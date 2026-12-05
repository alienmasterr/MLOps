import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from mlflow import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel
from sqlalchemy import create_engine, text

from mlops.core import previous_month, text_features   # ті самі функції, що й у тренуванні
from mlops.train import CAT, NUM

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ml-service")

MODEL_NAME = os.environ.get("MODEL_NAME", "toxicity-tfidf-lr")
ALIAS = os.environ.get("MODEL_ALIAS", "champion")
SERVING_MONTH = os.environ["SERVING_MONTH"]
HIDE_T = float(os.environ.get("HIDE_THRESHOLD", "0.9"))
REVIEW_T = float(os.environ.get("REVIEW_THRESHOLD", "0.5"))

engine = create_engine(os.environ["WAREHOUSE_URL"], pool_pre_ping=True, future=True)
STATE = {"model": None, "version": None, "rates": {}, "global_rate": None, "error": "starting"}

REQ = Counter("ml_requests_total", "requests", ["endpoint", "status"])
LAT = Histogram("ml_request_latency_seconds", "latency", ["endpoint"],
                buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5))
SCORE = Histogram("ml_prediction_score", "predicted toxicity", buckets=[i / 10 for i in range(1, 10)])
LOGERR = Counter("ml_request_log_errors_total", "failed request-log inserts")
READY = Gauge("ml_model_ready", "1 when model is loaded")
INFO = Gauge("ml_model_info", "loaded model", ["version", "alias"])

DDL = """
CREATE SCHEMA IF NOT EXISTS monitoring;
CREATE TABLE IF NOT EXISTS monitoring.prediction_log (
  id BIGSERIAL PRIMARY KEY, ts TIMESTAMPTZ NOT NULL DEFAULT now(), request_id TEXT NOT NULL UNIQUE,
  model_name TEXT NOT NULL, model_version TEXT NOT NULL,
  text_length INTEGER NOT NULL, upper_ratio DOUBLE PRECISION NOT NULL, exclamation_count INTEGER NOT NULL,
  is_reply INTEGER NOT NULL, publication_id INTEGER NOT NULL,
  publication_toxic_rate_prev_month DOUBLE PRECISION NOT NULL,
  prediction DOUBLE PRECISION NOT NULL, comment_text TEXT, label INTEGER);
CREATE INDEX IF NOT EXISTS prediction_log_ts ON monitoring.prediction_log (ts DESC);
"""
INSERT = text("""INSERT INTO monitoring.prediction_log
  (request_id, model_name, model_version, text_length, upper_ratio, exclamation_count, is_reply,
   publication_id, publication_toxic_rate_prev_month, prediction, comment_text)
  VALUES (:request_id, :model_name, :model_version, :text_length, :upper_ratio, :exclamation_count,
          :is_reply, :publication_id, :publication_toxic_rate_prev_month, :prediction, :comment_text)""")


def load_once() -> None:
    prev = previous_month(SERVING_MONTH)
    with engine.begin() as conn:
        conn.exec_driver_sql(DDL)
        rows = conn.execute(text("""SELECT publication_id, toxic_rate, n_comments, n_toxic
                                    FROM dwh.publication_month_stats WHERE batch_month = :p"""),
                            {"p": prev}).all()
    if not rows:
        raise RuntimeError(f"no publication_month_stats for {prev}")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS).version
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    STATE.update(model=model, version=str(version), error=None,
                 rates={int(r[0]): float(r[1]) for r in rows},
                 global_rate=sum(r[3] for r in rows) / sum(r[2] for r in rows))
    INFO.labels(version=str(version), alias=ALIAS).set(1)
    READY.set(1)
    log.info("loaded %s v%s (alias %s)", MODEL_NAME, version, ALIAS)


def load_loop() -> None:
    while True:
        try:
            load_once()
            return
        except Exception as e:                      # пода лишається not ready, поки модель не з'явиться
            STATE["error"] = f"{type(e).__name__}: {e}"[:300]
            log.warning("model not loaded: %s", STATE["error"])
            time.sleep(15)


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=load_loop, daemon=True).start()
    yield


app = FastAPI(title="toxicity-ml", lifespan=lifespan)


@app.middleware("http")
async def metrics_mw(request: Request, call_next):
    t0, status = time.perf_counter(), 500
    try:
        resp = await call_next(request)
        status = resp.status_code
        return resp
    finally:
        if request.url.path in ("/predict", "/feedback"):
            REQ.labels(request.url.path, str(status)).inc()
            LAT.labels(request.url.path).observe(time.perf_counter() - t0)


class PredictIn(BaseModel):
    comment_text: str
    publication_id: int
    parent_id: Optional[int] = None


class FeedbackIn(BaseModel):
    request_id: str
    label: int


def write_log(rec: dict) -> None:
    try:
        with engine.begin() as c:
            c.execute(INSERT, rec)
    except Exception:
        LOGERR.inc()
        log.exception("request log insert failed")


@app.get("/health")
def health():
    if STATE["model"] is None:
        return JSONResponse({"status": "not_ready", "reason": STATE["error"]}, status_code=503)
    return {"status": "ok", "model_name": MODEL_NAME, "model_version": STATE["version"], "alias": ALIAS,
            "image_commit": os.environ.get("GIT_COMMIT", "unknown")}


@app.post("/predict")
def predict(req: PredictIn, bg: BackgroundTasks):
    if STATE["model"] is None:
        raise HTTPException(503, f"model not loaded: {STATE['error']}")
    f = text_features(pd.Series([req.comment_text]))
    rate = STATE["rates"].get(req.publication_id, STATE["global_rate"])
    X = pd.DataFrame([{
        "text_length": float(f["text_length"].iloc[0]),
        "upper_ratio": float(f["upper_ratio"].iloc[0]),
        "exclamation_count": float(f["exclamation_count"].iloc[0]),
        "is_reply": float(req.parent_id is not None),
        "publication_toxic_rate_prev_month": rate,
        "publication_id": req.publication_id,
        "comment_text": req.comment_text}])[NUM + CAT + ["comment_text"]]
    score = float(STATE["model"].predict_proba(X)[:, 1][0])
    SCORE.observe(score)
    rid = str(uuid.uuid4())
    bg.add_task(write_log, {
        "request_id": rid, "model_name": MODEL_NAME, "model_version": STATE["version"],
        "text_length": int(X["text_length"].iloc[0]), "upper_ratio": float(X["upper_ratio"].iloc[0]),
        "exclamation_count": int(X["exclamation_count"].iloc[0]), "is_reply": int(X["is_reply"].iloc[0]),
        "publication_id": req.publication_id, "publication_toxic_rate_prev_month": float(rate),
        "prediction": score, "comment_text": req.comment_text})
    decision = "hide" if score >= HIDE_T else "review" if score >= REVIEW_T else "publish"
    return {"request_id": rid, "toxicity_score": score, "decision": decision, "model_version": STATE["version"]}


@app.post("/feedback")
def feedback(fb: FeedbackIn):
    with engine.begin() as c:
        n = c.execute(text("UPDATE monitoring.prediction_log SET label = :l WHERE request_id = :r"),
                      {"l": fb.label, "r": fb.request_id}).rowcount
    if n == 0:
        raise HTTPException(404, "unknown request_id")
    return {"updated": n}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
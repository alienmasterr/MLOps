import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel
from sqlalchemy import text

from mlops import core
from mlops.rag.config import file_hash, index_id, load
from mlops.rag.llm_client import chat, render
from mlops.rag.retrieve import _embedder, retrieve

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("llm-service")

cfg = load()
engine = core.get_engine()
STATE = {"ready": False, "error": "starting"}

REQ = Counter("llm_requests_total", "requests", ["endpoint", "status"])
LAT = Histogram("llm_request_latency_seconds", "end-to-end latency", ["endpoint"],
                buckets=(.1, .25, .5, 1, 2.5, 5, 10, 20, 40, 80))
TIN = Counter("llm_tokens_in_total", "prompt tokens (provider-reported)")
TOUT = Counter("llm_tokens_out_total", "completion tokens (provider-reported)")
LLMERR = Counter("llm_upstream_errors_total", "errors from the LLM API")
READY = Gauge("llm_ready", "1 when index and embedder are ready")


def check_ready() -> None:
    _embedder(cfg["embedding"]["model"])
    with engine.connect() as c:
        row = c.execute(text("SELECT n_chunks FROM rag.index_meta WHERE index_id = :i"),
                        {"i": index_id(cfg)}).first()
    if row is None:
        raise RuntimeError("vector index not found: run `make rag-index`")
    if not os.environ.get(cfg["llm"]["api_key_env"]):
        raise RuntimeError(f"{cfg['llm']['api_key_env']} is not set")
    STATE.update(ready=True, error=None)
    READY.set(1)
    log.info("ready: %d chunks, llm=%s", row[0], cfg["llm"]["model"])


def ready_loop() -> None:
    while True:
        try:
            check_ready()
            return
        except Exception as e:
            STATE["error"] = f"{type(e).__name__}: {e}"[:300]
            log.warning("not ready: %s", STATE["error"])
            time.sleep(15)


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=ready_loop, daemon=True).start()
    yield


app = FastAPI(title="toxicity-llm", lifespan=lifespan)


@app.middleware("http")
async def metrics_mw(request: Request, call_next):
    t0, status = time.perf_counter(), 500
    try:
        resp = await call_next(request)
        status = resp.status_code
        return resp
    finally:
        if request.url.path == "/ask":
            REQ.labels("/ask", str(status)).inc()
            LAT.labels("/ask").observe(time.perf_counter() - t0)


class AskIn(BaseModel):
    question: str


@app.get("/health")
def health():
    if not STATE["ready"]:
        return JSONResponse({"status": "not_ready", "reason": STATE["error"]}, status_code=503)
    return {"status": "ok", "llm_model": cfg["llm"]["model"], "top_k": cfg["retrieval"]["top_k"],
            "image_commit": os.environ.get("GIT_COMMIT", "unknown")}


@app.post("/ask")
def ask(req: AskIn):
    if not STATE["ready"]:
        raise HTTPException(503, STATE["error"])
    hits = retrieve(engine, cfg, req.question)
    ctx = "\n\n".join(f"[{h['doc_id']}] {h['text']}" for h in hits)
    try:
        r = chat(cfg["llm"], render(cfg["prompts"]["answer"], context=ctx, question=req.question))
    except Exception as e:
        LLMERR.inc()
        raise HTTPException(502, f"LLM upstream error: {type(e).__name__}")
    TIN.inc(r["tin"])
    TOUT.inc(r["tout"])
    return {"answer": r["text"], "sources": [h["doc_id"] for h in hits], "llm_latency_s": r["latency"],
            "tokens_in": r["tin"], "tokens_out": r["tout"], "llm_model": cfg["llm"]["model"],
            "prompt_hash": file_hash(cfg["prompts"]["answer"])}
    
class RetrieveIn(BaseModel):
    query: str
    top_k: Optional[int] = None

@app.post("/retrieve")
def retrieve_chunks(req: RetrieveIn):
    if not STATE["ready"]:
        raise HTTPException(503, STATE["error"])
    hits = retrieve(engine, cfg, req.query, req.top_k)
    return {"chunks": [{"doc_id": h["doc_id"], "chunk_id": h["chunk_id"],
                        "score": float(h["score"]), "text": h["text"]} for h in hits]}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
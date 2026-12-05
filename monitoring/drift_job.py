import argparse
import logging
import os
import time
from pathlib import Path

import pandas as pd
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
from sklearn.metrics import average_precision_score
from sqlalchemy import create_engine, text

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("drift")

NUMERIC = ["text_length", "upper_ratio", "exclamation_count", "publication_toxic_rate_prev_month", "score"]
CATEG = ["is_reply", "publication_id"]
COLS = NUMERIC + CATEG
REF = Path(os.environ.get("REFERENCE_PATH", "monitoring/reference/reference.parquet"))


def fetch_window(engine, minutes: int, max_rows: int) -> pd.DataFrame:
    q = text("""SELECT ts, text_length, upper_ratio, exclamation_count, is_reply, publication_id,
                       publication_toxic_rate_prev_month, prediction AS score, label
                FROM monitoring.prediction_log
                WHERE ts > now() - (:m * interval '1 minute')
                ORDER BY ts DESC LIMIT :n""")
    return pd.read_sql(q, engine, params={"m": minutes, "n": max_rows})


def window_age(engine) -> float:
    with engine.connect() as c:
        v = c.execute(text("SELECT EXTRACT(EPOCH FROM now() - max(ts)) FROM monitoring.prediction_log")).scalar()
    return float(v) if v is not None else 1e9


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df[COLS].copy()
    for c in NUMERIC:
        d[c] = d[c].astype(float)
    d["is_reply"] = d["is_reply"].astype(int)
    d["publication_id"] = d["publication_id"].astype(str)
    return d


def run_drift(ref: pd.DataFrame, cur: pd.DataFrame):
    from evidently.metric_preset import DataDriftPreset
    from evidently.pipeline.column_mapping import ColumnMapping
    from evidently.report import Report
    cm = ColumnMapping(numerical_features=NUMERIC, categorical_features=CATEG)
    rep = Report(metrics=[DataDriftPreset(num_stattest="ks", cat_stattest="chisquare",
                                          stattest_threshold=0.05)])
    rep.run(reference_data=ref, current_data=cur, column_mapping=cm)
    by = None
    for m in rep.as_dict()["metrics"]:
        if "drift_by_columns" in m.get("result", {}):
            by = m["result"]["drift_by_columns"]
    if by is None:
        raise RuntimeError("drift_by_columns not found: потрібен Evidently 0.4.x (legacy API)")
    return rep, by


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--html")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()

    engine = create_engine(os.environ["WAREHOUSE_URL"], future=True)
    minutes = int(os.environ.get("WINDOW_MINUTES", "60"))
    max_rows = int(os.environ.get("WINDOW_MAX_ROWS", "300"))
    min_rows = int(os.environ.get("MIN_ROWS", "50"))
    ref = pd.read_parquet(REF)
    try:
        cur, age = fetch_window(engine, minutes, max_rows), window_age(engine)
    except Exception as e:
        log.warning("request log unreadable: %s", e)
        cur, age = pd.DataFrame(columns=COLS + ["label", "ts"]), 1e9

    reg = CollectorRegistry()
    gauge = lambda n, d, labels=(): Gauge(n, d, list(labels), registry=reg)
    gauge("drift_window_rows", "rows in the current window").set(len(cur))
    gauge("drift_window_age_seconds", "age of the newest logged request").set(age)
    gauge("drift_reference_rows", "rows in the reference window").set(len(ref))
    gauge("drift_last_run_timestamp", "unix time of this run").set(time.time())

    if len(cur) >= min_rows:
        rep, by = run_drift(prepare(ref), prepare(cur))
        detected = {c: bool(v["drift_detected"]) for c, v in by.items()}
        share = sum(detected.values()) / len(detected)
        gauge("drift_share_of_drifted_columns", "share of drifted columns").set(share)
        sc, dt = gauge("drift_feature_score", "p-value of the drift test", ["feature"]), \
            gauge("drift_feature_detected", "1 if drift detected", ["feature"])
        for c, v in by.items():
            sc.labels(feature=c).set(float(v["drift_score"]))
            dt.labels(feature=c).set(float(detected[c]))
            log.info("%-36s p=%.4g  drift=%s  (%s)", c, v["drift_score"], detected[c], v.get("stattest_name"))
        log.info("rows=%d  share_of_drifted_columns=%.3f", len(cur), share)
        lab = cur.dropna(subset=["label"])
        gauge("quality_labeled_rows", "labelled rows in the window").set(len(lab))
        if len(lab) >= 20 and lab["label"].nunique() == 2:
            ap_ = average_precision_score(lab["label"].astype(int), lab["score"].astype(float))
            gauge("quality_pr_auc", "PR-AUC on labelled rows of the window").set(ap_)
            log.info("quality: labelled=%d PR-AUC=%.3f", len(lab), ap_)
        if a.html:
            rep.save_html(a.html)
    else:
        log.info("window too small: %d < %d rows, drift not computed", len(cur), min_rows)

    if not a.no_push:
        push_to_gateway(os.environ.get("PUSHGATEWAY_URL", "http://pushgateway:9091"),
                        job="drift_job", registry=reg)
        log.info("pushed to pushgateway")


if __name__ == "__main__":
    main()
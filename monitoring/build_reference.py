import argparse
import json
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from mlops import core
from mlops.train import CAT, MODEL_NAME, NUM, TRAIN, data_version, load_frame

ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="start", default=TRAIN[0])
ap.add_argument("--to", dest="end", default=TRAIN[1])
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{mv.version}")

df = load_frame(core.get_engine(), a.start, a.end)
s = df.sample(n=a.n, random_state=a.seed).reset_index(drop=True)
s["score"] = model.predict_proba(s[NUM + CAT + ["comment_text"]])[:, 1]
out = s[["text_length", "upper_ratio", "exclamation_count", "publication_toxic_rate_prev_month",
         "score", "is_reply", "publication_id"]].copy()
out["is_reply"] = out["is_reply"].astype(int)

d = Path("monitoring/reference")
d.mkdir(parents=True, exist_ok=True)
out.to_parquet(d / "reference.parquet", index=False)
(d / "reference_meta.json").write_text(json.dumps({
    "months": f"{a.start}..{a.end}", "n": a.n, "seed": a.seed, "data_version": data_version(),
    "model_name": MODEL_NAME, "model_version": str(mv.version)}, indent=2))
print("reference:", out.shape, "model v", mv.version)
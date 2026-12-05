import argparse
import time
from collections import Counter

import numpy as np
import pandas as pd
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8001")
ap.add_argument("--month", default="2017-07")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--shift", choices=["none", "shout"], default="none")
ap.add_argument("--fraction", type=float, default=0.4)
ap.add_argument("--feedback", action="store_true", help="після запитів відправити істинні мітки")
a = ap.parse_args()

df = pd.read_parquet(f"data/raw/{a.month}.parquet")
df = df[df["comment_text"].fillna("").str.strip() != ""].sample(n=a.n, random_state=a.seed).reset_index(drop=True)
rng = np.random.default_rng(a.seed)
mask = (rng.random(len(df)) < a.fraction) if a.shift != "none" else np.zeros(len(df), dtype=bool)
texts = df["comment_text"].where(~mask, df["comment_text"].str.upper() + "!!!")

s, ids, lat, decisions, errors, version = requests.Session(), [], [], Counter(), 0, None
for i, row in df.iterrows():
    body = {"comment_text": texts[i], "publication_id": int(row["publication_id"]),
            "parent_id": None if pd.isna(row["parent_id"]) else int(row["parent_id"])}
    t0 = time.perf_counter()
    r = s.post(f"{a.url}/predict", json=body, timeout=30)
    lat.append(time.perf_counter() - t0)
    if r.status_code != 200:
        errors += 1
        continue
    j = r.json()
    ids.append((j["request_id"], int(row["toxicity"] >= 0.5)))
    decisions[j["decision"]] += 1
    version = j["model_version"]
    time.sleep(0.02)

if a.feedback:
    time.sleep(3)
    for rid, label in ids:
        s.post(f"{a.url}/feedback", json={"request_id": rid, "label": label}, timeout=30)

print(f"sent={len(df)} shifted_rows={int(mask.sum())} errors={errors} model_version={version} decisions={dict(decisions)}")
print(f"client latency: p50={np.percentile(lat, 50) * 1000:.0f} ms  p95={np.percentile(lat, 95) * 1000:.0f} ms")
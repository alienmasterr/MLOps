import os
import subprocess
import sys

import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
try:
    mv = MlflowClient().get_model_version_by_alias("toxicity-tfidf-lr", "champion")
    print(f"champion is v{mv.version}: nothing to do")
    sys.exit(0)
except Exception as e:
    print("no champion in the registry yet:", type(e).__name__)

env = {**os.environ, "PYTHONPATH": "src"}
for cmd in (["make", "pull-data"],
            [sys.executable, "-m", "mlops.run_batch", "--from", "2016-03", "--to", "2017-06"],
            ["make", "train-register"]):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)
import os
import sys

import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
MlflowClient().set_registered_model_alias("toxicity-tfidf-lr", "champion", sys.argv[1])
print("champion ->", sys.argv[1])
from __future__ import annotations
import mlflow
from ai_tds.config import settings


def init_mlflow() -> None:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.experiment_name)

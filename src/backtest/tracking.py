"""Log experiments to a local MLflow store (mlruns/mlflow.db, git-ignored).

Browse them with:
  mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
"""

from __future__ import annotations

import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "mlruns" / "mlflow.db"


def log_run(experiment: str, run_name: str, params: dict, metrics: dict) -> None:
    """Record one run. Does nothing (with a warning) if MLflow is unavailable."""
    try:
        import mlflow
    except ImportError:
        logging.warning("mlflow not installed; skipping experiment logging")
        return
    STORE.parent.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{STORE.as_posix()}")
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})

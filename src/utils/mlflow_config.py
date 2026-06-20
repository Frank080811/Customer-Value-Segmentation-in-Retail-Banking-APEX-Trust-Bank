import mlflow
import os
from src.config import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME


def configure_mlflow():
    """
    Configure MLflow for both local and container environments.
    """

    # ==========================================
    # Set Tracking URI
    # ==========================================
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # ==========================================
    # LOCAL ARTIFACT STORE
    # ==========================================
    if "localhost" in MLFLOW_TRACKING_URI or "127.0.0.1" in MLFLOW_TRACKING_URI:
        os.environ["MLFLOW_ARTIFACT_URI"] = "file:./mlruns"

    # ==========================================
    # Set Experiment
    # ==========================================
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # ==========================================
    # Debug Info
    # ==========================================
    print("✅ MLflow configured successfully")
    print(f"📍 Tracking URI: {MLFLOW_TRACKING_URI}")
    print(f"🧪 Experiment: {MLFLOW_EXPERIMENT_NAME}")
    print(f"📦 Artifact URI: {os.environ.get('MLFLOW_ARTIFACT_URI', 'default (server-defined)')}")
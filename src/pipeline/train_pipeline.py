import joblib
import logging
import mlflow
import os
import tempfile
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from src.data.data_loader import load_data
from src.config.database import engine
from src.data.preprocessing import preprocess
from src.utils.mlflow_config import configure_mlflow
from src.features.feature_engineering import (
    build_features,
    log_transform,
    select_features,
)
from src.features.rfm import compute_rfm
from src.models.clustering import train_kmeans, train_hdbscan


from src.config.settings import (
    MODEL_PATH,
    SCALER_PATH,
    OUTPUT_PATH,
)

logging.basicConfig(level=logging.INFO)


# ==========================================
# SAFE SILHOUETTE (FOR LARGE DATASETS)
# ==========================================
def safe_silhouette(X, labels, sample_size=10000):
    try:
        if len(X) > sample_size:
            idx = np.random.choice(len(X), sample_size, replace=False)
            return silhouette_score(X[idx], labels[idx])
        return silhouette_score(X, labels)
    except Exception:
        return -1


def run_pipeline(retrain: bool = True):

    try:
        logging.info("🚀 Starting training pipeline")

        # ==========================================
        # MLFLOW SETUP
        # ==========================================
        configure_mlflow()

        with mlflow.start_run():

            # ==========================================
            # Load Data
            # ==========================================
            df = load_data(source="mongo")
            logging.info(f"Data loaded: {df.shape}")

            # ==========================================
            # Preprocess
            # ==========================================
            df = preprocess(df)

            # ==========================================
            # Feature Engineering
            # ==========================================
            customer_df = build_features(df)

            # ==========================================
            # Transform
            # ==========================================
            customer_df = log_transform(customer_df)

            # ==========================================
            # Select Features
            # ==========================================
            X = select_features(customer_df)

            # ==========================================
            # Scaling
            # ==========================================
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # ==========================================
            # Train Models
            # ==========================================
            logging.info("Training KMeans...")
            kmeans_model, kmeans_labels, _ = train_kmeans(X_scaled)

            logging.info("Training HDBSCAN...")
            hdbscan_model, hdbscan_labels, _ = train_hdbscan(X_scaled)

            # ==========================================
            # Evaluate Models (SAFE)
            # ==========================================
            kmeans_score = safe_silhouette(X_scaled, kmeans_labels)
            hdbscan_score = safe_silhouette(X_scaled, hdbscan_labels)

            # ==========================================
            # Model Selection
            # ==========================================
            if hdbscan_score > kmeans_score:
                model = hdbscan_model
                labels = hdbscan_labels
                score = hdbscan_score
                model_name = "HDBSCAN"
            else:
                model = kmeans_model
                labels = kmeans_labels
                score = kmeans_score
                model_name = "KMeans"

            logging.info(f"Selected Model: {model_name}")

            customer_df["cluster"] = labels

            # ==========================================
            # RFM Segmentation
            # ==========================================
            rfm_df = compute_rfm(customer_df)
            customer_df = customer_df.merge(rfm_df, on="CustomerID", how="left")

            # ==========================================
            # Business Labels
            # ==========================================
            cluster_map = {
                0: "Dormant High Spenders",
                1: "Loyal Low Value",
                2: "High Value Customers",
                3: "Inactive Customers",
            }

            customer_df["segment"] = customer_df["cluster"].map(cluster_map)

            # ==========================================
            # Ensure directories exist
            # ==========================================
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
            os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

            # ==========================================
            # Save locally
            # ==========================================
            joblib.dump(model, MODEL_PATH)
            joblib.dump(scaler, SCALER_PATH)
            customer_df.to_csv(OUTPUT_PATH, index=False)

            # ==========================================
            # Save locally
            # ==========================================
            customer_df.to_sql(
                "customer_segments",
                engine,
                if_exists="replace",
                index=False
            )

            # ==========================================
            # MLflow Logging
            # ==========================================
            mlflow.log_param("model_type", model_name)
            mlflow.log_metric("silhouette_score", score)

            if model_name == "KMeans":
                mlflow.log_param("n_clusters", model.n_clusters)

            # ==========================================
            # ARTIFACT LOGGING
            # ==========================================
            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    model_file = os.path.join(tmp_dir, "model.pkl")
                    joblib.dump(model, model_file)
                    mlflow.log_artifact(model_file, artifact_path="model")

                mlflow.log_artifact(SCALER_PATH, artifact_path="scaler")

            except Exception as artifact_error:
                logging.warning(f"⚠️ Artifact logging skipped: {artifact_error}")

            logging.info(
                f"✅ Pipeline complete | Model: {model_name} | Score: {score}"
            )

    except Exception as e:
        logging.error(f"❌ Pipeline failed: {str(e)}")
        raise


if __name__ == "__main__":
    run_pipeline()
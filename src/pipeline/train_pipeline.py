import joblib
import logging
import mlflow
import os
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.data.data_loader import load_data
from src.config.database import engine
from src.data.preprocessing import preprocess
from src.utils.mlflow_config import configure_mlflow
from src.features.feature_engineering import (
    build_features,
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
# SAFE SILHOUETTE
# ==========================================
def safe_silhouette(X, labels, sample_size=10000):

    try:
        if len(set(labels)) <= 1:
            return -1

        if len(X) > sample_size:
            idx = np.random.choice(len(X), sample_size, replace=False)
            return silhouette_score(X[idx], labels[idx])

        return silhouette_score(X, labels)

    except Exception as e:
        logging.warning(f"Silhouette failed: {e}")
        return -1


# ==========================================
# 🔥 SMART CLUSTER LABELING
# ==========================================
def label_clusters(df):

    summary = df.groupby("cluster").agg({
        "total_transaction_amount": "mean",
        "transaction_frequency": "mean",
        "recency_days": "mean"
    }).reset_index()

    summary["score"] = (
        0.5 * (summary["total_transaction_amount"] / summary["total_transaction_amount"].max()) +
        0.3 * (summary["transaction_frequency"] / summary["transaction_frequency"].max()) +
        0.2 * (1 - summary["recency_days"] / summary["recency_days"].max())
    )

    summary = summary.sort_values(by="score", ascending=False).reset_index(drop=True)

    labels = {}
    n = len(summary)

    for i, row in summary.iterrows():

        cluster = int(row["cluster"])

        if i == 0:
            labels[cluster] = "High Value Customers"

        elif i <= n * 0.3:
            labels[cluster] = "Loyal Customers"

        elif i >= n * 0.8:
            labels[cluster] = "Inactive Customers"

        else:
            labels[cluster] = "Low Value Customers"

    logging.info(f"🔥 FINAL Balanced Cluster labeling: {labels}")

    return labels

# ==========================================
# MAIN PIPELINE
# ==========================================
def run_pipeline(retrain: bool = True):

    try:
        logging.info("🚀 Starting training pipeline")

        use_mlflow = False

        if use_mlflow:
            configure_mlflow()
            mlflow.start_run()

        # ==========================
        # LOAD DATA
        # ==========================
        df = load_data(source="mongo")
        logging.info(f"Data loaded: {df.shape}")

        if df.empty:
            raise ValueError("Dataset is empty")

        # ==========================
        # PREPROCESS
        # ==========================
        df = preprocess(df)

        # ==========================
        # FEATURE ENGINEERING
        # ==========================
        customer_df = build_features(df)

        # ==========================
        # SELECT FEATURES
        # ==========================
        X = select_features(customer_df)

        logging.info(f"Features used: {list(X.columns)}")

        # ==========================
        # SCALE
        # ==========================
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # store feature order
        scaler.feature_names_in_ = np.array(X.columns)

        # ==========================
        # 🔥 PCA
        # ==========================
        pca = PCA(n_components=0.95, random_state=42)
        X_reduced = pca.fit_transform(X_scaled)

        logging.info(f"PCA reduced dimensions: {X_reduced.shape[1]}")

        # ==========================
        # TRAIN MODELS
        # ==========================
        logging.info("Training KMeans...")
        kmeans_model, kmeans_labels, _ = train_kmeans(X_reduced)

        logging.info("Training HDBSCAN...")
        hdbscan_model, hdbscan_labels, _ = train_hdbscan(X_reduced)

        # ==========================
        # EVALUATE
        # ==========================
        kmeans_score = safe_silhouette(X_reduced, kmeans_labels)
        hdbscan_score = safe_silhouette(X_reduced, hdbscan_labels)

        logging.info(f"KMeans Score: {kmeans_score}")
        logging.info(f"HDBSCAN Score: {hdbscan_score}")

        # ==========================
        # SELECT BEST MODEL
        # ==========================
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

        logging.info(f"✅ Selected Model: {model_name}")

        customer_df["cluster"] = labels

        # ==========================
        # 🔥 SMART SEGMENT LABELING
        # ==========================
        cluster_map = label_clusters(customer_df)
        customer_df["segment"] = customer_df["cluster"].map(cluster_map)

        # ==========================
        # RFM ANALYSIS
        # ==========================
        rfm_df = compute_rfm(customer_df)
        customer_df = customer_df.merge(rfm_df, on="CustomerID", how="left")

        # ==========================
        # SAVE ARTIFACTS
        # ==========================
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

        joblib.dump({
            "model": model,
            "scaler": scaler,
            "pca": pca,
            "features": list(X.columns)
        }, MODEL_PATH)

        customer_df.to_csv(OUTPUT_PATH, index=False)

        # ==========================
        # SAVE TO POSTGRES 
        # ==========================
        try:
            customer_df.to_sql(
                "customer_segments",
                engine,
                if_exists="replace",
                index=False
            )
            logging.info("✅ Saved to PostgreSQL")
        except Exception as db_error:
            logging.warning(f"⚠️ DB write skipped: {db_error}")

        # ==========================
        # MLFLOW LOGGING
        # ==========================
        if use_mlflow:
            mlflow.log_param("model_type", model_name)
            mlflow.log_metric("silhouette_score", score)
            mlflow.end_run()

        logging.info(
            f"✅ Pipeline complete | Model: {model_name} | Score: {score}"
        )

    except Exception as e:
        logging.error(f"❌ Pipeline failed: {str(e)}")
        raise


if __name__ == "__main__":
    run_pipeline()
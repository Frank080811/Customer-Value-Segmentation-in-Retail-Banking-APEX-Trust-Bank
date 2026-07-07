# src/pipeline/train_pipeline.py

import joblib
import logging
import os
import numpy as np
import pandas as pd

from pymongo import MongoClient

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.config.database import get_engine
from src.data.preprocessing import preprocess
from src.features.feature_engineering import build_features, select_features
from src.features.rfm import compute_rfm
from src.models.clustering import train_kmeans
from src.config.settings import MODEL_PATH, OUTPUT_PATH

logging.basicConfig(level=logging.INFO)


# ==========================
# LOAD FROM MONGO
# ==========================
def load_training_data():
    logging.info("📥 Loading data from MongoDB...")

    mongo_uri = os.getenv("MONGO_URI")

    if not mongo_uri:
        raise ValueError("❌ MONGO_URI not set")

    try:
        client = MongoClient(mongo_uri)

        # DATABASE
        db = client["Apex_trust_customer_transactions"]

        # COLLECTION
        collection = db["Apex_Customer"]

        # FETCH DATA
        data = list(collection.find({}, {"_id": 0}))

        if not data:
            raise ValueError("❌ No data found in MongoDB collection")

        df = pd.DataFrame(data)

        logging.info(f"Loaded data shape: {df.shape}")

        return df

    except Exception as e:
        logging.error(f"❌ MongoDB load failed: {e}")
        raise


# ==========================
# SAFE SILHOUETTE
# ==========================
def safe_silhouette(X, labels):
    try:
        if len(set(labels)) <= 1:
            return -1
        return silhouette_score(X, labels)
    except Exception as e:
        logging.warning(f"Silhouette failed: {e}")
        return -1


# ==========================
# CLUSTER LABELING
# ==========================
def label_clusters(df):

    summary = df.groupby("cluster").agg({
        "total_transaction_amount": "mean",
        "transaction_frequency": "mean",
        "recency_days": "mean"
    })

    labels = {}

    for cluster, row in summary.iterrows():

        if row["total_transaction_amount"] >= summary["total_transaction_amount"].quantile(0.75):
            labels[cluster] = "High Value Customers"

        elif row["transaction_frequency"] > summary["transaction_frequency"].mean():
            labels[cluster] = "Loyal Customers"

        elif row["recency_days"] > summary["recency_days"].mean():
            labels[cluster] = "Inactive Customers"

        else:
            labels[cluster] = "Low Value Customers"

    logging.info(f"🔥 Cluster labels: {labels}")

    return labels


# ==========================
# SAVE TO POSTGRES
# ==========================
def save_to_postgres(df):

    engine = get_engine()

    if engine is None:
        raise Exception("❌ DB engine not available")

    df.to_sql(
        "customer_segments",
        engine,
        if_exists="replace",
        index=False
    )

    logging.info("✅ Saved to PostgreSQL (customer_segments)")


# ==========================
# MAIN PIPELINE
# ==========================
def run_pipeline():

    logging.info("🚀 Starting training pipeline")

    # ==========================
    # LOAD DATA
    # ==========================
    df = load_training_data()

    # ==========================
    # PREPROCESS
    # ==========================
    df = preprocess(df)

    # ==========================
    # FEATURE ENGINEERING
    # ==========================
    customer_df = build_features(df)

    if customer_df.empty:
        raise ValueError("❌ Feature engineering failed")

    # ==========================
    # SELECT FEATURES
    # ==========================
    X = select_features(customer_df)

    if X.isnull().any().any():
        raise ValueError("❌ Missing values in features")

    logging.info(f"✅ Features used: {list(X.columns)}")

    # ==========================
    # TRANSFORM
    # ==========================
    X = np.log1p(X)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    scaler.feature_names_in_ = np.array(X.columns)

    # ==========================
    # PCA
    # ==========================
    pca = PCA(n_components=0.95, random_state=42)
    X_reduced = pca.fit_transform(X_scaled)

    logging.info(f"📉 PCA components: {X_reduced.shape[1]}")

    # ==========================
    # TRAIN MODEL
    # ==========================
    logging.info("🤖 Training KMeans...")
    model, labels, _ = train_kmeans(X_reduced)

    score = safe_silhouette(X_reduced, labels)
    logging.info(f"✅ Model Score: {score}")

    customer_df["cluster"] = labels

    # ==========================
    # LABEL CLUSTERS
    # ==========================
    cluster_map = label_clusters(customer_df)
    customer_df["segment"] = customer_df["cluster"].map(cluster_map)

    # ==========================
    # RFM
    # ==========================
    rfm_df = compute_rfm(customer_df)
    customer_df = customer_df.merge(rfm_df, on="CustomerID", how="left")

    # ==========================
    # SAVE PIPELINE
    # ==========================
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    pipeline = {
        "model": model,
        "scaler": scaler,
        "pca": pca,
        "features": list(X.columns),
        "cluster_map": cluster_map
    }

    joblib.dump(pipeline, MODEL_PATH)
    logging.info(f"✅ Pipeline saved → {MODEL_PATH}")

    # ==========================
    # SAVE CSV (BACKUP)
    # ==========================
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    customer_df.to_csv(OUTPUT_PATH, index=False)

    # ==========================
    # SAVE TO POSTGRES
    # ==========================
    try:
        save_to_postgres(customer_df)
    except Exception as e:
        logging.warning(f"⚠️ DB failed → CSV fallback: {e}")

    logging.info("🎯 PIPELINE COMPLETE")


# ==========================
# ENTRY POINT
# ==========================
if __name__ == "__main__":
    run_pipeline()
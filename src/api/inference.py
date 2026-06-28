import joblib
import numpy as np
import pandas as pd
import logging

from src.config.settings import MODEL_PATH

logging.basicConfig(level=logging.INFO)


# ==========================
# LOAD FULL PIPELINE
# ==========================
pipeline = joblib.load(MODEL_PATH)

if not isinstance(pipeline, dict):
    raise ValueError("❌ Model file is outdated. Please retrain and upload new pipeline.")

model = pipeline.get("model")
scaler = pipeline.get("scaler")
pca = pipeline.get("pca")
FEATURE_COLUMNS = pipeline.get("features")
cluster_map = pipeline.get("cluster_map", {})

# ==========================
# VALIDATION
# ==========================
if model is None:
    raise ValueError("❌ Model missing in pipeline")

if not hasattr(model, "predict"):
    logging.warning("⚠️ Model loaded but predict not detected — continuing anyway")

if scaler is None:
    raise ValueError("❌ Scaler missing in pipeline")

if pca is None:
    raise ValueError("❌ PCA missing in pipeline")

if FEATURE_COLUMNS is None:
    raise ValueError("❌ Feature list missing in pipeline")

logging.info(f"✅ Loaded pipeline with features: {FEATURE_COLUMNS}")


# ==========================
# PREPROCESS INPUT
# ==========================
def preprocess_input(data: dict):

    df = pd.DataFrame([data])

    # ==========================
    # BASE FEATURES
    # ==========================
    df["transaction_count"] = df.get("transaction_count", 0)
    df["total_transaction_amount"] = df.get("total_transaction_amount", 0)
    df["avg_account_balance"] = df.get("avg_account_balance", 0)
    df["recency_days"] = df.get("recency_days", 1)
    df["avg_transaction_amount"] = df.get("avg_transaction_amount", 0)
    df["high_value_transaction_rate"] = df.get("high_value_transaction_rate", 0)

    # ==========================
    # DERIVED FEATURES
    # ==========================
    df["transaction_frequency"] = df["transaction_count"] / (df["recency_days"] + 1)

    df["spending_intensity"] = df["total_transaction_amount"] / (
        df["transaction_count"] + 1
    )

    df["balance_to_spend_ratio"] = df["avg_account_balance"] / (
        df["total_transaction_amount"] + 1
    )

    df["high_value_ratio"] = df["high_value_transaction_rate"]

    df["value_score"] = (
        df["total_transaction_amount"] * df["transaction_frequency"]
    )

    # ==========================
    # ALIGN FEATURES
    # ==========================
    X = df.reindex(columns=FEATURE_COLUMNS)

    if X.isnull().any().any():
        raise ValueError("❌ Missing features after alignment")

    # ==========================
    # 🔥 SAME PIPELINE AS TRAINING
    # ==========================
    X = np.log1p(X)
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)

    return X_pca


# ==========================
# PREDICTION
# ==========================
def predict_segment(data: dict):

    try:
        X = preprocess_input(data)

        cluster = int(model.predict(X)[0])

        return {
            "cluster": cluster,
            "segment": cluster_map.get(cluster, "Unknown")
        }

    except Exception as e:
        logging.error(f"Inference error: {str(e)}")
        raise
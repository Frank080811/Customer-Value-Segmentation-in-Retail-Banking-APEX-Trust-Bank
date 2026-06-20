import joblib
import numpy as np
import pandas as pd
import logging

from src.config.settings import MODEL_PATH, SCALER_PATH

logging.basicConfig(level=logging.INFO)

# ---------------------------
# LOAD ARTIFACTS
# ---------------------------
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# 🔥 EXACT FEATURES USED DURING TRAINING
FEATURE_COLUMNS = [
    "transaction_count_log",
    "total_transaction_amount_log",
    "avg_account_balance_log",
    "recency_days_log",
    "avg_transaction_amount_log",
    "high_value_ratio_log",
    "spending_intensity_log",
    "transaction_frequency_log",
    "avg_balance_to_spend_ratio_log",
]

# ---------------------------
# FEATURE ENGINEERING (MATCH TRAINING)
# ---------------------------
def preprocess_input(data: dict):

    df = pd.DataFrame([data])

    # ---------------------------
    # BASIC FEATURES
    # ---------------------------
    df["transaction_count"] = df.get("transaction_count", 0)
    df["total_transaction_amount"] = df.get("total_transaction_amount", 0)
    df["avg_account_balance"] = df.get("avg_account_balance", 0)
    df["recency_days"] = df.get("recency_days", 1)
    df["avg_transaction_amount"] = df.get("avg_transaction_amount", 0)
    df["high_value_transaction_rate"] = df.get("high_value_transaction_rate", 0)

    # ---------------------------
    # 🔥 DERIVED FEATURES (CRITICAL FIX)
    # ---------------------------
    df["transaction_frequency"] = df["transaction_count"] / (df["recency_days"] + 1)

    df["spending_intensity"] = df["total_transaction_amount"] / (
        df["transaction_count"] + 1
    )

    df["avg_balance_to_spend_ratio"] = df["avg_account_balance"] / (
        df["total_transaction_amount"] + 1
    )

    df["high_value_ratio"] = df["high_value_transaction_rate"]

    # ---------------------------
    # LOG TRANSFORM
    # ---------------------------
    for col in [
        "transaction_count",
        "total_transaction_amount",
        "avg_account_balance",
        "recency_days",
        "avg_transaction_amount",
        "transaction_frequency",
        "spending_intensity",
        "avg_balance_to_spend_ratio",
        "high_value_ratio",
    ]:
        df[col + "_log"] = np.log1p(df[col])

    # ---------------------------
    # SELECT FEATURES
    # ---------------------------
    X = df[FEATURE_COLUMNS]

    return X


# ---------------------------
# PREDICTION
# ---------------------------
def predict_segment(data: dict):

    try:
        X = preprocess_input(data)

        # SAFETY CHECK
        if X.shape[1] != scaler.n_features_in_:
            raise ValueError(
                f"Feature mismatch: expected {scaler.n_features_in_}, got {X.shape[1]}"
            )

        X_scaled = scaler.transform(X)

        cluster = model.predict(X_scaled)[0]

        return {
            "cluster": int(cluster),
            "segment": map_cluster(cluster)
        }

    except Exception as e:
        logging.error(f"Inference error: {str(e)}")
        raise


# ---------------------------
# SEGMENT MAPPING
# ---------------------------
def map_cluster(cluster):

    cluster_map = {
        0: "Dormant High Spenders",
        1: "Loyal Low Value",
        2: "High Value",
        3: "Inactive"
    }

    return cluster_map.get(cluster, "Unknown")
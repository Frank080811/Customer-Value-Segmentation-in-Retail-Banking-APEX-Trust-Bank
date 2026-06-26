import joblib
import numpy as np
import pandas as pd
import logging

from src.config.settings import MODEL_PATH, SCALER_PATH

logging.basicConfig(level=logging.INFO)

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

FEATURE_COLUMNS = list(scaler.feature_names_in_)

logging.info(f"✅ Expected features: {FEATURE_COLUMNS}")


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
        raise ValueError("Missing features after alignment")

    return X


def predict_segment(data: dict):

    try:
        X = preprocess_input(data)

        X_scaled = scaler.transform(X)
        cluster = model.predict(X_scaled)[0]

        return {
            "cluster": int(cluster),
            "segment": map_cluster(cluster)
        }

    except Exception as e:
        logging.error(f"Inference error: {str(e)}")
        raise


def map_cluster(cluster):

    cluster_map = {
        0: "High Value Customers",
        1: "Loyal Customers",
        2: "Low Value Customers",
        3: "Inactive Customers"
    }

    return cluster_map.get(cluster, "Unknown")
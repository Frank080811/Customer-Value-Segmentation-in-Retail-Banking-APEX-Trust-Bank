import joblib
import numpy as np
import pandas as pd
import logging

from src.config.settings import MODEL_PATH
from src.api.monitoring import compute_drift

logging.basicConfig(level=logging.INFO)

# ==========================
# LOAD PIPELINE
# ==========================
try:
    pipeline = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"❌ Failed to load model pipeline: {e}")

if not isinstance(pipeline, dict):
    raise ValueError("❌ Model file is outdated. Please retrain pipeline.")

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
    raise ValueError("❌ Loaded model does not support prediction")

if scaler is None:
    raise ValueError("❌ Scaler missing in pipeline")

if pca is None:
    raise ValueError("❌ PCA missing in pipeline")

if FEATURE_COLUMNS is None:
    raise ValueError("❌ Feature list missing in pipeline")

logging.info(f"✅ Pipeline loaded successfully with features: {FEATURE_COLUMNS}")


# ==========================
# SAFE INPUT HANDLING
# ==========================
def safe_get(data, key, default=0.0):
    try:
        return float(data.get(key, default))
    except Exception:
        return default


# ==========================
# PREPROCESS INPUT
# ==========================
def preprocess_input(data: dict):

    df = pd.DataFrame([{
        "transaction_count": safe_get(data, "transaction_count", 0),
        "total_transaction_amount": safe_get(data, "total_transaction_amount", 0),
        "avg_account_balance": safe_get(data, "avg_account_balance", 0),
        "recency_days": safe_get(data, "recency_days", 1),
        "avg_transaction_amount": safe_get(data, "avg_transaction_amount", 0),
        "high_value_transaction_rate": safe_get(data, "high_value_transaction_rate", 0)
    }])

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
        missing_cols = X.columns[X.isnull().any()].tolist()
        raise ValueError(f"❌ Missing features after alignment: {missing_cols}")

    # ==========================
    # TRANSFORM
    # ==========================
    X_log = np.log1p(X)
    X_scaled = scaler.transform(X_log)
    X_pca = pca.transform(X_scaled)

    return X_pca, X  # 🔥 return both for drift


# ==========================
# PREDICTION + DRIFT
# ==========================
def predict_segment(data: dict):

    try:
        X_pca, X_raw = preprocess_input(data)

        cluster = int(model.predict(X_pca)[0])
        segment = cluster_map.get(cluster, "Unknown")

        # ==========================
        # 🔥 DRIFT CHECK
        # ==========================
        drift_result = None
        try:
            drift_result = compute_drift(X_raw)
        except Exception as drift_error:
            logging.warning(f"⚠️ Drift check failed: {drift_error}")

        logging.info(f"Prediction → Cluster: {cluster}, Segment: {segment}")

        return {
            "cluster": cluster,
            "segment": segment,
            "drift": drift_result  # 🔥 include drift output
        }

    except Exception as e:
        logging.error(f"❌ Inference error: {str(e)}")
        raise RuntimeError(f"Inference failed: {str(e)}")
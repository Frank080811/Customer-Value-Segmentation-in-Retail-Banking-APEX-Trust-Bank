import pandas as pd
from scipy.stats import ks_2samp
from src.config.database import get_engine

def compute_drift():

    engine = get_engine()

    if engine is None:
        return {"error": "DB not available"}

    try:
        train_df = pd.read_sql("SELECT * FROM customer_segments", engine)
        pred_df = pd.read_sql("SELECT * FROM prediction_logs", engine)

        if train_df.empty or pred_df.empty:
            return {"status": "insufficient data"}

        features = [
            "transaction_count",
            "total_transaction_amount",
            "avg_account_balance"
        ]

        drift_scores = {}

        for col in features:
            stat, p_value = ks_2samp(
                train_df[col].dropna(),
                pred_df[col].dropna()
            )

            drift_scores[col] = {
                "p_value": float(p_value),
                "drift_detected": p_value < 0.05
            }

        return drift_scores

    except Exception as e:
        return {"error": str(e)}
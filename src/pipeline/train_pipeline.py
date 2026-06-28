import joblib
import logging
import os
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.data.data_loader import load_data
from src.config.database import engine
from src.data.preprocessing import preprocess
from src.features.feature_engineering import build_features, select_features
from src.features.rfm import compute_rfm
from src.models.clustering import train_kmeans, train_hdbscan

from src.config.settings import MODEL_PATH, OUTPUT_PATH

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
# FINAL LABELING LOGIC
# ==========================================
def label_clusters(df):

    summary = df.groupby("cluster").agg({
        "total_transaction_amount": "mean",
        "transaction_frequency": "mean",
        "recency_days": "mean"
    })

    logging.info(f"📊 Cluster summary:\n{summary}")

    spend_q75 = summary["total_transaction_amount"].quantile(0.75)
    freq_mean = summary["transaction_frequency"].mean()
    recency_mean = summary["recency_days"].mean()

    labels = {}

    for cluster, row in summary.iterrows():

        if row["total_transaction_amount"] >= spend_q75:
            labels[cluster] = "High Value Customers"

        elif row["transaction_frequency"] > freq_mean:
            labels[cluster] = "Loyal Customers"

        elif row["recency_days"] > recency_mean:
            labels[cluster] = "Inactive Customers"

        else:
            labels[cluster] = "Low Value Customers"

    logging.info(f"🔥 FINAL Cluster labeling: {labels}")

    return labels


# ==========================================
# MAIN PIPELINE
# ==========================================
def run_pipeline():

    try:
        logging.info("🚀 Starting training pipeline")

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

        if customer_df.empty:
            raise ValueError("❌ Feature engineering produced empty dataset")

        # ==========================
        # SELECT FEATURES
        # ==========================
        X = select_features(customer_df)

        if X.isnull().any().any():
            raise ValueError("❌ Missing values detected in features")

        logging.info(f"Features used: {list(X.columns)}")

        # ==========================
        # LOG TRANSFORM
        # ==========================
        X = np.log1p(X)

        # ==========================
        # SCALE
        # ==========================
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 🔥 SAVE FEATURE ORDER (VERY IMPORTANT)
        scaler.feature_names_in_ = np.array(X.columns)

        # ==========================
        # PCA
        # ==========================
        pca = PCA(n_components=0.95, random_state=42)
        X_reduced = pca.fit_transform(X_scaled)

        logging.info(f"PCA reduced dimensions: {X_reduced.shape[1]}")

        # ==========================
        # TRAIN MODELS
        # ==========================
        logging.info("Training KMeans...")
        kmeans_model, kmeans_labels, _ = train_kmeans(X_reduced)

        # NOTE: HDBSCAN trained but NOT used (production safe)
        logging.info("Training HDBSCAN...")
        train_hdbscan(X_reduced)

        # ==========================
        # EVALUATE
        # ==========================
        kmeans_score = safe_silhouette(X_reduced, kmeans_labels)
        logging.info(f"KMeans Score: {kmeans_score}")

        # ==========================
        # SELECT MODEL (FORCED SAFE)
        # ==========================
        model = kmeans_model
        labels = kmeans_labels
        model_name = "KMeans (Production Safe)"

        logging.info("⚠️ Using KMeans only (predict-compatible)")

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
        # SAVE OUTPUT CSV
        # ==========================
        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
        customer_df.to_csv(OUTPUT_PATH, index=False)

        logging.info(f"✅ Output saved → {OUTPUT_PATH}")

        # ==========================
        # SAVE TO POSTGRES
        # ==========================
        try:
            if engine:
                customer_df.to_sql(
                    "customer_segments",
                    engine,
                    if_exists="replace",
                    index=False
                )
                logging.info("✅ Saved to PostgreSQL")

            else:
                raise Exception("DB not available")

        except Exception as db_error:
            logging.warning(f"⚠️ DB write failed: {db_error}")

            os.makedirs("data/segmented", exist_ok=True)
            fallback_path = "data/segmented/segmented_customers.csv"

            customer_df.to_csv(fallback_path, index=False)
            logging.info(f"✅ Saved to CSV fallback → {fallback_path}")

        logging.info("🎯 PIPELINE COMPLETE")

    except Exception as e:
        logging.error(f"❌ Pipeline failed: {str(e)}")
        raise


# ==========================================
# ENTRY POINT (FIXED POSITION)
# ==========================================
if __name__ == "__main__":
    run_pipeline()
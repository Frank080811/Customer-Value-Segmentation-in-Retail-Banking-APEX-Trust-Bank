import hdbscan
import numpy as np
import logging

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

logging.basicConfig(level=logging.INFO)


# ==========================
# SAFE SILHOUETTE
# ==========================
def safe_silhouette(X, labels):

    try:
        unique_labels = set(labels)

        # ❌ invalid clustering cases
        if len(unique_labels) <= 1:
            return -1

        # remove noise for HDBSCAN
        if -1 in unique_labels:
            mask = labels != -1
            if len(set(labels[mask])) <= 1:
                return -1
            return silhouette_score(X[mask], labels[mask])

        return silhouette_score(X, labels)

    except Exception as e:
        logging.warning(f"Silhouette failed: {e}")
        return -1


# ==========================
# KMEANS (AUTO-TUNED)
# ==========================
def train_kmeans(X):

    best_score = -1
    best_model = None
    best_labels = None

    logging.info("🔍 Searching optimal KMeans clusters...")

    for k in range(3, 8): 

        try:
            model = KMeans(
                n_clusters=k,
                random_state=42,
                n_init=20 
            )

            labels = model.fit_predict(X)

            score = safe_silhouette(X, labels)

            logging.info(f"KMeans k={k} → score={score}")

            if score > best_score:
                best_score = score
                best_model = model
                best_labels = labels

        except Exception as e:
            logging.warning(f"KMeans failed for k={k}: {e}")

    logging.info(f"✅ Best KMeans score: {best_score}")

    return best_model, best_labels, best_score


# ==========================
# HDBSCAN
# ==========================
def train_hdbscan(X):

    logging.info("🔍 Training HDBSCAN...")

    try:
        model = hdbscan.HDBSCAN(
            min_cluster_size=max(50, int(0.01 * len(X))),  # 🔥 adaptive
            min_samples=10,
            cluster_selection_epsilon=0.3
        )

        labels = model.fit_predict(X)

        score = safe_silhouette(X, labels)

        logging.info(f"HDBSCAN score={score}")
        logging.info(f"HDBSCAN clusters={len(set(labels))}")

        return model, labels, score

    except Exception as e:
        logging.error(f"HDBSCAN failed: {e}")
        return None, np.zeros(len(X)), -1
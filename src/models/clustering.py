import hdbscan
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ==========================
# KMEANS (AUTO-TUNED)
# ==========================
def train_kmeans(X):

    best_score = -1
    best_model = None
    best_labels = None

    for k in range(2, 10):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X)

        score = silhouette_score(X, labels)

        if score > best_score:
            best_score = score
            best_model = model
            best_labels = labels

    return best_model, best_labels, best_score

# ==========================
# 🔥 HDBSCAN (ADVANCED)
# ==========================
def train_hdbscan(X):

    model = hdbscan.HDBSCAN(
        min_cluster_size=100,
        min_samples=20,
        cluster_selection_epsilon=0.5
    )

    labels = model.fit_predict(X)

    # Remove noise (-1)
    valid_idx = labels != -1

    if len(set(labels[valid_idx])) > 1:
        score = silhouette_score(X[valid_idx], labels[valid_idx])
    else:
        score = -1

    return model, labels, score


    
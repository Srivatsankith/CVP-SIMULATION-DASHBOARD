"""HDBSCAN primary clustering and K-Means/DBSCAN comparisons."""
import numpy as np
import hdbscan
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def fit_hdbscan(X, min_cluster_size=20, min_samples=5):
    model = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, prediction_data=True)
    labels = model.fit_predict(X)
    return model, labels


def fit_comparisons(X, k_values=(2, 3, 4, 5, 6), dbscan_eps=1.5, min_samples=5, random_state=42):
    output = {}
    for k in k_values:
        if 2 <= k < len(X):
            model = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
            output[f"kmeans_k{k}"] = {"model": model, "labels": model.labels_}
    db = DBSCAN(eps=dbscan_eps, min_samples=min_samples).fit(X)
    output["dbscan"] = {"model": db, "labels": db.labels_}
    return output


def clustering_metrics(X, labels, probabilities=None, persistence=None) -> dict:
    labels = np.asarray(labels, dtype=int)
    non_noise = labels != -1
    distinct = np.unique(labels[non_noise])
    usable = non_noise & (labels >= 0)
    metrics = {
        "samples": int(len(labels)), "clusters": int(len(distinct)),
        "noise_count": int((~non_noise).sum()), "noise_percentage": float((~non_noise).mean() * 100),
        "cluster_sizes": {str(int(c)): int((labels == c).sum()) for c in distinct},
        "silhouette": None, "davies_bouldin": None, "calinski_harabasz": None,
        "mean_membership_probability": None, "cluster_persistence": None,
    }
    if usable.sum() >= 3 and np.unique(labels[usable]).size >= 2:
        values = X[usable]
        classes = labels[usable]
        if np.unique(classes).size < len(values):
            metrics["silhouette"] = float(silhouette_score(values, classes, sample_size=min(1000, len(values)), random_state=42))
            metrics["davies_bouldin"] = float(davies_bouldin_score(values, classes))
            metrics["calinski_harabasz"] = float(calinski_harabasz_score(values, classes))
    if probabilities is not None and len(probabilities):
        metrics["mean_membership_probability"] = float(np.mean(probabilities[non_noise])) if non_noise.any() else None
    if persistence is not None:
        metrics["cluster_persistence"] = [float(v) for v in np.asarray(persistence)]
    return metrics


def compare_models(X, hdbscan_result, comparisons):
    models = {"hdbscan": {"labels": hdbscan_result[1], "probabilities": hdbscan_result[0].probabilities_, "persistence": hdbscan_result[0].cluster_persistence_}}
    models.update({name: {"labels": item["labels"]} for name, item in comparisons.items()})
    return {name: clustering_metrics(X, item["labels"], item.get("probabilities"), item.get("persistence")) for name, item in models.items()}

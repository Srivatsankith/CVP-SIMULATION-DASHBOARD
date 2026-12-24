"""Separate input-quality flags, HDBSCAN noise, and geometric OOD checks."""
import numpy as np
from sklearn.neighbors import NearestNeighbors


def fit_ood_detector(X, percentile=99.5, neighbors=5):
    k = min(max(1, neighbors), len(X))
    nn = NearestNeighbors(n_neighbors=k).fit(X)
    distances, _ = nn.kneighbors(X)
    # Exclude the zero self-distance when available.
    scores = distances[:, -1] if k > 1 else distances[:, 0]
    return {"neighbors": nn, "threshold": float(np.percentile(scores, percentile)), "percentile": percentile}


def classify_segment_quality(signal_quality: dict, cluster_id: int | None, distance: float | None, threshold: float | None) -> dict:
    if not signal_quality.get("valid", False):
        return {"signal_quality": "Invalid", "quality_issues": signal_quality.get("issues", []), "statistical_outlier": False, "out_of_distribution": False, "anomaly_detected": False}
    ood = distance is not None and threshold is not None and distance > threshold
    noise = cluster_id is None or int(cluster_id) == -1
    return {"signal_quality": "Good", "quality_issues": [], "statistical_outlier": bool(ood), "out_of_distribution": bool(ood), "anomaly_detected": bool(noise or ood), "hdbscan_noise": bool(noise), "nearest_neighbor_distance": distance}


def distance_to_training(X, detector) -> np.ndarray:
    distances, _ = detector["neighbors"].kneighbors(X)
    return distances[:, -1] if distances.shape[1] > 1 else distances[:, 0]

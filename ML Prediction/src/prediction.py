"""Training-compatible single waveform prediction."""
import numpy as np
import hdbscan

from config import WINDOW_SECONDS, WINDOW_OVERLAP
from src.preprocessing import preprocess_signal
from src.signal_validation import validate_signal
from src.waveform_segmentation import sliding_windows
from src.feature_extraction import FEATURE_NAMES, extract_features
from src.dimensionality_reduction import transform_features
from src.anomaly_detection import distance_to_training, classify_segment_quality


def predict_waveform(signal, fs: float, unit: str, record_id: str, bundle: dict) -> dict:
    validation = validate_signal(signal, fs, unit)
    if not validation["valid"]:
        return {"status": "invalid_signal", "record_id": record_id, "signal_quality": "Invalid", "quality_issues": validation["issues"], "predictions": []}
    raw, filtered = preprocess_signal(signal, fs, unit)
    features, windows, starts = [], [], []
    for start, filtered_window in sliding_windows(filtered, fs, WINDOW_SECONDS, WINDOW_OVERLAP):
        raw_window = raw[start:start + len(filtered_window)]
        features.append(extract_features(raw_window, filtered_window, fs))
        windows.append(raw_window); starts.append(start)
    if not features:
        return {"status": "insufficient_data", "record_id": record_id, "signal_quality": "Insufficient", "predictions": []}
    matrix = np.asarray([[row.get(name, np.nan) for name in bundle["feature_names"]] for row in features], dtype=float)
    scaled, _ = transform_features(matrix, bundle["imputer"], bundle["scaler"], bundle["pca"])
    labels, probabilities = hdbscan.approximate_predict(bundle["hdbscan"], scaled)
    distances = distance_to_training(scaled, bundle["ood_detector"])
    threshold = bundle["ood_detector"]["threshold"]
    rows = []
    for i, (label, probability) in enumerate(zip(labels, probabilities)):
        quality = classify_segment_quality(validation, int(label), float(distances[i]), threshold)
        rows.append({
            "record_id": record_id, "segment_index": i, "start_seconds": starts[i] / fs,
            "cluster_id": int(label), "cluster_probability": float(probability),
            "pattern_category": "Noise / Unassigned" if int(label) == -1 else f"Cluster {int(label)}",
            "features": {name: (None if not np.isfinite(value) else float(value)) for name, value in features[i].items()},
            **quality,
        })
    return {"status": "success", "record_id": record_id, "sampling_frequency_hz": fs, "pressure_unit": "cmH2O", "segments_analyzed": len(rows), "predictions": rows, "confidence_status": "Unsupervised assignment; requires clinical validation"}

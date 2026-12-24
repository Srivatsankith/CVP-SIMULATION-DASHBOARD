"""Neutral cluster profiles and representative waveform summaries."""
import numpy as np
import pandas as pd


def summarize_clusters(feature_frame: pd.DataFrame, labels, raw_segments: list[np.ndarray]) -> list[dict]:
    labels = np.asarray(labels)
    summaries = []
    for cluster_id in sorted(int(x) for x in np.unique(labels) if x != -1):
        indices = np.flatnonzero(labels == cluster_id)
        subset = feature_frame.iloc[indices]
        segments = [np.asarray(raw_segments[i], dtype=float) for i in indices]
        length = min(map(len, segments))
        aligned = np.vstack([s[:length] for s in segments])
        mean_wave = np.mean(aligned, axis=0)
        median_wave = np.median(aligned, axis=0)
        median_features = subset.median(numeric_only=True)
        pressure = median_features.get("pressure_mean_cmh2o", np.nan)
        amplitude = median_features.get("filtered_peak_to_peak", np.nan)
        description = f"Cluster {cluster_id}"
        if np.isfinite(pressure) and np.isfinite(amplitude):
            description += f" · median mean pressure {pressure:.2f} cmH2O · median peak-to-peak {amplitude:.2f} cmH2O"
        summaries.append({
            "id": cluster_id, "description": description, "count": int(len(indices)),
            "feature_median": {k: (None if pd.isna(v) else float(v)) for k, v in subset.median(numeric_only=True).items()},
            "feature_iqr": {k: (None if pd.isna(v) else float(v)) for k, v in (subset.quantile(.75) - subset.quantile(.25)).items()},
            "mean_waveform_cmh2o": mean_wave.tolist(), "median_waveform_cmh2o": median_wave.tolist(),
            "representative_indices": indices[:min(5, len(indices))].astype(int).tolist(),
        })
    return summaries

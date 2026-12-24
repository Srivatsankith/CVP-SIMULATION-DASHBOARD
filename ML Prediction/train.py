"""Train unsupervised CVP waveform models on real WFDB MGH/MF recordings."""
import argparse
from datetime import datetime, timezone
import json
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import hdbscan

from config import (MAX_RECORDINGS, MAX_WINDOWS_PER_RECORDING, WINDOW_SECONDS, WINDOW_OVERLAP,
                    HDBSCAN_MIN_CLUSTER_SIZE, HDBSCAN_MIN_SAMPLES, DBSCAN_EPS, DBSCAN_MIN_SAMPLES,
                    RANDOM_STATE, PROCESSED_DIR, METADATA_DIR, OUTPUT_DIR)
from src.dataset_loader import load_dataset
from src.signal_validation import validate_signal
from src.preprocessing import preprocess_signal
from src.waveform_segmentation import sliding_windows
from src.feature_extraction import FEATURE_NAMES, extract_features
from src.dimensionality_reduction import fit_feature_transforms
from src.clustering import fit_hdbscan, fit_comparisons, clustering_metrics
from src.anomaly_detection import fit_ood_detector
from src.cluster_interpretation import summarize_clusters
from src.visualization import (plot_waveform, plot_pca, plot_cluster_populations,
                              plot_feature_distributions, plot_mean_waveforms,
                              plot_anomaly_distribution, plot_kmeans_elbow)
from src.model_manager import save_bundle

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("cvp-train")


def build_segments(records):
    rows, waveforms, groups, metadata, rejected = [], [], [], [], []
    wave_dir = OUTPUT_DIR / "waveforms"; wave_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = OUTPUT_DIR / "cluster_visualizations"; plot_dir.mkdir(parents=True, exist_ok=True)
    for record in records:
        quality = validate_signal(record.pressure, record.fs, record.unit)
        if not quality["valid"]:
            rejected.append({"record_id": record.record_id, "reason": quality["issues"]}); continue
        try:
            raw, filtered = preprocess_signal(record.pressure, record.fs, record.unit)
        except Exception as exc:
            rejected.append({"record_id": record.record_id, "reason": [str(exc)]}); continue
        plot_waveform(raw[:int(record.fs * 12)], filtered[:int(record.fs * 12)], record.fs,
                      plot_dir / f"{record.record_id}_waveform.png", f"{record.record_id} · converted and filtered")
        features, segments, starts = [], [], []
        for start, filtered_window in sliding_windows(filtered, record.fs, WINDOW_SECONDS, WINDOW_OVERLAP, MAX_WINDOWS_PER_RECORDING):
            raw_window = raw[start:start + len(filtered_window)]
            window_quality = validate_signal(raw_window, record.fs, "cmH2O")
            if not window_quality["valid"]:
                continue
            try:
                features.append(extract_features(raw_window, filtered_window, record.fs))
            except Exception:
                continue
            segments.append(raw_window); starts.append(start / record.fs)
        if not features:
            rejected.append({"record_id": record.record_id, "reason": ["No valid waveform windows"]}); continue
        np.savez_compressed(wave_dir / f"{record.record_id}_segments.npz", segments=np.asarray(segments), starts_seconds=np.asarray(starts), fs=record.fs)
        for index, feature in enumerate(features):
            rows.append({**feature, "record_id": record.record_id, "patient_id": record.patient_id,
                         "source": record.source, "channel": record.channel, "fs_hz": record.fs,
                         "segment_index": index, "start_seconds": starts[index]})
            waveforms.append(segments[index]); groups.append(record.patient_id)
        metadata.append({"record_id": record.record_id, "patient_id": record.patient_id, "source": record.source,
                         "channel": record.channel, "unit_in_header": record.unit, "fs_hz": record.fs,
                         "segments": len(features), "quality": quality})
    return pd.DataFrame(rows), waveforms, np.asarray(groups), metadata, rejected


def safe_hdbscan_predict(model, X):
    try:
        labels, probabilities = hdbscan.approximate_predict(model, X)
        return labels, probabilities
    except Exception as exc:
        LOG.warning("HDBSCAN approximate prediction unavailable: %s", exc)
        return np.full(len(X), -1, dtype=int), np.zeros(len(X), dtype=float)


def select_model(metrics: dict) -> dict:
    """Conservative holdout gate; report no selection when clusters are degenerate."""
    eligible = []
    reasons = {}
    for name, result in metrics.items():
        if not name.endswith("_holdout"):
            continue
        sizes = list(result.get("cluster_sizes", {}).values())
        minimum = max(5, int(np.ceil(result.get("samples", 0) * 0.05)))
        okay = result.get("clusters", 0) >= 2 and result.get("noise_percentage", 100) <= 75 and len(sizes) >= 2 and min(sizes) >= minimum
        if okay:
            eligible.append(name)
        else:
            reasons[name] = f"Requires >=2 clusters, each >= {minimum} holdout samples, and <=75% noise."
    return {"status": "candidate_found" if eligible else "not_promoted",
            "candidates": eligible, "selected": None if not eligible else eligible[0],
            "selection_rule": "Recording-level holdout: at least two clusters, each >=5% of holdout (minimum 5), and <=75% noise.",
            "rejected_reasons": reasons,
            "message": "No algorithm met the conservative holdout cluster-size/noise criteria; artifacts remain exploratory." if not eligible else "Candidate(s) passed the holdout gate; manual review remains required."}


def train(max_recordings=MAX_RECORDINGS, min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE):
    records, manifest = load_dataset(max_recordings=max_recordings)
    (METADATA_DIR).mkdir(parents=True, exist_ok=True)
    with (METADATA_DIR / "dataset_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    if not records:
        raise RuntimeError("No complete recordings with a CVP channel were found. Check WFDB .hea/.dat files and dependencies.")
    LOG.info("Loaded %d CVP recordings", len(records))
    frame, waveforms, groups, recording_meta, rejected = build_segments(records)
    if len(frame) < max(10, min_cluster_size):
        raise RuntimeError(f"Only {len(frame)} valid segments were extracted; too few for configured clustering.")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PROCESSED_DIR / "cvp_features.csv", index=False)
    feature_names = [name for name in FEATURE_NAMES if name in frame.columns]
    features = frame[feature_names].to_numpy(dtype=float)

    # Split whole recordings/patient groups before fitting any data transform.
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise RuntimeError("At least two distinct recordings are needed for a recording-level holdout evaluation.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=max(1 / len(unique_groups), .2), random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(features, groups=groups))
    if len(train_idx) < min_cluster_size:
        raise RuntimeError("Training recording split has fewer samples than HDBSCAN min_cluster_size.")
    imputer, scaler, pca, _, X_train, pca_train = fit_feature_transforms(features[train_idx], RANDOM_STATE)
    from src.dimensionality_reduction import transform_features
    X_test, pca_test = transform_features(features[test_idx], imputer, scaler, pca)

    hdb_model, train_labels = fit_hdbscan(X_train, min_cluster_size, HDBSCAN_MIN_SAMPLES)
    test_labels, test_probabilities = safe_hdbscan_predict(hdb_model, X_test)
    train_metrics = clustering_metrics(X_train, train_labels, hdb_model.probabilities_, hdb_model.cluster_persistence_)
    test_metrics = clustering_metrics(X_test, test_labels, test_probabilities)
    comparisons = fit_comparisons(X_train, dbscan_eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES, random_state=RANDOM_STATE)
    comparison_metrics = {"hdbscan_train": train_metrics, "hdbscan_holdout": test_metrics}
    for name, item in comparisons.items():
        if name.startswith("kmeans"):
            labels = item["model"].predict(X_test)
            comparison_metrics[name + "_holdout"] = {**clustering_metrics(X_test, labels),
                                                       "k": int(item["model"].n_clusters),
                                                       "training_inertia": float(item["model"].inertia_)}
        else:
            # DBSCAN has no standard out-of-sample prediction API; fit it only on holdout for a disjoint comparison.
            from sklearn.cluster import DBSCAN
            db_holdout = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(X_test)
            comparison_metrics["dbscan_holdout"] = clustering_metrics(X_test, db_holdout)
    selection = select_model(comparison_metrics)
    stability = {}
    for size in sorted(set([max(5, min_cluster_size // 2), min_cluster_size, min_cluster_size + 10])):
        candidate = hdbscan.HDBSCAN(min_cluster_size=size, min_samples=HDBSCAN_MIN_SAMPLES, prediction_data=True).fit(X_train)
        stability[str(size)] = {"labels": int(len(np.unique(candidate.labels_[candidate.labels_ >= 0]))),
                                "noise_percentage": float(np.mean(candidate.labels_ == -1) * 100),
                                "persistence": [float(x) for x in candidate.cluster_persistence_]}

    ood_detector = fit_ood_detector(X_train)
    ood_train = np.asarray(ood_detector["neighbors"].kneighbors(X_train)[0][:, -1]) > ood_detector["threshold"]
    train_frame = frame.iloc[train_idx].reset_index(drop=True)
    train_waves = [waveforms[int(i)] for i in train_idx]
    clusters = summarize_clusters(train_frame[feature_names], train_labels, train_waves)
    model_version = "venopro-cvp-hdbscan-1.0.0"
    trained_at = datetime.now(timezone.utc).isoformat()
    projection_min = pca_train.min(axis=0); projection_span = np.maximum(pca_train.max(axis=0) - projection_min, 1e-9)
    pca_visualization = [{"x": float(point[0]), "y": float(point[1]), "clusterId": int(label)}
                         for point, label in zip((pca_train - projection_min) / projection_span, train_labels)]
    metadata = {"algorithm": "HDBSCAN", "model_version": model_version, "training_date": trained_at,
                "dataset": "PhysioNet MGH/MF", "recordings_available": len(records),
                "recordings_used": len(recording_meta), "training_recordings": sorted(set(groups[train_idx].tolist())),
                "holdout_recordings": sorted(set(groups[test_idx].tolist())),
                "training_segments": int(len(train_idx)), "holdout_segments": int(len(test_idx)),
                "reference_sampling_frequency_hz": float(np.median([r.fs for r in records])),
                "live_window_samples": int(round(WINDOW_SECONDS * np.median([r.fs for r in records]))),
                "feature_config": {"features": feature_names, "window_seconds": WINDOW_SECONDS, "overlap": WINDOW_OVERLAP,
                                   "lowpass_hz": 12, "baseline_correction_hz": .05, "pressure_unit": "cmH2O",
                                   "landmarks": "Unavailable until a validated CVP morphology detector is implemented"},
                "explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
                "hdbscan": {"min_cluster_size": min_cluster_size, "min_samples": HDBSCAN_MIN_SAMPLES,
                            "cluster_count": train_metrics["clusters"], "noise_percentage": train_metrics["noise_percentage"]}}
    metadata["model_selection"] = selection
    bundle = {"imputer": imputer, "scaler": scaler, "pca": pca, "hdbscan": hdb_model,
              "ood_detector": ood_detector, "feature_names": feature_names, "clusters": clusters,
              "metadata": metadata, "comparison_metrics": comparison_metrics,
              "pca_visualization": pca_visualization[:5000]}
    from src.model_manager import save_bundle
    model_path = save_bundle(bundle)

    eval_dir = OUTPUT_DIR / "evaluation"; eval_dir.mkdir(parents=True, exist_ok=True)
    report_dir = OUTPUT_DIR / "reports"; report_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = OUTPUT_DIR / "cluster_visualizations"; vis_dir.mkdir(parents=True, exist_ok=True)
    plot_pca(pca_train, train_labels, vis_dir / "pca_hdbscan.png")
    plot_cluster_populations(train_labels, vis_dir / "hdbscan_cluster_population.png")
    plot_feature_distributions(train_frame[feature_names], train_labels, vis_dir / "hdbscan_feature_distributions.png")
    plot_mean_waveforms(clusters, float(np.median([r.fs for r in records])), vis_dir / "mean_waveforms_by_cluster.png")
    for name, item in comparisons.items():
        labels = item["labels"]
        plot_pca(pca_train, labels, vis_dir / f"pca_{name}.png", f"PCA comparison · {name}")
        plot_cluster_populations(labels, vis_dir / f"{name}_cluster_population.png", f"Cluster population · {name}")
    plot_anomaly_distribution(train_labels, ood_train, len(rejected), vis_dir / "anomaly_distribution.png")
    plot_kmeans_elbow(comparisons, vis_dir / "kmeans_elbow.png")
    report = {"metadata": metadata, "dataset_manifest_records": len(manifest), "recordings": recording_meta,
              "rejected_recordings": rejected, "evaluation": comparison_metrics, "stability": stability,
              "clusters": clusters, "model_path": str(model_path), "pca_training_plot": "cluster_visualizations/pca_hdbscan.png"}
    with (eval_dir / "evaluation.json").open("w", encoding="utf-8") as f: json.dump(report, f, indent=2, allow_nan=False)
    with (report_dir / "training_report.json").open("w", encoding="utf-8") as f: json.dump(report, f, indent=2, allow_nan=False)
    LOG.info("Training complete. HDBSCAN discovered %d clusters; noise %.1f%%. Bundle: %s", train_metrics["clusters"], train_metrics["noise_percentage"], model_path)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-recordings", type=int, default=MAX_RECORDINGS)
    parser.add_argument("--min-cluster-size", type=int, default=HDBSCAN_MIN_CLUSTER_SIZE)
    args = parser.parse_args()
    try:
        result = train(args.max_recordings, args.min_cluster_size)
        print(json.dumps({"status": "trained", "model": result["model_path"], "clusters": result["metadata"]["hdbscan"]["cluster_count"]}, indent=2))
    except Exception as exc:
        LOG.exception("Training stopped: %s", exc)
        sys.exit(1)

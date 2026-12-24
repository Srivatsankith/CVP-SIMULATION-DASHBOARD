"""Headless plots saved as experiment artifacts."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_waveform(raw, filtered, fs, path: Path, title="CVP waveform"):
    t = np.arange(len(raw)) / fs
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(t, raw, alpha=.45, label="Converted pressure")
    ax.plot(t, filtered, linewidth=1, label="Filtered")
    ax.set(xlabel="Time (s)", ylabel="Pressure (cmH₂O)", title=title)
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_pca(projection, labels, path: Path, title="PCA cluster projection"):
    fig, ax = plt.subplots(figsize=(8, 6))
    labels = np.asarray(labels)
    for label in sorted(np.unique(labels)):
        mask = labels == label
        ax.scatter(projection[mask, 0], projection[mask, 1], s=12, alpha=.7, label="Noise / Unassigned" if label == -1 else f"Cluster {label}")
    ax.set(xlabel="PC 1", ylabel="PC 2", title=title); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_cluster_populations(labels, path: Path, title="Cluster population"):
    ids, counts = np.unique(labels, return_counts=True)
    names = ["Noise / Unassigned" if i == -1 else f"Cluster {i}" for i in ids]
    fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(names, counts)
    ax.set(ylabel="Waveform segments", title=title); ax.tick_params(axis="x", rotation=25)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_feature_distributions(frame: pd.DataFrame, labels, path: Path):
    cols = [c for c in ("pressure_mean_cmh2o", "pressure_std_cmh2o", "filtered_peak_to_peak", "dominant_frequency_hz") if c in frame]
    fig, axes = plt.subplots(len(cols), 1, figsize=(9, max(3, 2.5 * len(cols))))
    if len(cols) == 1: axes = [axes]
    labels = np.asarray(labels)
    for ax, col in zip(axes, cols):
        for label in sorted(np.unique(labels)):
            values = frame.loc[labels == label, col].dropna()
            if len(values): ax.hist(values, bins=30, alpha=.45, label="Noise" if label == -1 else f"Cluster {label}")
        ax.set_title(col); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_mean_waveforms(cluster_summaries, fs, path: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    for cluster in cluster_summaries:
        wave = cluster["mean_waveform_cmh2o"]
        ax.plot(np.arange(len(wave)) / fs, wave, label=f"Cluster {cluster['id']} (n={cluster['count']})")
    ax.set(xlabel="Time (s)", ylabel="Pressure (cmH₂O)", title="Mean waveform by cluster")
    if cluster_summaries: ax.legend()
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_anomaly_distribution(labels, out_of_distribution, invalid_count, path: Path):
    labels = np.asarray(labels)
    values = [int(np.sum(labels == -1)), int(np.sum(out_of_distribution)), int(invalid_count)]
    names = ["HDBSCAN noise", "Statistical OOD", "Invalid recordings"]
    fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(names, values, color=["#7b8794", "#d88914", "#e24a55"])
    ax.set(ylabel="Segments / recordings", title="Noise and signal-quality counts")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_kmeans_elbow(comparison_models, path: Path):
    points = sorted((item["model"].n_clusters, item["model"].inertia_)
                    for name, item in comparison_models.items() if name.startswith("kmeans"))
    if not points: return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([p[0] for p in points], [p[1] for p in points], marker="o")
    ax.set(xlabel="K-Means cluster count (k)", ylabel="Training inertia", title="K-Means elbow comparison")
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)

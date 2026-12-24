"""Fixed-duration overlapping segmentation and conservative peak candidates."""
import numpy as np
from scipy.signal import find_peaks


def sliding_windows(signal, fs: float, seconds: float = 4.0, overlap: float = 0.5, max_windows: int | None = None):
    x = np.asarray(signal, dtype=float)
    length = int(round(seconds * fs))
    if length < 8 or not 0 <= overlap < 1:
        raise ValueError("Window duration must be >= 8 samples and overlap in [0, 1)")
    step = max(1, int(round(length * (1 - overlap))))
    starts = list(range(0, x.size - length + 1, step))
    if max_windows and len(starts) > max_windows:
        indices = np.linspace(0, len(starts) - 1, max_windows).astype(int)
        starts = [starts[i] for i in indices]
    for start in starts:
        yield start, x[start:start + length].copy()


def candidate_peaks(segment, fs: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(segment, dtype=float)
    distance = max(1, int(0.25 * fs))
    prominence = max(float(np.std(x)) * 0.2, 1e-6)
    peaks, _ = find_peaks(x, distance=distance, prominence=prominence)
    troughs, _ = find_peaks(-x, distance=distance, prominence=prominence)
    return peaks, troughs

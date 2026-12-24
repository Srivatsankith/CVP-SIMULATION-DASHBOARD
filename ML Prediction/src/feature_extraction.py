"""Stable statistical, morphology and frequency features for each CVP window."""
import numpy as np
from scipy.signal import welch
from src.waveform_segmentation import candidate_peaks

FEATURE_NAMES = [
    "pressure_mean_cmh2o", "pressure_min_cmh2o", "pressure_max_cmh2o", "pressure_std_cmh2o",
    "pressure_variance_cmh2o", "pressure_median_cmh2o", "pressure_iqr_cmh2o", "pressure_rms_cmh2o",
    "filtered_peak_to_peak", "peak_count", "trough_count", "mean_peak_height",
    "mean_trough_depth", "mean_peak_interval_s", "max_abs_slope", "mean_rising_slope",
    "mean_falling_slope", "waveform_symmetry", "dominant_frequency_hz", "spectral_energy",
    "spectral_entropy", "spectral_energy_0_0_5_hz", "spectral_energy_0_5_2_hz",
    "spectral_energy_2_5_hz", "spectral_energy_5_12_hz", "a_wave_amplitude", "a_wave_timing_s", "a_wave_available", "c_wave_amplitude",
    "c_wave_timing_s", "c_wave_available", "v_wave_amplitude", "v_wave_timing_s", "v_wave_available", "x_descent_slope", "x_descent_available", "y_descent_slope", "y_descent_available",
    "landmarks_available",
]


def extract_features(raw_pressure, filtered_wave, fs: float) -> dict:
    raw = np.asarray(raw_pressure, dtype=float)
    x = np.asarray(filtered_wave, dtype=float)
    if raw.size != x.size or raw.size < 8 or not np.isfinite(raw).all() or not np.isfinite(x).all():
        raise ValueError("Feature extraction requires matching finite pressure and filtered windows")
    peaks, troughs = candidate_peaks(x, fs)
    slopes = np.diff(x) * fs
    freqs, power = welch(x - x.mean(), fs=fs, nperseg=min(x.size, max(8, int(fs * 2))))
    positive = power[1:]
    spectral_total = float(positive.sum())
    probabilities = positive / spectral_total if spectral_total > 0 else np.array([])
    entropy = float(-(probabilities * np.log2(probabilities + 1e-15)).sum()) if probabilities.size else np.nan
    rising = slopes[slopes > 0]
    falling = slopes[slopes < 0]
    peak_interval = float(np.mean(np.diff(peaks)) / fs) if len(peaks) > 1 else np.nan
    band_energy = {"spectral_energy_0_0_5_hz": 0.0, "spectral_energy_0_5_2_hz": 0.0,
                   "spectral_energy_2_5_hz": 0.0, "spectral_energy_5_12_hz": 0.0}
    bands = ((0, .5), (.5, 2), (2, 5), (5, 12))
    for key, (lo, hi) in zip(band_energy, bands):
        band_energy[key] = float(power[(freqs >= lo) & (freqs < hi)].sum())
    # CVP a/c/v and x/y landmarks are not inferred from generic peak detection.
    # Their fields remain missing until a validated morphology detector exists.
    return {
        "pressure_mean_cmh2o": float(np.mean(raw)), "pressure_min_cmh2o": float(np.min(raw)),
        "pressure_max_cmh2o": float(np.max(raw)), "pressure_std_cmh2o": float(np.std(raw)),
        "pressure_variance_cmh2o": float(np.var(raw)), "pressure_median_cmh2o": float(np.median(raw)),
        "pressure_iqr_cmh2o": float(np.quantile(raw, .75) - np.quantile(raw, .25)),
        "pressure_rms_cmh2o": float(np.sqrt(np.mean(raw ** 2))), "filtered_peak_to_peak": float(np.ptp(x)),
        "peak_count": float(len(peaks)), "trough_count": float(len(troughs)),
        "mean_peak_height": float(np.mean(x[peaks])) if len(peaks) else np.nan,
        "mean_trough_depth": float(np.mean(x[troughs])) if len(troughs) else np.nan,
        "mean_peak_interval_s": peak_interval, "max_abs_slope": float(np.max(np.abs(slopes))),
        "mean_rising_slope": float(np.mean(rising)) if rising.size else np.nan,
        "mean_falling_slope": float(np.mean(falling)) if falling.size else np.nan,
        "waveform_symmetry": float((np.mean(x > np.median(x)) - .5) * 2),
        "dominant_frequency_hz": float(freqs[1:][np.argmax(positive)] if positive.size else np.nan),
        "spectral_energy": spectral_total, "spectral_entropy": entropy, **band_energy,
        "a_wave_amplitude": np.nan, "a_wave_timing_s": np.nan, "c_wave_amplitude": np.nan,
        "a_wave_available": 0.0,
        "c_wave_timing_s": np.nan, "c_wave_available": 0.0, "v_wave_amplitude": np.nan, "v_wave_timing_s": np.nan,
        "v_wave_available": 0.0, "x_descent_slope": np.nan, "x_descent_available": 0.0,
        "y_descent_slope": np.nan, "y_descent_available": 0.0, "landmarks_available": 0.0,
    }

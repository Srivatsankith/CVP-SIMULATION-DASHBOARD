"""Pressure unit conversion and zero-phase low-pass/baseline filtering."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from config import BASELINE_HZ, LOWPASS_HZ, MMHG_TO_CMH2O


def convert_to_cmh2o(signal, unit: str) -> np.ndarray:
    unit_key = unit.strip().lower().replace("₂", "2")
    values = np.asarray(signal, dtype=np.float64)
    if unit_key == "mmhg":
        return values * MMHG_TO_CMH2O
    if unit_key in {"cmh2o", ""}:
        return values.copy()
    raise ValueError(f"Unsupported pressure unit '{unit}'")


def preprocess_signal(signal, fs: float, unit: str, baseline_correction: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return raw converted pressure and filtered waveform in cmH2O."""
    raw = convert_to_cmh2o(signal, unit)
    if not np.isfinite(raw).all():
        indices = np.arange(raw.size)
        finite = np.isfinite(raw)
        if finite.sum() < 2:
            raise ValueError("Not enough finite samples for interpolation")
        raw = np.interp(indices, indices[finite], raw[finite])
    nyquist = fs / 2
    low = min(LOWPASS_HZ, nyquist * 0.8)
    filtered = sosfiltfilt(butter(4, low, btype="lowpass", fs=fs, output="sos"), raw)
    if baseline_correction and fs > 2 * BASELINE_HZ:
        trend = sosfiltfilt(butter(2, BASELINE_HZ, btype="lowpass", fs=fs, output="sos"), filtered)
        filtered = filtered - trend + np.median(trend)
    return raw, filtered

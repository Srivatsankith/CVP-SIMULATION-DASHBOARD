"""Signal-quality checks that reject unusable windows without diagnosing them."""
import numpy as np
from config import MAX_MISSING_FRACTION, MIN_SAMPLING_FREQUENCY


def validate_signal(signal, fs: float, unit: str = "") -> dict:
    x = np.asarray(signal, dtype=float).reshape(-1)
    finite = np.isfinite(x)
    missing_fraction = 1.0 - float(finite.mean()) if x.size else 1.0
    issues = []
    if not np.isfinite(fs) or fs <= 0:
        issues.append("Sampling frequency must be finite and positive")
    elif fs < MIN_SAMPLING_FREQUENCY:
        issues.append(f"Sampling frequency {fs:g} Hz is below {MIN_SAMPLING_FREQUENCY:g} Hz for training windows")
    if x.size < max(8, int(fs)):
        issues.append("Signal is too short")
    if missing_fraction > MAX_MISSING_FRACTION:
        issues.append(f"Missing/non-finite sample fraction {missing_fraction:.3f} exceeds limit")
    clean = x[finite]
    spike_fraction = 0.0
    if clean.size and np.ptp(clean) <= 1e-8:
        issues.append("Signal is flatline")
    if clean.size and np.ptp(clean) > 1000:
        issues.append("Signal range is implausibly large; check channel and units")
    if clean.size > 2:
        differences = np.abs(np.diff(clean))
        center = float(np.median(differences))
        mad = float(np.median(np.abs(differences - center)))
        scale = max(1.4826 * mad, np.finfo(float).eps)
        spike_fraction = float(np.mean(differences > center + 12 * scale))
        if spike_fraction > 0.02:
            issues.append(f"High isolated-spike fraction {spike_fraction:.3f}")
    if unit and unit.lower() not in {"mmhg", "cmh2o", "cmh₂o", "mmhg ", ""}:
        issues.append(f"Unsupported pressure unit '{unit}'")
    return {"valid": not issues, "issues": issues, "missing_fraction": missing_fraction,
            "spike_fraction": spike_fraction, "samples": int(x.size), "fs": float(fs), "unit": unit}

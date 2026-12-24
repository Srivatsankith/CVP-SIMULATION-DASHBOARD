"""WFDB and CSV dataset readers. WFDB headers are inspected before signals."""
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
import pandas as pd
import wfdb

from config import RAW_DIR, WFDB_DATASET_DIR, MAX_RECORDINGS


@dataclass
class CVPRecord:
    record_id: str
    patient_id: str
    pressure: np.ndarray
    fs: float
    unit: str
    source: str
    channel: str


def is_cvp_channel(name: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return normalized in {"cvp", "central venous pressure", "central venous pressure 1"} or normalized.startswith("cvp ")


def list_wfdb_records(directory: Path | None = None) -> list[Path]:
    """Return complete WFDB records; headers without data are excluded."""
    base = Path(directory or (RAW_DIR if any(RAW_DIR.glob("*.hea")) else WFDB_DATASET_DIR))
    return sorted(p.with_suffix("") for p in base.glob("*.hea") if p.with_suffix(".dat").exists())


def inspect_record(record_path: Path) -> dict:
    header = wfdb.rdheader(str(record_path))
    indices = [i for i, name in enumerate(header.sig_name or []) if is_cvp_channel(name)]
    return {
        "record_id": record_path.name,
        "fs": float(header.fs),
        "n_sig": int(header.n_sig),
        "sig_name": list(header.sig_name or []),
        "units": list(header.units or []),
        "cvp_indices": indices,
        "has_cvp": bool(indices),
        "sig_len": int(header.sig_len or 0),
        "comments": list(header.comments or []),
    }


def load_wfdb_record(record_path: Path) -> CVPRecord:
    record_path = Path(record_path)
    metadata = inspect_record(record_path)
    if not metadata["has_cvp"]:
        raise ValueError(f"{record_path.name}: no CVP channel in header")
    index = metadata["cvp_indices"][0]
    record = wfdb.rdrecord(str(record_path), channels=[index], physical=True)
    signal = np.asarray(record.p_signal[:, 0], dtype=np.float64)
    unit = (record.units or [""])[0].strip()
    return CVPRecord(record_path.name, record_path.name, signal, float(record.fs), unit, "PhysioNet MGH/MF", metadata["sig_name"][index])


def load_csv_record(csv_path: Path, pressure_column: str = "pressure") -> CVPRecord:
    csv_path = Path(csv_path)
    frame = pd.read_csv(csv_path)
    if pressure_column not in frame:
        raise ValueError(f"CSV must contain a '{pressure_column}' column")
    fs = float(frame.attrs.get("sampling_frequency", 0) or 0)
    if "sampling_frequency" in frame.columns:
        fs = float(frame["sampling_frequency"].dropna().iloc[0])
    if fs <= 0:
        raise ValueError("CSV needs a positive sampling_frequency column or metadata")
    unit = str(frame["unit"].dropna().iloc[0]) if "unit" in frame.columns and frame["unit"].notna().any() else "cmH2O"
    return CVPRecord(csv_path.stem, csv_path.stem, frame[pressure_column].to_numpy(dtype=np.float64), fs, unit, "CSV", pressure_column)


def load_dataset(max_recordings: int = MAX_RECORDINGS, directory: Path | None = None) -> tuple[list[CVPRecord], list[dict]]:
    records: list[CVPRecord] = []
    manifest: list[dict] = []
    paths = list_wfdb_records(directory)
    for path in paths:
        try:
            info = inspect_record(path)
            info["data_available"] = True
            manifest.append(info)
            if not info["has_cvp"] or info["fs"] <= 0:
                continue
            records.append(load_wfdb_record(path))
            if max_recordings > 0 and len(records) >= max_recordings:
                break
        except Exception as exc:
            manifest.append({"record_id": path.name, "data_available": True, "error": str(exc)})
    return records, manifest

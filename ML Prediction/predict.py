"""Run the persisted pipeline against an unseen CSV or WFDB record."""
import argparse
import json
from pathlib import Path
import numpy as np

from src.dataset_loader import load_csv_record, load_wfdb_record
from src.model_manager import load_bundle
from src.prediction import predict_waveform


def predict_file(path: Path, bundle=None) -> dict:
    path = Path(path); bundle = bundle or load_bundle()
    record = load_csv_record(path) if path.suffix.lower() == ".csv" else load_wfdb_record(path.with_suffix(""))
    return predict_waveform(record.pressure, record.fs, record.unit, record.record_id, bundle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV file or WFDB record base path")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = predict_file(args.input)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(text, encoding="utf-8")
    print(text)

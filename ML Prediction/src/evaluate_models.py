"""Evaluation report helpers; scores are only computed from actual labels/data."""
import json
from pathlib import Path


def load_evaluation(path: Path) -> dict:
    if not Path(path).exists():
        return {"available": False, "message": "Evaluation artifact not found. Run train.py first."}
    with Path(path).open(encoding="utf-8") as f:
        return {"available": True, **json.load(f)}

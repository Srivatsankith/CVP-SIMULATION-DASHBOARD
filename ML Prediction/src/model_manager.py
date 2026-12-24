"""Persist and load the complete training-time transformation/inference bundle."""
from pathlib import Path
import joblib
from config import MODEL_BUNDLE, MODEL_DIR


def save_bundle(bundle: dict, path: Path = MODEL_BUNDLE) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    joblib.dump(bundle["imputer"], MODEL_DIR / "scaler" / "imputer.joblib")
    joblib.dump(bundle["scaler"], MODEL_DIR / "scaler" / "standard_scaler.joblib")
    joblib.dump(bundle["pca"], MODEL_DIR / "pca" / "pca.joblib")
    joblib.dump(bundle["hdbscan"], MODEL_DIR / "hdbscan_model" / "hdbscan.joblib")
    return path


def load_bundle(path: Path = MODEL_BUNDLE) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No trained model bundle at {path}. Run train.py first.")
    return joblib.load(path)


def model_status(path: Path = MODEL_BUNDLE) -> dict:
    if not Path(path).exists():
        return {"loaded": False, "algorithm": "HDBSCAN", "message": "No trained model bundle. Run train.py.", "model_version": None}
    bundle = load_bundle(path)
    return {"loaded": True, "algorithm": bundle.get("metadata", {}).get("algorithm", "HDBSCAN"), **bundle.get("metadata", {})}

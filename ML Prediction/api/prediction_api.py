"""Standalone prediction API; does not alter or couple to the dashboard server."""
from functools import lru_cache
from io import StringIO
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import OUTPUT_DIR, MODEL_BUNDLE, WINDOW_SECONDS
from src.model_manager import load_bundle, model_status
from src.prediction import predict_waveform
from src.preprocessing import convert_to_cmh2o
from src.evaluate_models import load_evaluation

app = FastAPI(title="VenoPro CVP Waveform Clustering API", version="1.0.0", description="Educational unsupervised clustering; not a clinical diagnostic service.")


class PredictionRequest(BaseModel):
    record_id: str = "live-waveform"
    pressure: list[float] = Field(min_length=8)
    sampling_frequency_hz: float = Field(gt=0)
    pressure_unit: str = "cmH2O"


class CsvRequest(BaseModel):
    record_id: str = "csv-waveform"
    csv_text: str
    sampling_frequency_hz: float = Field(gt=0)
    pressure_unit: str = "cmH2O"
    pressure_column: str = "pressure"


@lru_cache(maxsize=1)
def get_bundle():
    return load_bundle()


@app.get("/health")
def health():
    status = model_status()
    return {"status": "ok", "model_loaded": status["loaded"]}


@app.get("/model/status")
def status():
    return model_status()


@app.get("/clusters")
def clusters():
    if not MODEL_BUNDLE.exists():
        return {"clusters": [], "message": "Train a model before cluster metadata is available."}
    return {"clusters": get_bundle().get("clusters", [])}


@app.get("/evaluation")
def evaluation():
    return load_evaluation(OUTPUT_DIR / "evaluation" / "evaluation.json")


def _run_prediction(record_id, values, fs, unit):
    try:
        return predict_waveform(values, fs, unit, record_id, get_bundle())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict")
def predict(request: PredictionRequest):
    result = _run_prediction(request.record_id, request.pressure, request.sampling_frequency_hz, request.pressure_unit)
    items = result.get("predictions", [])
    first = items[0] if len(items) == 1 else None
    return {"status": result["status"], "record_id": result["record_id"],
            "cluster_id": first.get("cluster_id") if first else None,
            "cluster_probability": first.get("cluster_probability") if first else None,
            "pattern_category": first.get("pattern_category") if first else ("Multiple waveform segments" if items else result.get("status")),
            "anomaly_detected": any(x.get("anomaly_detected", False) for x in items),
            "signal_quality": "Invalid" if result.get("status") == "invalid_signal" else ("Good" if items else "Insufficient"),
            "pressure_mean": float(pd.Series(convert_to_cmh2o(request.pressure, request.pressure_unit)).mean()) if request.pressure else None,
            "pressure_unit": "cmH2O", "confidence_status": result.get("confidence_status", "Requires clinical validation"),
            "segments_analyzed": result.get("segments_analyzed", 0), "predictions": items,
            "quality_issues": result.get("quality_issues", [])}


@app.post("/predict/csv")
def predict_csv(request: CsvRequest):
    try:
        frame = pd.read_csv(StringIO(request.csv_text))
        if request.pressure_column not in frame:
            raise ValueError(f"CSV needs a '{request.pressure_column}' column")
        values = frame[request.pressure_column].to_numpy(dtype=float)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _run_prediction(request.record_id, values, request.sampling_frequency_hz, request.pressure_unit)


@app.get("/api/ml/status")
def dashboard_status():
    """Adapter contract for the existing CVP Monitor backend proxy."""
    current = model_status()
    if not current["loaded"]:
        return {"loaded": False, "algorithm": "HDBSCAN", "message": current["message"]}
    bundle = get_bundle(); meta = bundle["metadata"]
    projection = bundle.get("pca_visualization", [])
    return {"loaded": True, "algorithm": "HDBSCAN", "modelVersion": meta.get("model_version"),
            "trainingDate": meta.get("training_date"), "trainingSegments": meta.get("training_segments"),
            "trainingRecordings": len(meta.get("training_recordings", [])),
            "featureConfig": meta.get("feature_config"), "pca": projection,
            "windowSeconds": WINDOW_SECONDS, "samplingFrequencyHz": meta.get("reference_sampling_frequency_hz"),
            "windowSize": meta.get("live_window_samples"),
            "modelSelection": meta.get("model_selection"),
            "message": meta.get("model_selection", {}).get("message", "Trained model loaded; clusters are descriptive only.")}


@app.get("/api/ml/clusters")
def dashboard_clusters():
    if not MODEL_BUNDLE.exists(): return {"clusters": []}
    values = get_bundle().get("clusters", [])
    return {"clusters": [{**item, "waveform": item.get("mean_waveform_cmh2o", []), "features": item.get("feature_median", {})} for item in values]}


@app.get("/api/ml/evaluation")
def dashboard_evaluation():
    evaluation_data = load_evaluation(OUTPUT_DIR / "evaluation" / "evaluation.json")
    if not evaluation_data.get("available"): return {"metrics": None, "message": evaluation_data.get("message")}
    return {"metrics": evaluation_data.get("evaluation", {})}


def _dashboard_prediction(payload: dict):
    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) < 2:
        raise HTTPException(status_code=422, detail="Provide a complete waveform window with timestamps and pressure values.")
    try:
        values = np.asarray([s["pressure"] if isinstance(s, dict) else s for s in samples], dtype=float)
        stamps = [pd.to_datetime(s.get("timestamp"), utc=True, errors="coerce") for s in samples if isinstance(s, dict)]
        stamps = [x for x in stamps if not pd.isna(x)]
        fs = float(payload.get("sampling_frequency_hz") or (1 / np.median(np.diff([x.timestamp() for x in stamps])) if len(stamps) > 1 else 0))
        unit = payload.get("unit", "cmH2O")
        record_id = str(payload.get("sessionId") or payload.get("record_id") or "live-waveform")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid waveform payload: {exc}") from exc
    result = _run_prediction(record_id, values, fs, unit)
    if result["status"] != "success" or not result.get("predictions"):
        raise HTTPException(status_code=422, detail={"status": result["status"], "signal_quality": result.get("signal_quality"), "quality_issues": result.get("quality_issues", []), "message": "Waveform could not be segmented into a valid model window."})
    predictions = result["predictions"]
    p = predictions[-1]
    feature = p["features"]
    return {"prediction": {
        "clusterId": p["cluster_id"], "membershipProbability": p["cluster_probability"],
        "anomaly": p["anomaly_detected"], "signalQuality": p["signal_quality"],
        "outOfDistribution": p["out_of_distribution"], "description": p["pattern_category"],
        "meanPressure": feature.get("pressure_mean_cmh2o"), "pressureUnit": "cmH2O",
        "modelVersion": get_bundle()["metadata"].get("model_version"),
        "timestamp": datetime.now(timezone.utc).isoformat(), "segmentsAnalyzed": len(predictions),
    }}


@app.post("/api/ml/predict")
def dashboard_predict(payload: dict):
    return _dashboard_prediction(payload)


@app.post("/api/ml/predict/live")
def dashboard_predict_live(payload: dict):
    return _dashboard_prediction(payload)

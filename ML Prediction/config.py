"""Central, reproducible configuration for CVP waveform experiments."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = ROOT.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
METADATA_DIR = ROOT / "data" / "metadata"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
WFDB_DATASET_DIR = REPOSITORY_ROOT / "dataset" / "mghmf-waveform-database-1.0.0"

MAX_RECORDINGS = int(os.getenv("CVP_MAX_RECORDINGS", "20"))
WINDOW_SECONDS = float(os.getenv("CVP_WINDOW_SECONDS", "4"))
WINDOW_OVERLAP = float(os.getenv("CVP_WINDOW_OVERLAP", "0.5"))
MAX_WINDOWS_PER_RECORDING = int(os.getenv("CVP_MAX_WINDOWS_PER_RECORDING", "200"))
MIN_SAMPLING_FREQUENCY = 20.0
MAX_MISSING_FRACTION = 0.01
MMHG_TO_CMH2O = 1.3595
LOWPASS_HZ = 12.0
BASELINE_HZ = 0.05
HDBSCAN_MIN_CLUSTER_SIZE = 20
HDBSCAN_MIN_SAMPLES = 5
DBSCAN_EPS = 1.5
DBSCAN_MIN_SAMPLES = 5
RANDOM_STATE = 42
MODEL_BUNDLE = MODEL_DIR / "hdbscan_model" / "model_bundle.joblib"

# VenoPro CVP Waveform Clustering

An educational, unsupervised analysis pipeline for waveform segments from PhysioNet's MGH/MF database. Cluster numbers describe waveform similarity; they are not clinical diagnoses or validated risk classes.

## Status and dataset

Place the PhysioNet MGH/MF dataset at `../dataset/mghmf-waveform-database-1.0.0/` before training. The source waveform files and derived segment data are excluded from Git; obtain the dataset from PhysioNet and follow its access and usage terms. The loader inspects WFDB headers, finds channels named CVP / Central Venous Pressure, checks that matching `.dat` files exist, and skips recordings without a usable CVP channel. It does not synthesize missing signals. The default training run selects at most 20 usable CVP recordings. Adjust `CVP_MAX_RECORDINGS` or pass `--max-recordings` to scale up.

The `data/raw/` directory is provided for a manually downloaded WFDB set or future sensor CSV files. If it contains WFDB headers, it takes precedence over the repository dataset. WFDB CSV input requires a `pressure` column and a `sampling_frequency` column (or an explicit frequency in the API request); a `unit` column is optional and defaults to `cmH2O`.

A local 10-record experiment produced an exploratory HDBSCAN artifact whose holdout split assigned 89.2% of unseen segments to noise. The comparison gate reported `not_promoted`. Model bundles, reports, plots, and waveform derivatives are excluded from Git. Download the dataset and retrain locally before using prediction; do not interpret this experiment as validated generalization.

## Install (Windows PowerShell)

Use CPython 3.11â€“3.13 (the current model was trained and tested with 3.13).

```powershell
cd "ML Prediction"
python -m pip install -r requirements.txt
```

Run this inside the Python environment you intend to use for training. If you use a virtual environment, activate it first.

If you cannot access package downloads, install the requirements on a connected machine or use a local wheelhouse. The WFDB data already in the repository can be used offline once these dependencies are installed.

## Train and evaluate

From `ML Prediction/`:

```powershell
python train.py
python train.py --max-recordings 40 --min-cluster-size 20
python evaluate.py
```

Training uses record-level train/holdout groups before fitting the imputer, scaler, and PCA. It preserves each recording ID, converts mmHg to cmH2O using 1 mmHg = 1.3595 cmH2O, filters the signal, creates 4-second windows with 50% overlap, and extracts a fixed feature schema. HDBSCAN is the primary model; K-Means and DBSCAN provide comparisons. K-Means is evaluated on held-out recordings. Since DBSCAN has no standard out-of-sample `predict`, its reported holdout result is a separate DBSCAN fit on held-out recordings and is labelled as such in the report.

The script does not force a cluster count. Degenerate scores are reported as unavailable. A conservative holdout gate requires two or more clusters, minimum cluster sizes, and no more than 75% noise. If no usable CVP records/windows or no recording-level split is possible, training exits with an error. If no comparison model passes the gate, the report says `not_promoted`; it still retains the fitted research artifact for inspection, and the API labels it as exploratory. Review the report and noise fraction before using any model.

## Artifacts

- `data/metadata/dataset_manifest.json`: headers inspected and records skipped/selected.
- `data/processed/cvp_features.csv`: actual extracted segment features and recording metadata.
- `models/hdbscan_model/`: HDBSCAN model and complete serialized model bundle.
- `models/scaler/`, `models/pca/`: fitted imputing/scaling and PCA components.
- `outputs/waveforms/`: compressed segmented pressure windows.
- `outputs/cluster_visualizations/`: waveform, PCA, population, feature, and mean-cluster plots.
- `outputs/evaluation/evaluation.json`: metrics, holdout results, and parameter stability.
- `outputs/reports/training_report.json`: dataset and training summary.

Artifacts are generated locally and are intentionally not required for importing the source package. Training may take time as the selected recordings are processed.

## Prediction

CSV files must contain finite `pressure` values, a positive sampling frequency (`sampling_frequency` column for CLI use), and an optional unit column (`mmHg` or `cmH2O`).

```powershell
python predict.py .\data\raw\my_recording.csv --output .\outputs\reports\my_prediction.json
```

The prediction path loads the exact training imputer, scaler, PCA, and HDBSCAN bundle. HDBSCAN approximate prediction is used only when prediction data was saved. Membership is the HDBSCAN membership strength, not a calibrated probability of a clinical condition. Invalid signals, signal quality issues, density noise, and geometric out-of-distribution flags are kept distinct.

CVP a/c/v waves and x/y descents are not labelled by generic peak detection. Those feature fields remain missing until a validated CVP landmark detector is implemented; no landmarks are fabricated.

## Standalone API

Start from this directory after installing dependencies:

```powershell
uvicorn api.prediction_api:app --host 127.0.0.1 --port 8000
```

Endpoints: `GET /health`, `GET /model/status`, `POST /predict`, `POST /predict/csv`, `GET /clusters`, and `GET /evaluation`. Example direct waveform request:

```powershell
$body = @{ record_id = "example"; pressure = @(8.1, 8.3, 7.9); sampling_frequency_hz = 100; pressure_unit = "cmH2O" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```

The list above is abbreviated for illustration; a usable request must contain enough samples for a full model window. `/predict/csv` accepts JSON containing `csv_text`, `sampling_frequency_hz`, and optional `pressure_column` / `pressure_unit`.

Dashboard proxy aliases are also available at `/api/ml/status`, `/api/ml/clusters`, `/api/ml/evaluation`, `/api/ml/predict`, and `/api/ml/predict/live`. To connect the existing Node dashboard, set `ML_SERVICE_URL=http://127.0.0.1:8000` when starting `server.mjs`. The dashboard buffers physical samples; the model service derives sampling frequency from their timestamps and rejects windows sampled too slowly or too briefly. The MGH/MF data is typically hundreds of samples per second; the existing ESP8266's current one-reading-per-second interface is not enough for waveform morphology. Hardware must stream a real high-rate waveform (with timestamps) before live waveform prediction can be valid. No upsampling of individual values is used to invent waveform detail.

## Limitations

- MGH/MF recordings have varying channels, units, and signal quality; header availability does not imply that every recording is suitable.
- The current CVP landmark fields are deliberately unpopulated pending a validated detector.
- HDBSCAN labels are unsupervised groups. Membership values and outlier flags are not clinical confidence or medical abnormality scores.
- Approximate HDBSCAN prediction may reject points in sparse regions; a failed prediction is an error, not a fabricated noise label.
- Results must be independently reviewed; this package is educational and not for patient-care decisions.



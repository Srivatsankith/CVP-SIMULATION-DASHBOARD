# CVP Monitor

A responsive prototype dashboard for central venous pressure monitoring. It runs with Node.js built-ins only; no frontend build or dependency install is required.

## Run

```powershell
npm start
```

Open `http://localhost:4173`. The backend stores measurements, sessions, calibration, and settings in `data/cvp-data.json`. Browser settings and readings are also cached in local storage so the UI can reopen offline.

For a non-default device token, set `DEVICE_TOKEN` before starting the server. The prototype default is `prototype-device-token`; change it before connecting a device on a shared network.

## ESP8266 integration

Configure the dashboard's API base URL to the machine running this app (for example `http://192.168.1.20:4173`). The ESP8266 posts JSON to `POST /api/readings` with an `Authorization: Bearer <DEVICE_TOKEN>` header:

```json
{
  "device_id": "ESP8266_CVP_01",
  "pressure": 8.4,
  "unit": "cmH2O",
  "timestamp": "2026-11-12T11:45:00Z",
  "sensor_status": "online"
}
```

`unit` may be `cmH2O` or `mmH2O`; conversion to cmHâ‚‚O happens before calibration. Validated, calibrated samples are stored and streamed to browser clients through Server-Sent Events at `/api/events`. This is a lightweight push transport for the prototype. The API also exposes `GET /api/state`, `POST /api/sessions`, `DELETE /api/sessions/:id`, `PUT /api/calibration`, and `PUT /api/settings`. The ESP8266 can read authenticated thresholds and its acquisition interval from `GET /api/device/config` with the same bearer token. Device token values are kept in browser storage and are redacted from backend state responses.

The device token is a prototype authentication mechanism. Keep the app on a trusted network and use a stronger credential and HTTPS when exposing it beyond a local demonstration setup.

## ML prediction integration

The dashboard includes an ML Prediction page and the backend exposes `/api/ml/status`, `/api/ml/clusters`, `/api/ml/evaluation`, `/api/ml/predict`, `/api/ml/predict/live`, `/api/ml/predictions/history`, and `/api/ml/predictions/latest`. Prediction history is stored in the existing `data/cvp-data.json` file and is streamed to open dashboards over the existing SSE connection. The training recording count is read from PhysioNet MGH/MF `.hea` records placed in `dataset/mghmf-waveform-database-1.0.0`. The waveform source data is not included in this repository; obtain it from PhysioNet and place it at that path before training.

The modular model code and standalone FastAPI service are in `ML Prediction/`. The local research experiment used 10 MGH/MF recordings (8 training recordings, 2 held out), found 10 training clusters across 1,486 segments, and had 89.2% held-out noise. The evaluation gate did not promote an algorithm. Dataset-derived files, trained model bundles, reports, and plots are excluded from Git; download the dataset and train locally before using prediction. Start the standalone API and set `ML_SERVICE_URL` to its base URL before starting the dashboard backend to enable inference. The service exposes dashboard proxy aliases for status, clusters, evaluation, and predictions. The Node backend buffers physical readings into windows of 1,440 samples by default (`ML_WINDOW_SIZE` can override this) and schedules inference outside the sensor request path. The training data uses high-rate waveforms; the existing ESP8266 API's one-reading-per-second stream is too slow for morphology analysis, so the model service rejects it rather than upsampling it into a false waveform. See `ML Prediction/README.md` for setup and hardware sampling requirements.

The model service must apply the same preprocessing and feature extraction used to train its saved model and should return model metadata (version, training date, feature configuration, and evaluation metrics) when available. Cluster descriptions are waveform similarity labels only, not diagnoses.

## Operating notes

- Physical data appears only when the ESP8266 sends readings. The dashboard never fabricates physical samples.
- Simulated waveforms are labelled and stored separately from physical measurements.
- Default warning bounds are 6â€“10 cmHâ‚‚O. The critical deviation is configurable in cmHâ‚‚O (0.9 cmHâ‚‚O is 9 mmHâ‚‚O).
- Thresholds are prototype settings, not clinical diagnostic recommendations.
- Use Reports to export a selected session as CSV or open the browser print dialog to save a PDF.
- Data retention removes old browser and backend records based on the configured number of days.



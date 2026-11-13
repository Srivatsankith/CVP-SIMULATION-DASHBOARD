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

`unit` may be `cmH2O` or `mmH2O`; conversion to cmH₂O happens before calibration. Validated, calibrated samples are stored and streamed to browser clients through Server-Sent Events at `/api/events`. This is a lightweight push transport for the prototype. The API also exposes `GET /api/state`, `POST /api/sessions`, `DELETE /api/sessions/:id`, `PUT /api/calibration`, and `PUT /api/settings`. The ESP8266 can read authenticated thresholds and its acquisition interval from `GET /api/device/config` with the same bearer token. Device token values are kept in browser storage and are redacted from backend state responses.

The device token is a prototype authentication mechanism. Keep the app on a trusted network and use a stronger credential and HTTPS when exposing it beyond a local demonstration setup.

## Operating notes

- Physical data appears only when the ESP8266 sends readings. The dashboard never fabricates physical samples.
- Simulated waveforms are labelled and stored separately from physical measurements.
- Default warning bounds are 6–10 cmH₂O. The critical deviation is configurable in cmH₂O (0.9 cmH₂O is 9 mmH₂O).
- Thresholds are prototype settings, not clinical diagnostic recommendations.
- Use Reports to export a selected session as CSV or open the browser print dialog to save a PDF.
- Data retention removes old browser and backend records based on the configured number of days.

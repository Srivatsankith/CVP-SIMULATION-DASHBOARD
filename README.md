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

## CVP Virtual Laboratory dashboard bridge

The companion `CVP_Virtual_Lab_Dashboard_Connected.html` is a standalone HTML simulator (downloaded from the project chat). Open it locally in a current browser and run this dashboard server with `npm start`.

1. In the virtual lab, enter the dashboard backend URL (default `http://localhost:4173`) and the `DEVICE_TOKEN` assigned to the server.
2. Click **Test connection** (checks `GET /api/simulator/status`), then turn on **Stream every 1 second**.
3. Open the dashboard in another browser tab. In **CVP Simulation**, synthetic readings appear through `GET /api/events`. **Live Measurement** remains reserved for real ESP8266 readings.
4. All incoming measurements are stored in cmH₂O. The virtual lab sends mmHg and the backend converts it using **1 mmHg = 1.35951 cmH₂O**.

The simulator posts to `POST /api/simulator/readings` with `Authorization: Bearer <DEVICE_TOKEN>`:

```json
{"device_id":"CVP_VIRTUAL_LAB_01","pressure":6.77,"unit":"mmHg","sensor_status":"simulated","timestamp":"2026-12-14T16:00:00Z"}
```

This route labels records as `source: simulation` and intentionally **does not set the physical ESP8266 status online** or apply the physical sensor calibration. Its prototype alert limits are independent from the lab's training LED thresholds. Change the default development token for network use; do not expose the HTTP prototype unauthenticated on the public Internet.


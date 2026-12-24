import http from 'node:http';
import { readFile, writeFile, mkdir, readdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const datasetDir = path.join(root, 'dataset', 'mghmf-waveform-database-1.0.0');
let trainingRecordings = 0;
try { trainingRecordings = (await readdir(datasetDir)).filter(name => /\.hea$/i.test(name)).length; } catch {}
const dataDir = path.join(root, 'data');
const dbFile = path.join(dataDir, 'cvp-data.json');
const port = Number(process.env.PORT || 4173);
const deviceToken = process.env.DEVICE_TOKEN || 'prototype-device-token';
let db = { readings: [], sessions: [], predictions: [], calibration: { offset: 0, factor: 1 }, settings: {} };
const clients = new Set();
const liveWindow = [];
const ML_WINDOW_SIZE = Number(process.env.ML_WINDOW_SIZE || 1440);
const mlServiceUrl = (process.env.ML_SERVICE_URL || '').replace(/\/$/, '');
let inferenceBusy = false;
let writeQueue = Promise.resolve();
await mkdir(dataDir, { recursive: true });
try { db = { ...db, ...JSON.parse(await readFile(dbFile, 'utf8')) }; } catch {}
if (db.settings) delete db.settings.token;
const persist = () => {
  const retention = Number(db.settings?.retention);
  if (Number.isFinite(retention) && retention > 0) {
    const cutoff = Date.now() - retention * 86400000;
    db.readings = db.readings.filter(r => new Date(r.timestamp).getTime() >= cutoff);
    db.sessions = db.sessions.filter(s => new Date(s.start).getTime() >= cutoff);
    db.predictions = (db.predictions || []).filter(p => new Date(p.timestamp).getTime() >= cutoff);
  }
  const snapshot = JSON.stringify(db, null, 2);
  writeQueue = writeQueue.then(() => writeFile(dbFile, snapshot));
  return writeQueue;
};
const send = (res, status, body) => { res.writeHead(status, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Content-Type, Authorization', 'Access-Control-Allow-Methods': 'GET,POST,PUT,DELETE,OPTIONS' }); res.end(JSON.stringify(body)); };
const jsonBody = async req => {
  let raw = '';
  for await (const chunk of req) {
    raw += chunk;
    if (raw.length > 8 * 1024 * 1024) { const error = new Error('Request body is too large'); error.status = 413; throw error; }
  }
  try { return raw ? JSON.parse(raw) : {}; }
  catch { const error = new Error('Request body must contain valid JSON'); error.status = 400; throw error; }
};
const broadcast = event => { const payload = `data: ${JSON.stringify(event)}\n\n`; for (const client of clients) client.write(payload); };
const modelCall = async (route, body) => {
  if (!mlServiceUrl) throw Object.assign(new Error('ML model is not configured. Set ML_SERVICE_URL to a trained model service.'), { status: 503 });
  const response = await fetch(`${mlServiceUrl}${route}`, { method: body ? 'POST' : 'GET', headers: body ? { 'Content-Type': 'application/json' } : {}, body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(10000) });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) { const detail = typeof data.detail === 'string' ? data.detail : data.detail ? JSON.stringify(data.detail) : ''; throw Object.assign(new Error(data.error || detail || `ML service returned HTTP ${response.status}`), { status: response.status }); }
  return data;
};
const savePrediction = async (result, window) => {
  if (!result || typeof result !== 'object' || !('clusterId' in result || 'cluster_id' in result || result.anomaly !== undefined)) throw new Error('ML service returned an invalid prediction.');
  const prediction = { ...result, id: crypto.randomUUID(), timestamp: result.timestamp && !Number.isNaN(Date.parse(result.timestamp)) ? new Date(result.timestamp).toISOString() : new Date().toISOString(), sessionId: window.at(-1)?.sessionId || null, meanPressure: window.reduce((sum, r) => sum + r.value, 0) / window.length, signalQuality: result.signalQuality || result.signal_quality || 'Not reported', modelVersion: result.modelVersion || result.model_version || null };
  db.predictions.unshift(prediction); db.predictions = db.predictions.slice(0, 5000);
  await persist(); broadcast({ type: 'ml-prediction', prediction });
  return prediction;
};
const runLiveInference = async window => {
  if (inferenceBusy) return;
  inferenceBusy = true;
  try {
    const data = await modelCall('/api/ml/predict/live', { samples: window.map(r => ({ pressure: r.value, timestamp: r.timestamp })), sessionId: window.at(-1)?.sessionId || null, unit: 'cmH2O' });
    await savePrediction(data.prediction || data, window);
  } catch (error) { broadcast({ type: 'ml-status', available: false, message: error.message }); }
  finally { inferenceBusy = false; }
};
const appendLiveSample = reading => {
  if (reading.source !== 'physical') return;
  liveWindow.push(reading); if (liveWindow.length > ML_WINDOW_SIZE) liveWindow.shift();
  if (liveWindow.length === ML_WINDOW_SIZE && !inferenceBusy) {
    const window = liveWindow.splice(0, ML_WINDOW_SIZE);
    setImmediate(() => runLiveInference(window));
  }
};

http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
  if (req.method === 'OPTIONS') return send(res, 204, {});
  try {
    if (url.pathname === '/api/events') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive', 'Access-Control-Allow-Origin': '*' });
      res.write(`data: ${JSON.stringify({ type: 'status', online: db.device?.online === true, lastSeen: db.device?.lastSeen || null })}\n\n`);
      clients.add(res); req.on('close', () => clients.delete(res)); return;
    }
    if (url.pathname.startsWith('/api/')) {
      if (req.method === 'GET' && url.pathname === '/api/device/config') {
        if (req.headers.authorization !== `Bearer ${deviceToken}`) return send(res, 401, { error: 'Invalid device token' });
        return send(res, 200, { acquisition_interval_seconds: Number(db.settings?.interval || 1), normal_low_cmH2O: Number(db.settings?.normalLow ?? 6), normal_high_cmH2O: Number(db.settings?.normalHigh ?? 10), critical_deviation_cmH2O: Number(db.settings?.critical ?? 0.9), calibration: db.calibration });
      }
      if (url.pathname === '/api/ml/status' && req.method === 'GET') {
        let service = null;
        if (mlServiceUrl) { try { service = await modelCall('/api/ml/status'); } catch (error) { return send(res, 200, { loaded: false, status: 'unavailable', message: error.message, dataset: 'PhysioNet MGH/MF', trainingRecordings, windowSize: ML_WINDOW_SIZE }); } }
        return send(res, 200, { loaded: service?.loaded === true, status: service?.loaded === true ? 'loaded' : mlServiceUrl ? 'not-loaded' : 'not-configured', message: service?.message || (mlServiceUrl ? 'Model service is reachable; no trained model is loaded.' : 'No trained model service is configured.'), algorithm: service?.algorithm || 'HDBSCAN', dataset: 'PhysioNet MGH/MF', trainingRecordings, windowSize: ML_WINDOW_SIZE, latestPrediction: db.predictions[0]?.timestamp || null, totalPredictions: db.predictions.length, ...service });
      }
      if (url.pathname === '/api/ml/clusters' && req.method === 'GET') { try { return send(res, 200, await modelCall('/api/ml/clusters')); } catch (error) { if (error.status !== 503) return send(res, error.status || 502, { clusters: [], error: error.message }); return send(res, 200, { clusters: [], message: error.message }); } }
      if (url.pathname === '/api/ml/evaluation' && req.method === 'GET') { try { return send(res, 200, await modelCall('/api/ml/evaluation')); } catch (error) { if (error.status !== 503) return send(res, error.status || 502, { metrics: null, error: error.message }); return send(res, 200, { metrics: null, message: error.message }); } }
      if (url.pathname === '/api/ml/predictions/history' && req.method === 'GET') {
        let rows = db.predictions;
        const from = Date.parse(url.searchParams.get('from') || ''); const to = Date.parse(url.searchParams.get('to') || ''); const session = url.searchParams.get('session'); const cluster = url.searchParams.get('cluster');
        if (Number.isFinite(from)) rows = rows.filter(x => Date.parse(x.timestamp) >= from);
        if (Number.isFinite(to)) rows = rows.filter(x => Date.parse(x.timestamp) <= to);
        if (session) rows = rows.filter(x => x.sessionId === session);
        if (cluster) rows = rows.filter(x => String(x.clusterId ?? x.cluster_id ?? 'unassigned') === cluster);
        return send(res, 200, { predictions: rows.slice(0, 1000), total: rows.length });
      }
      if (url.pathname === '/api/ml/predictions/latest' && req.method === 'GET') return send(res, 200, { prediction: db.predictions[0] || null });
      if (url.pathname === '/api/ml/predict' && req.method === 'POST') {
        const body = await jsonBody(req); const samples = body.samples;
        if (!Array.isArray(samples) || samples.length < ML_WINDOW_SIZE || samples.some(x => !Number.isFinite(typeof x === 'number' ? x : x?.pressure))) return send(res, 400, { error: `A valid waveform window of at least ${ML_WINDOW_SIZE} finite pressure samples is required.` });
        try { const result = await modelCall('/api/ml/predict', body); const prediction = await savePrediction(result.prediction || result, samples.map(x => ({ value: typeof x === 'number' ? x : x.pressure, timestamp: x.timestamp || new Date().toISOString(), sessionId: body.sessionId }))); return send(res, 200, { prediction }); } catch (error) { return send(res, error.status || 502, { error: error.message }); }
      }
      if (url.pathname === '/api/ml/predict/live' && req.method === 'POST') {
        const body = await jsonBody(req); const samples = body.samples;
        if (!Array.isArray(samples) || samples.length < ML_WINDOW_SIZE || samples.some(x => !Number.isFinite(typeof x === 'number' ? x : x?.pressure))) return send(res, 400, { error: `A valid waveform window of at least ${ML_WINDOW_SIZE} finite pressure samples is required.` });
        try { const result = await modelCall('/api/ml/predict/live', body); const prediction = await savePrediction(result.prediction || result, samples.map(x => ({ value: typeof x === 'number' ? x : x.pressure, timestamp: x.timestamp || new Date().toISOString(), sessionId: body.sessionId }))); return send(res, 200, { prediction }); } catch (error) { return send(res, error.status || 502, { error: error.message }); }
      }
      if (req.method === 'GET' && url.pathname === '/api/state') return send(res, 200, { readings: db.readings.slice(-3000), sessions: db.sessions, calibration: db.calibration, settings: db.settings, device: db.device || { online: false, lastSeen: null } });
      if (req.method === 'POST' && url.pathname === '/api/readings') {
        if (req.headers.authorization !== `Bearer ${deviceToken}`) return send(res, 401, { error: 'Invalid device token' });
        const body = await jsonBody(req);
        if (!body || typeof body !== 'object') return send(res, 400, { error: 'Reading payload must be a JSON object.' });
        if (body.sensor_status !== undefined && !['online', 'offline'].includes(body.sensor_status)) return send(res, 400, { error: 'sensor_status must be online or offline.' });
        if (body.sensor_status === 'offline') {
          liveWindow.length = 0;
          const lastSeen = new Date().toISOString();
          db.device = { online: false, lastSeen, id: String(body.device_id || 'ESP8266').slice(0, 80) };
          await persist();
          broadcast({ type: 'status', ...db.device, sensorReportedOffline: true });
          return send(res, 202, { accepted: true, sensor_status: 'offline', lastSeen });
        }
        if (!body || typeof body !== 'object' || typeof body.pressure !== 'number' || !Number.isFinite(body.pressure) || Math.abs(body.pressure) > 200 || !['cmH2O', 'mmH2O'].includes(body.unit)) {
          const message = 'Invalid ESP8266 reading: pressure must be finite and unit must be cmH2O or mmH2O.';
          broadcast({ type: 'hardware-alert', message, timestamp: new Date().toISOString() });
          return send(res, 400, { error: message });
        }
        const rawCm = body.unit === 'mmH2O' ? body.pressure / 10 : body.pressure;
        const receivedAt = new Date().toISOString();
        const reading = { id: crypto.randomUUID(), deviceId: String(body.device_id || 'ESP8266').slice(0, 80), raw: rawCm, value: (rawCm - Number(db.calibration.offset || 0)) * Number(db.calibration.factor || 1), unit: 'cmH2O', timestamp: body.timestamp && !Number.isNaN(Date.parse(body.timestamp)) ? new Date(body.timestamp).toISOString() : receivedAt, receivedAt, source: 'physical', sensorStatus: body.sensor_status === 'online' ? 'online' : 'unknown' };
        db.readings.push(reading); db.readings = db.readings.slice(-20000); db.device = { online: true, lastSeen: receivedAt, id: reading.deviceId }; appendLiveSample(reading); await persist(); broadcast({ type: 'reading', reading }); return send(res, 201, reading);
      }
      if (req.method === 'POST' && url.pathname === '/api/sessions') {
        const session = await jsonBody(req);
        if (!session || typeof session.id !== 'string' || typeof session.patient !== 'string' || !['Physical', 'Simulation'].includes(session.type) || !Number.isFinite(Date.parse(session.start)) || !Number.isFinite(Date.parse(session.end)) || !Array.isArray(session.readings)) return send(res, 400, { error: 'Session requires id, patient, type, start/end timestamps, and readings.' });
        db.sessions = db.sessions.filter(s => s.id !== session.id);
        db.sessions.unshift(session);
        await persist();
        return send(res, 201, session);
      }
      if (req.method === 'DELETE' && url.pathname.startsWith('/api/sessions/')) { const id = decodeURIComponent(url.pathname.split('/').pop()); const session = db.sessions.find(s => s.id === id); const readingIds = new Set((session?.readings || []).map(r => r.id)); db.sessions = db.sessions.filter(s => s.id !== id); db.readings = db.readings.filter(r => !readingIds.has(r.id)); await persist(); return send(res, 200, { ok: true }); }
      if (req.method === 'PUT' && url.pathname === '/api/calibration') {
        const calibration = await jsonBody(req);
        if (!calibration || typeof calibration !== 'object' || !Number.isFinite(calibration.offset) || !Number.isFinite(calibration.factor) || calibration.factor <= 0) return send(res, 400, { error: 'Calibration offset must be finite and factor must be greater than zero.' });
        db.calibration = calibration;
        await persist();
        return send(res, 200, db.calibration);
      }
      if (req.method === 'PUT' && url.pathname === '/api/settings') {
        const settings = await jsonBody(req);
        if (!settings || typeof settings !== 'object') return send(res, 400, { error: 'Settings must be a JSON object.' });
        if (settings.normalLow !== undefined && (!Number.isFinite(settings.normalLow) || !Number.isFinite(settings.normalHigh) || settings.normalLow >= settings.normalHigh)) return send(res, 400, { error: 'Normal low threshold must be lower than normal high.' });
        if (settings.interval !== undefined && (!Number.isFinite(settings.interval) || settings.interval <= 0)) return send(res, 400, { error: 'Acquisition interval must be greater than zero.' });
        if (settings.timeout !== undefined && (!Number.isFinite(settings.timeout) || settings.timeout <= 0)) return send(res, 400, { error: 'Connection timeout must be greater than zero.' });
        if (settings.retention !== undefined && (!Number.isFinite(settings.retention) || settings.retention < 1)) return send(res, 400, { error: 'Retention must be at least one day.' });
        delete settings.token;
        db.settings = settings;
        await persist();
        return send(res, 200, db.settings);
      }
      return send(res, 404, { error: 'API route not found' });
    }
    if (url.pathname !== '/' && url.pathname !== '/index.html') return send(res, 404, { error: 'Not found' });
    const fullPath = path.join(root, 'index.html');
    const content = await readFile(fullPath);
    const ext = path.extname(fullPath);
    res.writeHead(200, { 'Content-Type': ({ '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript', '.svg': 'image/svg+xml' })[ext] || 'application/octet-stream' }); res.end(content);
  } catch (e) { console.error(e); send(res, e.status || 500, { error: e.message || 'Server error' }); }
}).listen(port, () => console.log(`CVP Monitor listening on http://localhost:${port}`));

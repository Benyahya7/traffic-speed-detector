/* SpeedCam — YOLO11n in the browser (ONNX Runtime Web) + two-line speed measurement.
   Same method as the Python detector: a vehicle crossing line A then line B
   gives speed = distance / time. Video never leaves the device. */
'use strict';

const MODEL_URL = 'yolo11n.onnx';
// The .mjs loader is imported relative to ort.min.js (site root) and the
// .wasm is fetched relative to the page, so with ort.min.js at the root,
// './vendor/' is right for both.
const ORT_WASM_PATH = './vendor/';
const INPUT = 640;
const CONF = 0.35;
const NMS_IOU = 0.45;
const VEHICLES = { 2: 'Car', 3: 'Motorcycle', 5: 'Bus', 7: 'Truck' };
const COLORS = { slow: '#22c55e', mid: '#eab308', fast: '#ef4444', measuring: '#d4d4d4', line: '#2f9bff' };

const video = document.getElementById('video');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
const statusEl = document.getElementById('status');
const fpsEl = document.getElementById('fps');
const countEl = document.getElementById('count');
const logEl = document.getElementById('log');
const hintEl = document.getElementById('tap-hint');
const btnStart = document.getElementById('btn-start');
const btnSwitch = document.getElementById('btn-switch');
const distanceInput = document.getElementById('distance');
const lineAPos = document.getElementById('lineA-pos');
const lineBPos = document.getElementById('lineB-pos');

const off = document.createElement('canvas'); // 640x640 inference canvas
off.width = INPUT; off.height = INPUT;
const offCtx = off.getContext('2d', { willReadFrequently: true });

let session = null;
let streaming = false;
let stream = null;
let facingMode = 'environment';
let inferring = false;
let lastDetections = []; // {x1,y1,x2,y2,cls,speed,tid}
let lines = { a: 0.60, b: 0.80 }; // fractions of frame height
let tracks = new Map(); // tid -> {lastY, crossA, crossB, speed, dir, cls, lastSeen}
let nextId = 1;
let logRows = [];
let fpsEMA = 0;
let lastFrameTime = 0;
let dragLine = null;

function setStatus(text, kind) {
  statusEl.textContent = text;
  statusEl.className = 'pill ' + (kind || 'loading');
}
function speedColor(s) {
  if (s == null) return COLORS.measuring;
  if (s < 60) return COLORS.slow;
  if (s <= 100) return COLORS.mid;
  return COLORS.fast;
}

/* ---------------- model ---------------- */
async function initModel() {
  try {
    ort.env.wasm.wasmPaths = ORT_WASM_PATH;
    // Threaded WASM needs cross-origin isolation (GitHub Pages doesn't send
    // those headers), so fall back to a single thread when unavailable.
    ort.env.wasm.numThreads = window.crossOriginIsolated ? 4 : 1;
    session = await ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    setStatus('Model ready — start the camera', 'ready');
    btnStart.disabled = false;
  } catch (e) {
    console.error(e);
    setStatus('Model failed to load — check connection', 'error');
  }
}

/* ---------------- camera ---------------- */
async function startCamera() {
  try {
    setStatus('Starting camera…', 'loading');
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    streaming = true;
    hintEl.classList.add('hidden');
    btnStart.textContent = '■ Stop camera';
    btnStart.classList.add('stop');
    btnSwitch.disabled = false;
    setStatus('Live — point at a road', 'ready');
    requestAnimationFrame(loop);
  } catch (e) {
    console.error(e);
    setStatus('Camera blocked — allow camera access and retry', 'error');
  }
}
function stopCamera() {
  streaming = false;
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  video.srcObject = null;
  lastDetections = [];
  tracks.clear();
  hintEl.classList.remove('hidden');
  btnStart.textContent = '▶ Start camera';
  btnStart.classList.remove('stop');
  btnSwitch.disabled = true;
  setStatus('Camera off', 'loading');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}
btnStart.addEventListener('click', () => (streaming ? stopCamera() : startCamera()));
btnSwitch.addEventListener('click', async () => {
  facingMode = facingMode === 'environment' ? 'user' : 'environment';
  stopCamera();
  await startCamera();
});

/* ---------------- inference ---------------- */
function preprocess() {
  const vw = video.videoWidth, vh = video.videoHeight;
  const s = Math.min(INPUT / vw, INPUT / vh);
  const dw = (INPUT - vw * s) / 2, dh = (INPUT - vh * s) / 2;
  offCtx.fillStyle = '#000';
  offCtx.fillRect(0, 0, INPUT, INPUT);
  offCtx.drawImage(video, dw, dh, vw * s, vh * s);
  const img = offCtx.getImageData(0, 0, INPUT, INPUT).data;
  const data = new Float32Array(3 * INPUT * INPUT);
  for (let i = 0, n = INPUT * INPUT; i < n; i++) {
    data[i] = img[i * 4] / 255;
    data[n + i] = img[i * 4 + 1] / 255;
    data[2 * n + i] = img[i * 4 + 2] / 255;
  }
  return { tensor: new ort.Tensor('float32', data, [1, 3, INPUT, INPUT]), scale: s, dw, dh };
}
function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return ua > 0 ? inter / ua : 0;
}
function nms(boxes) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of boxes) {
    if (keep.every(k => iou(b, k) <= NMS_IOU)) keep.push(b);
  }
  return keep;
}
async function infer() {
  if (inferring || !streaming) return;
  inferring = true;
  try {
    const { tensor, scale, dw, dh } = preprocess();
    const out = await session.run({ images: tensor });
    const key = Object.keys(out)[0];
    const arr = out[key].data; // [1, 84, 8400]: 4 box + 80 classes
    const vw = video.videoWidth, vh = video.videoHeight;
    const boxes = [];
    for (let i = 0; i < 8400; i++) {
      let bestCls = -1, bestScore = 0;
      for (const c of [2, 3, 5, 7]) {
        const s = arr[(4 + c) * 8400 + i];
        if (s > bestScore) { bestScore = s; bestCls = c; }
      }
      if (bestScore < CONF) continue;
      const cx = arr[0 * 8400 + i], cy = arr[1 * 8400 + i];
      const w = arr[2 * 8400 + i], h = arr[3 * 8400 + i];
      boxes.push({
        x1: (cx - w / 2 - dw) / scale, y1: (cy - h / 2 - dh) / scale,
        x2: (cx + w / 2 - dw) / scale, y2: (cy + h / 2 - dh) / scale,
        cls: VEHICLES[bestCls], score: bestScore,
      });
    }
    updateTracks(nms(boxes));
  } catch (e) {
    console.error('inference error', e);
  }
  inferring = false;
}

/* ---------------- tracking + speed ---------------- */
// Wide gate on purpose: on a phone the detector may only manage a few
// frames per second, so a car jumps far between two sightings. Greedy
// closest-first pairing keeps ID switches rare in practice.
function gatePx() { return Math.max(60, video.videoWidth * 0.15); }
function updateTracks(detections) {
  const now = performance.now();
  const vh = video.videoHeight;
  const top = Math.min(lines.a, lines.b) * vh;
  const bottom = Math.max(lines.a, lines.b) * vh;
  // Greedy nearest-centroid matching.
  const pairs = [];
  detections.forEach((d, di) => {
    const cx = (d.x1 + d.x2) / 2, cy = (d.y1 + d.y2) / 2;
    for (const [tid, tr] of tracks) {
      const dist = Math.hypot(cx - tr.cx, cy - tr.cy);
      if (dist <= gatePx()) pairs.push([dist, di, tid]);
    }
  });
  pairs.sort((a, b) => a[0] - b[0]);
  const usedDet = new Set(), usedTrk = new Set();
  const out = [];
  for (const [, di, tid] of pairs) {
    if (usedDet.has(di) || usedTrk.has(tid)) continue;
    usedDet.add(di); usedTrk.add(tid);
    const d = detections[di];
    const tr = tracks.get(tid);
    tr.cx = (d.x1 + d.x2) / 2; tr.cy = (d.y1 + d.y2) / 2;
    tr.cls = d.cls; tr.lastSeen = now;
    out.push(applyCrossing(tid, tr, d, top, bottom, now));
  }
  detections.forEach((d, di) => {
    if (usedDet.has(di)) return;
    const tid = nextId++;
    const tr = { cx: (d.x1 + d.x2) / 2, cy: (d.y1 + d.y2) / 2, cls: d.cls,
                 lastY: null, crossA: null, crossB: null, speed: null, dir: null,
                 logged: false, lastSeen: now };
    tracks.set(tid, tr);
    out.push(applyCrossing(tid, tr, d, top, bottom, now));
  });
  for (const [tid, tr] of tracks) {
    if (now - tr.lastSeen > 3000) tracks.delete(tid);
  }
  lastDetections = out;
}
function applyCrossing(tid, tr, d, top, bottom, now) {
  const cy = (d.y1 + d.y2) / 2;
  for (const [lineY, key] of [[top, 'crossA'], [bottom, 'crossB']]) {
    if (tr.lastY != null && tr[key] == null) {
      if ((tr.lastY - lineY) * (cy - lineY) < 0) tr[key] = now;
    }
  }
  tr.lastY = cy;
  if (tr.speed == null && tr.crossA != null && tr.crossB != null) {
    const dt = Math.abs(tr.crossB - tr.crossA) / 1000;
    if (dt > 0) {
      const dist = parseFloat(distanceInput.value) || 15;
      tr.speed = dist / dt * 3.6;
      tr.dir = tr.crossB > tr.crossA ? 'down' : 'up';
      if (!tr.logged) {
        tr.logged = true;
        addLog({ time: new Date(), vehicle: tr.cls, speed: Math.round(tr.speed * 10) / 10, dir: tr.dir });
      }
    }
  }
  return { ...d, tid, speed: tr.speed };
}

/* ---------------- drawing ---------------- */
function draw(now) {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw) return;
  if (canvas.width !== vw) { canvas.width = vw; canvas.height = vh; }
  ctx.clearRect(0, 0, vw, vh);
  const top = Math.min(lines.a, lines.b) * vh;
  const bottom = Math.max(lines.a, lines.b) * vh;
  // Measurement lines + handles.
  for (const [y, name] of [[top, 'A'], [bottom, 'B']]) {
    ctx.strokeStyle = COLORS.line; ctx.lineWidth = Math.max(2, vw / 640);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(vw, y); ctx.stroke();
    ctx.fillStyle = COLORS.line;
    ctx.beginPath(); ctx.arc(26, y, 15, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#fff'; ctx.font = `bold ${Math.max(14, vw / 45)}px sans-serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(name, 26, y + 1);
  }
  ctx.fillStyle = COLORS.line; ctx.font = `${Math.max(13, vw / 55)}px sans-serif`;
  ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
  ctx.fillText(`LINE A — ${distanceInput.value || 15} m apart — LINE B`, 10, top - 8);
  // Boxes.
  for (const d of lastDetections) {
    const color = speedColor(d.speed);
    ctx.strokeStyle = color; ctx.lineWidth = Math.max(2, vw / 500);
    ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);
    const label = d.speed != null ? `${d.cls} ${Math.round(d.speed)} km/h` : `${d.cls} …`;
    ctx.font = `600 ${Math.max(14, vw / 50)}px sans-serif`;
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = color;
    ctx.fillRect(d.x1, d.y1 - 24, tw + 10, 24);
    ctx.fillStyle = '#fff'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(label, d.x1 + 5, d.y1 - 12);
  }
  // Legend.
  const items = [['< 60 km/h', COLORS.slow], ['60–100 km/h', COLORS.mid], ['> 100 km/h', COLORS.fast]];
  let lx = 10; const ly = vh - 14;
  ctx.font = `${Math.max(13, vw / 55)}px sans-serif`;
  for (const [text, col] of items) {
    ctx.fillStyle = col; ctx.fillRect(lx, ly - 12, 18, 14);
    ctx.fillStyle = '#fff'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(text, lx + 23, ly - 4);
    lx += 23 + ctx.measureText(text).width + 16;
  }
  ctx.fillStyle = '#fff'; ctx.textAlign = 'right';
  ctx.fillText(`measured: ${logRows.length}`, vw - 10, ly - 4);
  // FPS.
  if (lastFrameTime) {
    const dt = now - lastFrameTime;
    if (dt > 0) fpsEMA = fpsEMA ? fpsEMA * 0.9 + (1000 / dt) * 0.1 : 1000 / dt;
    fpsEl.textContent = fpsEMA.toFixed(0);
  }
  lastFrameTime = now;
}

/* ---------------- log + CSV ---------------- */
function addLog(row) {
  logRows.unshift(row);
  countEl.textContent = logRows.length;
  const empty = logEl.querySelector('.empty');
  if (empty) empty.remove();
  const li = document.createElement('li');
  li.innerHTML = `<span>${row.vehicle} · ${row.dir === 'down' ? '↓' : '↑'}</span>` +
    `<span class="spd" style="color:${speedColor(row.speed)}">${row.speed} km/h</span>` +
    `<span class="t">${row.time.toLocaleTimeString()}</span>`;
  logEl.prepend(li);
  while (logEl.children.length > 50) logEl.lastChild.remove();
}
document.getElementById('btn-csv').addEventListener('click', () => {
  const csv = 'time,vehicle,speed_kmh,direction\n' +
    [...logRows].reverse().map(r =>
      `${r.time.toLocaleTimeString()},${r.vehicle},${r.speed},${r.dir}`).join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  a.download = 'speeds.csv';
  a.click();
  URL.revokeObjectURL(a.href);
});
document.getElementById('btn-clear').addEventListener('click', () => {
  logRows = [];
  countEl.textContent = '0';
  logEl.innerHTML = '<li class="empty">Nothing measured yet — cars crossing both blue lines will appear here.</li>';
});
distanceInput.addEventListener('input', () => { /* used live on next measurement */ });

/* ---------------- draggable lines ---------------- */
function lineAt(clientY) {
  const r = canvas.getBoundingClientRect();
  return Math.min(0.98, Math.max(0.02, (clientY - r.top) / r.height));
}
canvas.addEventListener('pointerdown', e => {
  const f = lineAt(e.clientY);
  const vh = video.videoHeight || 1;
  const yPx = f * vh;
  const dA = Math.abs(yPx - lines.a * vh), dB = Math.abs(yPx - lines.b * vh);
  if (Math.min(dA, dB) < vh * 0.06) {
    dragLine = dA <= dB ? 'a' : 'b';
    canvas.setPointerCapture(e.pointerId);
  }
});
canvas.addEventListener('pointermove', e => {
  if (!dragLine) return;
  lines[dragLine] = lineAt(e.clientY);
  lineAPos.textContent = Math.round(lines.a * 100) + '%';
  lineBPos.textContent = Math.round(lines.b * 100) + '%';
});
canvas.addEventListener('pointerup', () => { dragLine = null; });
canvas.addEventListener('pointercancel', () => { dragLine = null; });

/* ---------------- main loop ---------------- */
function loop(now) {
  if (!streaming) return;
  draw(now);
  infer(); // skips while a previous inference is still running
  requestAnimationFrame(loop);
}

lineAPos.textContent = Math.round(lines.a * 100) + '%';
lineBPos.textContent = Math.round(lines.b * 100) + '%';
initModel();

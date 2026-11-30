'use strict';
// Demo dashboard: playback of an exported bundle (scripts/export_demo_bundle.py) with the E5 closed-loop decisions
// of every strategy on held-out test drives (scripts/export_demo_predictions.py), an optional live service, and a
// guided demonstration for the viva (docs/v2/DEMO_RUNBOOK.md).

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

const S = {
  index: null, entry: null, manifest: null, base: '',
  frames: [], k: 0, ra: null, rd: null, lidar: null, lidarOffsets: [], imgs: [],
  playing: false, speed: 1, lastTick: 0, acc: 0, lidarScr: false,
  pred: null, predRow: [], strategy: 'hybu_K3', predNote: '', nn: null,
  view3d: { yaw: -Math.PI / 2, pitch: 0.95, zoom: 1 },
  loadSeq: 0, passSeq: null,  // loadSeq: only the latest scenario/pass load may write state (no stale overwrite)
  live: { rows: null, health: null, running: false, stop: false },  // live mode: decisions of the running service
  svc: { ok: false, url: '' },  // the service health for the current site
  guide: { on: false, i: 0 },
  compare: false,  // the timeline shows one strip per strategy
};
const SERVICE_SCENARIO = { scenario9: 'S9', scenario31: 'S31' };
// one service per site (scripts/demo.ps1 starts both); the URL follows the site unless the user typed another
const SERVICE_URL = { scenario9: 'http://127.0.0.1:8000', scenario31: 'http://127.0.0.1:8001' };
const DEFAULT_PASS = { scenario9: 55, scenario31: 42 };  // the drives the runbook presents (most scored frames)
const FEW_SCORED = 20;  // a test drive with fewer scored (link) frames is flagged as near-empty
const BASELINE = 'hold_local_n1';  // the no-learning policy with the hybrid's budget (3 beams)

// strategy order = keys 1-7; fam picks the colour role: hyb (hybrid), mdl (model alone), rule (no learning)
const STRATS = [
  { key: 'hybu_K3', short: 'Hybrid: tracker + model', name: 'Hybrid', fam: 'hyb', group: 'Recommended' },
  { key: 'hold_local_n1', short: 'Hold ±1 (3 beams)', name: 'Hold ±1', fam: 'rule', group: 'No learning' },
  { key: 'hold_local_n2', short: 'Hold ±2 (5 beams)', name: 'Hold ±2', fam: 'rule', group: 'No learning' },
  { key: 'ft_2_K3', short: 'Top 3', name: 'Model top 3', fam: 'mdl', group: 'Model alone' },
  { key: 'loso_K3', short: 'Top 3, other sites', name: 'Top 3, other sites', fam: 'mdl', group: 'Model alone' },
  { key: 'ft_2_adaptive', short: 'Adaptive K', name: 'Adaptive K', fam: 'mdl', group: 'Model alone' },
  { key: 'ft_2_K1', short: 'Top 1 ⚠', name: 'Model top 1', fam: 'mdl', group: 'Model alone' },
];
const BY_KEY = Object.fromEntries(STRATS.map((s) => [s.key, s]));
const famOf = (key) => (key === 'live' ? 'hyb' : BY_KEY[key]?.fam ?? 'mdl');

// ---------- colour map (viridis) for the sensor heatmaps ----------
const VIRIDIS = ['#440154', '#482878', '#3e4989', '#31688e', '#26828e', '#1f9e89', '#35b779', '#6ece58', '#b5de2b', '#fde725'];
const LUT = (() => {
  const rgb = VIRIDIS.map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (rgb.length - 1);
    const j = Math.min(Math.floor(t), rgb.length - 2);
    const f = t - j;
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = rgb[j][c] + (rgb[j + 1][c] - rgb[j][c]) * f;
  }
  return lut;
})();
const lutColor = (i) => `rgb(${LUT[i * 3]},${LUT[i * 3 + 1]},${LUT[i * 3 + 2]})`;

// ---------- canvas helpers ----------
function fit(canvas) {
  const r = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(r.width * dpr));
  const h = Math.max(1, Math.round(r.height * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, r.width, r.height);
  return { ctx, w: r.width, h: r.height };
}
function plotRect(w, h, m = { l: 46, r: 8, t: 6, b: 36 }) {
  return { x: m.l, y: m.t, w: Math.max(10, w - m.l - m.r), h: Math.max(10, h - m.t - m.b) };
}
// sensor panels (dark plot background in both themes)
function drawAxesDark(ctx, p, { xTicks = [], yTicks = [], xLabel = '', yLabel = '' }) {
  ctx.save();
  ctx.font = `11px ${FONT}`;
  ctx.strokeStyle = '#4b5664'; ctx.fillStyle = '#9aa6b4'; ctx.lineWidth = 1;
  ctx.strokeRect(p.x + 0.5, p.y + 0.5, p.w - 1, p.h - 1);
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (const t of xTicks) {
    const x = Math.round(p.x + t.f * p.w) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, p.y + p.h); ctx.lineTo(x, p.y + p.h + 4); ctx.stroke();
    ctx.fillText(t.label, x, p.y + p.h + 6);
  }
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (const t of yTicks) {
    const y = Math.round(p.y + p.h - t.f * p.h) + 0.5;
    ctx.beginPath(); ctx.moveTo(p.x - 4, y); ctx.lineTo(p.x, y); ctx.stroke();
    ctx.fillText(t.label, p.x - 6, y);
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
  ctx.fillText(xLabel, p.x + p.w / 2, p.y + p.h + 35);
  ctx.translate(2, p.y + p.h / 2); ctx.rotate(-Math.PI / 2); ctx.textBaseline = 'top';
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
}
// decision charts: recessive hairline grid at the y ticks, a baseline, muted tick text
function drawAxesLight(ctx, p, { xTicks = [], yTicks = [], xLabel = '', yLabel = '' }) {
  ctx.save();
  ctx.font = `11px ${FONT}`; ctx.lineWidth = 1;
  ctx.strokeStyle = css('--grid');
  for (const t of yTicks) {
    const y = Math.round(p.y + p.h - t.f * p.h) + 0.5;
    ctx.beginPath(); ctx.moveTo(p.x, y); ctx.lineTo(p.x + p.w, y); ctx.stroke();
  }
  ctx.strokeStyle = css('--axis');
  ctx.beginPath(); ctx.moveTo(p.x, p.y + p.h + 0.5); ctx.lineTo(p.x + p.w, p.y + p.h + 0.5); ctx.stroke();
  ctx.fillStyle = css('--muted');
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (const t of xTicks) ctx.fillText(t.label, p.x + t.f * p.w, p.y + p.h + 5);
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (const t of yTicks) ctx.fillText(t.label, p.x - 6, p.y + p.h - t.f * p.h);
  ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
  ctx.fillText(xLabel, p.x + p.w / 2, p.y + p.h + 33);
  ctx.translate(1, p.y + p.h / 2); ctx.rotate(-Math.PI / 2); ctx.textBaseline = 'top';
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
}

const offscreen = new Map();
function heatmap(canvas, data, offset, rows, cols, shownRows, axes) {
  const { ctx, w, h } = fit(canvas);
  const p = plotRect(w, h);
  let off = offscreen.get(canvas);
  if (!off) { off = document.createElement('canvas'); offscreen.set(canvas, off); }
  off.width = cols; off.height = shownRows;
  const oc = off.getContext('2d');
  const im = oc.createImageData(cols, shownRows);
  for (let r = 0; r < shownRows; r++) {
    const y = shownRows - 1 - r; // range 0 at the bottom
    const src = offset + r * cols;
    for (let c = 0; c < cols; c++) {
      const v = data[src + c];
      const o = (y * cols + c) * 4;
      im.data[o] = LUT[v * 3]; im.data[o + 1] = LUT[v * 3 + 1]; im.data[o + 2] = LUT[v * 3 + 2]; im.data[o + 3] = 255;
    }
  }
  oc.putImageData(im, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, p.x, p.y, p.w, p.h);
  drawAxesDark(ctx, p, axes);
}

// ---------- tooltip ----------
function showTip(html, x, y) {
  const t = $('tip');
  t.innerHTML = html; t.hidden = false;
  const r = t.getBoundingClientRect();
  const left = Math.min(window.innerWidth - r.width - 8, x + 14);
  const top = y + 16 + r.height > window.innerHeight ? y - r.height - 12 : y + 16;
  t.style.left = `${Math.max(8, left)}px`; t.style.top = `${Math.max(8, top)}px`;
}
function hideTip() { $('tip').hidden = true; }

// ---------- glossary: hover or focus a dotted term for a plain-language explanation ----------
const GLOSS = {
  sweep: ['Full sweep', 'Measure all 64 beams and serve the strongest. It always finds the best beam but costs 64 measurements per decision. Used when there is no beam history yet or the inputs fail a check.'],
  measured: ['Beams measured', 'The share of the 64 beams measured per decision, averaged over the drive. Three beams are 4.7%; full sweeps (the first frame, failed checks) raise the average.'],
  loss: ['Loss (dB)', 'How far the served beam’s received power is below the true best beam’s on that frame: 10·log10(best / served). 0 dB means the best beam was served. Averaged over scored frames only.'],
  outage: ['Outage', 'The share of scored frames where the served beam is less than 3 dB above the noise, so the link would effectively drop although a usable beam existed.'],
  scored: ['Scored frame', 'A frame where the best of all 64 beams is at least 3 dB above the noise. On the other frames no beam gives a usable link, so they count in neither loss nor outage.'],
  tracker: ['GPS tracker (no learning)', 'Extrapolates the car’s last two GPS fixes to now, turns its bearing from the base station into a beam with a fit calibrated on the site’s first drive, and corrects its offset from each sweep.'],
  model: ['The model', 'A small transformer (164k parameters, INT8 ONNX). Input: up to the last 8 frames (1 s) of served beams and GPS. Output: a score for each of the 64 beams on the next frame.'],
  hybrid: ['Hybrid (recommended)', 'Measure the GPS tracker’s beam plus the model’s two best other beams, 3 of 64, and serve the strongest. Each covers the other’s mistakes.'],
  hold: ['Hold ±1 / ±2 (no learning)', 'Re-measure the last served beam and its 1 (or 2) neighbours on each side: 3 (or 5) beams. Hold ±1 is the baseline with the hybrid’s budget.'],
  top3: ['Model top 3', 'The model alone: measure its 3 highest-scored beams. Fine-tuned on this site’s first 2 labelled drives.'],
  loso: ['Top 3, other sites', 'The same model trained only on the 7 other sites and not fine-tuned here: how it does at a site it has never seen.'],
  adaptive: ['Adaptive K', 'Measure as few of the model’s top beams as cover a set share of its confidence; a full sweep when its top beam is not confident enough.'],
  top1: ['Model top 1', 'Trust the model’s single best beam. It fails in closed loop: one wrong beam becomes the next input (exposure bias).'],
  exposure: ['Exposure bias', 'The model was trained on histories of the true best beams, but deployed it sees the beams it actually served. With one beam, a single miss corrupts the next input and the errors cascade.'],
  hier: ['Hierarchical 8+8 (reference)', 'No learning: 8 wide beams, then the 8 narrow beams inside the best one, 16 beams (25%). The wide beams are emulated from the narrow ones, so this is optimistic.'],
  reference: ['Reference points', 'Not part of this replay: a full sweep (all 64 beams, no loss by definition) and hierarchical 8+8 search (16 beams; site average, open loop, emulated wide beams, so optimistic).'],
  live: ['Live service', 'The deployed FastAPI service running the INT8 ONNX model, one session per car. The page sends each frame’s time, position and measurements, as a base station would, and gets back the beams to measure.'],
  rtt: ['Round trip / in the service', 'Round trip: from the browser sending a frame’s decide request to receiving the beams, HTTP included. In the service: the time the service reports for the decision itself.'],
  seeds: ['3 seeds', 'The model trained three times from different random starts. The spread of their mean loss shows how much training luck matters; the frames shown are seed 0.'],
  sector: ['Beam sector', 'The direction the served beam points, from the site’s beam-to-bearing calibration. Its width is the drive’s typical calibration error, so it is a rough direction only.'],
  ra: ['Range–angle map', 'Radar echoes by distance and direction, with the static clutter removed, so moving targets such as the car stand out. Context only: not a model input.'],
  rd: ['Range–Doppler map', 'Radar echoes by distance and radial speed. The vertical line at zero speed is everything static. Context only: not a model input.'],
  lidar: ['LiDAR', 'Laser ranging around the base station: Scenario 9 has a 2D scanner (one plane), Scenario 31 a 3D one. Context only: not a model input.'],
  compare: ['Compare strategies', 'One strip per strategy, frame by frame, coloured by loss; the number on the right is its mean loss over the drive. Click a name to select that strategy.'],
};
const STRAT_TERM = { hybu_K3: 'hybrid', hold_local_n1: 'hold', hold_local_n2: 'hold', ft_2_K3: 'top3', loso_K3: 'loso',
  ft_2_adaptive: 'adaptive', ft_2_K1: 'top1', live: 'live' };
const term = (key, text) => `<span class="term" data-term="${key}" tabindex="0">${text}</span>`;
function bindGlossary() {
  const show = (el) => {
    const g = GLOSS[el.dataset.term]; if (!g) return;
    const r = el.getBoundingClientRect();
    S.tipTerm = el;
    showTip(`<b>${g[0]}</b>${el.dataset.note ? ` <span class="note">${el.dataset.note}</span>` : ''}<br>${g[1]}`, r.left - 14, r.bottom - 8);
  };
  const at = (e) => (e.target instanceof Element ? e.target.closest('[data-term]') : null);
  document.addEventListener('pointerover', (e) => { const el = at(e); if (el) show(el); });
  document.addEventListener('pointerout', (e) => { const el = at(e); if (el && !el.contains(e.relatedTarget)) hideTip(); });
  document.addEventListener('focusin', (e) => { const el = at(e); if (el) show(el); });
  document.addEventListener('focusout', (e) => { if (at(e)) hideTip(); });
}

// ---------- data loading ----------
async function getJSON(url) {
  // revalidate: a heuristically cached manifest from before an export would hide new files (nn.json)
  const r = await fetch(url, { cache: 'no-cache' });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}
async function getBin(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.arrayBuffer();
}
function showMessage(html) { const m = $('message'); m.innerHTML = html; m.hidden = false; }

async function boot() {
  initMap();
  try {
    S.index = await getJSON('data/index.json');
  } catch (e) {
    showMessage('No exported data found. From the project root run <code>python scripts/export_demo_bundle.py</code>, ' +
      'then <code>.\\scripts\\demo.ps1</code> and open <code>http://127.0.0.1:8791</code>.');
    return;
  }
  $('scenario').innerHTML = S.index.scenarios.map((s, i) => `<option value="${i}">${s.label}</option>`).join('');
  await loadScenario(0);
}

async function loadScenario(i, wantSeq = null) {
  const seq = ++S.loadSeq;
  const entry = S.index.scenarios[i];
  const manifest = await getJSON(`data/${entry.manifest}`);
  if (seq !== S.loadSeq) return;  // a newer selection superseded this one
  S.entry = entry; S.manifest = manifest;
  S.base = `data/${S.entry.scenario}/`;
  $('scenario').value = String(i);
  if (Object.values(SERVICE_URL).includes($('svc').value.replace(/\/$/, '')) && SERVICE_URL[entry.scenario]) $('svc').value = SERVICE_URL[entry.scenario];
  const m = S.manifest;
  const star = DEFAULT_PASS[entry.scenario];
  $('pass').innerHTML = m.passes.map((p, j) => {
    const what = !p.prediction ? 'calibration / fine-tune'
      : `${p.n_scored ?? '?'} scored${p.n_scored !== undefined && p.n_scored < FEW_SCORED ? ' (near-empty)' : ''}`;
    return `<option value="${j}">Pass ${p.seq} · ${p.frames} frames · ${what}${p.seq === star ? ' ★' : ''}</option>`;
  }).join('');
  $('ranote').textContent = `Static clutter removed. Range: ${m.radar.range_note}. 4 receive antennas: about 29° native ` +
    'angular resolution (the heatmap is interpolated).';
  $('rdnote').textContent = m.radar.doppler_mps_per_bin
    ? `Zero-Doppler line = static scene. ${m.radar.doppler_mps_per_bin.toFixed(3)} m/s per bin.`
    : 'Zero-Doppler line = static scene. Doppler in bins (chirp period not published).';
  setupLidarTools();
  checkService();
  // open on the presented drive, else the first test drive (pass 1 only calibrates and fine-tunes the model)
  let j = m.passes.findIndex((p) => p.seq === (wantSeq ?? star) && p.prediction);
  if (j < 0) j = Math.max(0, m.passes.findIndex((p) => p.prediction));
  $('pass').value = String(j);
  await loadPass(j, seq, wantSeq === null);
}

const LIVE_IDLE = ($('livestat')?.innerHTML || '').trim();
async function loadPass(j, seq = ++S.loadSeq, midDrive = false) {
  pause();
  const manifest = S.manifest, base = S.base;
  const entry = manifest.passes[j];
  const dir = `${base}${entry.dir}/`;
  const [fj, ra, rd, li] = await Promise.all([
    getJSON(`${dir}frames.json`), getBin(`${dir}ra.bin`), getBin(`${dir}rd.bin`), getBin(`${dir}lidar.bin`),
  ]);
  const pred = entry.prediction ? await getJSON(`${dir}${entry.prediction}`) : null;
  // the model internals (scripts/export_demo_nn.py) are optional: without them the rest of the demo is unchanged
  const nn = pred && entry.nn ? await getJSON(`${dir}${entry.nn}`).catch(() => null) : null;
  if (seq !== S.loadSeq) return;  // the user picked another pass or scenario while this one was loading
  S.passSeq = entry.seq;
  $('pass').value = String(j);
  // a finished live run describes the drive it streamed: do not leave it under a different drive
  if (!S.live.running) $('livestat').innerHTML = LIVE_IDLE;
  S.frames = fj.frames;
  S.ra = new Uint8Array(ra);
  S.rd = new Uint8Array(rd);
  S.lidar = new Int16Array(li);
  S.lidarOffsets = [];
  let o = 0;
  const per = S.manifest.lidar === '2d' ? 2 : 4;
  for (const f of S.frames) {
    const starts = [];
    for (const n of f.lidar_counts) { starts.push([o, n]); o += n * per; }
    S.lidarOffsets.push(starts);
  }
  S.imgs = S.frames.map((_, k) => { const im = new Image(); im.src = `${dir}img/${k}.jpg`; return im; });
  S.pred = pred; S.nn = nn; S.predRow = []; S.predNote = entry.prediction_note || 'no predictions exported for this pass';
  S.live.stop = true; S.live.rows = null;  // live results belong to the drive they were streamed for
  if (pred) {
    const at = new Map(pred.csv_index.map((c, i) => [c, i]));
    S.predRow = S.frames.map((f) => (at.has(f.index) ? at.get(f.index) : -1));
  }
  setupStrategies();
  mapPass();
  let k0 = 0;
  if (midDrive && pred) {  // start mid-drive on a scored frame, where the strategies differ
    const half = Math.floor(S.frames.length / 2);
    const k = S.predRow.findIndex((r, i) => i >= half && r >= 0 && pred.link[r]);
    k0 = k >= 0 ? k : 0;
  }
  setFrame(k0);
}

// ---------- frame + playback ----------
function setFrame(k) {
  S.k = Math.max(0, Math.min(S.frames.length - 1, k));
  const f = S.frames[S.k];
  $('cam').src = S.imgs[S.k].src;
  $('readout').textContent = `Frame ${S.k + 1} of ${S.frames.length} · ${(S.k * S.manifest.frame_interval_s).toFixed(1)} s · sample ${f.index}`;
  $('timeline').setAttribute('aria-valuenow', String(S.k + 1));
  drawAll();
}
function play() {
  if (S.k >= S.frames.length - 1) setFrame(0);
  S.playing = true; S.lastTick = performance.now(); S.acc = 0;
  $('play').textContent = 'Pause';
  requestAnimationFrame(tick);
}
function pause() { S.playing = false; $('play').textContent = 'Play'; }
function tick(now) {
  if (!S.playing) return;
  S.acc += now - S.lastTick; S.lastTick = now;
  const step = (S.manifest.frame_interval_s * 1000) / S.speed;
  if (S.acc >= step) {  // advance as many frames as real time requires (a slow redraw drops frames, not time)
    const adv = Math.floor(S.acc / step);
    S.acc -= adv * step;
    if (S.k >= S.frames.length - 1) { pause(); return; }
    setFrame(Math.min(S.frames.length - 1, S.k + adv));
  }
  requestAnimationFrame(tick);
}
function setSpeed(v) { S.speed = v; $('speed').value = String(v); }

function drawAll() {
  if (!S.frames.length) return;
  drawTimeline(); drawFrame(); drawDrive(); mapFrame();
  if (!$('more').hidden) drawSensors();
  if (!$('nnview').hidden) drawNN();
  if (S.tipTerm && !S.tipTerm.isConnected) { S.tipTerm = null; hideTip(); }  // its term was redrawn away
}
function drawSensors() { drawLidar(); drawRA(); drawRD(); }

// ---------- decisions ----------
const LOSS_OK = 0.5, LOSS_WARN = 3;  // dB buckets of the timeline
function decisionFor(key, k) {
  if (!S.pred || S.predRow[k] < 0) return null;
  if (key === 'live') return S.live.rows ? S.live.rows[k] : null;
  return S.pred.strategies[key]?.frames[S.predRow[k]] ?? null;
}
const decisionAt = (k) => decisionFor(S.strategy, k);
const isLink = (k) => S.pred && S.predRow[k] >= 0 && S.pred.link[S.predRow[k]];
function bucket(d, k) {
  if (!d || !isLink(k) || d.loss_db === null || d.loss_db === undefined) return '--na';
  return d.loss_db <= LOSS_OK ? '--good' : d.loss_db <= LOSS_WARN ? '--warning' : '--critical';
}
function lossBadge(loss) {
  if (loss === null || loss === undefined) return '<span class="note">no measurable beam</span>';
  const [sym, word] = loss <= LOSS_OK ? ['✓', 'good'] : loss <= LOSS_WARN ? ['!', 'warning'] : ['✗', 'critical'];
  return `<b>${loss.toFixed(2)} dB</b> ${term('loss', 'loss')} <span style="color:var(--${word});font-weight:700" aria-label="${word}">${sym}</span>`;
}

function setupStrategies() {
  const box = $('strategies');
  if (!S.pred) { box.innerHTML = '<span class="note">This pass has no predictions.</span>'; return; }
  const have = STRATS.filter((s) => S.pred.strategies[s.key]);
  const keys = have.map((s) => s.key);
  if (S.live.rows) keys.push('live');
  if (!keys.includes(S.strategy)) S.strategy = keys[0];
  const groups = [];
  for (const s of have) {
    let g = groups.find((x) => x.name === s.group);
    if (!g) { g = { name: s.group, items: [] }; groups.push(g); }
    g.items.push(s);
  }
  if (S.live.rows) groups.push({ name: 'Live', items: [{ key: 'live', short: 'Live service' }] });
  const GROUP_TERM = { Recommended: 'hybrid', 'No learning': 'hold', 'Model alone': 'model', Live: 'live' };
  box.innerHTML = groups.map((g) => `<span class="grp"><span class="glabel term" data-term="${GROUP_TERM[g.name]}">${g.name}</span>` + g.items.map((s) => {
    const n = keys.indexOf(s.key) + 1;
    return `<button class="chip" data-s="${s.key}" aria-pressed="${s.key === S.strategy}" data-term="${STRAT_TERM[s.key]}" data-note="key ${n}">` +
      `${s.short}<span class="k">${n}</span></button>`;
  }).join('') + '</span>').join('');
  for (const b of box.querySelectorAll('button')) b.onclick = () => setStrategy(b.dataset.s);
}
function setStrategy(key) {
  if (!S.pred || (key !== 'live' && !S.pred.strategies[key]) || (key === 'live' && !S.live.rows)) return;
  S.strategy = key;
  for (const o of $('strategies').querySelectorAll('button')) o.setAttribute('aria-pressed', String(o.dataset.s === key));
  drawAll();
}
function summaryOf(key) { return key === 'live' ? liveStrategy().summary : S.pred.strategies[key]?.summary; }

// ---------- timeline (the scrubber) ----------
// Compare mode: one strip per strategy (names on the left, mean loss on the right), the same scrubbing.
const TL_ROW = 11, TL_GAP = 2;
function timelineRows() {
  if (!S.compare || !S.pred) return null;
  const rows = STRATS.filter((s) => S.pred.strategies[s.key]).map((s) => ({ key: s.key, name: s.name }));
  if (S.live.rows) rows.push({ key: 'live', name: 'Live service' });
  return rows;
}
const famColour = (key) => css(famOf(key) === 'hyb' ? '--hyb' : famOf(key) === 'mdl' ? '--mdl' : '--rule');
function drawTimeline() {
  const c = $('timeline');
  const rows = timelineRows();
  const wantH = `${rows ? rows.length * (TL_ROW + TL_GAP) + 4 : 22}px`;
  if (c.style.height !== wantH) c.style.height = wantH;
  const { ctx, w, h } = fit(c);
  const n = S.frames.length;
  ctx.font = `600 11.5px ${FONT}`;
  const x0 = rows ? Math.ceil(Math.max(...rows.map((r) => ctx.measureText(r.name).width))) + 22 : 0;
  const x1 = rows ? w - 62 : w;
  const cw = (x1 - x0) / n, gap = cw > 4 ? 1 : 0;
  S.tl = { x0, x1, n, rows, top: 2, rh: TL_ROW + TL_GAP };
  if (!rows) {
    ctx.fillStyle = css('--chip'); ctx.fillRect(0, 0, w, h);
    for (let k = 0; k < n; k++) {
      const d = decisionAt(k);
      ctx.fillStyle = css(S.pred ? bucket(d, k) : '--na');
      ctx.fillRect(k * cw, 3, Math.max(1, cw - gap), h - 9);
      if (d && d.n_swept >= 64) { ctx.fillStyle = css('--text'); ctx.fillRect(k * cw, h - 4, Math.max(1, cw - gap), 3); }
    }
  } else {
    ctx.textBaseline = 'middle';
    rows.forEach((r, i) => {
      const y = 2 + i * (TL_ROW + TL_GAP), sel = r.key === S.strategy;
      ctx.fillStyle = famColour(r.key);
      if (famOf(r.key) === 'hyb') { ctx.beginPath(); ctx.moveTo(7, y + 1); ctx.lineTo(11.5, y + TL_ROW / 2); ctx.lineTo(7, y + TL_ROW - 1); ctx.lineTo(2.5, y + TL_ROW / 2); ctx.fill(); }
      else { ctx.beginPath(); ctx.arc(7, y + TL_ROW / 2, 3.5, 0, 2 * Math.PI); ctx.fill(); }
      ctx.font = `${sel ? 600 : 400} 11.5px ${FONT}`; ctx.fillStyle = css(sel ? '--text' : '--muted'); ctx.textAlign = 'left';
      ctx.fillText(r.name, 16, y + TL_ROW / 2 + 0.5);
      ctx.fillStyle = css('--chip'); ctx.fillRect(x0, y, x1 - x0, TL_ROW);
      for (let k = 0; k < n; k++) {
        ctx.fillStyle = css(bucket(decisionFor(r.key, k), k));
        ctx.fillRect(x0 + k * cw, y, Math.max(1, cw - gap), TL_ROW);
      }
      if (sel) { ctx.strokeStyle = css('--text'); ctx.lineWidth = 1.5; ctx.strokeRect(x0 - 1.5, y - 1, x1 - x0 + 2, TL_ROW + 2); }
      const sm = summaryOf(r.key);
      ctx.textAlign = 'right'; ctx.fillStyle = css(sel ? '--text' : '--muted');
      if (sm && sm.n_eval) ctx.fillText(`${sm.mean_loss_db.toFixed(2)} dB`, w - 2, y + TL_ROW / 2 + 0.5);
    });
  }
  ctx.strokeStyle = css('--text'); ctx.lineWidth = 2;
  ctx.strokeRect(x0 + S.k * cw + 1, 1, Math.max(3, cw - 2), h - 2);
  $('legend').innerHTML = `<span><i style="background:${css('--good')}"></i>${term('loss', 'loss')} ≤ ${LOSS_OK} dB</span>` +
    `<span><i style="background:${css('--warning')}"></i>≤ ${LOSS_WARN} dB</span>` +
    `<span><i style="background:${css('--critical')}"></i>> ${LOSS_WARN} dB</span>` +
    `<span><i style="background:${css('--na')}"></i>${term('scored', 'no usable link (not scored)')}</span>` +
    (rows ? '<span>right: mean loss · click a name to select</span>' : `<span>underline = ${term('sweep', 'full sweep')}</span>`);
}
function setCompare(on) {
  S.compare = on;
  $('comparebtn').setAttribute('aria-pressed', String(on));
  relayout();
}
function frameTip(key, k) {
  const d = decisionFor(key, k);
  if (!isLink(k)) return 'no usable link: not scored';
  if (!d) return key === 'live' ? 'not streamed yet' : 'not in the replay';
  return `${d.loss_db === null || d.loss_db === undefined ? 'no measurable beam' : `${d.loss_db.toFixed(2)} dB loss`} · ` +
    (d.n_swept >= 64 ? 'full sweep' : `${d.n_swept} beams measured`);
}
function bindTimeline() {
  const c = $('timeline');
  let down = false;
  const pos = (e) => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const frameAt = (x) => Math.max(0, Math.min(S.tl.n - 1, Math.floor(((x - S.tl.x0) / (S.tl.x1 - S.tl.x0)) * S.tl.n)));
  const rowAt = (y) => (S.tl?.rows ? S.tl.rows[Math.floor((y - S.tl.top) / S.tl.rh)] ?? null : null);
  c.addEventListener('pointerdown', (e) => {
    if (!S.frames.length || !S.tl) return;
    const [x, y] = pos(e);
    if (S.tl.rows && x < S.tl.x0) { const r = rowAt(y); if (r) setStrategy(r.key); return; }
    down = true; c.setPointerCapture(e.pointerId); pause(); setFrame(frameAt(x));
  });
  c.addEventListener('pointermove', (e) => {
    if (!S.frames.length || !S.tl) return;
    const [x, y] = pos(e);
    if (down) { setFrame(frameAt(x)); return; }
    const r = S.tl.rows ? rowAt(y) : { key: S.strategy, name: BY_KEY[S.strategy]?.name ?? 'Live service' };
    c.style.cursor = S.tl.rows && x < S.tl.x0 && r ? 'pointer' : '';
    if (!r || x > S.tl.x1) { hideTip(); return; }
    if (x < S.tl.x0) { const g = GLOSS[STRAT_TERM[r.key]]; showTip(`<b>${r.name}</b>${g ? `<br>${g[1]}` : ''}<br><span class="note">click to select</span>`, e.clientX, e.clientY); return; }
    const k = frameAt(x);
    showTip(`<b>${r.name}</b> · frame ${k + 1}<br>${frameTip(r.key, k)}`, e.clientX, e.clientY);
  });
  c.addEventListener('pointerup', () => { down = false; });
  c.addEventListener('pointerleave', hideTip);
}

// ---------- this frame: caption + 64-beam chart ----------
function roles(d) {  // beam -> 'trk' | 'mdl' | 'rule' for the measured beams of this decision
  const r = new Map();
  if (!d) return r;
  if (d.n_swept >= 64) { for (let b = 0; b < 64; b++) r.set(b, 'rule'); return r; }
  const fam = famOf(S.strategy);
  for (const b of d.swept) r.set(b, fam === 'rule' ? 'rule' : 'mdl');
  if (d.tracker !== undefined && d.tracker !== null && r.has(d.tracker)) r.set(d.tracker, 'trk');
  return r;
}
const beamList = (bs) => bs.map((b) => b + 1).join(', ');
const who = (role, text) => `<span class="who"><i style="background:${css(`--${role}`)}"></i>${text}</span>`;

function drawFrame() {
  const cap = $('framecap');
  $('framesub').textContent = S.frames.length ? `frame ${S.k + 1} of ${S.frames.length}` : '';
  const f = S.frames[S.k];
  const d = decisionAt(S.k);
  const row = S.predRow[S.k];
  const snr = S.pred?.snr_db && row >= 0 ? S.pred.snr_db[row] : null;
  if (!S.pred) cap.innerHTML = `<span class="note">This pass has no predictions: ${S.predNote}.</span>`;
  else if (!d) cap.innerHTML = `<span class="note">${S.strategy === 'live' ? 'Not streamed yet.' : 'This frame is not in the replay.'}</span>`;
  else {
    const fam = famOf(S.strategy);
    let line1;
    if (d.n_swept >= 64) {
      const why = d.reason ? d.reason.replace(/_/g, ' ') : 'no beam history yet';
      line1 = `${who('rule', `<b>${term('sweep', 'Full sweep')}:</b> all 64 beams measured (${why})`)}`;
    } else if (fam === 'rule') {
      line1 = who('rule', `${term('hold', 'Fixed rule')} → beams ${beamList(d.swept)} <span class="note" style="display:inline">(the last served beam and its neighbours)</span>`);
    } else {
      const trk = d.tracker ?? null;
      const mdl = d.swept.filter((b) => b !== trk);
      line1 = (trk !== null ? who('trk', `${term('tracker', 'GPS tracker')} → beam <b>${trk + 1}</b>`) : '') +
        who('mdl', `${term('model', 'Model')} → ${mdl.length > 1 ? 'beams' : 'beam'} <b>${beamList(mdl)}</b>`) +
        (fam === 'hyb' && trk === null ? '<span class="note" style="display:inline">no usable GPS: the model chose all 3</span>' : '');
    }
    let line2, line3 = '';
    if (!isLink(S.k)) {
      line2 = `Served beam <b>${d.served + 1}</b>.`;
      line3 = `No usable link on this frame${snr !== null ? ` (best beam ${snr.toFixed(1)} dB above noise; a link needs 3 dB)` : ''}, so it is not scored.`;
    } else {
      const best = f.beam;
      line2 = d.served === best
        ? `Served <b>${d.served + 1}</b>, the strongest measured and the true best: ${lossBadge(d.loss_db)}`
        : `Served <b>${d.served + 1}</b>, the strongest measured; the true best was <b>${best + 1}</b>: ${lossBadge(d.loss_db)}`;
      if (fam === 'hyb' && d.tracker !== undefined && d.tracker !== null && d.n_swept < 64) {
        const top0 = d.top ? d.top[0][0] : null;
        if (d.served === d.tracker && top0 !== null && top0 !== d.tracker) line3 = '<span class="verdict">The tracker’s beam won</span> — the model had ranked it lower.';
        else if (d.served === d.tracker) line3 = 'Tracker and model agreed on this beam.';
        else line3 = '<span class="verdict">A model beam won</span> — the GPS direction alone was off.';
      }
      if (d.top && fam !== 'rule' && d.n_swept < 64) {
        line3 += `${line3 ? ' ' : ''}<span class="note" style="display:inline">Model ranking: ${d.top.map(([b, q]) => `${b + 1} (${Math.round(q * 100)}%)`).join(', ')}.</span>`;
      }
    }
    cap.innerHTML = `<div>${line1}</div><div>${line2}</div>${line3 ? `<div>${line3}</div>` : ''}`;
  }
  drawBeams(d);
}

const BEAM_M = { l: 40, r: 10, t: 34, b: 36 };
function drawBeams(d) {
  const f = S.frames[S.k];
  const n = f.power.length;
  const finite = f.power.filter((v) => v !== null && Number.isFinite(v));
  const peak = finite.length ? Math.max(...finite) : 1;
  const floor = -30;
  const dbAt = (v) => (v === null || !Number.isFinite(v) ? floor : Math.max(floor, 10 * Math.log10(Math.max(v, 1e-12) / peak)));
  const { ctx, w, h } = fit($('beams'));
  const p = plotRect(w, h, BEAM_M);
  const bw = p.w / n;
  const r = roles(d);
  const yTicks = [0, -10, -20, -30].map((v) => ({ f: (v - floor) / -floor, label: v === 0 ? '0' : `${v}` }));
  const xTicks = [1, 16, 32, 48, 64].filter((b) => b <= n).map((b) => ({ f: (b - 0.5) / n, label: String(b) }));
  drawAxesLight(ctx, p, { xTicks, yTicks, xLabel: 'Beam (1–64)', yLabel: 'dB below the best beam' });
  const col = { trk: css('--trk'), mdl: css('--mdl'), rule: css('--rule'), none: css('--unmeas') };
  const barW = Math.max(1, Math.min(24, bw - 2));
  const topY = (i) => p.y + p.h - ((dbAt(f.power[i]) - floor) / -floor) * p.h;
  for (let i = 0; i < n; i++) {
    const y = topY(i), bh = p.y + p.h - y;
    if (bh <= 0) continue;
    ctx.fillStyle = col[r.get(i) ?? 'none'];
    const x = p.x + i * bw + (bw - barW) / 2, rad = Math.min(2, barW / 2, bh);
    ctx.beginPath();  // rounded data end, square at the baseline
    ctx.moveTo(x, p.y + p.h); ctx.lineTo(x, y + rad); ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.lineTo(x + barW - rad, y); ctx.quadraticCurveTo(x + barW, y, x + barW, y + rad); ctx.lineTo(x + barW, p.y + p.h);
    ctx.fill();
  }
  // markers in two rows above the plot so their labels never collide: true best (ring), served (triangle)
  const cx = (b) => p.x + (b + 0.5) * bw;
  const clampX = (x, tw) => Math.max(p.x + tw / 2, Math.min(p.x + p.w - tw / 2, x));
  ctx.font = `600 11.5px ${FONT}`; ctx.textBaseline = 'middle';
  const label = (txt, x, y, mark) => {
    const tw = ctx.measureText(txt).width + 14;
    const lx = clampX(x, tw);
    ctx.fillStyle = css('--text'); ctx.strokeStyle = css('--text'); ctx.lineWidth = 2;
    if (mark === 'ring') { ctx.beginPath(); ctx.arc(lx - tw / 2 + 4, y, 3.5, 0, 2 * Math.PI); ctx.stroke(); }
    else { ctx.beginPath(); ctx.moveTo(lx - tw / 2, y - 4); ctx.lineTo(lx - tw / 2 + 8, y - 4); ctx.lineTo(lx - tw / 2 + 4, y + 3); ctx.fill(); }
    ctx.textAlign = 'left'; ctx.fillText(txt, lx - tw / 2 + 12, y);
    // a hairline from the label down to the bar
    ctx.strokeStyle = css('--axis'); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x + 0.5, y + 6); ctx.lineTo(x + 0.5, Math.max(y + 6, topY(Math.round((x - p.x) / bw - 0.5)) - 3)); ctx.stroke();
  };
  if (S.pred && d && isLink(S.k)) {
    if (d.served === f.beam) label(`served = best (${f.beam + 1})`, cx(f.beam), p.y - 11, 'tri');
    else { label(`best ${f.beam + 1}`, cx(f.beam), p.y - 25, 'ring'); label(`served ${d.served + 1}`, cx(d.served), p.y - 11, 'tri'); }
  } else if (d) label(`served ${d.served + 1}`, cx(d.served), p.y - 11, 'tri');
  else { ctx.fillStyle = css('--muted'); ctx.textAlign = 'left'; ctx.fillText(`true best ${f.beam + 1}`, p.x, p.y - 11); }
  // legend: only the roles on screen
  const present = new Set(r.values());
  const items = [];
  if (present.has('trk')) items.push(`<span><i style="background:${col.trk}"></i>measured: ${term('tracker', 'GPS tracker')}</span>`);
  if (present.has('mdl')) items.push(`<span><i style="background:${col.mdl}"></i>measured: ${term('model', 'model')}</span>`);
  if (present.has('rule')) items.push(`<span><i style="background:${col.rule}"></i>measured${d && d.n_swept >= 64 ? ' (full sweep)' : ': fixed rule'}</span>`);
  if (!d || d.n_swept < 64) items.push(`<span><i style="background:${col.none}"></i>not measured (shown for reference)</span>`);
  $('beamlegend').innerHTML = items.join('');
  S.beamGeom = { p, bw, n, dbAt, r };
}
function bindBeamHover() {
  const c = $('beams');
  c.addEventListener('pointermove', (e) => {
    const g = S.beamGeom; if (!g) return;
    const rc = c.getBoundingClientRect();
    const b = Math.floor((e.clientX - rc.left - g.p.x) / g.bw);
    if (b < 0 || b >= g.n) { hideTip(); return; }
    const f = S.frames[S.k];
    const role = { trk: 'measured — the GPS tracker’s beam', mdl: 'measured — chosen by the model', rule: 'measured' }[g.r.get(b)] ?? 'not measured by this strategy';
    showTip(`<b>Beam ${b + 1}</b>${b === f.beam ? ' · true best' : ''}<br>${g.dbAt(f.power[b]) > -0.05 ? 'the strongest beam' : `${Math.abs(g.dbAt(f.power[b])).toFixed(1)} dB below the best`}<br>${role}`, e.clientX, e.clientY);
  });
  c.addEventListener('pointerleave', hideTip);
}

// ---------- this drive: tiles + cost-vs-loss chart ----------
function drawDrive() {
  if (!S.pred) {
    $('tiles').innerHTML = ''; $('drivesub').textContent = ''; $('scatterlegend').innerHTML = ''; fit($('scatter'));
    return;
  }
  const key = S.strategy;
  const sm = summaryOf(key);
  const cmpKey = key === BASELINE ? 'hybu_K3' : BASELINE;
  const cmp = S.pred.strategies[cmpKey]?.summary;
  const cmpName = cmpKey === BASELINE ? 'no learning' : 'hybrid';
  const seeds = S.pred.strategies[key]?.summary_seeds;
  $('drivesub').innerHTML = `${sm.n_eval} of ${sm.n_frames} frames ${term('scored', 'scored')}` +
    (seeds ? ` · ${term('seeds', '3 seeds')}: ${seeds.map((x) => x.mean_loss_db.toFixed(2)).join(' / ')} dB` : '');
  const tile = (label, value, delta) => `<div class="tile"><div class="label">${label}</div><div class="value">${value}</div><div class="delta">${delta}</div></div>`;
  const html = tile(term('measured', 'Beams measured'), pct(sm.mean_overhead), `saves ${pct(1 - sm.mean_overhead)} of a full sweep`) +
    tile(term('loss', 'Mean loss'), `${sm.mean_loss_db.toFixed(2)} dB`, cmp ? `${cmpName}: ${cmp.mean_loss_db.toFixed(2)} dB` : '') +
    tile(term('outage', 'Outage'), pct(sm.outage_frac), cmp ? `${cmpName}: ${pct(cmp.outage_frac)}` : 'served beam < 3 dB above noise');
  $('tiles').innerHTML = html;
  const extra = [];
  if (sm.n_eval < FEW_SCORED) extra.push(`<div class="warnline">Near-empty drive: only ${sm.n_eval} scored frames, so its totals say little.</div>`);
  if (S.live.rows && liveRowsDone().length) extra.push(`<div class="livecheck">${liveShort()}</div>`);
  const old = $('drivepanel').querySelectorAll('.warnline, .livecheck');
  old.forEach((x) => x.remove());
  $('tiles').insertAdjacentHTML('afterend', extra.join(''));
  drawLatency();
  drawScatter();
}

// ---------- live latency: one point per streamed frame ----------
function drawLatency() {
  const rows = S.live.rows ? liveRowsDone() : [];
  $('latrow').hidden = !rows.length;
  if (!rows.length) { S.latGeom = null; return; }
  const { ctx, w, h } = fit($('latency'));
  const n = S.frames.length, st = liveStats();
  // scale to the typical range (1.5 x the 95th percentile); rarer spikes are drawn as ▲ at the top, the tooltip
  // gives their value
  const vmax = Math.max(Math.min(Math.max(...rows.map((r) => r.rtt_ms)), 1.5 * st.rtt95), 1);
  const step = vmax <= 10 ? 2 : vmax <= 25 ? 5 : vmax <= 60 ? 10 : vmax <= 250 ? 50 : 100;
  const ymax = Math.ceil(vmax / step) * step;
  const clipped = rows.filter((r) => r.rtt_ms > ymax);
  ctx.font = `11px ${FONT}`;
  const lab1 = `round trip ${st.rtt.toFixed(1)} ms`, lab2 = `in the service ${st.srv.toFixed(1)} ms`;
  const rw = Math.max(ctx.measureText(lab1).width, ctx.measureText(lab2).width) + 30;
  const lw = ctx.measureText(`${ymax} ms`).width + 8;
  const p = { x: lw, y: 6, w: Math.max(20, w - lw - rw), h: h - 9 };
  const X = (k) => p.x + ((k + 0.5) / n) * p.w, Y = (v) => p.y + p.h - (Math.min(v, ymax) / ymax) * p.h;
  ctx.strokeStyle = css('--grid'); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(p.x, p.y + 0.5); ctx.lineTo(p.x + p.w, p.y + 0.5); ctx.stroke();
  ctx.strokeStyle = css('--axis'); ctx.beginPath(); ctx.moveTo(p.x, p.y + p.h + 0.5); ctx.lineTo(p.x + p.w, p.y + p.h + 0.5); ctx.stroke();
  ctx.fillStyle = css('--muted'); ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  ctx.fillText(`${ymax} ms`, p.x - 4, p.y + 3); ctx.fillText('0', p.x - 4, p.y + p.h - 2);
  const srv = rows.filter((r) => Number.isFinite(r.server_ms));
  if (srv.length) {  // in the service: a light area
    ctx.beginPath(); ctx.moveTo(X(srv[0].k), p.y + p.h);
    for (const r of srv) ctx.lineTo(X(r.k), Y(r.server_ms));
    ctx.lineTo(X(srv[srv.length - 1].k), p.y + p.h); ctx.closePath();
    ctx.fillStyle = css('--unmeas'); ctx.fill();
  }
  ctx.strokeStyle = css('--text'); ctx.lineWidth = 1.5; ctx.lineJoin = 'round';  // round trip: the line
  ctx.beginPath(); rows.forEach((r, i) => (i ? ctx.lineTo(X(r.k), Y(r.rtt_ms)) : ctx.moveTo(X(r.k), Y(r.rtt_ms)))); ctx.stroke();
  ctx.fillStyle = css('--text');
  for (const r of clipped) { const x = X(r.k); ctx.beginPath(); ctx.moveTo(x - 3.5, p.y + 1); ctx.lineTo(x + 3.5, p.y + 1); ctx.lineTo(x, p.y - 5); ctx.fill(); }
  if (S.live.rows[S.k]) { ctx.fillStyle = css('--text'); ctx.beginPath(); ctx.arc(X(S.k), Y(S.live.rows[S.k].rtt_ms), 3, 0, 2 * Math.PI); ctx.fill(); }
  const lx = p.x + p.w + 10;
  ctx.textAlign = 'left';
  ctx.strokeStyle = css('--text'); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(lx, p.y + p.h * 0.28); ctx.lineTo(lx + 12, p.y + p.h * 0.28); ctx.stroke();
  ctx.fillStyle = css('--unmeas'); ctx.fillRect(lx, p.y + p.h * 0.78 - 4, 12, 8);
  ctx.fillStyle = css('--text'); ctx.fillText(lab1, lx + 17, p.y + p.h * 0.28);
  ctx.fillStyle = css('--muted'); ctx.fillText(lab2, lx + 17, p.y + p.h * 0.78);
  S.latGeom = { p, n };
}
function bindLatency() {
  const c = $('latency');
  c.addEventListener('pointermove', (e) => {
    const g = S.latGeom; if (!g || !S.live.rows) return;
    const x = e.clientX - c.getBoundingClientRect().left;
    const k = Math.floor(((x - g.p.x) / g.p.w) * g.n);
    const r = k >= 0 && k < g.n ? S.live.rows[k] : null;
    if (!r) { hideTip(); return; }
    showTip(`<b>Frame ${k + 1}</b><br>round trip ${r.rtt_ms.toFixed(1)} ms` +
      (Number.isFinite(r.server_ms) ? ` · in the service ${r.server_ms.toFixed(2)} ms` : '') +
      '<br><span class="note">the labels give the medians over the drive; ▲ = above the scale</span>', e.clientX, e.clientY);
  });
  c.addEventListener('pointerleave', hideTip);
}


const SC_M = { l: 42, r: 14, t: 12, b: 38 };
const XMIN = 2, XMAX = 100;
function drawScatter() {
  const { ctx, w, h } = fit($('scatter'));
  const p = plotRect(w, h, SC_M);
  const pts = STRATS.filter((s) => S.pred.strategies[s.key]).map((s) => {
    const sm = S.pred.strategies[s.key].summary;
    return { key: s.key, name: s.name, fam: s.fam, x: 100 * sm.mean_overhead, y: sm.mean_loss_db, out: sm.outage_frac };
  });
  pts.push({ key: 'full', name: 'Full sweep', fam: 'ref', x: 100, y: 0, note: 'measures all 64 beams: no loss by definition' });
  const ref = S.pred.reference;
  if (ref) pts.push({ key: 'hier', name: 'Hierarchical 8+8', fam: 'ref', x: 100 * ref.hier_8x8_overhead, y: ref.hier_8x8_loss_db,
    note: 'site average, open loop, emulated wide beams (optimistic)' });
  const ymaxRaw = Math.max(...pts.map((q) => q.y), 0.5);
  const step = ymaxRaw <= 1 ? 0.25 : ymaxRaw <= 2.5 ? 0.5 : ymaxRaw <= 5 ? 1 : 2;
  const ymax = Math.ceil((ymaxRaw * 1.08) / step) * step;
  const X = (x) => p.x + ((Math.log(Math.max(XMIN, x)) - Math.log(XMIN)) / (Math.log(XMAX) - Math.log(XMIN))) * p.w;
  const Y = (y) => p.y + p.h - (y / ymax) * p.h;
  const yTicks = [];
  for (let v = 0; v <= ymax + 1e-9; v += step) yTicks.push({ f: v / ymax, label: String(Number(v.toFixed(2))) });
  const xTicks = [2, 5, 10, 25, 50, 100].map((v) => ({ f: (X(v) - p.x) / p.w, label: `${v}%` }));
  drawAxesLight(ctx, p, { xTicks, yTicks, xLabel: 'Beams measured (% of a full sweep, log scale)', yLabel: 'Mean loss (dB)' });
  const sel = S.strategy === 'live' ? 'hybu_K3' : S.strategy;
  // the strategies at about the hybrid's budget sit within a fraction of a dB of each other: list them, ranked, in
  // the empty top-right of the plot (their dots overlap in the main view)
  const cl = pts.filter((q) => q.x < 20 && q.y < 0.5 && q.fam !== 'ref').sort((a, b) => a.y - b.y);
  let inset = null;
  if (cl.length >= 2 && p.w > 240 && p.h > 40 + 18 * cl.length) {
    const iw = Math.min(p.w * 0.56, 300), ih = 26 + 18 * cl.length;
    inset = { box: { x: p.x + p.w - iw, y: p.y + 2, w: iw, h: ih } };
  }
  const surface = css('--panel');
  const dot = (q, x, y) => {
    ctx.lineWidth = 2;
    if (q.fam === 'hyb') {  // diamond with a surface ring
      const s = 7;
      ctx.beginPath(); ctx.moveTo(x, y - s); ctx.lineTo(x + s, y); ctx.lineTo(x, y + s); ctx.lineTo(x - s, y); ctx.closePath();
      ctx.strokeStyle = surface; ctx.stroke(); ctx.fillStyle = css('--hyb'); ctx.fill();
    } else if (q.fam === 'ref') {
      ctx.beginPath(); ctx.arc(x, y, 5, 0, 2 * Math.PI); ctx.fillStyle = surface; ctx.fill(); ctx.strokeStyle = css('--muted'); ctx.stroke();
    } else {
      ctx.beginPath(); ctx.arc(x, y, 5, 0, 2 * Math.PI); ctx.strokeStyle = surface; ctx.stroke();
      ctx.fillStyle = css(q.fam === 'mdl' ? '--mdl' : '--rule'); ctx.fill();
    }
    if (q.key === sel) { ctx.beginPath(); ctx.arc(x, y, 10.5, 0, 2 * Math.PI); ctx.strokeStyle = css('--text'); ctx.lineWidth = 1.5; ctx.stroke(); }
  };
  const hit = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
  const labels = (list, bounds, placed) => {  // greedy: selected, hybrid and references first; skip what does not fit
    const order = [...list].sort((a, b) => (b.q.key === sel) - (a.q.key === sel) || (b.q.fam === 'hyb') - (a.q.fam === 'hyb') ||
      (b.q.fam === 'ref') - (a.q.fam === 'ref') || b.q.y - a.q.y);
    ctx.textBaseline = 'middle';
    for (const { q, x, y } of order) {
      const strong = q.key === sel || q.fam === 'hyb';
      ctx.font = `${strong ? 600 : 400} 11.5px ${FONT}`;
      const tw = ctx.measureText(q.name).width, th = 14;
      const o = q.key === sel ? 14 : 10;  // clear the selection ring
      const cands = [[x + o, y - th / 2], [x - o - tw, y - th / 2], [x - tw / 2, y - o - 2 - th], [x - tw / 2, y + o + 1],
        [x + o, y - th - 5], [x - o - tw, y - th - 5], [x + o, y + 5]];
      const box = cands.map(([bx, by]) => ({ x: bx, y: by, w: tw, h: th }))
        .find((b) => b.x >= bounds.x && b.x + b.w <= bounds.x + bounds.w && b.y >= bounds.y && b.y + b.h <= bounds.y + bounds.h &&
          !placed.some((o) => o.own !== q.key && hit(b, o)));
      if (!box) continue;  // no room: the tooltip names it
      placed.push(box);
      ctx.fillStyle = css(strong ? '--text' : '--muted'); ctx.textAlign = 'left';
      ctx.fillText(q.name, box.x, box.y + th / 2);
    }
  };
  const inCl = new Set(inset ? cl.map((q) => q.key) : []);
  for (const q of pts) { q.px = X(q.x); q.py = Y(q.y); dot(q, q.px, q.py); }
  const mainPlaced = pts.map((q) => ({ x: q.px - 8, y: q.py - 8, w: 16, h: 16, own: q.key }));
  if (inset) mainPlaced.push({ ...inset.box, own: null });
  labels(pts.filter((q) => !inCl.has(q.key)).map((q) => ({ q, x: q.px, y: q.py })),
    { x: p.x - 30, y: 0, w: p.w + 30 + SC_M.r, h: p.y + p.h - 4 }, mainPlaced);
  if (inset) {
    const b = inset.box, xs = cl.map((q) => q.x);
    const zx0 = X(Math.min(...xs) * 0.9), zx1 = X(Math.max(...xs) * 1.1), zy = Y(Math.max(...cl.map((q) => q.y))) - 9;
    ctx.strokeStyle = css('--axis'); ctx.lineWidth = 1; ctx.setLineDash([3, 3]);  // the region listed in the inset
    ctx.strokeRect(zx0, zy, zx1 - zx0, p.y + p.h - zy); ctx.setLineDash([]);
    ctx.fillStyle = surface; ctx.strokeStyle = css('--border');
    ctx.fillRect(b.x, b.y, b.w, b.h); ctx.strokeRect(b.x + 0.5, b.y + 0.5, b.w - 1, b.h - 1);
    ctx.font = `11px ${FONT}`; ctx.fillStyle = css('--muted'); ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(`Zoom: the strategies near ${Math.round(xs.reduce((u, v) => u + v, 0) / xs.length)}% of the beams`, b.x + 8, b.y + 11);
    const vmax = Math.max(...cl.map((q) => q.y), 0.01);
    ctx.font = `600 11.5px ${FONT}`;
    const nameW = Math.max(...cl.map((q) => ctx.measureText(q.name).width)) + 6;
    const barX = b.x + 26 + nameW, barMax = Math.max(20, b.x + b.w - 62 - barX);
    cl.forEach((q, i) => {
      const y = b.y + 30 + i * 18;
      dot(q, b.x + 14, y); q.ix = b.x + 14; q.iy = y;
      const strong = q.key === sel || q.fam === 'hyb';
      ctx.font = `${strong ? 600 : 400} 11.5px ${FONT}`; ctx.fillStyle = css(strong ? '--text' : '--muted');
      ctx.textAlign = 'left'; ctx.fillText(q.name, b.x + 26, y);
      const bw2 = Math.max(2, (q.y / vmax) * barMax);
      ctx.fillStyle = css(q.fam === 'hyb' ? '--hyb' : q.fam === 'mdl' ? '--mdl' : '--rule');
      ctx.beginPath(); ctx.moveTo(barX, y - 4); ctx.lineTo(barX + bw2 - 2, y - 4); ctx.quadraticCurveTo(barX + bw2, y - 4, barX + bw2, y - 2);
      ctx.lineTo(barX + bw2, y + 2); ctx.quadraticCurveTo(barX + bw2, y + 4, barX + bw2 - 2, y + 4); ctx.lineTo(barX, y + 4); ctx.fill();
      ctx.fillStyle = css('--text'); ctx.font = `11.5px ${FONT}`;
      ctx.fillText(`${q.y.toFixed(2)} dB`, barX + bw2 + 6, y);
    });
  }
  S.scatterPts = pts;
  $('scatterlegend').innerHTML = `<span><i class="diamond" style="background:${css('--hyb')}"></i>${term('hybrid', 'hybrid')}</span>` +
    `<span><i class="dot" style="background:${css('--mdl')}"></i>${term('model', 'model alone')}</span>` +
    `<span><i class="dot" style="background:${css('--rule')}"></i>${term('hold', 'no learning')}</span>` +
    `<span><i class="ring" style="border-color:${css('--muted')}"></i>${term('reference', 'reference')}</span>` +
    '<span>bottom-left is best · click a point to select it</span>';
}
function bindScatter() {
  const c = $('scatter');
  const near = (e) => {
    const r = c.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    let best = null, bd = 14;
    for (const q of S.scatterPts || []) {
      for (const [qx, qy] of [[q.px, q.py], [q.ix, q.iy]]) {
        if (qx === undefined) continue;
        const dd = Math.hypot(qx - x, qy - y); if (dd < bd) { bd = dd; best = q; }
      }
    }
    return best;
  };
  c.addEventListener('pointermove', (e) => {
    const q = near(e);
    c.style.cursor = q && q.fam !== 'ref' ? 'pointer' : 'default';
    if (!q) { hideTip(); return; }
    showTip(`<b>${q.name}</b><br>${q.x.toFixed(1)}% of the beams · ${q.y.toFixed(2)} dB mean loss` +
      (q.out !== undefined ? ` · outage ${pct(q.out)}` : '') + (q.note ? `<br><span class="note">${q.note}</span>` : '') +
      (GLOSS[STRAT_TERM[q.key]] ? `<br><span class="note">${GLOSS[STRAT_TERM[q.key]][1]}</span>` : ''), e.clientX, e.clientY);
  });
  c.addEventListener('pointerleave', hideTip);
  c.addEventListener('click', (e) => { const q = near(e); if (q && q.fam !== 'ref') setStrategy(q.key); });
}

// ---------- live mode: stream the drive to the running service ----------
const pctl = (xs, q) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : NaN; };
function parseTime(t) {  // "HH-MM-SS-mmm" (S9) or "HH:MM:SS-uuuuuu" (S31) -> seconds
  const [h, m, s, frac = ''] = String(t).split(/[-:]/);
  const v = Number(h) * 3600 + Number(m) * 60 + Number(s) + (frac ? Number(frac) / 10 ** frac.length : 0);
  return Number.isFinite(v) ? v : null;
}
function liveRowsDone() { return (S.live.rows || []).filter(Boolean); }
function liveStrategy() {
  const rows = liveRowsDone();
  const scored = rows.filter((r) => isLink(r.k) && r.loss_db !== null);
  const snr = (r) => S.pred.snr_db[S.predRow[r.k]] - (r.loss_db ?? 0);
  return { label: 'Live service', summary: {
    n_eval: scored.length, n_frames: rows.length,
    mean_overhead: rows.reduce((a, r) => a + r.n_swept, 0) / Math.max(1, rows.length * 64),
    mean_loss_db: scored.reduce((a, r) => a + r.loss_db, 0) / Math.max(1, scored.length),
    outage_frac: scored.filter((r) => snr(r) < 3).length / Math.max(1, scored.length) } };
}
function liveStats() {
  const rows = liveRowsDone();
  const agree = rows.filter((r) => r.offline !== null);
  return { n: rows.length, same: agree.filter((r) => r.offline === r.served).length, cmp: agree.length,
    rtt: pctl(rows.map((r) => r.rtt_ms), 0.5), rtt95: pctl(rows.map((r) => r.rtt_ms), 0.95),
    srv: pctl(rows.map((r) => r.server_ms), 0.5), srv95: pctl(rows.map((r) => r.server_ms), 0.95) };
}
function liveShort() {
  const s = liveStats();
  return `${term('live', 'Live service')}${S.live.running ? ' (streaming…)' : ''}: same beam as the offline replay on <b>${s.same} of ${s.cmp}</b> frames · ` +
    `${term('rtt', 'round trip')} ${s.rtt.toFixed(1)} ms (${s.srv.toFixed(1)} ms in the service)`;
}
function liveLong() {
  const h = S.live.health, s = liveStats();
  return `live · ${h?.lcm?.site ?? h?.model ?? 'service'} · policy ${h?.session_policy?.level} · round trip p50 ${s.rtt.toFixed(2)} ms, ` +
    `p95 ${s.rtt95.toFixed(2)} ms (service ${s.srv.toFixed(2)} / ${s.srv95.toFixed(2)} ms) · same served beam as the offline ` +
    `union-hybrid replay on ${s.same} of ${s.cmp} frames`;
}
async function postJSON(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status} ${await r.text()}`);
  return r.json();
}
async function checkService() {
  const pill = $('svcpill'), btn = $('livebtn');
  const url = $('svc').value.replace(/\/$/, ''), want = SERVICE_SCENARIO[S.entry?.scenario];
  S.svc = { ok: false, url };
  pill.dataset.state = ''; pill.textContent = 'checking service…'; pill.title = url;
  let h = null;
  try {
    const ac = new AbortController(); const to = setTimeout(() => ac.abort(), 1200);
    h = await (await fetch(`${url}/health`, { signal: ac.signal })).json(); clearTimeout(to);
  } catch (e) { h = null; }
  if (url !== $('svc').value.replace(/\/$/, '')) return;  // superseded
  if (!h) { pill.dataset.state = 'off'; pill.textContent = 'no service · replay only'; }
  else if (h.lcm?.scenario && h.lcm.scenario !== want) { pill.dataset.state = 'wrong'; pill.textContent = `service runs ${h.lcm.scenario}, not ${want}`; }
  else { S.svc = { ok: true, url, health: h }; pill.dataset.state = 'ok'; pill.textContent = `${want} service ready`; }
  btn.disabled = !S.svc.ok && !S.live.running;
  pill.title = `${url}${h ? ` · ${h.model} · policy ${h.session_policy?.level}` : ''}`;
}
async function runLive() {
  if (S.live.running) { S.live.stop = true; return; }
  const stat = $('livestat'), btn = $('livebtn');
  if (!S.pred) { stat.textContent = 'Pick a test drive: live mode compares the service with the offline replay.'; return; }
  const url = $('svc').value.replace(/\/$/, '');
  let h;
  try { h = await (await fetch(`${url}/health`)).json(); } catch (e) {
    stat.innerHTML = `No service at <code>${url}</code>. Start the services with <code>.\\scripts\\demo.ps1</code>.`;
    checkService(); return;
  }
  const want = SERVICE_SCENARIO[S.entry.scenario];
  if (h.lcm?.scenario && h.lcm.scenario !== want) {
    stat.textContent = `The service runs scenario ${h.lcm.scenario}; this drive is ${want}.`; checkService(); return;
  }
  S.live = { rows: new Array(S.frames.length).fill(null), health: h, running: true, stop: false };
  btn.textContent = 'Stop'; btn.disabled = false;
  S.strategy = 'live';
  setupStrategies();
  const ue = `demo-${S.entry.scenario}-${S.passSeq}-${Date.now()}`;
  const offline = S.pred.strategies.hybu_K3;
  const t0 = performance.now(), step = (S.manifest.frame_interval_s * 1000) / S.speed;
  pause();
  const live = S.live;
  try {
    for (let k = 0; k < S.frames.length && !live.stop; k++) {
      const f = S.frames[k];
      const a = performance.now();
      const d = await postJSON(`${url}/ue/${ue}/decide`, { t_s: parseTime(f.time) });
      const rtt = performance.now() - a;
      const finite = f.power.filter((x) => x !== null && Number.isFinite(x));
      const floor = finite.length ? Math.min(...finite) : null;  // the metrics floor rule for unmeasured beams
      const pw = (b) => (f.power[b] !== null && Number.isFinite(f.power[b]) ? f.power[b] : floor);
      const swept = floor === null ? null : Object.fromEntries(d.beams.map((b) => [String(b), pw(b)]));
      const ok = Number.isFinite(f.east) && Number.isFinite(f.north);
      const rep = await postJSON(`${url}/ue/${ue}/report`, { position: ok ? [f.east, f.north] : null, gps_valid: ok, swept });
      if (live.stop) break;
      const best = finite.length ? Math.max(...finite) : null;
      const srv = pw(rep.served);
      const row = S.predRow[k];
      live.rows[k] = { k, swept: d.beams.slice(0, 16), n_swept: d.beams.length, reason: d.fallback ? d.reason : '',
        served: rep.served, tracker: d.tracker_beam ?? null,
        loss_db: best && srv ? Math.round(1000 * 10 * Math.log10(best / srv)) / 1000 : null,
        rtt_ms: rtt, server_ms: d.latency_ms, offline: offline && row >= 0 ? offline.frames[row].served : null };
      setFrame(k);
      const wait = t0 + (k + 1) * step - performance.now();  // real-time pacing at the playback speed
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
    }
    await fetch(`${url}/ue/${ue}`, { method: 'DELETE' }).catch(() => {});
    if (S.live === live) stat.textContent = liveLong();
  } catch (e) {
    stat.textContent = `Live mode stopped: ${e.message}`;
    showMessage(`Live mode stopped: ${e.message}`);
  } finally {
    live.running = false;
    btn.textContent = 'Stream live';
    btn.disabled = !S.svc.ok;
    if (S.live === live) drawAll();
  }
}

// ---------- LiDAR ----------
function setupLidarTools() {
  const tools = $('lidartools');
  if (S.manifest.lidar === '2d') {
    tools.innerHTML = '<button class="chip" id="lidarscr" aria-pressed="false">Overlay SCR scan</button>' +
      '<span class="note">Top-down, sensor frame. This site\'s LiDAR is a 2D scanner (one horizontal plane: range and ' +
      'angle, no height), so there is no 3D view; Scenario 31 has a 3D LiDAR.</span>';
    $('lidarscr').onclick = (e) => {
      S.lidarScr = !S.lidarScr; e.target.setAttribute('aria-pressed', String(S.lidarScr)); drawLidar();
    };
  } else {
    tools.innerHTML = '<button class="chip" id="lidarreset">Reset view</button><span class="note">Drag to orbit, scroll to zoom · colour = height</span>';
    $('lidarreset').onclick = () => { S.view3d = { yaw: -Math.PI / 2, pitch: 0.95, zoom: 1 }; drawLidar(); };
  }
}
function drawLidar() { S.manifest.lidar === '2d' ? drawLidar2d() : drawLidar3d(); }
function drawLidar2d() {
  const { ctx, w, h } = fit($('lidar'));
  const [[o, n], [os, ns]] = S.lidarOffsets[S.k];
  const R = 16;
  const s = (Math.min(w, h) / 2 / R) * 0.94;
  const cx = w / 2, cy = h / 2;
  ctx.fillStyle = css('--plot-bg'); ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#2a3440'; ctx.fillStyle = '#7d8a99'; ctx.lineWidth = 1;
  ctx.font = `10px ${FONT}`; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
  for (const r of [5, 10, 15]) {
    ctx.beginPath(); ctx.arc(cx, cy, r * s, 0, 2 * Math.PI); ctx.stroke();
    ctx.fillText(`${r} m`, cx + r * s * 0.71 + 3, cy - r * s * 0.71);
  }
  ctx.beginPath(); ctx.moveTo(cx - R * s, cy); ctx.lineTo(cx + R * s, cy); ctx.moveTo(cx, cy - R * s); ctx.lineTo(cx, cy + R * s); ctx.stroke();
  const L = S.lidar;
  for (let i = 0; i < n; i++) {
    const x = L[o + 2 * i] / 100, y = L[o + 2 * i + 1] / 100;
    ctx.fillStyle = lutColor(Math.min(255, Math.round((Math.hypot(x, y) / R) * 255)));
    ctx.fillRect(cx + x * s - 1.2, cy - y * s - 1.2, 2.4, 2.4);
  }
  if (S.lidarScr) {
    ctx.fillStyle = '#ff7a45';
    for (let i = 0; i < ns; i++) {
      const x = L[os + 2 * i] / 100, y = L[os + 2 * i + 1] / 100;
      ctx.beginPath(); ctx.arc(cx + x * s, cy - y * s, 2.4, 0, 2 * Math.PI); ctx.fill();
    }
  }
  ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(cx, cy, 3.5, 0, 2 * Math.PI); ctx.fill();
  $('lidarsub').textContent = `2D scanner · ${n} returns` + (S.lidarScr ? ` · ${ns} SCR` : '');
}
function drawLidar3d() {
  const { ctx, w, h } = fit($('lidar'));
  const [[o, n]] = S.lidarOffsets[S.k];
  const v = S.view3d;
  const cyw = Math.cos(v.yaw), syw = Math.sin(v.yaw), cp = Math.cos(v.pitch), sp = Math.sin(v.pitch);
  const scale = (Math.min(w, h) / 2 / 45) * v.zoom;
  const cx = w / 2, cy = h * 0.55;
  const project = (x, y, z) => {
    const xr = x * cyw - y * syw, yr = x * syw + y * cyw;
    return [cx + xr * scale, cy - (z * cp + yr * sp) * scale];
  };
  ctx.fillStyle = css('--plot-bg'); ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = '#2a3440'; ctx.lineWidth = 1;
  for (const r of [10, 20, 40, 60]) {
    ctx.beginPath();
    for (let a = 0; a <= 64; a++) {
      const [px, py] = project(r * Math.cos((a / 64) * 2 * Math.PI), r * Math.sin((a / 64) * 2 * Math.PI), 0);
      a ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.stroke();
  }
  const buckets = 24, zLo = -1.5, zHi = 6;  // bucket points by colour so fillStyle changes 24 times, not 8000
  const groups = Array.from({ length: buckets }, () => []);
  const L = S.lidar;
  for (let i = 0; i < n; i++) {
    const b = o + 4 * i;
    const z = L[b + 2] / 100;
    const t = Math.min(buckets - 1, Math.max(0, Math.floor(((z - zLo) / (zHi - zLo)) * buckets)));
    groups[t].push(project(L[b] / 100, L[b + 1] / 100, z));
  }
  groups.forEach((pts, t) => {
    ctx.fillStyle = lutColor(Math.round((t / (buckets - 1)) * 255));
    for (const [px, py] of pts) ctx.fillRect(px - 0.8, py - 0.8, 1.6, 1.6);
  });
  const [ox, oy] = project(0, 0, 0);
  ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(ox, oy, 3.5, 0, 2 * Math.PI); ctx.fill();
  $('lidarsub').textContent = `${n.toLocaleString()} points shown (subsampled)`;
}
function bindOrbit() {
  const c = $('lidar');
  let drag = null;
  c.addEventListener('pointerdown', (e) => {
    if (S.manifest?.lidar !== '3d') return;
    drag = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId);
  });
  c.addEventListener('pointermove', (e) => {
    if (!drag) return;
    S.view3d.yaw += (e.clientX - drag[0]) * 0.01;
    S.view3d.pitch = Math.min(Math.PI / 2, Math.max(0.05, S.view3d.pitch + (e.clientY - drag[1]) * 0.01));
    drag = [e.clientX, e.clientY];
    drawLidar();
  });
  c.addEventListener('pointerup', () => { drag = null; });
  c.addEventListener('wheel', (e) => {
    if (S.manifest?.lidar !== '3d') return;
    e.preventDefault();
    S.view3d.zoom = Math.min(8, Math.max(0.3, S.view3d.zoom * Math.exp(-e.deltaY * 0.001)));
    drawLidar();
  }, { passive: false });
}

// ---------- radar ----------
function shownRangeBins() {
  const r = S.manifest.radar;
  return r.display_max_range_m ? Math.min(r.range_bins, Math.round(r.display_max_range_m / r.range_m_per_bin)) : r.range_bins;
}
function rangeTicks(shown) {
  const res = S.manifest.radar.range_m_per_bin;
  const maxM = shown * res;
  const step = maxM > 80 ? 25 : 10;
  const ticks = [];
  for (let m = 0; m <= maxM; m += step) ticks.push({ f: m / maxM, label: String(m) });
  return ticks;
}
function drawRA() {
  const r = S.manifest.radar;
  const rows = r.range_bins, cols = r.angle_bins, shown = shownRangeBins();
  const half = cols / 2;
  const xTicks = [-60, -30, 0, 30, 60].map((deg) => ({
    f: (half + half * Math.sin((deg * Math.PI) / 180) + 0.5) / cols, label: `${deg}°`,
  }));
  heatmap($('ra'), S.ra, S.k * rows * cols, rows, cols, shown, { xTicks, yTicks: rangeTicks(shown), xLabel: 'Angle', yLabel: 'Range (m)' });
}
function drawRD() {
  const r = S.manifest.radar;
  const rows = r.range_bins, cols = r.doppler_bins, shown = shownRangeBins();
  const zero = cols / 2;
  let xTicks, xLabel;
  if (r.doppler_mps_per_bin) {
    const vmax = zero * r.doppler_mps_per_bin;
    xTicks = [-15, -10, -5, 0, 5, 10, 15].filter((v) => Math.abs(v) <= vmax)
      .map((v) => ({ f: (zero + v / r.doppler_mps_per_bin + 0.5) / cols, label: String(v) }));
    xLabel = 'Radial velocity (m/s)';
  } else {
    xTicks = [-100, -50, 0, 50, 100].filter((b) => Math.abs(b) < zero).map((b) => ({ f: (zero + b + 0.5) / cols, label: String(b) }));
    xLabel = 'Doppler bin';
  }
  heatmap($('rd'), S.rd, S.k * rows * cols, rows, cols, shown, { xTicks, yTicks: rangeTicks(shown), xLabel, yLabel: 'Range (m)' });
}

// ---------- map ----------
// On satellite imagery: car = white dot, base station = dark dot, served beam = white sector, the GPS tracker's
// direction = dashed line in the tracker colour (hybrid only). The true best beam is in the beam chart.
const M = { map: null, layers: null, ue: null, bs: null, canvas: null, cones: [] };
function initMap() {
  if (!window.L) {
    $('map').innerHTML = '<canvas id="mapcanvas"></canvas>';
    M.canvas = $('mapcanvas');
    return;
  }
  M.map = L.map('map', { zoomControl: true, attributionControl: true });
  const tiles = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
    maxZoom: 21, maxNativeZoom: 19, attribution: 'Imagery © Esri, Maxar, Earthstar Geographics',
  }).addTo(M.map);
  // Leaflet can be cached while the tile server is unreachable (offline viva room): fall back to the canvas map
  let loaded = 0, failed = 0;
  tiles.on('tileload', () => { loaded++; });
  tiles.on('tileerror', () => {
    if (++failed >= 4 && loaded === 0 && M.map) {
      M.map.remove(); M.map = null;
      $('map').innerHTML = '<canvas id="mapcanvas"></canvas>';
      M.canvas = $('mapcanvas');
      if (S.frames.length) mapFrame();
    }
  });
  L.control.scale({ imperial: false }).addTo(M.map);
  M.layers = L.layerGroup().addTo(M.map);
}
function mapPass() {
  const m = S.manifest;
  M.bs = [m.bs.lat, m.bs.lon];
  if (!M.map) return;
  M.layers.clearLayers(); M.cones = [];
  const pts = S.frames.map((f) => [f.lat, f.lon]);
  L.polyline(pts, { color: '#ffffff', weight: 2, dashArray: '3 6', opacity: 0.7 }).addTo(M.layers);
  L.circleMarker(M.bs, { radius: 7, color: '#ffffff', weight: 2, fillColor: '#111820', fillOpacity: 1 })
    .bindTooltip('Base station (60 GHz array, camera, radar, LiDAR)').addTo(M.layers);
  M.ue = L.circleMarker(pts[0], { radius: 7, color: '#111820', weight: 2, fillColor: '#ffffff', fillOpacity: 1 })
    .bindTooltip('Car (user)').addTo(M.layers);
  M.map.invalidateSize();
  M.map.fitBounds(L.latLngBounds([...pts, M.bs]).pad(0.3), { maxZoom: 20 });
}
// Beam direction: invert the scenario's first-pass calibration (E2b), beam = a sin(bearing - theta) + b. The sector's
// half-width is the drive's median calibration error (true beam vs the user's GPS bearing), at least about one
// codebook step: at S9 that error is 4.5-17 deg, so the sector shows a rough direction only.
const CONE_HALF_DEG = 1.5;
const coneHalfDeg = () => Math.max(CONE_HALF_DEG, S.pred?.beam_to_bearing?.check_median_abs_deg_true_beam_vs_user ?? 0);
function beamBearingDeg(beam) {
  const c = S.pred && S.pred.beam_to_bearing;
  if (!c) return null;
  const s = Math.max(-1, Math.min(1, (beam - c.b) / c.a));
  return c.theta_deg + (Math.asin(s) * 180) / Math.PI;
}
const at = (deg, len) => { const r = (deg * Math.PI) / 180; return [len * Math.sin(r), len * Math.cos(r)]; };
function conePoints(bearingDeg, len) {  // [east, north] metres: BS, then the arc
  const hw = coneHalfDeg(), pts = [[0, 0]];
  for (let i = 0; i <= 8; i++) pts.push(at(bearingDeg - hw + (2 * hw * i) / 8, len));
  return pts;
}
function enToLatLng([e, n]) {
  const R = 6371000, lat0 = (M.bs[0] * Math.PI) / 180;
  return [M.bs[0] + (n / R) * (180 / Math.PI), M.bs[1] + (e / (R * Math.cos(lat0))) * (180 / Math.PI)];
}
function mapShapes() {
  const d = decisionAt(S.k);
  if (!d || !isLink(S.k)) return { served: null, ray: null };
  const len = 1.25 * Math.max(...S.frames.map((g) => Math.hypot(g.east, g.north)));
  const served = conePoints(beamBearingDeg(d.served), len);
  const ray = d.tracker !== undefined && d.tracker !== null && d.n_swept < 64 ? [[0, 0], at(beamBearingDeg(d.tracker), len)] : null;
  return { served, ray };
}
function mapLegend(hasRay) {
  $('maplegend').innerHTML = '<span><i style="width:9px;height:9px;border-radius:50%;background:#fff;border:2px solid #111820"></i>car</span>' +
    '<span><i style="width:9px;height:9px;border-radius:50%;background:#111820;border:2px solid #fff"></i>base station</span>' +
    '<span><i style="width:12px;height:9px;background:rgba(255,255,255,0.55);border:1px solid #fff"></i>served beam</span>' +
    (hasRay ? `<span><i style="width:14px;height:0;border-top:3px dashed ${css('--trk')}"></i>GPS tracker’s beam</span>` : '');
}
function mapFrame() {
  const f = S.frames[S.k];
  const chk = S.pred && S.pred.beam_to_bearing;
  $('mapsub').innerHTML = `car ${Math.hypot(f.east, f.north).toFixed(1)} m from the base station` +
    (chk ? ` · ${term('sector', 'beam sectors')} ±${coneHalfDeg().toFixed(1)}°` : '');
  const { served, ray } = mapShapes();
  mapLegend(!!ray);
  if (M.map) {
    M.ue.setLatLng([f.lat, f.lon]);
    for (const c of M.cones) M.layers.removeLayer(c);
    M.cones = [];
    if (served) M.cones.push(L.polygon(served.map(enToLatLng), { color: '#ffffff', weight: 1.5, fillColor: '#ffffff', fillOpacity: 0.4 })
      .bindTooltip('Served beam (approximate direction)').addTo(M.layers));
    if (ray) M.cones.push(L.polyline(ray.map(enToLatLng), { color: css('--trk'), weight: 3, dashArray: '7 6' })
      .bindTooltip('The GPS tracker’s beam').addTo(M.layers));
    M.ue.bringToFront();
    return;
  }
  // offline fallback: metric plot, base station at the origin, north up
  const { ctx, w, h } = fit(M.canvas);
  ctx.fillStyle = css('--plot-bg'); ctx.fillRect(0, 0, w, h);
  const xs = S.frames.map((g) => g.east).concat(0), ys = S.frames.map((g) => g.north).concat(0);
  const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 10) * 1.3;
  const s = Math.min(w, h) / span;
  const mx = (Math.max(...xs) + Math.min(...xs)) / 2, my = (Math.max(...ys) + Math.min(...ys)) / 2;
  const P = (e, n) => [w / 2 + (e - mx) * s, h / 2 - (n - my) * s];
  ctx.strokeStyle = 'rgba(255,255,255,0.6)'; ctx.lineWidth = 1.5; ctx.setLineDash([3, 6]); ctx.beginPath();
  S.frames.forEach((g, i) => { const [x, y] = P(g.east, g.north); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.stroke(); ctx.setLineDash([]);
  if (served) {
    ctx.beginPath(); served.forEach(([e, n], i) => { const [x, y] = P(e, n); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.closePath();
    ctx.fillStyle = 'rgba(255,255,255,0.4)'; ctx.fill(); ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5; ctx.stroke();
  }
  if (ray) {
    const [[e0, n0], [e1, n1]] = ray; const [x0, y0] = P(e0, n0), [x1, y1] = P(e1, n1);
    ctx.strokeStyle = css('--trk'); ctx.lineWidth = 3; ctx.setLineDash([7, 6]); ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); ctx.setLineDash([]);
  }
  const [bx, by] = P(0, 0), [ux, uy] = P(f.east, f.north);
  ctx.lineWidth = 2;
  ctx.fillStyle = '#111820'; ctx.strokeStyle = '#ffffff'; ctx.beginPath(); ctx.arc(bx, by, 6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#111820'; ctx.beginPath(); ctx.arc(ux, uy, 6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#9aa6b4'; ctx.font = `11px ${FONT}`; ctx.textAlign = 'right'; ctx.fillText('offline map: metres, north up', w - 8, 14);
}

// ---------- guided demonstration (docs/v2/DEMO_RUNBOOK.md) ----------
async function goto(scenario, seq, strategy = 'hybu_K3') {
  S.live.stop = true;
  if (S.live.rows) { S.live = { rows: null, health: null, running: false, stop: false }; setupStrategies(); }  // each step starts from the replay
  pause();
  const i = S.index.scenarios.findIndex((s) => s.scenario === scenario);
  if (S.entry?.scenario !== scenario) await loadScenario(i, seq);
  else if (S.passSeq !== seq) await loadPass(S.manifest.passes.findIndex((p) => p.seq === seq));
  setStrategy(strategy);
}
function findFrame(test) {
  for (let k = 1; k < S.frames.length; k++) {
    const r = S.predRow[k];
    if (r >= 0 && S.pred.link[r] && test(S.pred.strategies.hybu_K3.frames[r], k)) return k;
  }
  return null;
}
const flash = (id) => { const el = $(id); el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash'); };
const sumOf = (key) => S.pred.strategies[key].summary;
// a step's setup awaits loading; if the presenter moved on meanwhile, it must not start streaming on another step
const stillOn = (i) => S.guide.on && S.guide.i === i;
const STEPS = [
  { title: 'A car passes a 60 GHz base station.', run: async () => { await goto('scenario9', 55); setSpeed(1); setFrame(0); },
    body: () => 'The station has 64 narrow beams and must point the right one at the car every 0.1 s. Measuring all 64 ' +
      'each time costs too much, so we predict which few to measure. The first frame has no history yet, so it measures all 64.' },
  { title: 'How the hybrid picks 3 beams.', run: async () => {
    await goto('scenario9', 55);
    const k = findFrame((d) => d.tracker != null && d.top && d.top[0][0] !== d.tracker && d.served === d.tracker && d.loss_db === 0);
    setFrame(k ?? 1); flash('framecap');
  }, body: () => `It measures the ${term('tracker', 'GPS tracker’s')} beam (orange) and the ${term('model', 'model’s')} two best other beams (blue), and serves the ` +
      'strongest. On this frame the tracker’s beam won: the model had ranked it lower.' },
  { title: 'The model covers the tracker too.', run: async () => {
    await goto('scenario9', 55);
    const k = findFrame((d, kk) => kk > 5 && d.tracker != null && d.served !== d.tracker && d.loss_db === 0);
    setFrame(k ?? 2); flash('framecap');
  }, body: () => 'Here GPS geometry pointed slightly off and one of the model’s beams was the best. Each covers the other’s mistakes.' },
  { title: 'The whole drive.', run: async () => { await goto('scenario9', 55); setSpeed(0.5); setFrame(0); play(); flash('tiles'); },
    body: () => { const s = sumOf('hybu_K3'); return `Played at half speed. Over the drive the hybrid measures ${pct(s.mean_overhead)} of the beams ` +
      `(saving ${pct(1 - s.mean_overhead)}) for a mean ${term('loss', 'loss')} of ${s.mean_loss_db.toFixed(2)} dB and ${pct(s.outage_frac)} ${term('outage', 'outage')}.`; } },
  { title: 'Trusting the model with one beam.', run: async () => { await goto('scenario9', 55, 'ft_2_K1'); setFrame(Math.floor(S.frames.length / 2)); flash('timeline'); },
    body: () => { const s = sumOf('ft_2_K1'); return `Loss ${s.mean_loss_db.toFixed(2)} dB, outage ${pct(s.outage_frac)}. One wrong beam becomes ` +
      `the next input, and the errors cascade (${term('exposure', 'exposure bias')}): see the timeline turn red. So the deployed policy always measures at least 3.`; } },
  { title: 'The same 3 beams without learning.', run: async () => { await goto('scenario9', 55, BASELINE); setCompare(true); setFrame(Math.floor(S.frames.length / 2)); flash('timeline'); },
    body: () => { const s = sumOf(BASELINE), hy = sumOf('hybu_K3'); return `Hold the last beam and measure its two neighbours: ${s.mean_loss_db.toFixed(2)} dB loss and ` +
      `${pct(s.outage_frac)} outage, against ${hy.mean_loss_db.toFixed(2)} dB for the hybrid at the same cost. The car moves faster than the beam follows. The strips compare every strategy frame by frame.`; } },
  { title: 'Cost versus loss.', run: async () => { await goto('scenario9', 55); flash('scatter'); },
    body: () => { const hy = sumOf('hybu_K3'), m3 = sumOf('ft_2_K3');
      const d = m3.mean_loss_db < hy.mean_loss_db
        ? `On this drive the model alone (top 3) is slightly better (${m3.mean_loss_db.toFixed(2)} vs ${hy.mean_loss_db.toFixed(2)} dB). `
        : '';
      const pooled = 'Pooled over 26 test drives (E8b), the hybrid is not worse than the model alone (−0.12 dB) and 0.49 dB better than the GPS tracker alone, so it is the default.';
      return `Every strategy on this drive: bottom-left is best. A full sweep has no loss but measures 100% of the beams. ${d}${pooled}`; } },
  { title: 'The deployed service, live.', run: async () => { await goto('scenario9', 55); await checkService(); if (S.svc.ok && stillOn(7)) { setSpeed(1); runLive().catch(report); } },
    body: () => (S.svc.ok ? `The same drive streamed frame by frame over HTTP to the ${term('live', 'INT8 ONNX service')}, which keeps a session per car. ` +
      'It must choose the same beams as the offline replay; the match count and the latency of every frame appear under the tiles.'
      : 'No service is running. Start both with <code>.\\scripts\\demo.ps1</code>, then press Back and Next.') },
  { title: 'A second site.', run: async () => { await goto('scenario31', 42); await checkService(); if (S.svc.ok && stillOn(8)) { setSpeed(1); runLive().catch(report); } },
    body: () => 'A different base station, with its own calibrated tracker and adapted model. Grey frames have no usable link and are not ' +
      `scored.${S.svc.ok ? ' Streamed live to that site’s service.' : ''}` },
];
async function guideShow(i) {
  closeViews();  // each step sets up the main view itself
  if (S.compare) setCompare(false);
  S.guide.i = Math.max(0, Math.min(STEPS.length - 1, i));
  const st = STEPS[S.guide.i];
  $('guidestep').textContent = `Step ${S.guide.i + 1} of ${STEPS.length}`;
  $('guidetitle').textContent = st.title;
  $('guidebody').textContent = '…';
  $('guideback').disabled = S.guide.i === 0;
  $('guidenext').textContent = S.guide.i === STEPS.length - 1 ? 'Finish' : 'Next';
  const mine = S.guide.i;
  await st.run();
  if (mine === S.guide.i) $('guidebody').innerHTML = st.body();
}
function guideStart() { S.guide.on = true; $('guide').hidden = false; $('guidebtn').textContent = 'Restart demo'; guideShow(0).catch(report); requestAnimationFrame(drawAll); }
function guideExit() { S.guide.on = false; $('guide').hidden = true; $('guidebtn').textContent = 'Guided demo'; requestAnimationFrame(drawAll); }
function guideNext() { if (S.guide.i >= STEPS.length - 1) guideExit(); else guideShow(S.guide.i + 1).catch(report); }
function guideBack() { guideShow(S.guide.i - 1).catch(report); }

// ---------- views: other sensors, and full screen for one panel ----------
// The sensors view takes the stage's place (the header, guide and timeline stay), so it is a page view, not an overlay.
function relayout() { requestAnimationFrame(() => { drawAll(); M.map?.invalidateSize(); }); }
function setSensors(on) {
  if (S.maxPanel) setMax(null);
  if (on && !$('nnview').hidden) setNN(false);
  $('more').hidden = !on;
  document.body.classList.toggle('sensors-on', on);
  $('sensorsbtn').setAttribute('aria-pressed', String(on));
  $('sensorsbtn').textContent = on ? 'Main view' : 'Other sensors';
  relayout();
}
const ICON_MAX = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><path d="M2 6V2h4M10 2h4v4M14 10v4h-4M6 14H2v-4"/></svg>';
const ICON_MIN = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><path d="M6 2v4H2M14 6h-4V2M10 14v-4h4M2 10h4v4"/></svg>';
// One panel fills the screen (the browser goes full screen too where it allows it); Esc or the button restores it.
// Frame keys (Space, arrows) keep working, so the enlarged panel can still be played through.
function setMax(panel) {
  const prev = S.maxPanel;
  if (prev) {
    prev.classList.remove('max');
    const b = prev.querySelector('.maxbtn');
    b.innerHTML = ICON_MAX; b.title = 'Full screen'; b.setAttribute('aria-label', 'Full screen');
  }
  undock();
  S.maxPanel = panel;
  document.body.classList.toggle('has-max', !!panel);
  if (panel) {
    panel.classList.add('max');
    dock(panel);
    const b = panel.querySelector('.maxbtn');
    b.innerHTML = ICON_MIN; b.title = 'Exit full screen (Esc)'; b.setAttribute('aria-label', 'Exit full screen');
    if (!document.fullscreenElement && document.documentElement.requestFullscreen) {
      S.maxFs = true;
      document.documentElement.requestFullscreen().catch(() => { S.maxFs = false; });  // not allowed: the panel still fills the window
    }
  } else if (S.maxFs) {
    S.maxFs = false;
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  }
  relayout();
}
function addMaxButtons() {
  document.querySelectorAll('.stage .panel, .sensors .grid .panel').forEach((p) => {
    const h = p.querySelector('h2');
    const hint = document.createElement('span');
    hint.className = 'sub maxhint';
    hint.textContent = 'Esc to close';
    const b = document.createElement('button');
    b.className = 'maxbtn'; b.innerHTML = ICON_MAX; b.title = 'Full screen'; b.setAttribute('aria-label', 'Full screen');
    b.onclick = () => { b.blur(); setMax(S.maxPanel === p ? null : p); };
    h.append(hint, b);
  });
}
// The full-screen panel borrows the page's own controls (moved, not copied, so their state and handlers stay the
// same): play / step / speed and the timeline for every panel, plus the strategy chips and Stream live where the
// panel's content depends on the strategy (this frame, this drive, the map).
function dock(panel) {
  const want = [document.querySelector('.transport'), document.querySelector('.scrubrow')];
  const withStrat = panel.matches('.frame, .drive, .map');
  if (withStrat) want.push(document.querySelector('.strat'));
  const d = document.createElement('div'); d.className = 'fsdock';
  const row = document.createElement('div'); row.className = 'fsrow';
  d.append(row);
  S.docked = { el: d, items: [] };
  want.forEach((el, i) => {
    const ph = document.createComment('docked');
    el.before(ph);
    S.docked.items.push({ el, ph });
    (i < 2 ? row : d).append(el);
  });
  panel.append(d);
}
function undock() {
  if (!S.docked) return;
  S.docked.items.forEach(({ el, ph }) => ph.replaceWith(el));
  S.docked.el.remove();
  S.docked = null;
}
function closeViews() {
  if (S.maxPanel) setMax(null);
  if (!$('more').hidden) setSensors(false);
  if (!$('nnview').hidden) setNN(false);
}

// ---------- inside the model: the hybrid's model calls on this drive (scripts/export_demo_nn.py) ----------
// The view takes the stage's place like the sensors view. It always shows the model inside the union hybrid
// (hybu_K3), whatever strategy the timeline shows, because that is the model call the deployed policy makes.
const NN_TOK = ['CLS', ...Array.from({ length: 8 }, (_, i) => (i === 7 ? 'B0' : `B${i - 7}`)),
  ...Array.from({ length: 8 }, (_, i) => (i === 7 ? 'G0' : `G${i - 7}`))];
const NN_VIEW = { mode: 'trace', head: -1, from: { col: 3, tok: 0 }, nodes: [] };
const nnColor = (t) => css(t === 0 ? '--text' : t <= 8 ? '--mdl' : '--trk');
const nnName = (t) => (t === 0 ? '[CLS] summary token' : t <= 8 ? `beam token, step ${NN_TOK[t].slice(1)}` : `GPS token, step ${NN_TOK[t].slice(1)}`);
function nnRgba(hex, a) {
  const h = hex.replace('#', '');
  const f = h.length === 3 ? h.split('').map((c) => c + c).join('') : h;
  const n = parseInt(f, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
function nnFrame() {  // this frame's model call, or null (calibration drive, fallback frame, not loaded)
  if (!S.nn) return null;
  const r = S.predRow[S.k];
  return r >= 0 ? S.nn.frames[r] : null;
}
function nnAttn(f) {  // (layers, heads, T, T) as nested arrays, decoded once per frame
  if (f._attn) return f._attn;
  const { layers: L, heads: H, tokens: T } = S.nn.shape;
  const raw = atob(f.attn_u8);
  const out = [];
  let o = 0;
  for (let l = 0; l < L; l++) {
    const hs = [];
    for (let h = 0; h < H; h++) {
      const m = [];
      for (let q = 0; q < T; q++) { const row = new Array(T); for (let k = 0; k < T; k++) row[k] = raw.charCodeAt(o++) / 255; m.push(row); }
      hs.push(m);
    }
    out.push(hs);
  }
  f._attn = out;
  return out;
}
function nnHeadMatrix(f, l) {
  const A = nnAttn(f)[l];
  if (NN_VIEW.head >= 0) return A[NN_VIEW.head];
  return A[0].map((row, q) => row.map((_, k) => A.reduce((s, m) => s + m[q][k], 0) / A.length));
}
function nnRollout(f) {  // attention rollout from the traced token back to the inputs, residual share 0.5
  const T = S.nn.shape.tokens;
  const r = [null, null, null, null];
  r[NN_VIEW.from.col] = Array.from({ length: T }, (_, i) => (i === NN_VIEW.from.tok ? 1 : 0));
  const flows = [];
  for (let l = NN_VIEW.from.col - 1; l >= 0; l--) {
    const A = nnHeadMatrix(f, l), nxt = r[l + 1], cur = new Array(T).fill(0), fl = [];
    for (let q = 0; q < T; q++) {
      if (nxt[q] < 1e-6) continue;
      for (let k = 0; k < T; k++) { const v = nxt[q] * (0.5 * A[q][k] + (q === k ? 0.5 : 0)); cur[k] += v; if (v > 1e-4) fl.push([k, q, v]); }
    }
    r[l] = cur; flows[l] = fl;
  }
  return { r, flows };
}
function nnHybRow() { const r = S.predRow[S.k]; return r >= 0 && S.pred ? S.pred.strategies.hybu_K3?.frames[r] : null; }
function nnEmpty(canvas, msg) {
  const { ctx, w, h } = fit(canvas);
  ctx.fillStyle = css('--muted'); ctx.font = `13px ${FONT}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  const words = msg.split(' '); const lines = []; let line = '';
  for (const wd of words) { const t = line ? `${line} ${wd}` : wd; if (ctx.measureText(t).width > w - 40 && line) { lines.push(line); line = wd; } else line = t; }
  lines.push(line);
  lines.forEach((ln, i) => ctx.fillText(ln, w / 2, h / 2 + (i - (lines.length - 1) / 2) * 18));
}
function drawNN() {
  const f = nnFrame();
  const sel = S.strategy === 'hybu_K3' ? '' : ` The timeline shows ${BY_KEY[S.strategy]?.name ?? 'the live run'}; this view always shows the hybrid's model.`;
  if (!S.nn) {
    $('nnsub').textContent = '';
    const why = S.pred ? 'Run python scripts/export_demo_nn.py to export the model internals for this drive.'
      : 'This drive calibrates and fine-tunes the model, so there are no test decisions to look inside. Pick a test drive.';
    ['nnmap', 'nnfan', 'nnnet'].forEach((id) => nnEmpty($(id), why));
    $('nnfacts').innerHTML = ''; $('nnroll').textContent = '';
    return;
  }
  $('nnsub').textContent = `The model inside the hybrid, on this drive: ${S.nn.shape.params.toLocaleString('en-US')} parameters, ` +
    `FP32 copy of the served INT8 model (same top beam on ${S.nn.fp32_int8_top1_agree} of ${S.nn.n_calls} calls).${sel}`;
  if (!f) {
    const row = nnHybRow();
    const msg = `No model call on this frame: the hybrid did a full sweep${row?.reason ? ` (${row.reason})` : ' (no beam history yet)'}. Step to the next frame.`;
    ['nnfan', 'nnnet'].forEach((id) => nnEmpty($(id), msg));
    drawNNMap(null); $('nnfacts').innerHTML = ''; $('nnroll').textContent = '';
    return;
  }
  drawNNMap(f); drawNNFan(f); drawNNNet(f);
}
function drawNNMap(f) {
  const { ctx, w, h } = fit($('nnmap'));
  const P = S.nn.pos, j = S.predRow[S.k];
  const pts = P.concat([[0, 0]]);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const pad = 26, x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const s = Math.min((w - 2 * pad) / (x1 - x0 || 1), (h - 2 * pad) / (y1 - y0 || 1));
  const cx = (w - (x1 - x0) * s) / 2, cy = (h - (y1 - y0) * s) / 2;
  const X = (v) => cx + (v - x0) * s, Y = (v) => h - (cy + (v - y0) * s);
  ctx.strokeStyle = css('--axis'); ctx.lineWidth = 1; ctx.beginPath();
  P.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])))); ctx.stroke();
  if (f) {  // the GPS history the model received (valid fixes only), oldest faint, newest strong
    const hist = f.gps.filter((g) => g[2]);
    hist.forEach((g, i) => { ctx.fillStyle = nnRgba(css('--trk'), 0.3 + 0.7 * (i + 1) / hist.length); ctx.beginPath(); ctx.arc(X(g[0]), Y(g[1]), 4.5, 0, 7); ctx.fill(); });
  }
  if (j >= 0 && P[j]) {
    ctx.strokeStyle = nnRgba(css('--muted'), 0.6); ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(P[j][0]), Y(P[j][1])); ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle = css('--text'); ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(P[j][0]), Y(P[j][1]), 7, 0, 7); ctx.stroke();
  }
  ctx.fillStyle = css('--text'); ctx.beginPath(); ctx.moveTo(X(0), Y(0) - 8); ctx.lineTo(X(0) - 7, Y(0) + 6); ctx.lineTo(X(0) + 7, Y(0) + 6); ctx.closePath(); ctx.fill();
  ctx.font = `11.5px ${FONT}`; ctx.fillStyle = css('--muted'); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
  ctx.fillText('base station', X(0) + 10, Y(0) + 5);
  const L = 5 * s; ctx.strokeStyle = css('--muted'); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(10, h - 10); ctx.lineTo(10 + L, h - 10); ctx.stroke();
  ctx.fillText('5 m', 14 + L, h - 6);
  ctx.fillText('positions as the model sees them (m, rotated to the array)', 10, 14);
}
function drawNNFan(f) {
  const { ctx, w, h } = fit($('nnfan'));
  const p = f.probs, N = p.length, row = nnHybRow(), best = S.pred.best[S.predRow[S.k]];
  const cx = w / 2, cy = h - 22, R = Math.max(30, Math.min(w / 2 - 54, h - 62)), r0 = R * 0.2;
  const ang = (b) => Math.PI - Math.PI * (b + 0.5) / N, half = Math.PI / N / 2;
  const pmax = Math.max(...p);
  const wedge = (b, rad) => { const a = ang(b); ctx.beginPath(); ctx.arc(cx, cy, rad, -a - half, -a + half); ctx.arc(cx, cy, r0, -a + half, -a - half, true); ctx.closePath(); };
  for (let b = 0; b < N; b++) {
    ctx.fillStyle = css('--grid'); wedge(b, R); ctx.fill();
    if (p[b] > 0.002) { ctx.fillStyle = nnRgba(css('--mdl'), 0.25 + 0.75 * p[b] / pmax); wedge(b, r0 + (R - r0) * Math.sqrt(p[b] / pmax)); ctx.fill(); }
  }
  ctx.strokeStyle = css('--good'); ctx.lineWidth = 2.2; wedge(best, R + 2); ctx.stroke();
  if (row?.tracker !== undefined && row?.tracker !== null) {
    const a = ang(row.tracker); ctx.fillStyle = css('--trk'); ctx.beginPath(); ctx.arc(cx + (R + 8) * Math.cos(-a), cy + (R + 8) * Math.sin(-a), 4.5, 0, 7); ctx.fill();
  }
  ctx.font = `11px ${FONT}`; ctx.fillStyle = css('--muted'); ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  [1, 16, 32, 48, 64].forEach((n) => { const a = ang(n - 1); ctx.fillText(String(n), cx + (R + 20) * Math.cos(-a), cy + (R + 20) * Math.sin(-a)); });
  ctx.fillText('beam', cx, cy + 12);
  const top = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  const a0 = ang(top[0][1]);
  ctx.fillStyle = css('--text'); ctx.font = `600 12.5px ${FONT}`;
  ctx.textAlign = Math.cos(-a0) > 0.2 ? 'left' : Math.cos(-a0) < -0.2 ? 'right' : 'center';
  ctx.fillText(`beam ${top[0][1] + 1} · ${(100 * top[0][0]).toFixed(0)}%`, Math.max(46, Math.min(w - 46, cx + (R + 34) * Math.cos(-a0))), Math.max(10, cy + (R + 34) * Math.sin(-a0)));
  const served = row ? row.served : null, loss = row ? row.loss_db : null;
  $('nnfacts').innerHTML =
    `<span><b>Model's top 3</b> ${top.map((t) => `${t[1] + 1} <span class="note">${(100 * t[0]).toFixed(0)}%</span>`).join(' · ')}</span>` +
    `<span><b>Tracker</b> <span style="color:${css('--trk')}">${row?.tracker != null ? row.tracker + 1 : '–'}</span></span>` +
    `<span><b>Measured</b> ${row ? row.swept.map((b) => b + 1).join(', ') : '–'} → <b>served ${served != null ? served + 1 : '–'}</b></span>` +
    `<span><b>Best</b> <span style="color:${css('--good')}">${best + 1}</span>${loss != null ? ` · loss ${loss.toFixed(2)} dB` : ''}</span>`;
}
function drawNNNet(f) {
  const { ctx, w, h } = fit($('nnnet'));
  const T = S.nn.shape.tokens;
  const narrow = w < 640;
  const left = narrow ? 62 : 128, right = narrow ? 64 : 150, top = 26, bot = 8;
  const colX = (c) => left + (w - left - right) * c / 3, rowY = (t) => top + (h - top - bot) * (t + 0.5) / T;
  ctx.font = `600 11.5px ${FONT}`; ctx.fillStyle = css('--muted'); ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
  ['Input tokens', 'After layer 1', 'After layer 2', 'After layer 3'].forEach((t, c) => ctx.fillText(narrow ? (c ? `L${c}` : 'In') : t, colX(c), 14));
  const R = NN_VIEW.mode === 'trace' ? nnRollout(f) : null;
  for (let l = 0; l < 3; l++) {
    let edges = [];
    if (R) edges = l < NN_VIEW.from.col ? (R.flows[l] || []) : [];
    else { const A = nnHeadMatrix(f, l); for (let q = 0; q < T; q++) for (let k = 0; k < T; k++) if (A[q][k] > 0.06) edges.push([k, q, A[q][k]]); }
    const m = Math.max(1e-9, ...edges.map((e) => e[2]));
    edges.sort((a, b) => a[2] - b[2]).forEach(([k, q, v]) => {
      const t = v / m, x0 = colX(l), x1 = colX(l + 1), y0 = rowY(k), y1 = rowY(q);
      ctx.strokeStyle = nnRgba(nnColor(k), R ? 0.12 + 0.88 * t : 0.06 + 0.7 * t);
      ctx.lineWidth = R ? 0.6 + 5 * t : 0.4 + 2.6 * t;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo((x0 + x1) / 2, y0, (x0 + x1) / 2, y1, x1, y1); ctx.stroke();
    });
  }
  NN_VIEW.nodes = [];
  const nmax = Math.max(...f.tok_norm.flat());
  const rmax = Math.max(4, Math.min(9, (h - top - bot) / T / 2.4));
  for (let c = 0; c < 4; c++) for (let t = 0; t < T; t++) {
    const rad = 2 + (rmax - 2) * Math.sqrt(f.tok_norm[c][t] / nmax), X0 = colX(c), Y0 = rowY(t);
    const lit = !R || (R.r[c] && R.r[c][t] > 0.01) || c > NN_VIEW.from.col;
    ctx.fillStyle = lit ? nnColor(t) : nnRgba(nnColor(t), 0.22); ctx.beginPath(); ctx.arc(X0, Y0, rad, 0, 7); ctx.fill();
    if (R && c === NN_VIEW.from.col && t === NN_VIEW.from.tok) { ctx.strokeStyle = css('--text'); ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X0, Y0, rad + 4, 0, 7); ctx.stroke(); }
    NN_VIEW.nodes.push({ c, t, X: X0, Y: Y0, rad: Math.max(rad, 8) });
  }
  ctx.font = `11px ${FONT}`; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let t = 0; t < T; t++) {
    let lab = NN_TOK[t];
    if (!narrow && t >= 1 && t <= 8) lab += ` = beam ${f.beam_hist[t - 1] + 1}`;
    if (!narrow && t >= 9) { const g = f.gps[t - 9]; lab += g[2] ? `  ${g[0].toFixed(1)}, ${g[1].toFixed(1)}` : '  no fix'; }
    ctx.fillStyle = nnColor(t); ctx.fillText(lab, left - 12, rowY(t));
  }
  // linear head and the 64 output probabilities
  const p = f.probs, best = S.pred.best[S.predRow[S.k]], pm = Math.max(...p);
  const ox = w - right + (narrow ? 26 : 60), ow = narrow ? 32 : 64, oy0 = top, oy1 = h - bot, bh = (oy1 - oy0) / p.length;
  const cX = colX(3), cY = rowY(0);
  ctx.strokeStyle = css('--text'); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(cX + 9, cY);
  ctx.bezierCurveTo(cX + 30, cY, ox - 24, (oy0 + oy1) / 2, ox - 4, (oy0 + oy1) / 2); ctx.stroke();
  ctx.fillStyle = css('--muted'); ctx.font = `600 11.5px ${FONT}`; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
  ctx.fillText(narrow ? '64 beams' : 'Output: 64 beams', ox + ow / 2, 14);
  for (let b = 0; b < p.length; b++) {
    const yy = oy0 + b * bh;
    ctx.fillStyle = css('--grid'); ctx.fillRect(ox, yy, ow, Math.max(1, bh - 0.6));
    ctx.fillStyle = css('--mdl'); ctx.fillRect(ox, yy, ow * p[b] / pm, Math.max(1, bh - 0.6));
    if (b === best) { ctx.strokeStyle = css('--good'); ctx.lineWidth = 1.5; ctx.strokeRect(ox - 2, yy - 1, ow + 4, bh + 1); }
  }
  ctx.fillStyle = css('--muted'); ctx.font = `11px ${FONT}`; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  ctx.fillText('1', ox - 5, oy0 + 4); ctx.fillText('64', ox - 5, oy1 - 4);
  if (R && NN_VIEW.from.col > 0) {
    const r0 = R.r[0], tot = r0.reduce((a, b) => a + b, 0);
    const c0 = r0[0] / tot, cb = r0.slice(1, 9).reduce((a, b) => a + b, 0) / tot, cg = r0.slice(9).reduce((a, b) => a + b, 0) / tot;
    const who = NN_VIEW.from.tok === 0 && NN_VIEW.from.col === 3 ? 'the final [CLS] token (all the output head reads)' : `${nnName(NN_VIEW.from.tok)} after layer ${NN_VIEW.from.col}`;
    $('nnroll').innerHTML = `Traced back to the inputs, ${who} draws <b style="color:${css('--mdl')}">${(100 * cb).toFixed(0)}%</b> on beam history, ` +
      `<b style="color:${css('--trk')}">${(100 * cg).toFixed(0)}%</b> on GPS and <b>${(100 * c0).toFixed(0)}%</b> on its own starting vector` +
      `${NN_VIEW.head >= 0 ? ` (head ${NN_VIEW.head + 1} only)` : ' (heads averaged)'}. Click any dot to trace from it.`;
  } else {
    $('nnroll').textContent = R ? 'An input token has nothing earlier to trace. Click a dot in a later column.'
      : 'Every attention link above 6% between consecutive layers. Thicker = read more.';
  }
}
function setNNMode(m) {
  NN_VIEW.mode = m;
  document.querySelectorAll('#nnmodes [data-mode]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === m)));
  drawNN();
}
function setupNN() {
  $('nnheads').innerHTML = ['Mean of heads', 'H1', 'H2', 'H3', 'H4'].map((t, i) =>
    `<button class="chip small" data-head="${i - 1}" aria-pressed="${i === 0}">${t}</button>`).join('');
  $('nnheads').onclick = (e) => {
    const b = e.target.closest('[data-head]'); if (!b) return;
    b.blur(); NN_VIEW.head = Number(b.dataset.head);
    $('nnheads').querySelectorAll('button').forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
    drawNN();
  };
  $('nnmodes').onclick = (e) => {
    const b = e.target.closest('[data-mode]'); if (!b) return;
    b.blur();
    if (b.dataset.mode === 'trace') NN_VIEW.from = { col: 3, tok: 0 };
    setNNMode(b.dataset.mode);
  };
  const hit = (e) => {
    const r = $('nnnet').getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    return NN_VIEW.nodes.find((n) => Math.hypot(n.X - mx, n.Y - my) <= n.rad + 3);
  };
  $('nnnet').addEventListener('click', (e) => { const n = hit(e); if (!n) return; NN_VIEW.from = { col: n.c, tok: n.t }; setNNMode('trace'); });
  $('nnnet').addEventListener('mousemove', (e) => {
    const n = hit(e), f = nnFrame();
    $('nnnet').style.cursor = n ? 'pointer' : 'default';
    if (n && f) showTip(`<b>${nnName(n.t)}</b><br>${['input', 'after layer 1', 'after layer 2', 'after layer 3'][n.c]} · vector size ${f.tok_norm[n.c][n.t].toFixed(2)}<br><span class="note">click to trace from here</span>`, e.clientX, e.clientY);
    else hideTip();
  });
  $('nnnet').addEventListener('mouseleave', hideTip);
}
function setNN(on) {
  if (S.maxPanel) setMax(null);
  if (on && !$('more').hidden) setSensors(false);
  $('nnview').hidden = !on;
  document.body.classList.toggle('nn-on', on);
  $('nnbtn').setAttribute('aria-pressed', String(on));
  $('nnbtn').textContent = on ? 'Main view' : 'Inside the model';
  relayout();
}

// ---------- wiring ----------
function applyTheme(t) {
  document.documentElement.setAttribute('data-theme', t);
  try { localStorage.setItem('bm-theme', t); } catch (e) { /* private window: the toggle still works for this visit */ }
  drawAll();
}
try { const t = localStorage.getItem('bm-theme'); if (t === 'dark' || t === 'light') document.documentElement.setAttribute('data-theme', t); } catch (e) { /* default light */ }

// blur the selects after a choice, so the arrow keys step frames instead of silently switching drives
$('scenario').onchange = (e) => { e.target.blur(); loadScenario(Number(e.target.value)).catch(report); };
$('pass').onchange = (e) => { e.target.blur(); loadPass(Number(e.target.value)).catch(report); };
$('prev').onclick = () => { pause(); setFrame(S.k - 1); };
$('next').onclick = () => { pause(); setFrame(S.k + 1); };
$('play').onclick = () => (S.playing ? pause() : play());
$('speed').onchange = (e) => { e.target.blur(); S.speed = Number(e.target.value); };
$('theme').onclick = () => applyTheme(getComputedStyle(document.documentElement).colorScheme.includes('dark') ? 'light' : 'dark');
$('livebtn').onclick = () => { runLive().catch(report); };
$('svc').onchange = () => checkService();
$('guidebtn').onclick = guideStart;
$('guidenext').onclick = guideNext;
$('guideback').onclick = guideBack;
$('guideexit').onclick = guideExit;
$('sensorsbtn').onclick = () => setSensors($('more').hidden);
$('sensorsback').onclick = () => setSensors(false);
$('nnbtn').onclick = (e) => { e.currentTarget.blur(); setNN($('nnview').hidden); };
$('nnback').onclick = () => setNN(false);
$('comparebtn').onclick = (e) => { e.currentTarget.blur(); setCompare(!S.compare); };
document.addEventListener('keydown', (e) => {
  hideTip();
  if (['SELECT', 'INPUT', 'TEXTAREA'].includes(e.target.tagName) || !S.frames.length || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key;
  if (k === ' ') { e.preventDefault(); S.playing ? pause() : play(); }
  else if (k === 'ArrowLeft') { e.preventDefault(); pause(); setFrame(S.k - 1); }
  else if (k === 'ArrowRight') { e.preventDefault(); pause(); setFrame(S.k + 1); }
  else if (k === 'PageDown') { e.preventDefault(); S.guide.on ? guideNext() : guideStart(); }
  else if (k === 'PageUp') { e.preventDefault(); if (S.guide.on) guideBack(); }
  else if (k === 'Escape') { if (S.maxPanel) setMax(null); else if (!$('more').hidden) setSensors(false); else if (!$('nnview').hidden) setNN(false); else if (S.guide.on) guideExit(); }
  else if (k === 's' || k === 'S') setSensors($('more').hidden);
  else if (k === 'm' || k === 'M') setNN($('nnview').hidden);
  else if (k === 'c' || k === 'C') setCompare(!S.compare);
  else if (k === 'g' || k === 'G') (S.guide.on ? guideExit() : guideStart());
  else if (k === 'l' || k === 'L') runLive().catch(report);
  else if (/^[1-8]$/.test(k)) {
    const keys = STRATS.filter((s) => S.pred?.strategies[s.key]).map((s) => s.key).concat(S.live.rows ? ['live'] : []);
    if (keys[Number(k) - 1]) setStrategy(keys[Number(k) - 1]);
  }
});
new ResizeObserver(() => { drawAll(); M.map?.invalidateSize(); }).observe($('stage'));
window.addEventListener('resize', relayout);
document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement && S.maxPanel && S.maxFs) setMax(null); });
addMaxButtons();
setupNN();
bindTimeline(); bindBeamHover(); bindScatter(); bindOrbit(); bindLatency(); bindGlossary();

function report(e) { console.error(e); showMessage(`Something went wrong: ${e.message}`); }
boot().catch(report);

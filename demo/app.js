'use strict';
// Demo dashboard: playback of an exported bundle (scripts/export_demo_bundle.py).
// Raw-data panels plus the E5 closed-loop predictions on test drives (scripts/export_demo_predictions.py).

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const S = {
  index: null, entry: null, manifest: null, base: '',
  frames: [], k: 0, ra: null, rd: null, lidar: null, lidarOffsets: [], imgs: [],
  playing: false, speed: 1, lastTick: 0, acc: 0,
  beamDb: true, lidarScr: false,
  pred: null, predRow: [], strategy: 'hybu_K3', predNote: '',
  view3d: { yaw: -Math.PI / 2, pitch: 0.95, zoom: 1 },
  loadSeq: 0, passSeq: null,  // loadSeq: only the latest scenario/pass load may write state (no stale overwrite)
  live: { rows: null, health: null, running: false, stop: false },  // live mode: decisions of the running service
};
const SERVICE_SCENARIO = { scenario9: 'S9', scenario31: 'S31' };
// one service per site (scripts/demo.ps1 starts both); the URL follows the scenario unless the user typed another
const SERVICE_URL = { scenario9: 'http://127.0.0.1:8000', scenario31: 'http://127.0.0.1:8001' };
const FEW_SCORED = 20;  // a test drive with fewer scored (link) frames is flagged as near-empty

// ---------- colour map (viridis) ----------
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

function plotRect(w, h) {
  const m = { l: 46, r: 8, t: 6, b: 36 };
  return { x: m.l, y: m.t, w: Math.max(10, w - m.l - m.r), h: Math.max(10, h - m.t - m.b) };
}

function drawAxes(ctx, p, { xTicks = [], yTicks = [], xLabel = '', yLabel = '' }) {
  ctx.save();
  ctx.font = '11px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  ctx.strokeStyle = css('--axis');
  ctx.fillStyle = css('--muted');
  ctx.lineWidth = 1;
  ctx.strokeRect(p.x + 0.5, p.y + 0.5, p.w - 1, p.h - 1);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const t of xTicks) {
    const x = Math.round(p.x + t.f * p.w) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, p.y + p.h); ctx.lineTo(x, p.y + p.h + 4); ctx.stroke();
    ctx.fillText(t.label, x, p.y + p.h + 6);
  }
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const t of yTicks) {
    const y = Math.round(p.y + p.h - t.f * p.h) + 0.5;
    ctx.beginPath(); ctx.moveTo(p.x - 4, y); ctx.lineTo(p.x, y); ctx.stroke();
    ctx.fillText(t.label, p.x - 6, y);
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'bottom';
  ctx.fillText(xLabel, p.x + p.w / 2, p.y + p.h + 35);
  ctx.translate(2, p.y + p.h / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textBaseline = 'top';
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
  drawAxes(ctx, p, axes);
}

// ---------- data loading ----------
async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}
async function getBin(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.arrayBuffer();
}

function showMessage(html) {
  const m = $('message');
  m.innerHTML = html;
  m.hidden = false;
}

async function boot() {
  initMap();
  try {
    S.index = await getJSON('data/index.json');
  } catch (e) {
    showMessage('No exported data found. From the project root run <code>python scripts/export_demo_bundle.py</code>, ' +
      'then serve this folder with <code>python -m http.server 8000 -d demo</code> and open <code>http://localhost:8000</code>.');
    return;
  }
  const sel = $('scenario');
  sel.innerHTML = S.index.scenarios.map((s, i) => `<option value="${i}">${s.label}</option>`).join('');
  await loadScenario(0);
}

async function loadScenario(i) {
  const seq = ++S.loadSeq;
  const entry = S.index.scenarios[i];
  const manifest = await getJSON(`data/${entry.manifest}`);
  if (seq !== S.loadSeq) return;  // a newer selection superseded this one
  S.entry = entry; S.manifest = manifest;
  S.base = `data/${S.entry.scenario}/`;
  if (Object.values(SERVICE_URL).includes($('svc').value.replace(/\/$/, '')) && SERVICE_URL[entry.scenario]) $('svc').value = SERVICE_URL[entry.scenario];
  const m = S.manifest;
  const kind = (p) => (p.prediction ? 'test drive' : 'calibration / fine-tune');
  $('pass').innerHTML = m.passes.map((p, j) => `<option value="${j}">${p.seq} · ${p.frames} frames · ${kind(p)}</option>`).join('');
  $('ranote').textContent = `Static clutter removed. Range: ${m.radar.range_note}. 4 receive antennas: about 29° native ` +
    'angular resolution (the heatmap is interpolated).';
  $('rdnote').textContent = m.radar.doppler_mps_per_bin
    ? `Zero-Doppler line = static scene. ${m.radar.doppler_mps_per_bin.toFixed(3)} m/s per bin.`
    : 'Zero-Doppler line = static scene. Doppler in bins (chirp period not published).';
  setupLidarTools();
  // open on the first test drive (pass 1 only calibrates and fine-tunes the model, so it has no predictions)
  const first = Math.max(0, m.passes.findIndex((p) => p.prediction));
  $('pass').value = String(first);
  await loadPass(first, seq, true);
}

const LIVE_IDLE = (document.getElementById('livestat')?.textContent || '').trim();
async function loadPass(j, seq = ++S.loadSeq, midDrive = false) {
  pause();
  const manifest = S.manifest, base = S.base;
  const entry = manifest.passes[j];
  const dir = `${base}${entry.dir}/`;
  const [fj, ra, rd, li] = await Promise.all([
    getJSON(`${dir}frames.json`), getBin(`${dir}ra.bin`), getBin(`${dir}rd.bin`), getBin(`${dir}lidar.bin`),
  ]);
  const pred = entry.prediction ? await getJSON(`${dir}${entry.prediction}`) : null;
  if (seq !== S.loadSeq) return;  // the user picked another pass or scenario while this one was loading
  S.passSeq = entry.seq;
  // a finished live run describes the drive it streamed: do not leave it under a different drive
  if (!S.live?.running && $('livestat')) $('livestat').textContent = LIVE_IDLE;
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
  S.pred = pred; S.predRow = []; S.predNote = entry.prediction_note || 'no predictions exported for this pass';
  S.live.stop = true; S.live.rows = null;  // live results belong to the drive they were streamed for
  if (pred) {
    const at = new Map(pred.csv_index.map((c, i) => [c, i]));
    S.predRow = S.frames.map((f) => (at.has(f.index) ? at.get(f.index) : -1));
  }
  setupStrategies();
  $('frame').max = S.frames.length - 1;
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
  $('frame').value = S.k;
  const f = S.frames[S.k];
  $('cam').src = S.imgs[S.k].src;
  $('readout').textContent = `Frame ${S.k + 1} / ${S.frames.length} · sample ${f.index} · ${f.time}`;
  $('camsub').textContent = `pass ${S.passSeq} · context only, not a model input`;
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

function drawAll() {
  if (!S.frames.length) return;
  drawBeams(); drawLidar(); drawRA(); drawRD(); mapFrame(); drawDecision();
}

// ---------- beam power ----------
function drawBeams() {
  const f = S.frames[S.k];
  const n = f.power.length;
  const peak = Math.max(...f.power) || 1;
  const floor = -30;
  const vals = f.power.map((v) => S.beamDb
    ? (Math.max(floor, 10 * Math.log10(Math.max(v, 1e-12) / peak)) - floor) / -floor
    : v / peak);
  const { ctx, w, h } = fit($('beams'));
  const p = plotRect(w, h);
  const bw = p.w / n;
  const d = decisionAt(S.k);
  const swept = d && d.n_swept < n ? new Set(d.swept) : null;
  if (swept) {  // shade the beams this strategy measured
    ctx.fillStyle = css('--accent2'); ctx.globalAlpha = 0.16;
    for (const b of swept) ctx.fillRect(p.x + b * bw, p.y, bw, p.h);
    ctx.globalAlpha = 1;
  }
  for (let i = 0; i < n; i++) {
    const bh = vals[i] * p.h;
    ctx.fillStyle = i === f.beam ? css('--accent') : (swept && swept.has(i) ? css('--accent2') : css('--bar'));
    ctx.fillRect(p.x + i * bw + 0.5, p.y + p.h - bh, Math.max(1, bw - 1), bh);
  }
  if (d) {  // the served beam: a marker above its bar
    const x = p.x + (d.served + 0.5) * bw;
    ctx.fillStyle = css('--text');
    ctx.beginPath(); ctx.moveTo(x - 5, p.y + 1); ctx.lineTo(x + 5, p.y + 1); ctx.lineTo(x, p.y + 9); ctx.fill();
  }
  const xTicks = [1, 16, 32, 48, 64].filter((b) => b <= n).map((b) => ({ f: (b - 0.5) / n, label: String(b) }));
  const yTicks = S.beamDb
    ? [-30, -20, -10, 0].map((d) => ({ f: (d - floor) / -floor, label: String(d) }))
    : [0, 0.25, 0.5, 0.75, 1].map((v) => ({ f: v, label: String(v) }));
  drawAxes(ctx, p, { xTicks, yTicks, xLabel: 'Beam index (1–64, as published)', yLabel: S.beamDb ? 'dB re. best beam' : 'Power / best' });
  $('beamsub').textContent = `best beam ${f.beam + 1}` + (f.relabelled ? ' · label corrected (NaN row)' : '') +
    (d ? ` · served ${d.served + 1} (▼) · measured: ${d.n_swept < n ? 'blue only; grey bars are the full sweep, shown for reference, not measured' : 'all 64'}` : '');
}

// ---------- beam decision (E5 closed-loop replay) ----------
const LOSS_OK = 0.5, LOSS_WARN = 3;  // dB buckets of the timeline
function decisionAt(k) {
  if (!S.pred || S.predRow[k] < 0) return null;
  if (S.strategy === 'live') return S.live.rows ? S.live.rows[k] : null;
  return S.pred.strategies[S.strategy].frames[S.predRow[k]];
}
function setupStrategies() {
  const box = $('strategies');
  if (!S.pred) { box.innerHTML = ''; return; }
  const keys = Object.keys(S.pred.strategies);
  if (S.live.rows) keys.unshift('live');
  if (!keys.includes(S.strategy)) S.strategy = keys[0];
  const label = (key) => (key === 'live' ? `Live service (${S.live.health?.session_policy?.level ?? '?'})`
    : S.pred.strategies[key].label);
  box.innerHTML = keys.map((key) => `<button class="chip" data-s="${key}" aria-pressed="${key === S.strategy}">` +
    `${label(key)}</button>`).join('');
  for (const b of box.querySelectorAll('button')) {
    b.onclick = () => {
      S.strategy = b.dataset.s;
      for (const o of box.querySelectorAll('button')) o.setAttribute('aria-pressed', String(o === b));
      drawAll();
    };
  }
}
function bucket(d, k) {
  if (!d) return '--na';
  if (!S.pred.link[S.predRow[k]] || d.loss_db === null) return '--na';
  return d.loss_db <= LOSS_OK ? '--ok' : d.loss_db <= LOSS_WARN ? '--warn' : '--bad';
}
function drawDecision() {
  const legend = $('legend');
  if (!S.pred) {
    $('decsub').textContent = '';
    $('decnow').innerHTML = `<span class="note">This pass has no predictions: ${S.predNote}.</span>`;
    $('dectotal').innerHTML = '';
    legend.innerHTML = '';
    fit($('timeline'));
    return;
  }
  const st = S.strategy === 'live' ? liveStrategy() : S.pred.strategies[S.strategy];
  $('decsub').textContent = S.strategy === 'live' ? liveSubtitle()
    : `${S.pred.site} · held-out test drive · replayed offline (INT8 ONNX, seed 0 of 3; about 0.3 ms per inference on a CPU)`;
  const d = decisionAt(S.k), f = S.frames[S.k];
  const row = S.predRow[S.k];
  const snr = S.pred.snr_db && row >= 0 ? S.pred.snr_db[row] : null;
  const snrTxt = snr === null ? '' : ` · best beam ${snr.toFixed(1)} dB above the noise floor`;
  if (d) {
    const cls = bucket(d, S.k).replace('--', '');
    const top = d.top ? `model top ${d.top.length}: ${d.top.map(([b, q]) => `${b + 1} (${Math.round(q * 100)}%)`).join(', ')}<br>` : '';
    const why = d.reason ? ` · <b>full sweep</b> (${d.reason.replace('_', ' ')})` : '';
    if (!S.pred.link[row]) {
      $('decnow').innerHTML = `${top}measured <b>${d.n_swept}</b> of 64 beams${why}<br>` +
        `served beam <b>${d.served + 1}</b>. <span class="note">No usable link on this frame${snrTxt} ` +
        '(a link needs at least 3 dB): the "best" beam is noise, so the frame is not scored.</span>';
    } else {
      const loss = d.loss_db === null ? 'no measurable beam'
        : `<b class="${cls === 'ok' ? 'good' : cls}">${d.loss_db.toFixed(2)} dB</b> below the best`;
      $('decnow').innerHTML = `${top}measured <b>${d.n_swept}</b> of 64 beams${why}<br>` +
        `served beam <b>${d.served + 1}</b>, true best <b>${f.beam + 1}</b>: ${loss}<br>` +
        `<span class="note" title="The loss of a wrong beam is bounded by this margin: at low SNR even a far-off beam ` +
        `costs only a few dB.">${snrTxt.slice(3)} (bounds the possible loss)</span>`;
    }
  } else {
    $('decnow').innerHTML = '<span class="note">This frame is not in the replay.</span>';
  }
  // timeline
  const { ctx, w, h } = fit($('timeline'));
  const n = S.frames.length, cw = w / n;
  for (let k = 0; k < n; k++) {
    ctx.fillStyle = css(bucket(decisionAt(k), k));
    ctx.fillRect(k * cw, 4, Math.max(1, cw - (cw > 3 ? 1 : 0)), h - 8);
    const dk = decisionAt(k);
    if (dk && dk.reason) { ctx.fillStyle = css('--text'); ctx.fillRect(k * cw, h - 4, Math.max(1, cw - 1), 3); }
  }
  ctx.strokeStyle = css('--text'); ctx.lineWidth = 2;
  ctx.strokeRect(S.k * cw + 1, 1, Math.max(2, cw - 2), h - 2);
  legend.innerHTML = `<span><i style="background:${css('--ok')}"></i>≤ ${LOSS_OK} dB</span>` +
    `<span><i style="background:${css('--warn')}"></i>≤ ${LOSS_WARN} dB</span>` +
    `<span><i style="background:${css('--bad')}"></i>> ${LOSS_WARN} dB</span>` +
    `<span><i style="background:${css('--na')}"></i>no link (not scored)</span><span>underline = full-sweep fallback</span>` +
    '<span title="Link: best beam at least 3 dB above the noise floor. Outage: the served beam is below that.">' +
    'link: best ≥ 3 dB above noise · outage: served below it</span>';
  // pass totals: selected strategy, its 3-seed spread, the two hold baselines and the fixed references
  const sm = st.summary;
  const pct = (x) => `${(100 * x).toFixed(1)}%`;
  const few = sm.n_eval < FEW_SCORED
    ? `<br><b class="warn">Near-empty drive: only ${sm.n_eval} scored frames.</b> Its totals say little.` : '';
  const seeds = st.summary_seeds
    ? `<span class="note">seeds 0/1/2: ${st.summary_seeds.map((x) => x.mean_loss_db.toFixed(2)).join(' / ')} dB</span>` : '';
  const hold = ['hold_local_n1', 'hold_local_n2'].filter((k) => k !== S.strategy && S.pred.strategies[k])
    .map((k) => { const b = S.pred.strategies[k].summary; return `hold + local K=${k.endsWith('1') ? 3 : 5}: ${b.mean_loss_db.toFixed(2)} dB at ${pct(b.mean_overhead)}`; });
  const ref = S.pred.reference;
  const refs = [...hold, 'full sweep: 0 dB at 100%',
    ref ? `hierarchical 8+8: about ${ref.hier_8x8_loss_db.toFixed(2)} dB at 25% (site average, open loop, emulated wide beams)` : ''];
  $('dectotal').innerHTML = `This drive: <b>${sm.n_eval}</b> of ${sm.n_frames} frames scored (link frames)${few}<br>` +
    `beams measured <b>${pct(sm.mean_overhead)}</b> of a full sweep (saves ${pct(1 - sm.mean_overhead)})<br>` +
    `mean loss <b>${sm.mean_loss_db.toFixed(2)} dB</b>, outage ${pct(sm.outage_frac)}${seeds}` +
    `<span class="note">for comparison on this drive: ${refs.filter(Boolean).join(' · ')}</span>`;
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
  const scored = rows.filter((r) => S.predRow[r.k] >= 0 && S.pred.link[S.predRow[r.k]] && r.loss_db !== null);
  const snr = (r) => S.pred.snr_db[S.predRow[r.k]] - (r.loss_db ?? 0);
  return { label: 'Live service', summary: {
    n_eval: scored.length, n_frames: rows.length,
    mean_overhead: rows.reduce((a, r) => a + r.n_swept, 0) / Math.max(1, rows.length * 64),
    mean_loss_db: scored.reduce((a, r) => a + r.loss_db, 0) / Math.max(1, scored.length),
    outage_frac: scored.filter((r) => snr(r) < 3).length / Math.max(1, scored.length) } };
}
function liveSubtitle() {
  const h = S.live.health, rows = liveRowsDone();
  const rtt = rows.map((r) => r.rtt_ms), srv = rows.map((r) => r.server_ms);
  const agree = rows.filter((r) => r.offline !== null);
  const same = agree.filter((r) => r.offline === r.served).length;
  return `live · ${h?.lcm?.site ?? h?.model ?? 'service'} · policy ${h?.session_policy?.level} · ` +
    `round trip p50 ${pctl(rtt, 0.5).toFixed(2)} ms, p95 ${pctl(rtt, 0.95).toFixed(2)} ms (service ${pctl(srv, 0.5).toFixed(2)} / ` +
    `${pctl(srv, 0.95).toFixed(2)} ms) · same served beam as the offline union-hybrid replay on ${same} of ${agree.length} frames`;
}
async function postJSON(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status} ${await r.text()}`);
  return r.json();
}
async function runLive() {
  if (S.live.running) { S.live.stop = true; return; }
  const stat = $('livestat'), btn = $('livebtn');
  if (!S.pred) { stat.textContent = 'Pick a test drive: live mode compares the service with the offline replay.'; return; }
  const url = $('svc').value.replace(/\/$/, '');
  let h;
  try { h = await (await fetch(`${url}/health`)).json(); } catch (e) {
    stat.innerHTML = `No service at <code>${url}</code>. Start one (README, Demo), e.g. <code>python scripts/v2_serve.py ` +
      `--model outputs/v2/e5/models/${S.pred.site.replace('+', '_')}/ft_2_seed0.int8.onnx --scenario ` +
      `${SERVICE_SCENARIO[S.entry.scenario]}</code>.`;
    return;
  }
  const want = SERVICE_SCENARIO[S.entry.scenario];
  if (h.lcm?.scenario && h.lcm.scenario !== want) {
    stat.textContent = `The service runs scenario ${h.lcm.scenario}; this drive is ${want}. Restart it with --scenario ${want}.`;
    return;
  }
  S.live = { rows: new Array(S.frames.length).fill(null), health: h, running: true, stop: false };
  btn.textContent = 'Stop';
  S.strategy = 'live';
  setupStrategies();
  const ue = `demo-${S.entry.scenario}-${S.passSeq}-${Date.now()}`;
  const offline = S.pred.strategies.hybu_K3;
  const t0 = performance.now(), step = (S.manifest.frame_interval_s * 1000) / S.speed;
  pause();
  try {
    for (let k = 0; k < S.frames.length && !S.live.stop; k++) {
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
      const best = finite.length ? Math.max(...finite) : null;
      const srv = pw(rep.served);
      const row = S.predRow[k];
      S.live.rows[k] = { k, swept: d.beams.slice(0, 16), n_swept: d.beams.length, reason: d.fallback ? d.reason : '',
        served: rep.served, loss_db: best && srv ? Math.round(1000 * 10 * Math.log10(best / srv)) / 1000 : null,
        rtt_ms: rtt, server_ms: d.latency_ms, offline: offline && row >= 0 ? offline.frames[row].served : null };
      setFrame(k);
      const wait = t0 + (k + 1) * step - performance.now();  // real-time pacing at the playback speed
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
    }
    await fetch(`${url}/ue/${ue}`, { method: 'DELETE' }).catch(() => {});
    stat.textContent = liveSubtitle();
  } catch (e) {
    stat.textContent = `Live mode stopped: ${e.message}`;
  } finally {
    S.live.running = false;
    btn.textContent = 'Stream drive to service';
    drawAll();
  }
}
$('livebtn').onclick = () => { runLive().catch(report); };

$('timeline').onclick = (e) => {
  if (!S.frames.length) return;
  const r = e.currentTarget.getBoundingClientRect();
  pause(); setFrame(Math.floor(((e.clientX - r.left) / r.width) * S.frames.length));
};

// ---------- LiDAR ----------
function setupLidarTools() {
  const tools = $('lidartools');
  if (S.manifest.lidar === '2d') {
    tools.innerHTML = '<button class="chip" id="lidarscr" aria-pressed="false">Overlay SCR scan</button>' +
      '<span class="note">2D scan, top-down, sensor frame</span>';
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
  ctx.font = '10px system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
  for (const r of [5, 10, 15]) {
    ctx.beginPath(); ctx.arc(cx, cy, r * s, 0, 2 * Math.PI); ctx.stroke();
    ctx.fillText(`${r} m`, cx + r * s * 0.71 + 3, cy - r * s * 0.71);
  }
  ctx.beginPath(); ctx.moveTo(cx - R * s, cy); ctx.lineTo(cx + R * s, cy); ctx.moveTo(cx, cy - R * s); ctx.lineTo(cx, cy + R * s); ctx.stroke();
  const L = S.lidar;
  for (let i = 0; i < n; i++) {
    const x = L[o + 2 * i] / 100, y = L[o + 2 * i + 1] / 100;
    const r = Math.hypot(x, y);
    ctx.fillStyle = lutColor(Math.min(255, Math.round((r / R) * 255)));
    ctx.fillRect(cx + x * s - 1.2, cy - y * s - 1.2, 2.4, 2.4);
  }
  if (S.lidarScr) {
    ctx.fillStyle = css('--accent');
    for (let i = 0; i < ns; i++) {
      const x = L[os + 2 * i] / 100, y = L[os + 2 * i + 1] / 100;
      ctx.beginPath(); ctx.arc(cx + x * s, cy - y * s, 2.4, 0, 2 * Math.PI); ctx.fill();
    }
  }
  ctx.fillStyle = '#ffffff';
  ctx.beginPath(); ctx.arc(cx, cy, 3.5, 0, 2 * Math.PI); ctx.fill();
  $('lidarsub').textContent = `${n} returns` + (S.lidarScr ? ` · ${ns} SCR` : '');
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
  // bucket points by colour so fillStyle changes 24 times, not 8000
  const buckets = 24, zLo = -1.5, zHi = 6;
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
  ctx.fillStyle = '#ffffff';
  ctx.beginPath(); ctx.arc(ox, oy, 3.5, 0, 2 * Math.PI); ctx.fill();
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
  heatmap($('ra'), S.ra, S.k * rows * cols, rows, cols, shown, {
    xTicks, yTicks: rangeTicks(shown), xLabel: 'Angle', yLabel: 'Range (m)',
  });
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
    xTicks = [-100, -50, 0, 50, 100].filter((b) => Math.abs(b) < zero)
      .map((b) => ({ f: (zero + b + 0.5) / cols, label: String(b) }));
    xLabel = 'Doppler bin';
  }
  heatmap($('rd'), S.rd, S.k * rows * cols, rows, cols, shown, { xTicks, yTicks: rangeTicks(shown), xLabel, yLabel: 'Range (m)' });
}

// ---------- map ----------
const M = { map: null, layers: null, ue: null, link: null, bs: null, canvas: null };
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
  M.layers.clearLayers();
  const pts = S.frames.map((f) => [f.lat, f.lon]);
  L.polyline(pts, { color: css('--accent2'), weight: 2, dashArray: '4 5', opacity: 0.9 }).addTo(M.layers);
  M.link = L.polyline([M.bs, pts[0]], { color: css('--accent'), weight: 2.5 }).addTo(M.layers);
  L.circleMarker(M.bs, { radius: 7, color: '#ffffff', weight: 2, fillColor: '#111820', fillOpacity: 1 })
    .bindTooltip('Base station (camera, radar, LiDAR, 60 GHz array)').addTo(M.layers);
  M.ue = L.circleMarker(pts[0], { radius: 7, color: '#ffffff', weight: 2, fillColor: css('--accent'), fillOpacity: 1 })
    .bindTooltip('User (vehicle)').addTo(M.layers);
  M.map.invalidateSize();
  M.map.fitBounds(L.latLngBounds([...pts, M.bs]).pad(0.3), { maxZoom: 20 });
}

// Beam direction: invert the scenario's first-pass calibration (E2b), beam = a sin(bearing - theta) + b.
// The cone is drawn as an uncertainty sector: half-width = the drive's median calibration error (true beam vs the
// user's GPS bearing), never less than about one codebook step. At S9 that error is 4.5-17 deg, far wider than a beam,
// so the cones show a rough direction only; they are hidden on frames without a usable link.
const CONE_HALF_DEG = 1.5;  // floor: about one codebook step near broadside (asin(1/45) = 1.3 deg)
const coneHalfDeg = () => Math.max(CONE_HALF_DEG, S.pred?.beam_to_bearing?.check_median_abs_deg_true_beam_vs_user ?? 0);
function beamBearingDeg(beam) {
  const c = S.pred && S.pred.beam_to_bearing;
  if (!c) return null;
  const s = Math.max(-1, Math.min(1, (beam - c.b) / c.a));
  return c.theta_deg + (Math.asin(s) * 180) / Math.PI;
}
function conePoints(bearingDeg, len) {  // [east, north] metres: BS, left edge, right edge
  const at = (d) => { const r = (d * Math.PI) / 180; return [len * Math.sin(r), len * Math.cos(r)]; };
  const hw = coneHalfDeg(), pts = [[0, 0]];
  for (let i = 0; i <= 8; i++) pts.push(at(bearingDeg - hw + (2 * hw * i) / 8));
  return pts;
}
function enToLatLng([e, n]) {
  const R = 6371000, lat0 = (M.bs[0] * Math.PI) / 180;
  return [M.bs[0] + (n / R) * (180 / Math.PI), M.bs[1] + (e / (R * Math.cos(lat0))) * (180 / Math.PI)];
}
function cones() {  // served beam (filled) and true best beam (outline), or [] without predictions
  const d = decisionAt(S.k);
  if (!d || !S.pred.link[S.predRow[S.k]]) return [];
  const len = 1.25 * Math.max(...S.frames.map((g) => Math.hypot(g.east, g.north)));
  return [
    { pts: conePoints(beamBearingDeg(d.served), len), served: true },
    { pts: conePoints(beamBearingDeg(S.frames[S.k].beam), len), served: false },
  ];
}

function mapFrame() {
  const f = S.frames[S.k];
  const chk = S.pred && S.pred.beam_to_bearing;
  $('mapsub').textContent = `user ${Math.hypot(f.east, f.north).toFixed(1)} m from base station` +
    (chk ? ` · beam sectors approximate: ±${coneHalfDeg().toFixed(1)}°, the calibration's median error on this drive` : '');
  if (M.map) {
    M.ue.setLatLng([f.lat, f.lon]);
    M.link.setLatLngs([M.bs, [f.lat, f.lon]]);
    for (const c of M.cones || []) M.layers.removeLayer(c);
    M.cones = cones().map((c) => L.polygon(c.pts.map(enToLatLng), c.served
      ? { color: css('--accent2'), weight: 1, fillColor: css('--accent2'), fillOpacity: 0.45 }
      : { color: css('--accent'), weight: 1.5, dashArray: '4 4', fill: false })
      .bindTooltip(c.served ? 'Served beam (selected strategy)' : 'True best beam').addTo(M.layers));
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
  ctx.strokeStyle = css('--accent2'); ctx.setLineDash([4, 5]); ctx.beginPath();
  S.frames.forEach((g, i) => { const [x, y] = P(g.east, g.north); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.stroke(); ctx.setLineDash([]);
  const [bx, by] = P(0, 0), [ux, uy] = P(f.east, f.north);
  ctx.strokeStyle = css('--accent'); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(ux, uy); ctx.stroke();
  for (const c of cones()) {
    ctx.beginPath(); c.pts.forEach(([e, n], i) => { const [x, y] = P(e, n); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.closePath();
    if (c.served) { ctx.fillStyle = css('--accent2'); ctx.globalAlpha = 0.45; ctx.fill(); ctx.globalAlpha = 1; }
    else { ctx.strokeStyle = css('--accent'); ctx.setLineDash([4, 4]); ctx.lineWidth = 1.5; ctx.stroke(); ctx.setLineDash([]); }
  }
  ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(bx, by, 5, 0, 2 * Math.PI); ctx.fill();
  ctx.fillStyle = css('--accent'); ctx.beginPath(); ctx.arc(ux, uy, 5, 0, 2 * Math.PI); ctx.fill();
  ctx.fillStyle = '#8a96a5'; ctx.font = '11px system-ui, sans-serif'; ctx.fillText('offline: metres from base station, north up', 8, h - 8);
}

// ---------- wiring ----------
function applyTheme(t) {
  if (t) document.documentElement.setAttribute('data-theme', t);
  if (M.map && M.ue) { M.ue.setStyle({ fillColor: css('--accent') }); M.link.setStyle({ color: css('--accent') }); }
  drawAll();
}

// blur the selects after a choice, so the arrow keys step frames instead of silently switching drives
$('scenario').onchange = (e) => { e.target.blur(); loadScenario(Number(e.target.value)).catch(report); };
$('pass').onchange = (e) => { e.target.blur(); loadPass(Number(e.target.value)).catch(report); };
$('frame').oninput = (e) => { pause(); setFrame(Number(e.target.value)); };
$('prev').onclick = () => { pause(); setFrame(S.k - 1); };
$('next').onclick = () => { pause(); setFrame(S.k + 1); };
$('play').onclick = () => (S.playing ? pause() : play());
$('speed').onchange = (e) => { S.speed = Number(e.target.value); };
$('beammode').onclick = (e) => {
  S.beamDb = !S.beamDb;
  e.target.textContent = S.beamDb ? 'Show linear' : 'Show dB';
  drawBeams();
};
$('theme').onclick = () => {
  const dark = getComputedStyle(document.documentElement).colorScheme.includes('dark');
  applyTheme(dark ? 'light' : 'dark');
};
document.addEventListener('keydown', (e) => {
  // the frame slider handles its own arrows; a focused select keeps native keys (it is blurred after a change)
  if (['SELECT', 'INPUT'].includes(e.target.tagName) || !S.frames.length) return;
  if (e.key === ' ') { e.preventDefault(); S.playing ? pause() : play(); }
  if (e.key === 'ArrowLeft') { pause(); setFrame(S.k - 1); }
  if (e.key === 'ArrowRight') { pause(); setFrame(S.k + 1); }
});
new ResizeObserver(() => { drawAll(); M.map?.invalidateSize(); }).observe($('grid'));
bindOrbit();

function report(e) { console.error(e); showMessage(`Could not load data: ${e.message}`); }
boot().catch(report);

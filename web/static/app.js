import { SR, decodeToMono16k, encodeWav, decodeWav, wienerEnhance, spectrogramDb, envelope } from './dsp.js';

const $ = (id) => document.getElementById(id);
const MAX_SECONDS = 300;

const ARCH_LABEL = { wiener: 'Wiener filter', wave_unet: 'Wave-U-Net', crn: 'CRN', dccrn: 'DCCRN' };
const ARCH_NOTE = {
  wiener: 'Baseline tanpa deep learning. Selalu tersedia dan tidak butuh GPU.',
  wave_unet: 'Memproses gelombang suara secara langsung (domain waktu).',
  crn: 'Memproses magnitudo spektrum dengan lapisan konvolusi dan LSTM.',
  dccrn: 'Memproses spektrum kompleks sehingga magnitudo dan fase ikut diperbaiki.',
};
const SCEN_LABEL = { random: 'Random-mixed', nccl: 'NCCL' };

const state = {
  mode: 'checking',            // 'server' | 'browser'
  models: [],                  // dari /api/status
  arch: 'wiener',
  scenario: null,
  fileBase: 'voicenote',
  noisy: null,
  clean: null,
  cleanLabel: '',
  busy: false,
  blind: { on: false, map: [0, 1], revealed: false },
};

/* ================= Koneksi server ================= */
async function checkServer() {
  const conn = $('conn');
  try {
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), 2500);
    const res = await fetch('api/status', { signal: ctrl.signal, cache: 'no-store' });
    clearTimeout(to);
    if (!res.ok) throw new Error(String(res.status));
    const data = await res.json();
    state.mode = 'server';
    state.models = data.models;
    const nDl = data.models.filter((m) => m.arch !== 'wiener' && m.available).length;
    conn.dataset.state = 'server';
    $('connText').textContent = nDl
      ? `Server lokal aktif, ${nDl} model siap di ${data.device.toUpperCase()}`
      : 'Server lokal aktif, model deep learning belum dilatih';
    loadResults();
  } catch {
    state.mode = 'browser';
    state.models = [{ id: 'wiener', arch: 'wiener', scenario: null, available: true }];
    conn.dataset.state = 'browser';
    $('connText').textContent = 'Mode browser: hanya Wiener filter';
    renderResults([]);
  }
  renderModelChips();
}

/* ================= Pilihan model ================= */
function archAvailable(arch) {
  return state.models.some((m) => m.arch === arch && m.available);
}
function selectedModel() {
  return state.models.find((m) => m.arch === state.arch && (m.scenario || null) === (state.scenario || null));
}

function renderModelChips() {
  const wrap = $('modelChips');
  wrap.innerHTML = '';
  wrap.setAttribute('role', 'radiogroup');
  wrap.setAttribute('aria-label', 'Arsitektur model');
  const archs = state.mode === 'server' ? ['wiener', 'wave_unet', 'crn', 'dccrn'] : ['wiener'];
  for (const arch of archs) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip';
    b.setAttribute('role', 'radio');
    b.textContent = ARCH_LABEL[arch];
    b.disabled = !archAvailable(arch);
    b.setAttribute('aria-checked', String(state.arch === arch));
    if (b.disabled) b.title = 'Checkpoint belum ada';
    b.addEventListener('click', () => {
      state.arch = arch;
      const scens = state.models.filter((m) => m.arch === arch && m.available).map((m) => m.scenario);
      state.scenario = scens.includes(state.scenario) ? state.scenario : (scens.includes('nccl') ? 'nccl' : scens[0] || null);
      renderModelChips();
    });
    wrap.appendChild(b);
  }

  const sWrap = $('scenarioChips');
  sWrap.innerHTML = '';
  const scens = state.models.filter((m) => m.arch === state.arch && m.scenario);
  sWrap.hidden = scens.length === 0;
  sWrap.setAttribute('role', 'radiogroup');
  sWrap.setAttribute('aria-label', 'Skenario training');
  for (const m of scens) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip';
    b.setAttribute('role', 'radio');
    b.textContent = SCEN_LABEL[m.scenario] || m.scenario;
    b.disabled = !m.available;
    b.setAttribute('aria-checked', String(state.scenario === m.scenario));
    b.addEventListener('click', () => { state.scenario = m.scenario; renderModelChips(); });
    sWrap.appendChild(b);
  }

  let note = ARCH_NOTE[state.arch];
  if (state.mode === 'browser') {
    note = 'Server lokal tidak aktif, jadi Wiener filter dijalankan langsung di browser. Jalankan python web/server.py untuk memakai model deep learning.';
  } else if (!['wave_unet', 'crn', 'dccrn'].some(archAvailable)) {
    note += ' Model deep learning aktif otomatis setelah checkpoint ada di folder checkpoints.';
  }
  $('modelNote').textContent = note;
}

/* ================= File masuk ================= */
const drop = $('drop');
$('pickBtn').addEventListener('click', () => $('fileInput').click());
$('replaceBtn').addEventListener('click', () => $('fileInput').click());
$('fileInput').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) loadFile(f); e.target.value = ''; });
['dragenter', 'dragover'].forEach((ev) => document.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('is-over'); }));
['dragleave', 'drop'].forEach((ev) => document.addEventListener(ev, (e) => {
  e.preventDefault();
  if (ev === 'dragleave' && e.relatedTarget) return;
  drop.classList.remove('is-over');
}));
document.addEventListener('drop', (e) => { const f = e.dataTransfer?.files?.[0]; if (f) loadFile(f); });

function showMsg(text, kind = 'error') {
  const m = $('msg');
  m.textContent = text;
  m.dataset.kind = kind;
  m.hidden = !text;
}

async function loadFile(file) {
  showMsg('');
  stop();
  let samples;
  try {
    samples = await decodeToMono16k(await file.arrayBuffer());
  } catch {
    showMsg('File ini tidak bisa dibuka oleh browser. Ubah ke WAV atau MP3, lalu unggah lagi.');
    return;
  }
  const dur = samples.length / SR;
  if (dur < 0.3) { showMsg('Rekaman terlalu pendek. Gunakan voice note minimal 0,3 detik.'); return; }
  if (dur > MAX_SECONDS) { showMsg('Rekaman lebih dari 5 menit. Potong menjadi beberapa bagian, lalu unggah satu per satu.'); return; }

  state.noisy = samples;
  state.clean = null;
  state.fileBase = file.name.replace(/\.[^.]+$/, '') || 'voicenote';
  state.blind.map = Math.random() < 0.5 ? [0, 1] : [1, 0];
  state.blind.revealed = false;

  $('fileName').textContent = file.name;
  $('fileSub').textContent = `${fmtTime(dur)} durasi, diubah ke 16 kHz mono`;
  $('tDur').textContent = fmtTime(dur);
  $('tCur').textContent = '0:00';
  drop.hidden = true;
  $('work').hidden = false;
  $('stats').hidden = true;
  $('lgClean').hidden = true;
  setDownload(null);
  player.setBuffers([samples]);
  setTrack(0);
  updateAbLabels();
  drawWave();
  $('spectroSec').hidden = false;
  specScale = null;
  drawSpec($('specA'), samples);
  clearSpec($('specB'));
  $('specBCap').textContent = 'Hasil akan muncul di sini';
  $('abB').disabled = true;
  applyBlind();
}

/* ================= Proses ================= */
$('runBtn').addEventListener('click', run);

async function run() {
  if (!state.noisy || state.busy) return;
  state.busy = true;
  const btn = $('runBtn');
  btn.disabled = true;
  btn.textContent = 'Memproses…';
  showMsg('');
  const model = selectedModel() || { id: 'wiener', arch: 'wiener' };
  let out, ms, label;
  try {
    if (state.mode === 'server') {
      try {
        ({ out, ms, label } = await enhanceOnServer(model));
      } catch (err) {
        if (err.kind === 'server') throw err;
        state.mode = 'browser';
        $('conn').dataset.state = 'browser';
        $('connText').textContent = 'Mode browser: hanya Wiener filter';
        showMsg('Server lokal tidak merespons, jadi audio diproses di browser dengan Wiener filter.', 'info');
        ({ out, ms, label } = await enhanceInBrowser());
        state.arch = 'wiener'; state.scenario = null;
        renderModelChips();
      }
    } else {
      ({ out, ms, label } = await enhanceInBrowser());
    }
  } catch (err) {
    showMsg(err.message || 'Proses gagal. Coba lagi atau pilih model lain.');
    btn.disabled = false; btn.textContent = 'Perjelas suara'; state.busy = false;
    return;
  }

  state.clean = out;
  state.cleanLabel = label;
  const wasPlaying = player.playing;
  const pos = player.position();
  player.setBuffers([state.noisy, out]);
  if (wasPlaying) player.play(pos); else player.offset = pos;
  $('abB').disabled = false;
  $('lgClean').hidden = state.blind.on;
  if (!state.blind.on) setTrack(1);
  updateAbLabels();
  drawWave();
  drawSpec($('specB'), out);
  $('specBCap').textContent = `Hasil (${label})`;

  const dur = state.noisy.length / SR;
  $('stats').hidden = false;
  $('sDur').textContent = fmtTime(dur);
  $('sTime').textContent = ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
  $('sRtf').textContent = (ms / 1000 / dur).toFixed(3);
  $('sModel').textContent = label;
  setDownload(encodeWav(out), `${state.fileBase}_rescued.wav`);
  btn.disabled = false;
  btn.textContent = 'Perjelas ulang';
  state.busy = false;
  applyBlind();
}

async function enhanceOnServer(model) {
  const body = encodeWav(state.noisy);
  let res;
  try {
    res = await fetch(`api/enhance?model=${encodeURIComponent(model.id)}`, {
      method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body,
    });
  } catch (e) {
    const err = new Error('network'); err.kind = 'network'; throw err;
  }
  if (!res.ok) {
    let detail = '';
    try { detail = (await res.json()).error; } catch { /* abaikan */ }
    const err = new Error(detail || `Server menolak permintaan (kode ${res.status}).`);
    err.kind = 'server';
    throw err;
  }
  const { samples } = decodeWav(await res.arrayBuffer());
  const ms = Number(res.headers.get('X-Process-Ms') || 0);
  const label = res.headers.get('X-Model-Label') || modelLabel(model);
  return { out: samples, ms, label };
}

async function enhanceInBrowser() {
  await new Promise((r) => setTimeout(r, 30)); // beri kesempatan UI menampilkan "Memproses…"
  const t0 = performance.now();
  const out = wienerEnhance(state.noisy);
  return { out, ms: performance.now() - t0, label: 'Wiener filter (browser)' };
}

function modelLabel(m) {
  return m.scenario ? `${ARCH_LABEL[m.arch]}, ${SCEN_LABEL[m.scenario]}` : ARCH_LABEL[m.arch];
}

function setDownload(blob, name) {
  const a = $('dlBtn');
  if (a.dataset.url) URL.revokeObjectURL(a.dataset.url);
  if (!blob) { a.setAttribute('aria-disabled', 'true'); a.removeAttribute('href'); delete a.dataset.url; return; }
  const url = URL.createObjectURL(blob);
  a.href = url; a.download = name; a.dataset.url = url;
  a.setAttribute('aria-disabled', 'false');
}

/* ================= Pemutar A/B ================= */
const player = {
  ctx: null, buffers: [], sources: [], gains: [], playing: false, startedAt: 0, offset: 0, track: 0,
  ensureCtx() {
    if (!this.ctx) this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    return this.ctx;
  },
  setBuffers(arrs) {
    const ctx = this.ensureCtx();
    this.stopSources();
    this.buffers = arrs.map((a) => { const b = ctx.createBuffer(1, a.length, SR); b.copyToChannel(a, 0); return b; });
    if (this.track >= this.buffers.length) this.track = 0;
    this.playing = false;
    this.offset = 0;
    syncPlayIcon();
  },
  duration() { return this.buffers[0] ? this.buffers[0].duration : 0; },
  position() {
    if (!this.playing) return this.offset;
    return Math.min(this.duration(), this.ctx.currentTime - this.startedAt);
  },
  play(from = this.offset) {
    const ctx = this.ensureCtx();
    ctx.resume();
    this.stopSources();
    if (from >= this.duration() - 0.02) from = 0;
    this.sources = []; this.gains = [];
    this.buffers.forEach((buf, i) => {
      const src = ctx.createBufferSource();
      const g = ctx.createGain();
      src.buffer = buf;
      g.gain.value = i === this.track ? 1 : 0;
      src.connect(g).connect(ctx.destination);
      src.start(0, from);
      this.sources.push(src); this.gains.push(g);
    });
    this.sources[0].onended = () => {
      if (this.playing && this.position() >= this.duration() - 0.05) { this.playing = false; this.offset = 0; syncPlayIcon(); }
    };
    this.startedAt = ctx.currentTime - from;
    this.playing = true;
    syncPlayIcon();
    tick();
  },
  pause() { this.offset = this.position(); this.stopSources(); this.playing = false; syncPlayIcon(); },
  stopSources() {
    this.sources.forEach((s) => { s.onended = null; try { s.stop(); } catch { /* sudah berhenti */ } });
    this.sources = []; this.gains = [];
  },
  setTrack(t) {
    this.track = t;
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    this.gains.forEach((g, i) => {
      g.gain.cancelScheduledValues(now);
      g.gain.setValueAtTime(g.gain.value, now);
      g.gain.linearRampToValueAtTime(i === t ? 1 : 0, now + 0.03);
    });
  },
};

function stop() { if (player.ctx) player.pause(); }

function syncPlayIcon() {
  $('icoPlay').hidden = player.playing;
  $('icoPause').hidden = !player.playing;
  $('playBtn').setAttribute('aria-label', player.playing ? 'Jeda' : 'Putar');
}

function tick() {
  if (!player.playing) { drawWave(); return; }
  $('tCur').textContent = fmtTime(player.position());
  drawWave();
  requestAnimationFrame(tick);
}

$('playBtn').addEventListener('click', () => (player.playing ? player.pause() : player.play()));

// Tombol A/B: indeks tampilan (0/1) dipetakan ke track. Mode buta mengacak pemetaannya.
document.querySelectorAll('.ab-opt').forEach((b) => b.addEventListener('click', () => {
  const display = Number(b.dataset.track);
  setTrack(state.blind.on ? state.blind.map[display] : display);
}));

function setTrack(track) {
  if (track === 1 && !state.clean) return;
  player.setTrack(track);
  const display = state.blind.on ? state.blind.map.indexOf(track) : track;
  $('abA').setAttribute('aria-checked', String(display === 0));
  $('abB').setAttribute('aria-checked', String(display === 1));
  $('abGroup').dataset.active = String(display);
  drawWave();
}

function updateAbLabels() {
  const blind = state.blind.on;
  $('abA').textContent = blind ? 'Versi 1' : 'Asli';
  $('abB').textContent = blind ? 'Versi 2' : 'Hasil';
  $('abGroup').classList.toggle('is-blind', blind);
}

document.addEventListener('keydown', (e) => {
  if (!state.noisy || e.target.closest('input, textarea, select')) return;
  if (e.code === 'Space' && !e.target.closest('button, a')) {
    e.preventDefault();
    player.playing ? player.pause() : player.play();
  } else if (e.key === 't' || e.key === 'T') {
    if (state.clean) setTrack(player.track === 0 ? 1 : 0);
  }
});

/* ================= Mode uji buta ================= */
$('blindToggle').addEventListener('change', (e) => {
  state.blind.on = e.target.checked;
  state.blind.revealed = false;
  applyBlind();
});
$('revealBtn').addEventListener('click', () => {
  state.blind.revealed = true;
  const hasilIdx = state.blind.map.indexOf(1) + 1;
  $('blindNote').firstChild.textContent = `Jawaban: Versi ${hasilIdx} adalah hasil model, Versi ${3 - hasilIdx} adalah audio asli.`;
  $('revealBtn').hidden = true;
});
function applyBlind() {
  const on = state.blind.on;
  $('blindNote').hidden = !on;
  if (on && !state.blind.revealed) {
    $('blindNote').firstChild.textContent = 'Label diganti menjadi Versi 1 dan Versi 2 dengan urutan acak. Warna gelombang dan spektrogram disembunyikan. ';
    $('revealBtn').hidden = false;
  }
  $('spectroSec').hidden = on || !state.noisy;
  $('lgClean').hidden = on || !state.clean;
  $('waveLegend').hidden = on;
  updateAbLabels();
  setTrack(player.track);
}

/* ================= Gambar gelombang ================= */
const waveCanvas = $('wave');
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function drawWave() {
  if (!state.noisy) return;
  const c = waveCanvas;
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);

  const barW = 3, gap = 2;
  const nBars = Math.max(10, Math.floor(w / (barW + gap)));
  const key = `${nBars}:${state.clean ? state.clean.length : 0}`;
  if (drawWave.key !== key) {
    drawWave.key = key;
    drawWave.envN = envelope(state.noisy, nBars);
    drawWave.envC = state.clean ? envelope(state.clean, nBars) : null;
    let m = 1e-6; drawWave.envN.forEach((v) => { if (v > m) m = v; });
    drawWave.peak = m;
  }
  const { envN, envC, peak } = drawWave;
  const mid = h / 2 + 8, maxH = h / 2 - 18;
  const noisyCol = cssVar('--noisy'), cleanCol = cssVar('--clean'), marker = cssVar('--marker');
  const showClean = envC && !state.blind.on;
  const dur = player.duration() || 1;
  const playX = (player.position() / dur) * w;

  const bar = (i, v, col, alpha) => {
    const bh = Math.max(2, Math.pow(Math.min(1, v / peak), 0.7) * maxH);
    g.globalAlpha = alpha;
    g.fillStyle = col;
    const x = i * (barW + gap);
    g.beginPath();
    g.roundRect(x, mid - bh, barW, bh * 2, 1.5);
    g.fill();
  };
  const noisyActive = player.track === 0 || !showClean;
  for (let i = 0; i < nBars; i++) {
    const played = i * (barW + gap) < playX;
    bar(i, envN[i], noisyCol, (noisyActive ? 1 : 0.45) * (played ? 1 : 0.8));
  }
  if (showClean) {
    for (let i = 0; i < nBars; i++) {
      const played = i * (barW + gap) < playX;
      bar(i, envC[i], cleanCol, (player.track === 1 ? 1 : 0.55) * (played ? 1 : 0.85));
    }
  }
  g.globalAlpha = 1;
  if (player.position() > 0 || player.playing) {
    g.fillStyle = marker;
    g.fillRect(Math.round(playX) - 1, 4, 2, h - 8);
  }
}

function seekFromEvent(e) {
  const r = waveCanvas.getBoundingClientRect();
  const frac = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
  const pos = frac * player.duration();
  if (player.playing) player.play(pos); else { player.offset = pos; $('tCur').textContent = fmtTime(pos); drawWave(); }
}
waveCanvas.addEventListener('pointerdown', seekFromEvent);
window.addEventListener('resize', () => { drawWave.key = null; drawWave(); if (state.noisy && !state.blind.on) { drawSpec($('specA'), state.noisy); if (state.clean) drawSpec($('specB'), state.clean); } });

/* ================= Spektrogram ================= */
const STOPS = [
  [0.00, [22, 26, 58]], [0.30, [52, 58, 140]], [0.55, [18, 162, 122]],
  [0.75, [155, 229, 100]], [0.90, [255, 212, 71]], [1.00, [255, 251, 234]],
];
function cmap(t) {
  for (let i = 1; i < STOPS.length; i++) {
    if (t <= STOPS[i][0]) {
      const [t0, c0] = STOPS[i - 1], [t1, c1] = STOPS[i];
      const f = (t - t0) / (t1 - t0);
      return c0.map((v, k) => Math.round(v + (c1[k] - v) * f));
    }
  }
  return STOPS[STOPS.length - 1][1];
}
let specScale = null; // skala dB disamakan dengan audio asli agar sebanding
function drawSpec(canvas, x) {
  const s = spectrogramDb(x, { maxCols: Math.max(200, Math.floor(canvas.clientWidth)) });
  if (canvas.id === 'specA' || specScale === null) specScale = s.max;
  const top = specScale, range = 75;
  const img = new ImageData(s.cols, s.bins);
  for (let c = 0; c < s.cols; c++) {
    for (let k = 0; k < s.bins; k++) {
      const t = Math.min(1, Math.max(0, (s.db[c * s.bins + k] - (top - range)) / range));
      const [r, g, b] = cmap(t);
      const p = ((s.bins - 1 - k) * s.cols + c) * 4;
      img.data[p] = r; img.data[p + 1] = g; img.data[p + 2] = b; img.data[p + 3] = 255;
    }
  }
  const off = document.createElement('canvas');
  off.width = s.cols; off.height = s.bins;
  off.getContext('2d').putImageData(img, 0, 0);
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(canvas.clientWidth * dpr);
  canvas.height = Math.round(canvas.clientHeight * dpr);
  const g = canvas.getContext('2d');
  g.imageSmoothingEnabled = true;
  g.drawImage(off, 0, 0, canvas.width, canvas.height);
}
function clearSpec(canvas) { const g = canvas.getContext('2d'); g.clearRect(0, 0, canvas.width, canvas.height); }

/* ================= Papan hasil ================= */
async function loadResults() {
  try {
    const res = await fetch('api/results', { cache: 'no-store' });
    const data = await res.json();
    renderResults(data.rows || [], data.set);
  } catch { renderResults([]); }
}
const SET_LABEL = {
  indspeech_test: 'Rata-rata pada test set INDspeech (10.000 rekaman).',
  val: 'Rata-rata pada validation set INDspeech. Angka test set muncul setelah konfigurasi akhir dievaluasi.',
  fleurs_test: 'Rata-rata pada test set FLEURS bahasa Indonesia.',
};
function renderResults(rows, set) {
  if (set && SET_LABEL[set]) $('boardSet').textContent = SET_LABEL[set];
  const body = $('boardBody');
  body.innerHTML = '';
  $('boardEmpty').hidden = rows.length > 0;
  $('boardTable').parentElement.hidden = rows.length === 0;
  if (!rows.length) return;
  const dl = rows.filter((r) => ['wave_unet', 'crn', 'dccrn'].includes(r.arch));
  const best = dl.reduce((a, r) => (!a || r.stoi > a.stoi || (r.stoi === a.stoi && r.pesq_wb > a.pesq_wb) ? r : a), null);
  const f = (v, d) => (v === null || v === undefined || Number.isNaN(v) ? '–' : Number(v).toFixed(d));
  for (const r of rows) {
    const tr = document.createElement('tr');
    if (r === best) tr.className = 'is-best';
    const params = r.params ? (r.params >= 1e6 ? `${(r.params / 1e6).toFixed(2)} jt` : `${(r.params / 1e3).toFixed(0)} rb`) : '–';
    tr.innerHTML = `<td>${r.label || ARCH_LABEL[r.arch] || r.arch}</td><td>${r.scenario ? (SCEN_LABEL[r.scenario] || r.scenario) : '–'}</td>`
      + `<td class="num">${f(r.pesq_wb, 2)}</td><td class="num">${f(r.stoi, 3)}</td><td class="num">${f(r.si_sdr, 2)}</td>`
      + `<td class="num">${params}</td><td class="num">${f(r.rtf, 3)}</td>`;
    body.appendChild(tr);
  }
}

function fmtTime(s) {
  s = Math.max(0, s);
  const m = Math.floor(s / 60), ss = Math.floor(s % 60);
  return `${m}:${String(ss).padStart(2, '0')}`;
}

checkServer();

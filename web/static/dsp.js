// VoiceNote Rescue — DSP helpers yang berjalan di browser.
// Isi: FFT radix-2, STFT/ISTFT, Wiener filter (sama dengan vnr/models/wiener.py),
// resampling ke 16 kHz mono, encode/decode WAV, dan perhitungan spektrogram.

export const SR = 16000;

/* ---------- FFT ---------- */
function fftInPlace(re, im, inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (2 * Math.PI / len) * (inverse ? 1 : -1);
    const wr = Math.cos(ang), wi = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < half; k++) {
        const ar = re[i + k + half], ai = im[i + k + half];
        const tr = ar * cr - ai * ci, ti = ar * ci + ai * cr;
        re[i + k + half] = re[i + k] - tr;
        im[i + k + half] = im[i + k] - ti;
        re[i + k] += tr;
        im[i + k] += ti;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}

function hann(n) {
  // periodic Hann, sama seperti torch.hann_window / scipy get_window('hann')
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
  return w;
}

/* ---------- STFT ---------- */
export function stft(x, nFft = 512, hop = 128) {
  const w = hann(nFft);
  const pad = nFft >> 1;
  const padded = new Float64Array(x.length + 2 * pad);
  padded.set(x, pad);
  const nFrames = 1 + Math.floor((padded.length - nFft) / hop);
  const nBins = (nFft >> 1) + 1;
  const re = new Float64Array(nFrames * nBins);
  const im = new Float64Array(nFrames * nBins);
  const fr = new Float64Array(nFft), fi = new Float64Array(nFft);
  for (let t = 0; t < nFrames; t++) {
    const off = t * hop;
    for (let i = 0; i < nFft; i++) { fr[i] = padded[off + i] * w[i]; fi[i] = 0; }
    fftInPlace(fr, fi);
    re.set(fr.subarray(0, nBins), t * nBins);
    im.set(fi.subarray(0, nBins), t * nBins);
  }
  return { re, im, nFrames, nBins, nFft, hop, length: x.length };
}

export function istft(S) {
  const { re, im, nFrames, nBins, nFft, hop, length } = S;
  const w = hann(nFft);
  const pad = nFft >> 1;
  const outLen = (nFrames - 1) * hop + nFft;
  const y = new Float64Array(outLen);
  const norm = new Float64Array(outLen);
  const fr = new Float64Array(nFft), fi = new Float64Array(nFft);
  for (let t = 0; t < nFrames; t++) {
    for (let k = 0; k < nBins; k++) { fr[k] = re[t * nBins + k]; fi[k] = im[t * nBins + k]; }
    for (let k = nBins; k < nFft; k++) { fr[k] = fr[nFft - k]; fi[k] = -fi[nFft - k]; }
    fftInPlace(fr, fi, true);
    const off = t * hop;
    for (let i = 0; i < nFft; i++) { y[off + i] += fr[i] * w[i]; norm[off + i] += w[i] * w[i]; }
  }
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const n = norm[i + pad];
    out[i] = n > 1e-8 ? y[i + pad] / n : 0;
  }
  return out;
}

/* ---------- Wiener filter (baseline) ----------
 * Estimasi PSD noise dari 15% frame dengan energi terendah (voice note biasanya
 * punya jeda), SNR a-priori dengan metode decision-directed (Ephraim–Malah),
 * gain Wiener G = xi / (1 + xi) dengan batas bawah -20 dB.
 * Parameter sama dengan vnr/models/wiener.py agar hasil web = hasil evaluasi.
 */
export function wienerEnhance(x, opts = {}) {
  const { nFft = 512, hop = 128, alpha = 0.98, gainFloor = 0.1, noiseQuantile = 0.15 } = opts;
  const S = stft(x, nFft, hop);
  const { re, im, nFrames, nBins } = S;
  const P = new Float64Array(nFrames * nBins);
  const frameEnergy = new Float64Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    let e = 0;
    for (let k = 0; k < nBins; k++) {
      const p = re[t * nBins + k] ** 2 + im[t * nBins + k] ** 2;
      P[t * nBins + k] = p; e += p;
    }
    frameEnergy[t] = e;
  }
  const order = Array.from(frameEnergy.keys()).sort((a, b) => frameEnergy[a] - frameEnergy[b]);
  const nNoise = Math.max(1, Math.round(noiseQuantile * nFrames));
  const noise = new Float64Array(nBins);
  for (let j = 0; j < nNoise; j++) {
    const t = order[j];
    for (let k = 0; k < nBins; k++) noise[k] += P[t * nBins + k];
  }
  for (let k = 0; k < nBins; k++) noise[k] = noise[k] / nNoise + 1e-10;

  const prevClean = new Float64Array(nBins);
  for (let t = 0; t < nFrames; t++) {
    for (let k = 0; k < nBins; k++) {
      const idx = t * nBins + k;
      const post = P[idx] / noise[k];
      const ml = Math.max(post - 1, 0);
      const xi = t === 0 ? ml : alpha * (prevClean[k] / noise[k]) + (1 - alpha) * ml;
      const g = Math.max(xi / (1 + xi), gainFloor);
      re[idx] *= g; im[idx] *= g;
      prevClean[k] = g * g * P[idx];
    }
  }
  return istft(S);
}

/* ---------- Decode file apa pun → Float32Array 16 kHz mono ---------- */
export async function decodeToMono16k(arrayBuffer) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  let decoded;
  try {
    decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
  } finally {
    ctx.close();
  }
  const length = Math.max(1, Math.ceil(decoded.duration * SR));
  const off = new OfflineAudioContext(1, length, SR);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start();
  const rendered = await off.startRendering();
  return rendered.getChannelData(0).slice();
}

/* ---------- WAV ---------- */
export function encodeWav(samples, sampleRate = SR) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); str(8, 'WAVE');
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, 'data'); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: 'audio/wav' });
}

export function decodeWav(arrayBuffer) {
  const v = new DataView(arrayBuffer);
  const tag = (o) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));
  if (tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('Respons server bukan file WAV.');
  let off = 12, fmt = null;
  while (off + 8 <= v.byteLength) {
    const id = tag(off), size = v.getUint32(off + 4, true);
    if (id === 'fmt ') {
      fmt = { format: v.getUint16(off + 8, true), channels: v.getUint16(off + 10, true),
              rate: v.getUint32(off + 12, true), bits: v.getUint16(off + 22, true) };
    } else if (id === 'data' && fmt) {
      const n = Math.floor(size / (fmt.bits / 8) / fmt.channels);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const p = off + 8 + i * fmt.channels * (fmt.bits / 8);
        out[i] = fmt.bits === 16 ? v.getInt16(p, true) / 32768 : v.getFloat32(p, true);
      }
      return { samples: out, sampleRate: fmt.rate };
    }
    off += 8 + size + (size & 1);
  }
  throw new Error('Chunk data WAV tidak ditemukan.');
}

/* ---------- Spektrogram (dB) untuk tampilan ---------- */
export function spectrogramDb(x, { nFft = 512, hop = 160, maxCols = 900 } = {}) {
  const S = stft(x, nFft, hop);
  const { re, im, nFrames, nBins } = S;
  const group = Math.max(1, Math.ceil(nFrames / maxCols));
  const cols = Math.ceil(nFrames / group);
  const db = new Float32Array(cols * nBins).fill(-200);
  let max = -200;
  for (let t = 0; t < nFrames; t++) {
    const c = Math.floor(t / group);
    for (let k = 0; k < nBins; k++) {
      const p = re[t * nBins + k] ** 2 + im[t * nBins + k] ** 2;
      const d = 10 * Math.log10(p + 1e-12);
      const i = c * nBins + k;
      if (d > db[i]) db[i] = d;
      if (d > max) max = d;
    }
  }
  return { db, cols, bins: nBins, max };
}

/* ---------- Envelope untuk gelombang ---------- */
export function envelope(x, nBars) {
  const out = new Float32Array(nBars);
  const step = x.length / nBars;
  for (let b = 0; b < nBars; b++) {
    const s = Math.floor(b * step), e = Math.max(s + 1, Math.floor((b + 1) * step));
    let sum = 0;
    for (let i = s; i < e && i < x.length; i++) sum += x[i] * x[i];
    out[b] = Math.sqrt(sum / (e - s));
  }
  return out;
}

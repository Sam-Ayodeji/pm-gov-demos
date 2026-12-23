// Signal processing used by Demonstrations 2 and 3. Mirrors the Python in codebook/.

/** Complex FFT, length a power of two, in place. inv = true gives the scaled inverse. */
export function fft(re, im, inv) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let L = 2; L <= n; L <<= 1) {
    const a = (inv ? 2 : -2) * Math.PI / L, wr = Math.cos(a), wi = Math.sin(a), h = L >> 1;
    for (let i = 0; i < n; i += L) {
      let cr = 1, ci = 0;
      for (let k = 0; k < h; k++) {
        const p = i + k, q = p + h, xr = re[q] * cr - im[q] * ci, xi = re[q] * ci + im[q] * cr;
        re[q] = re[p] - xr; im[q] = im[p] - xi; re[p] += xr; im[p] += xi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
  if (inv) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}
export function rfft(x) {
  const re = Float64Array.from(x), im = new Float64Array(x.length); fft(re, im);
  const h = x.length / 2 + 1; return { re: re.slice(0, h), im: im.slice(0, h) };
}
export function irfft(re, im, n) {
  const R = new Float64Array(n), I = new Float64Array(n), h = n / 2;
  for (let i = 0; i <= h; i++) { R[i] = re[i]; I[i] = i === 0 || i === h ? 0 : im[i]; }
  for (let i = 1; i < h; i++) { R[n - i] = R[i]; I[n - i] = -I[i]; }
  fft(R, I, true); return R;
}
export function magnitude(x) { const f = rfft(x); return Array.from(f.re, (r, i) => Math.hypot(r, f.im[i])); }

/** Squared-envelope spectrum of a band-passed record (demo2.squared_envelope_spectrum). */
export function envelopeSpectrum(x, fs, band) {
  const n = x.length; let m = 0; for (const v of x) m += v; m /= n;
  const re = Float64Array.from(x, v => v - m), im = new Float64Array(n); fft(re, im);
  for (let i = 0; i < n; i++) {
    const f = (i < n / 2 ? i : i - n) * fs / n;                 // numpy fftfreq convention
    const keep = f >= 0 && f >= band[0] && f <= band[1];
    if (keep) { re[i] *= 2; im[i] *= 2; } else re[i] = im[i] = 0;
  }
  fft(re, im, true);
  const env = Float64Array.from(re, (r, i) => r * r + im[i] * im[i]);
  let e = 0; for (const v of env) e += v; e /= n;
  const s = magnitude(env.map(v => v - e)).map(v => v / n);
  return { f: s.map((_, i) => i * fs / n), s };
}
/** Coarse kurtogram: the band whose envelope is most impulsive (demo2.select_resonance_band). */
export function resonanceBand(x, fs, nBands = 8, lo = 1000, hi = 6000) {
  const n = x.length; let m = 0; for (const v of x) m += v; m /= n;
  const R = Float64Array.from(x, v => v - m), I = new Float64Array(n); fft(R, I);
  hi = Math.min(hi, fs / 2 - 1); let best = null, bk = -Infinity;
  for (let b = 0; b < nBands; b++) {
    const a = lo + (hi - lo) * b / nBands, z = lo + (hi - lo) * (b + 1) / nBands;
    const re = new Float64Array(n), im = new Float64Array(n);
    for (let i = 0; i < n / 2; i++) { const f = i * fs / n; if (f >= a && f <= z) { re[i] = 2 * R[i]; im[i] = 2 * I[i]; } }
    fft(re, im, true);
    const e = Float64Array.from(re, (r, i) => Math.hypot(r, im[i]));
    let mu = 0; for (const v of e) mu += v; mu /= n;
    let v2 = 0, v4 = 0; for (const v of e) { const d = (v - mu) ** 2; v2 += d; v4 += d * d; }
    const k = (v4 / n) / ((v2 / n) ** 2 || 1);
    if (isFinite(k) && k > bk) { bk = k; best = [a, z]; }
  }
  return { band: best, kurtosis: bk };
}
/** Characteristic frequencies of the SKF 6205 drive-end bearing, from its geometry. */
export function bearingFrequencies(rpm, n = 9, d = .3126, D = 1.537) {
  const fr = rpm / 60, r = d / D, bsf = D / (2 * d) * fr * (1 - r * r);
  return { shaft: fr, BPFO: n / 2 * fr * (1 - r), BPFI: n / 2 * fr * (1 + r), BSF: bsf, BDF: 2 * bsf, FTF: fr / 2 * (1 - r) };
}

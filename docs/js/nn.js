// Inference for the trained models, in plain JavaScript. No framework: every weight comes
// from the Keras / scikit-learn model the codebook trained, and tests/parity.mjs checks
// these functions against the Python outputs.

export function f32(b64) {
  const s = atob(b64), n = s.length, u = new Uint8Array(n);
  for (let i = 0; i < n; i++) u[i] = s.charCodeAt(i);
  return new Float32Array(u.buffer);
}
export function u16(b64) {
  const s = atob(b64), n = s.length, u = new Uint8Array(n);
  for (let i = 0; i < n; i++) u[i] = s.charCodeAt(i);
  return new Uint16Array(u.buffer);
}
const sig = x => 1 / (1 + Math.exp(-x));

/** Small seeded generator (mulberry32), so every "random" result can be reproduced. */
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------------ dense and LSTM
export function dense(x, w, b, nOut, relu) {
  const nIn = x.length, out = new Float32Array(nOut);
  for (let o = 0; o < nOut; o++) {
    let s = b[o];
    for (let i = 0; i < nIn; i++) s += x[i] * w[i * nOut + o];
    out[o] = relu && s < 0 ? 0 : s;
  }
  return out;
}

/** Keras LSTM: gate order i, f, c, o; kernels stored [in, 4u] and [u, 4u]. */
export function lstm(seq, steps, nIn, L, returnSeq) {
  const u = L.units, { W, U, b } = L, G = 4 * u;
  let h = new Float32Array(u), c = new Float32Array(u);
  const z = new Float32Array(G), all = returnSeq ? new Float32Array(steps * u) : null;
  for (let t = 0; t < steps; t++) {
    z.set(b);
    for (let i = 0; i < nIn; i++) {
      const v = seq[t * nIn + i];
      if (v !== 0) for (let g = 0, k = i * G; g < G; g++) z[g] += v * W[k + g];
    }
    for (let i = 0; i < u; i++) {
      const v = h[i];
      if (v !== 0) for (let g = 0, k = i * G; g < G; g++) z[g] += v * U[k + g];
    }
    for (let j = 0; j < u; j++) {
      c[j] = sig(z[u + j]) * c[j] + sig(z[j]) * Math.tanh(z[2 * u + j]);
      h[j] = sig(z[3 * u + j]) * Math.tanh(c[j]);
    }
    if (all) all.set(h, t * u);
  }
  return all || h;
}

export class RulModel {
  constructor(m) {
    this.m = m; this.seqLen = m.sequence_length; this.clip = m.rul_clip;
    const L = l => ({ units: l.units, W: f32(l.W), U: f32(l.U), b: f32(l.b) });
    this.l1 = L(m.lstm1); this.l2 = L(m.lstm2);
    this.d1 = { w: f32(m.dense1.w), b: f32(m.dense1.b), n: m.dense1.n };
    this.d2 = { w: f32(m.dense2.w), b: f32(m.dense2.b), n: 1 };
    this.nIn = m.features.length;
  }
  /** x: scaled window, seqLen x nIn. With `drop`, both dropout layers stay active. */
  predict(x, drop) {
    const T = this.seqLen;
    let a = lstm(x, T, this.nIn, this.l1, true);
    if (drop) a = dropout(a, this.m.dropout, drop);
    let h = lstm(a, T, this.l1.units, this.l2, false);
    if (drop) h = dropout(h, this.m.dropout, drop);
    h = dense(h, this.d1.w, this.d1.b, this.d1.n, true);
    const y = dense(h, this.d2.w, this.d2.b, 1, false)[0];
    return Math.min(this.clip, Math.max(0, y));
  }
  /** 80% interval by Monte Carlo dropout, as in demo1.mc_dropout_predict. */
  interval(x, passes = 50, seed = 42) {
    const r = rng(seed), d = [];
    for (let i = 0; i < passes; i++) d.push(this.predict(x, r));
    d.sort((p, q) => p - q);
    return { lo: quantile(d, .1), hi: quantile(d, .9), mean: d.reduce((s, v) => s + v, 0) / passes };
  }
}
function dropout(a, p, r) {
  const o = new Float32Array(a.length), k = 1 / (1 - p);
  for (let i = 0; i < a.length; i++) o[i] = r() < p ? 0 : a[i] * k;
  return o;
}
export function quantile(sorted, q) {
  const p = (sorted.length - 1) * q, i = Math.floor(p), f = p - i;
  return i + 1 < sorted.length ? sorted[i] * (1 - f) + sorted[i + 1] * f : sorted[i];
}

// ------------------------------------------------------------------------ 1-D CNN
/** Conv1D 'same' + ReLU. x is [len, nIn], kernel stored [k, nIn, nOut]. */
function conv(x, len, L) {
  const { k, stride, nIn, nOut, w, b } = L;
  const out = Math.ceil(len / stride), pad = Math.max((out - 1) * stride + k - len, 0) >> 1;
  const y = new Float32Array(out * nOut);
  for (let t = 0; t < out; t++) {
    const base = t * nOut, s = t * stride - pad;
    for (let o = 0; o < nOut; o++) y[base + o] = b[o];
    for (let j = 0; j < k; j++) {
      const p = s + j; if (p < 0 || p >= len) continue;
      for (let i = 0; i < nIn; i++) {
        const v = x[p * nIn + i]; if (v === 0) continue;
        const q = (j * nIn + i) * nOut;
        for (let o = 0; o < nOut; o++) y[base + o] += v * w[q + o];
      }
    }
    for (let o = 0; o < nOut; o++) if (y[base + o] < 0) y[base + o] = 0;
  }
  return y;
}
/** Inference-time batch normalisation reduces to y = x * scale + shift. */
function bn(x, n, scale, shift) {
  for (let i = 0; i < x.length; i++) x[i] = x[i] * scale[i % n] + shift[i % n];
  return x;
}
function pool2(x, n) {
  const len = x.length / n >> 1, y = new Float32Array(len * n);
  for (let t = 0; t < len; t++) for (let o = 0; o < n; o++)
    y[t * n + o] = Math.max(x[2 * t * n + o], x[(2 * t + 1) * n + o]);
  return y;
}
export function softmax(z) {
  const m = Math.max(...z), e = Array.from(z, v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}
export class BearingCnn {
  constructor(m) {
    this.classes = m.classes;
    this.conv = m.conv.map(c => ({ ...c, w: f32(c.w), b: f32(c.b), scale: f32(c.scale), shift: f32(c.shift) }));
    this.d = m.dense.map(d => ({ n: d.n, w: f32(d.w), b: f32(d.b) }));
  }
  /** raw: one 1,024-sample window. It is z-scored here, exactly as in training. */
  predict(raw) {
    let x = zscore(raw), len = x.length;
    this.conv.forEach((c, i) => {
      x = bn(conv(x, len, c), c.nOut, c.scale, c.shift); len = x.length / c.nOut;
      if (i < 2) { x = pool2(x, c.nOut); len = x.length / c.nOut; }
    });
    const n = this.conv[2].nOut, g = new Float32Array(n);
    for (let i = 0; i < x.length; i++) g[i % n] += x[i] / len;
    return softmax(dense(dense(g, this.d[0].w, this.d[0].b, this.d[0].n, true), this.d[1].w, this.d[1].b, this.d[1].n, false));
  }
}
export function zscore(x) {
  let m = 0, v = 0; for (const a of x) m += a; m /= x.length;
  for (const a of x) v += (a - m) ** 2;
  const s = Math.sqrt(v / x.length) || 1;
  return Float32Array.from(x, a => (a - m) / s);
}

// ------------------------------------------------------------------ random forest
/** Trees are flattened: feature 65535 marks a leaf; `right` is the right child, the left
 *  child is always the next node; leaf class shares sit in `leaf`, in leaf order. */
export class Forest {
  constructor(m) {
    this.classes = m.classes; this.k = m.classes.length;
    this.root = m.roots; this.feat = u16(m.feature); this.thr = f32(m.threshold);
    this.right = u16(m.right); this.leaf = u16(m.leaf);
    this.leafId = new Int32Array(this.feat.length);
    for (let i = 0, n = 0; i < this.feat.length; i++) if (this.feat[i] === 65535) this.leafId[i] = n++;
  }
  predict(x) {
    const p = new Float64Array(this.k);
    for (const r of this.root) {
      let i = r;
      while (this.feat[i] !== 65535) i = x[this.feat[i]] <= this.thr[i] ? i + 1 : r + this.right[i];
      const q = this.leafId[i] * this.k;
      for (let c = 0; c < this.k; c++) p[c] += this.leaf[q + c] / 65535;
    }
    const s = p.reduce((a, b) => a + b, 0);
    return Array.from(p, v => v / s);
  }
}

// PM-GOV rules used on every page. The numbers are the book's: Figure 4.2 (tier criteria),
// Figure 4.3 (escalation matrix), Section 7.6 (PSI trigger), Section 8.4 (operating point).

export const TIERS = {
  1: { name: 'Safety-Critical', p: .01, window: '72 hours', action: 'Immediate high-priority work order, spare parts check, technician alert',
    human: 'Senior engineer review and physical inspection', authority: 'Plant Director or Site Safety Officer', response: 'Acknowledge immediately, respond within 1 hour' },
  2: { name: 'Production-Critical', p: .02, window: '7 days', action: 'Planned work order, parts pre-ordered, maintenance window scheduled',
    human: 'Maintenance supervisor acknowledges and confirms the plan', authority: 'Maintenance Manager', response: '24 hours' },
  3: { name: 'Operations-Important', p: .10, window: '30 days', action: 'Advisory work order in the next maintenance cycle queue',
    human: 'Technician review, inspection at the next scheduled visit', authority: 'Maintenance Lead', response: '72 hours' },
  4: { name: 'Non-Critical', p: .25, window: '90 days', action: 'Log entry in the periodic review queue',
    human: 'Annual review', authority: 'Maintenance Coordinator', response: 'Next scheduled cycle' }
};
export const PSI_TRIGGER = 0.20, RUL_ALERT = 30, NOMINAL = 0.80;

/** Population stability index on quantile bins of the reference (demo1). Values outside the
 *  reference range fall outside every bin, as in numpy.histogram; `outside` reports them. */
export function psi(ref, cur, bins = 10) {
  const s = Float64Array.from(ref).sort(), q = [];
  for (let i = 0; i <= bins; i++) {
    const p = (s.length - 1) * i / bins, k = Math.floor(p), f = p - k;
    const v = k + 1 < s.length ? s[k] + (s[k + 1] - s[k]) * f : s[k];
    if (!q.length || v !== q[q.length - 1]) q.push(v);
  }
  if (q.length < 3) return { psi: 0, outside: 0 };
  const hist = a => {
    const h = new Array(q.length - 1).fill(0); let out = 0;
    for (const v of a) {
      if (v < q[0] || v > q[q.length - 1]) { out++; continue; }
      let i = 0; while (i < h.length - 1 && v >= q[i + 1]) i++; h[i]++;
    }
    return { h, out };
  };
  const r = hist(ref), c = hist(cur), sr = r.h.reduce((a, b) => a + b, 0) || 1, sc = c.h.reduce((a, b) => a + b, 0) || 1;
  let t = 0;
  r.h.forEach((v, i) => { const a = Math.max(v / sr, 1e-6), b = Math.max(c.h[i] / sc, 1e-6); t += (b - a) * Math.log(b / a); });
  return { psi: t, outside: c.out / cur.length };
}

/** Regression metrics as in demo1.regression_metrics. */
export function rulMetrics(y, p) {
  let se = 0, late = 0, nasa = 0;
  y.forEach((t, i) => { const d = p[i] - t; se += d * d; if (d > 0) late++; nasa += d < 0 ? Math.exp(-d / 13) - 1 : Math.exp(d / 10) - 1; });
  return { rmse: Math.sqrt(se / y.length), late: late / y.length, nasa };
}

/** Spearman rank correlation with average ranks for ties (demo3.spearman). */
export function spearman(a, b) {
  const rank = x => {
    const o = x.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]), r = new Array(x.length);
    for (let i = 0; i < o.length;) {
      let j = i; while (j + 1 < o.length && o[j + 1][0] === o[i][0]) j++;
      for (let k = i; k <= j; k++) r[o[k][1]] = (i + j) / 2 + 1; i = j + 1;
    }
    return r;
  };
  const p = rank(a), q = rank(b), m = (p.length + 1) / 2;
  let n = 0, u = 0, v = 0;
  p.forEach((x, i) => { n += (x - m) * (q[i] - m); u += (x - m) ** 2; v += (q[i] - m) ** 2; });
  return u && v ? n / Math.sqrt(u * v) : 0;
}
export function concordance(shap, lime, threshold, k = 5) {
  const A = shap.map(Math.abs), B = lime.map(Math.abs);
  const top = x => x.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]).slice(-k).map(p => p[1]);
  const s = top(A), l = top(B), all = [...new Set([...s, ...l])].filter(i => shap[i] && lime[i]);
  const rho = spearman(A, B), overlap = s.filter(i => l.includes(i)).length / k;
  const sign = all.length ? all.filter(i => Math.sign(shap[i]) === Math.sign(lime[i])).length / all.length : 0;
  return { rho, overlap, sign, concordant: rho >= threshold && sign >= .6 };
}

/** Expected annual cost at one threshold (demo5.expected_cost), averaged over seeds. */
export function confusionAt(y, score, t) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (let i = 0; i < y.length; i++) { const a = score[i] >= t; if (y[i]) a ? tp++ : fn++; else a ? fp++ : tn++; }
  return { tp, fp, fn, tn };
}

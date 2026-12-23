// Demonstration 5: what damaged training data does. The models were fitted in Python; every
// score they gave is in quality.json, so thresholds and costs are recomputed here.
import { $, load, figs, num, pct, money, Chart } from './ui.js';
import { u16 } from './nn.js';

let D, L, yv, yt, grid;
export async function ready() {
  if (D) return; D = await load('quality.json');
  const Z = Math.log((1 - D.eps) / D.eps);
  const dec = b => Float32Array.from(u16(b), v => 1 / (1 + Math.exp(-(v / 65535 * 2 * Z - Z))));
  const bits = s => Uint8Array.from(s, c => c === '1');
  yv = bits(D.y_val); yt = bits(D.y_test);
  L = D.levels.map(l => ({ ...l, get v() { return this._v ??= dec(this.val); }, get t() { return this._t ??= dec(this.test); } }));
  // demo5.choose_threshold's grid, extended below 0.001 only for drawing
  grid = [...new Set([...Array(200)].map((_, i) => +(.001 + i * .199 / 199).toFixed(6)).concat([...Array(76)].map((_, i) => +(.2 + i * .01).toFixed(6))))];
}
export const api = { get D() { return D; }, get L() { return L; } };
/** Counts at threshold t for one seed's slice. */
function counts(y, p, n, s, t) { let fn = 0, fp = 0, tp = 0; for (let i = s * n; i < (s + 1) * n; i++) { const a = p[i] >= t; if (y[i]) a ? tp++ : fn++; else if (a) fp++; } return { fn, fp, tp }; }
/** Evaluate a level: threshold per seed (cheapest on validation, or fixed), scored on test. */
export function evaluate(l, cfn, cfp, fixed) {
  let c = 0, r = 0, pr = 0, th = 0, FN = 0, FP = 0, TP = 0;
  const G = fixed == null ? [...grid, cfp / (cfp + cfn)].sort((a, b) => a - b) : null;
  for (let s = 0; s < D.seeds; s++) {
    let t = fixed;
    if (G) { let b = Infinity; const sc = sorted(l, s); for (const g of G) { const k = sc.at(g), v = k.fn * cfn + k.fp * cfp; if (v < b) { b = v; t = g; } } }
    const k = counts(yt, l.t, D.n_test, s, t), f = D.per_year / D.n_test;
    c += (k.fn * cfn + k.fp * cfp) * f; r += k.tp / (k.tp + k.fn); pr += k.tp + k.fp ? k.tp / (k.tp + k.fp) : 0; th += t; FN += k.fn * f; FP += k.fp * f; TP += k.tp * f;
  }
  const n = D.seeds; return { cost: c / n, recall: r / n, precision: pr / n, threshold: th / n, fn: FN / n, fp: FP / n, tp: TP / n };
}
/** Sorted validation scores for one seed, so thousands of thresholds stay instant. */
function sorted(l, s) {
  l._s ??= []; if (l._s[s]) return l._s[s];
  const P = [], N = []; for (let i = s * D.n_val; i < (s + 1) * D.n_val; i++) (yv[i] ? P : N).push(l.v[i]);
  P.sort((a, b) => a - b); N.sort((a, b) => a - b);
  const below = (a, t) => { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; a[m] < t ? lo = m + 1 : hi = m; } return lo; };
  return l._s[s] = { at: t => ({ fn: below(P, t), fp: N.length - below(N, t) }) };
}
const KIND = { missing_class_dependent: ['Failure records lost', v => pct(v) + ' of rows'], missing_random: ['Rows lost at random', v => pct(v) + ' of rows'], noise: ['Sensor noise', v => v + ' dB SNR'],
  label_transfer: ['Labels on the wrong record', v => pct(v) + ' of failure labels'], label_flip: ['Labels flipped at random', v => pct(v) + ' of failure labels'], combined: ['All three together', v => 'level ' + v] };
const S = { kind: 'missing_class_dependent', i: 1, fn: 0, fp: 0, th: null }; let curve, sev;
const of = k => L.filter(l => l.kind === k);

export async function open(el) {
  await ready(); S.fn = D.cost_fn; S.fp = D.cost_fp;
  const c = L[0], a = of('missing_class_dependent')[1], b = of('missing_random')[1];
  el.innerHTML = `<div class="top"><h1>Lose the failure records and the model finds ${pct(a.recall)} of failures, down from ${pct(c.recall)}</h1>
  <p class="read">Remove 10% of the training rows at random and nothing much happens: the model still finds ${pct(b.recall)}. Let the same 10% include four in five of the failure records, and it misses about half of the failures. The modelled cost goes from ${money(c.annual_cost)} to ${money(a.annual_cost)} a year.</p></div>
  <div class="bench"><form class="ctl" id="dq-form">
    <label for="dq-k" style="display:block">Damage to the training data<select id="dq-k" style="margin-top:6px">${Object.entries(KIND).map(([k, v]) => `<option value="${k}">${v[0]}</option>`).join('')}</select></label>
    <div><label for="dq-i">Severity <output id="dq-io"></output></label><input type="range" id="dq-i" min="0"></div>
    <div><label for="dq-fn">Cost of a missed failure <output id="dq-fno"></output></label><input type="range" id="dq-fn" min="10000" max="300000" step="5000"></div>
    <div><label for="dq-fp">Cost of a false alarm <output id="dq-fpo"></output></label><input type="range" id="dq-fp" min="200" max="12000" step="200"></div>
    <div><label for="dq-t">Alert threshold <output id="dq-to"></output></label><input type="range" id="dq-t" min="-3" max="-0.03" step="0.01" value="-1.7"><button type="button" id="dq-a" style="margin-top:6px;width:100%">Use the cheapest threshold</button></div></form>
  <div class="stage"><div id="dq-f"></div>
    <figure><h3>Failures found as the damage grows</h3><p class="note">Share of real failures caught, mean of ${D.seeds} runs. Shaded: 95% confidence interval. These points use the book’s costs. <span id="dq-n"></span></p><div id="dq-s"></div></figure>
    <figure><h3>Cost of every possible threshold</h3><p class="note">Modelled annual cost on test data. Dots mark the thresholds in use. The scale is logarithmic because the cheapest thresholds are small.</p><div id="dq-c"></div></figure>
  </div></div>
  <div class="gov"><div><h2>What governance takes from this</h2><p class="read">Ask which records are missing, not only how many. With a missed failure costing 50 times a false alarm, the cheapest threshold is far below the default of 50%, so the cost ratio has to be approved before the threshold is set (Section 8.4).</p></div>
  <div><h2>What it does not show</h2><p class="read">Flipping labels at random did not raise the share of failures found on this data, although an earlier draft of the book expected it to. The severity levels are choices made in the script, so this does not validate the Data Audit score.</p></div>
  <div><h2>Data and code</h2><p class="read">AI4I 2020, CC BY 4.0: ${num(D.records)} synthetic records, ${D.failures} failures. Costs are the book’s illustration, not measurements. Chapter 7, Section 7.7 and Appendix E. <span data-code="demo5_data_quality.py"></span></p></div></div>`;
  curve = new Chart($('#dq-c'), () => {
    const l = cur(), T = [...Array(60)].map((_, i) => 10 ** (-3 + i * 2.98 / 59)), f = q => T.map(t => [t, evaluate(q, S.fn, S.fp, t).cost / 1e6]), A = f(L[0]), B = f(l), A0 = evaluate(L[0], S.fn, S.fp, S.th), B0 = evaluate(l, S.fn, S.fp, S.th);
    const top = Math.max(...A.map(p => p[1]), ...B.map(p => p[1])) * 1.05, X = v => Math.max(.001, v);
    return { h: 320, left: 58, x: [.001, 1], y: [0, top], logx: true, xt: [.001, .01, .1, 1], fx: v => +(v * 100).toPrecision(3) + '%', fy: v => '$' + num(v) + 'M', xl: 'Alert when the predicted failure probability is at least', alt: 'Cost by threshold',
      draw: c => { c.line(A, 'var(--blue)', 2.5); c.line(B, 'var(--rust)', 2.5); c.dot(X(A0.threshold), A0.cost / 1e6, 'var(--blue)', 6); c.dot(X(B0.threshold), B0.cost / 1e6, 'var(--rust)', 6);
        c.text(c.X(.0011), c.m.t + 12, 'Damaged data'); c.text(c.X(.0011), c.m.t + 32, 'Clean data'); c.raw(`<circle cx="${c.X(.0011) + 92}" cy="${c.m.t + 7}" r="5" fill="var(--rust)"/><circle cx="${c.X(.0011) + 92}" cy="${c.m.t + 27}" r="5" fill="var(--blue)"/>`); },
      hover: v => { let i = 0; T.forEach((t, j) => { if (Math.abs(Math.log(t / v)) < Math.abs(Math.log(T[i] / v))) i = j; }); return { x: T[i], html: `At ${pct(T[i], 1)}<br>Clean ${money(A[i][1] * 1e6)}<br>Damaged ${money(B[i][1] * 1e6)}` }; } };
  });
  sev = new Chart($('#dq-s'), () => { const l = of(S.kind), P = l.map((q, i) => [i + 1, q.recall, q.recall_ci95]), base = L[0].recall, f = KIND[S.kind][1];
    return { h: 260, left: 52, right: 26, x: [0, l.length], y: [0, 1], xt: [0, ...P.map(p => p[0])], fx: v => v ? f(l[v - 1].value).split(' of ')[0].replace(' SNR', '') : 'Clean', fy: v => pct(v), xl: KIND[S.kind][0] + (S.kind === 'combined' ? ', labelled with audit scores' : S.kind.startsWith('missing') ? ', share of training rows' : S.kind === 'noise' ? ', signal-to-noise ratio' : ', share of failure labels'), alt: 'Recall by severity',
      draw: c => { const Q = [[0, base, L[0].recall_ci95], ...P]; c.band(Q.map(p => [p[0], Math.min(1, p[1] + p[2]), p[1] - p[2]]), 'var(--rust)'); c.line(Q.map(p => [p[0], p[1]]), 'var(--rust)', 2.5); c.hz(base, 'var(--blue)'); c.text(c.W - c.m.r, c.Y(base) - 8, `Clean data, ${pct(base)}`, 'end'); Q.forEach(p => c.dot(p[0], p[1], 'var(--rust)', p[0] === S.i + 1 ? 8 : 4.5, p[0] === S.i + 1 ? 'style="stroke:var(--ink)"' : '')); },
      hover: v => { const i = Math.max(0, Math.min(l.length, Math.round(v))), q = i ? l[i - 1] : L[0]; return { x: i, y: q.recall, html: `${q.name}<br>Found ${pct(q.recall, 1)} ± ${pct(q.recall_ci95, 1)}` }; },
      click: v => { const i = Math.round(v); if (i >= 1) { S.i = Math.min(l.length, i) - 1; $('#dq-i').value = S.i; paint(); } } }; });
  $('#dq-form').onsubmit = e => e.preventDefault();
  $('#dq-k').value = S.kind; $('#dq-fn').value = S.fn; $('#dq-fp').value = S.fp;
  $('#dq-k').onchange = e => { S.kind = e.target.value; S.i = Math.min(1, of(S.kind).length - 1); range(); paint(); };
  $('#dq-i').oninput = e => { S.i = +e.target.value; paint(); };
  $('#dq-fn').oninput = e => { S.fn = +e.target.value; paint(); }; $('#dq-fp').oninput = e => { S.fp = +e.target.value; paint(); };
  $('#dq-t').oninput = e => { S.th = 10 ** +e.target.value; paint(); }; $('#dq-a').onclick = () => { S.th = null; paint(); };
  range(); paint();
}
const cur = () => of(S.kind)[S.i];
function range() { $('#dq-i').max = of(S.kind).length - 1; $('#dq-i').value = S.i; }
function paint() {
  const l = cur(), a = evaluate(L[0], S.fn, S.fp, S.th), b = evaluate(l, S.fn, S.fp, S.th);
  $('#dq-io').textContent = KIND[S.kind][1](l.value); $('#dq-fno').textContent = '$' + num(S.fn); $('#dq-fpo').textContent = '$' + num(S.fp);
  $('#dq-to').textContent = S.th == null ? `${pct(b.threshold, 1)}, cheapest` : pct(S.th, 1); if (S.th == null) $('#dq-t').value = Math.log10(Math.max(.001, b.threshold)); $('#dq-a').disabled = S.th == null;
  $('#dq-f').innerHTML = figs([[pct(b.recall), `of failures found, ${pct(a.recall)} on clean data`], [num(b.fn), `missed a year, ${num(a.fn)} on clean data`], [num(b.fp), `false alarms a year, ${num(a.fp)} on clean data`], [money(b.cost), `modelled cost a year, ${money(a.cost)} on clean data`]]);
  $('#dq-n').textContent = S.kind === 'missing_class_dependent' ? 'The line flattens because the study never removes more than 80% of the failure records, and 10% of rows already reaches that.' : '';
  curve.draw(); sev.draw();
}

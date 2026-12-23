// Does the browser code give the same answers as the Python that trained the models?
//   node tests/parity.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const docs = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'docs');
const fake = () => ({ removeAttribute() {}, querySelector: fake });
globalThis.document = fake(); globalThis.location = { protocol: 'http:' };
globalThis.fetch = async p => new Response(fs.readFileSync(path.join(docs, p)));
const js = f => import(path.join(docs, 'js', f));
let failed = 0;
const check = (name, got, limit) => { const ok = got <= limit; if (!ok) failed++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${got.toPrecision(3)} (limit ${limit})`); };
const max = a => a.reduce((x, y) => Math.max(x, y), 0);
const G = await js('gov.js');

// 1. LSTM. Keras's CPU kernels approximate tanh and sigmoid, hence cycles, not 1e-6.
const R = await js('rul.js'); await R.ready();
{ const D = R.api.D, p = R.fleet(-1, 0), y = D.cycles.map((n, i) => R.truthAt(i, n)), m = G.rulMetrics(y, p);
  check('1 LSTM, worst of 100 engines (cycles)', max(p.map((v, i) => Math.abs(v - D.python_prediction[i]))), .06);
  check('1 fleet RMSE (cycles)', Math.abs(m.rmse - D.test_metrics.rmse), .005);
  check('1 late-prediction rate', Math.abs(m.late - D.test_metrics.late_prediction_rate), 1e-9);
  const s = D.model.features.indexOf(D.drift.sensor), g = D.drift.terminal_gain;
  check('1 drift scenario, PSI', Math.abs(R.drift(s, g).psi - D.drift.input_distribution_psi), 1e-3);
  check('1 drift scenario, RMSE', Math.abs(G.rulMetrics(y, R.fleet(s, g)).rmse - D.drift.drifted.rmse), .005); }

// 2. CNN, on all 15 windows of every held-out recording.
const B = await js('bearing.js'); await B.ready();
{ const { D, M, sig } = B.api; let e = 0, flips = 0;
  D.recordings.forEach((r, i) => r.python_proba.forEach((q, w) => { const p = M.predict(sig[i].slice(w * 512, w * 512 + 1024)); e = Math.max(e, max(p.map((v, k) => Math.abs(v - q[k])))); if (p.indexOf(Math.max(...p)) !== q.indexOf(Math.max(...q))) flips++; }));
  check(`2 CNN, worst class probability over ${D.recordings.length * 15} windows`, e, 1e-3); check('2 changed answers', flips, 0); }

// 3. Explanations: the concordance arithmetic, and the FFT round trip behind the what-if.
const X = await js('explain.js'); await X.ready();
{ const D = X.api.D; let e = 0, v = 0, w = 0;
  for (const it of D.items) { const q = X.whatIf(it, 5, 0); w = Math.max(w, max(q.map((a, k) => Math.abs(a - it.proba[k]))));
    if (!it.concordance) continue; const c = G.concordance(it.shap, it.lime, D.threshold);
    e = Math.max(e, Math.abs(c.rho - it.concordance.spearman_rho), Math.abs(c.sign - it.concordance.sign_agreement), Math.abs(c.overlap - it.concordance.top_k_overlap)); if (c.concordant !== it.concordance.concordant) v++; }
  check('3 concordance statistics', e, 5e-3); check('3 changed verdicts', v, 0); check('3 what-if at 0 dB equals the original', w, 1e-3); }

// 4. Random forests, on every kept-back cycle.
const H = await js('hydraulic.js'); await H.ready();
{ const D = H.api.D;
  for (const [t, rows] of Object.entries(D.python_proba)) { let e = 0, hit = 0;
    rows.forEach((q, r) => { const p = H.predict(r, [], t); e = Math.max(e, max(p.map((v, k) => Math.abs(v - q[k])))); if (p.indexOf(Math.max(...p)) === H.actual(r, t)) hit++; });
    check(`4 ${t}, worst class probability over ${rows.length} cycles`, e, 1e-4); check(`4 ${t} accuracy`, Math.abs(hit / rows.length - D.targets[t].accuracy), 1e-9); } }

// 5. Threshold choice and cost, for every damage level.
const Q = await js('quality.js'); await Q.ready();
{ const { D, L } = Q.api; let c = 0, r = 0, t = 0;
  for (const l of L) { const e = Q.evaluate(l, D.cost_fn, D.cost_fp, null); c = Math.max(c, Math.abs(e.cost / l.annual_cost - 1)); r = Math.max(r, Math.abs(e.recall - l.recall)); t = Math.max(t, Math.abs(e.threshold - l.threshold)); }
  check(`5 modelled cost, worst of ${L.length} levels (relative)`, c, .005); check('5 failures found', r, .003); check('5 threshold', t, .002); }

// 6. The agent: every case ends in a draft, and bad inputs never reach the model.
const A = await js('agent.js');
for (const [id, C] of Object.entries(A.cases)) { await C.needs.ready(); const c = C.make(), r = A.run(c), tools = r.log.map(s => s.tool);
  const ok = r.known.draft && (r.known.inputs ? tools.includes('predict') : !tools.includes('predict') && tools.at(-1) === 'open_data_ticket') && (r.known.cleared || r.known.draft.type !== 'Work order');
  check(`6 agent case "${id}" (${tools.length} steps, ends: ${r.known.draft?.type})`, ok ? 0 : 1, 0); }
console.log(failed ? `\n${failed} check(s) failed` : '\nAll checks passed'); process.exit(failed ? 1 : 0);

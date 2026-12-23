// Demonstration 1: remaining useful life. The LSTM runs in this page.
import { $, load, later, figs, num, pct, Chart } from './ui.js';
import { RulModel, f32 } from './nn.js';
import { psi, rulMetrics, PSI_TRIGGER, RUL_ALERT, NOMINAL } from './gov.js';

let D, M, raw, starts;
export const SENSOR = { sensor_2: 'LPC outlet temperature', sensor_3: 'HPC outlet temperature', sensor_4: 'LPT outlet temperature',
  sensor_7: 'HPC outlet pressure', sensor_8: 'Fan speed', sensor_9: 'Core speed', sensor_11: 'HPC static pressure',
  sensor_12: 'Fuel flow ratio', sensor_13: 'Corrected fan speed', sensor_14: 'Corrected core speed', sensor_15: 'Bypass ratio',
  sensor_17: 'Bleed enthalpy', sensor_20: 'HPT coolant bleed', sensor_21: 'LPT coolant bleed' };

export async function ready() {
  if (D) return;
  D = await load('rul.json'); M = new RulModel(D.model); 
  // The source files carry at most four decimals; rounding restores them after float32.
  raw = Float64Array.from(f32(D.raw), v => Math.round(v * 1e4) / 1e4);
  starts = []; let a = 0; for (const c of D.cycles) { starts.push(a); a += c; }
}
/** Scaled record of engine u (0-based), with an optional ramped gain on one sensor. */
export function record(u, sensor = -1, gain = 0) {
  const n = D.cycles[u], k = M.nIn, x = new Float32Array(n * k), o = starts[u] * k, { min, span } = D.scaler;
  for (let t = 0; t < n; t++) for (let j = 0; j < k; j++) {
    let v = (raw[o + t * k + j] - min[j]) / span[j];
    if (j === sensor) v *= 1 + gain * t / Math.max(n - 1, 1);
    x[t * k + j] = v;
  }
  return x;
}
/** The 30-cycle window ending at cycle t (1-based), front-padded for short records. */
export function windowAt(x, t) {
  const k = M.nIn, T = M.seqLen, w = new Float32Array(T * k);
  for (let i = 0; i < T; i++) { const s = Math.max(0, t - T + i) * k; w.set(x.subarray(s, s + k), i * k); }
  return w;
}
export const truthAt = (u, t) => Math.min(M.clip, D.cycles[u] - t + D.end_rul[u]);
export const api = { get D() { return D; }, get M() { return M; } };
export const fleet = (s, g) => D.cycles.map((n, u) => M.predict(windowAt(record(u, s, g), n)));
export function drift(s, g) {
  const k = M.nIn, a = [], b = [];
  D.cycles.forEach((n, u) => { const p = record(u), q = record(u, s, g); for (let t = 0; t < n; t++) { a.push(p[t * k + s]); b.push(q[t * k + s]); } });
  return psi(a, b);
}

/** An engine with a long record and a genuine alert, so a page opens on a decision. */
export const alerted = () => { const p = fleet(-1, 0); return p.findIndex((v, i) => v < 28 && v > 12 && D.cycles[i] >= 150 && truthAt(i, D.cycles[i]) < 30); };

const S = { u: 33, t: 0, s: 5, g: 0 };
let clean, now, traj = {}, iv, dr, main, scat;

export async function open(el) {
  await ready();
  const F = D.model.features;
  S.s = F.indexOf('sensor_9');
  clean = now = fleet(-1, 0);
  S.u = alerted(); S.t = D.cycles[S.u];
  const m = rulMetrics(D.cycles.map((n, i) => truthAt(i, n)), clean);
  el.innerHTML = `<div class="top"><h1>Remaining life is predicted to about ${m.rmse.toFixed(1)} cycles, and most of the errors run late</h1>
  <p class="read">A two-layer LSTM trained on ${D.engines_train} NASA turbofan engines estimates how many cycles each of 100 unseen engines has left. A late estimate promises life the engine does not have, so it is counted separately.</p></div>
  <div class="bench"><form class="ctl" id="rul-form">
    <label for="rul-u" style="display:block">Test engine<select id="rul-u" style="margin-top:6px">${D.units.map((u, i) => `<option value="${i}">Engine ${u}, ${D.cycles[i]} cycles seen</option>`).join('')}</select></label>
    <div><label for="rul-t">Seen up to cycle <output id="rul-to"></output></label><input type="range" id="rul-t" min="1"></div>
    <div><label for="rul-s" style="display:block">Sensor that drifts<select id="rul-s" style="margin-top:6px">${F.map((f, i) => `<option value="${i}" ${i === S.s ? 'selected' : ''}>${f.replace('_', ' ')}: ${SENSOR[f]}</option>`).join('')}</select></label></div>
    <div><label for="rul-g">Calibration drift <output id="rul-go"></output></label><input type="range" id="rul-g" min="-60" max="60" step="2" value="0">
    <small>Grows from zero to this value over each engine’s record. No alarm is raised and nothing fails.</small></div>
    <button type="reset" id="rul-r">Remove the drift</button></form>
  <div class="stage"><div id="rul-v" class="verdict" aria-live="polite"></div>
    <figure><h3 id="rul-h"></h3><p class="note">Solid: predicted. Dashed: true remaining life, capped at 125 as in training. Bar: 80% interval at the selected cycle.</p><div id="rul-c"></div></figure>
    <div id="rul-f"></div>
    <figure><h3>All 100 engines at their last seen cycle</h3><p class="note">Above the diagonal the model is late. Select a dot to open that engine.</p><div id="rul-p"></div></figure>
  </div></div>
  <div class="gov"><div><h2>What governance takes from this</h2><p class="read">The 80% interval contains the true value for only ${pct(D.uncertainty.realised_coverage)} of the engines. Until that is near 80%, the interval may not set an escalation band, and the model stays at Tier 3, advisory.</p></div>
  <div><h2>Data and code</h2><p class="read">NASA C-MAPSS FD001, a simulation, so this is not evidence about engines in service. Chapter 2, Section 2.5 and Appendix A. <span data-code="demo1_lstm_cmapss.py"></span></p></div></div>`;
  main = new Chart($('#rul-c'), () => {
    const p = path(), c0 = p.pts[0][0], n = D.cycles[S.u];
    return { h: 300, x: [c0, Math.max(n, c0 + 10)], y: [0, 130], xl: 'Operating cycle', alt: 'Predicted and true remaining life by cycle',
      draw: c => {
        c.line(p.pts.map(([t]) => [t, truthAt(S.u, t)]), 'var(--grey)', 2, '6 5');
        c.hz(RUL_ALERT, 'var(--rust)', '2 4'); c.text(c.m.l + 6, c.Y(RUL_ALERT) - 7, `Alert below ${RUL_ALERT} cycles`);
        if (S.g) c.line(p.base, 'var(--grey)', 1.5);
        c.line(p.pts, S.g ? 'var(--rust)' : 'var(--blue)', 2.5);
        c.raw(`<line x1="${c.X(S.t)}" x2="${c.X(S.t)}" y1="${c.Y(iv.lo)}" y2="${c.Y(iv.hi)}" stroke="var(--ink)" stroke-width="6" opacity=".45"/>`);
        c.dot(S.t, at(S.t), 'var(--ink)', 6);
      },
      hover: v => { const t = Math.max(c0, Math.min(n, Math.round(v))); return { x: t, y: at(t), html: `Cycle ${t}<br>Predicted ${at(t).toFixed(0)}, true ${truthAt(S.u, t)}` }; },
      click: v => { S.t = Math.max(1, Math.min(n, Math.round(v))); $('#rul-t').value = S.t; paint(); } };
  });
  scat = new Chart($('#rul-p'), () => ({ h: 340, x: [0, 130], y: [0, 130], xl: 'True remaining life (cycles)', alt: 'Predicted against true remaining life for 100 engines',
    draw: c => {
      c.raw(`<line class="axis" x1="${c.X(0)}" y1="${c.Y(0)}" x2="${c.X(130)}" y2="${c.Y(130)}"/>`);
      now.forEach((p, i) => { const t = truthAt(i, D.cycles[i]); c.dot(t, p, p > t ? 'var(--rust)' : 'var(--blue)', i === S.u ? 8 : 4.5, i === S.u ? 'style="stroke:var(--ink)"' : ''); });
      c.text(c.X(4), c.Y(118), c.W < 480 ? 'Late' : 'Late: more life promised than there is'); c.text(c.W - c.m.r - 6, c.Y(6), 'Early', 'end');
    },
    hover: (v, x, y, c) => { const i = near(x, y, c); return i < 0 ? null : { x: truthAt(i, D.cycles[i]), y: now[i], html: `Engine ${D.units[i]}<br>Predicted ${now[i].toFixed(0)}, true ${truthAt(i, D.cycles[i])}` }; },
    click: (v, x, y, c) => { const i = near(x, y, c); if (i >= 0) pick(i); } }));
  const f = $('#rul-form'); f.onsubmit = e => e.preventDefault();
  $('#rul-u').onchange = e => pick(+e.target.value);
  $('#rul-t').oninput = e => { S.t = +e.target.value; paint(); };
  const run = later(recompute, 60);
  $('#rul-s').onchange = e => { S.s = +e.target.value; traj = {}; run(); };
  $('#rul-g').oninput = e => { S.g = e.target.value / 100; $('#rul-go').textContent = (S.g > 0 ? '+' : '') + pct(S.g); run(); };
  $('#rul-r').onclick = e => { e.preventDefault(); $('#rul-g').value = 0; S.g = 0; recompute(); };
  pick(S.u);
}
function near(x, y, c) {
  let b = -1, bd = 18 ** 2;
  now.forEach((p, i) => { const d = (c.X(truthAt(i, D.cycles[i])) - x) ** 2 + (c.Y(p) - y) ** 2; if (d < bd) { bd = d; b = i; } });
  return b;
}
function path() {
  const run = (s, g) => { const x = record(S.u, s, g), n = D.cycles[S.u], o = []; for (let t = Math.min(M.seqLen, n); t <= n; t++) o.push([t, M.predict(windowAt(x, t))]); return o; };
  const k = S.u + '/' + S.s + '/' + S.g;
  if (traj.k !== k) { const base = traj.u === S.u && traj.base ? traj.base : run(-1, 0); traj = { k, u: S.u, base, pts: S.g ? run(S.s, S.g) : base }; }
  return traj;
}
const at = t => { const p = path().pts; return t < p[0][0] ? M.predict(windowAt(record(S.u, S.s, S.g), t)) : p[t - p[0][0]][1]; };
function pick(i) { S.u = i; S.t = D.cycles[i]; $('#rul-u').value = i; $('#rul-t').max = S.t; $('#rul-t').value = S.t; recompute(); }
function recompute() { now = S.g ? fleet(S.s, S.g) : clean; dr = S.g ? drift(S.s, S.g) : { psi: 0, outside: 0 }; paint(); }
function paint() {
  iv = M.interval(windowAt(record(S.u, S.s, S.g), S.t));
  const y = D.cycles.map((n, i) => truthAt(i, n)), a = rulMetrics(y, clean), b = rulMetrics(y, now), p = at(S.t), t = truthAt(S.u, S.t);
  $('#rul-to').textContent = S.t; $('#rul-go').textContent = S.g ? (S.g > 0 ? '+' : '') + pct(S.g) : 'none';
  $('#rul-h').textContent = `Engine ${D.units[S.u]}: ${p.toFixed(0)} cycles predicted at cycle ${S.t}, ${t} remaining`;
  const cmp = (v, w) => S.g ? `, was ${w}` : '', fired = dr.psi >= PSI_TRIGGER;
  $('#rul-f').innerHTML = figs([
    [b.rmse.toFixed(1), 'cycles RMSE' + cmp(0, a.rmse.toFixed(1))], [pct(b.late), 'of engines predicted late' + cmp(0, pct(a.late))],
    [pct(D.uncertainty.realised_coverage), `of true values inside the ${pct(NOMINAL)} interval, undrifted`],
    [dr.psi.toFixed(2), `input shift (PSI), trigger ${PSI_TRIGGER.toFixed(2)}`]]);
  const v = $('#rul-v'), alert = p < RUL_ALERT;
  v.className = 'verdict ' + (fired || (S.g && !fired && Math.abs(b.rmse - a.rmse) > .5) ? 'bad' : '');
  v.innerHTML = S.g
    ? fired ? `<strong>The input monitor fires: stop using these predictions</strong><span>${D.model.features[S.s].replace('_', ' ')} no longer looks like the data the model learned from. Section 7.6 sends this to the Model Review Committee, not to the workshop.</span>`
      : `<strong>The input monitor stays silent</strong><span>The shift index is ${dr.psi.toFixed(2)}, under the ${PSI_TRIGGER.toFixed(2)} trigger, while fleet error moves from ${a.rmse.toFixed(1)} to ${b.rmse.toFixed(1)} cycles and late predictions from ${pct(a.late)} to ${pct(b.late)}.</span>`
    : alert ? `<strong>Alert: raise an advisory work order</strong><span>Predicted life is below ${RUL_ALERT} cycles. The Maintenance Lead has 72 hours to respond (Tier 3, Figure 4.3).</span>`
      : `<strong>No alert at this cycle</strong><span>Predicted life is above the ${RUL_ALERT}-cycle alert line. The next estimate comes with the next cycle of data.</span>`;
  main.draw(); scat.draw();
}

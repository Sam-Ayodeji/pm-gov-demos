// Demonstration 4: four hydraulic components from one set of sensors. The forests run here.
import { $, load, figs, matrix, num, pct, words, Chart } from './ui.js';
import { Forest, f32 } from './nn.js';
import { TIERS } from './gov.js';

let D, X, M, cols;
export async function ready() {
  if (D) return; D = await load('hydraulic.json'); X = f32(D.x); M = {};
  for (const [k, t] of Object.entries(D.targets)) M[k] = new Forest(t.forest);
  cols = {}; D.features.forEach((f, i) => (cols[f.split('_')[0]] ??= []).push(i));
}
export const api = { get D() { return D; }, get M() { return M; } };
export const NAME = { cooler: 'Cooler', valve: 'Valve', pump_leakage: 'Pump', accumulator: 'Accumulator' };
/** Features of test cycle r. A failed sensor's features are replaced by the training
 *  medians, which is what the pipeline's imputer does with missing values. */
export function features(r, dead, target) {
  const n = D.features.length, x = X.slice(r * n, (r + 1) * n);
  for (const s of dead) for (const i of cols[s]) x[i] = D.targets[target].impute[i];
  return x;
}
export const predict = (r, dead, t) => M[t].predict(features(r, dead, t));
export const actual = (r, t) => D.targets[t].classes.indexOf(D.profile[r][Object.keys(NAME).indexOf(t)]);
const S = { r: 0, dead: new Set(), t: 'valve', split: 'blocked' }; let strip;
const SENS = { PS: 'Pressure', EPS: 'Motor power', FS: 'Flow', TS: 'Temperature', VS: 'Vibration', CE: 'Cooling efficiency', CP: 'Cooling power', SE: 'Efficiency factor' };

export async function open(el) {
  await ready();
  const T = D.targets, ks = Object.keys(NAME), bl = ks.filter(k => T[k].defensible), big = bl.reduce((a, b) => T[a].premium > T[b].premium ? a : b);
  S.t = big; S.r = Math.round(D.cycles.length * .3);
  el.innerHTML = `<div class="top"><h1>The usual test makes the ${NAME[big].toLowerCase()} model look ${num(T[big].premium * 100)} points better than it is</h1>
  <p class="read">Seventeen sensors on one hydraulic rig feed four separate models, one for each component. The rig ran its faults in planned blocks, so shuffling the cycles before testing lets a model see near-copies of the answers.</p></div>
  <div class="bench"><form class="ctl" id="hyd-form">
    <div><label for="hyd-r">Rig cycle <output id="hyd-ro"></output></label><input type="range" id="hyd-r" min="0" max="${D.cycles.length - 1}" value="${S.r}"><small>Only cycles kept back from training.</small></div>
    <fieldset><legend>Sensors that have failed</legend><div class="seg" id="hyd-s">${Object.keys(D.sensors).map(s => `<button type="button" data-s="${s}" aria-pressed="false" title="${SENS[s.replace(/\d/, '')]}" style="flex:1 0 56px">${s}</button>`).join('')}</div>
    <small>PS pressure, EPS motor power, FS flow, TS temperature, VS vibration, CE and CP cooling, SE efficiency. A failed sensor is filled with its training median.</small></fieldset></form>
  <div class="stage"><figure><h3 id="hyd-h"></h3><div id="hyd-p" class="scroll" style="margin-top:8px"></div></figure>
    <figure><h3>How the ${num(D.n_cycles)} cycles were run</h3><p class="note">Each row steps through that component’s conditions; higher is healthier. Shaded cycles are the test block. The line is the selected cycle.</p><div id="hyd-c"></div></figure>
  </div></div>
  <div class="gov"><div><h2>Same model, two ways of testing</h2><div class="scroll"><table><tr><th>Component</th><th class="n">Shuffled</th><th class="n">Block kept back</th><th class="n">Worst condition found</th></tr>${ks.map(k => { const t = T[k]; return `<tr><td>${NAME[k]}<br><span class="note">Tier ${t.tier}</span></td><td class="n">${pct(t.defensible ? t.random.accuracy : t.accuracy, 1)}</td><td class="n">${t.defensible ? `<b>${pct(t.accuracy, 1)}</b>` : 'Not testable'}</td><td class="n">${t.defensible ? pct(t.worst_class_recall, 1) : ''}</td></tr>`; }).join('')}</table></div>
    <p class="note" style="margin-top:8px">${ks.filter(k => !T[k].defensible).map(k => NAME[k]).join(' and ') || 'No component'}: the kept-back block does not contain every condition, so only the shuffled score exists and it is optimistic.</p></div>
  <div><div class="seg" id="hyd-t" style="margin-bottom:10px">${bl.map(k => `<button type="button" data-t="${k}">${NAME[k]}</button>`).join('')}</div><div id="hyd-m"></div></div>
  <div><h2>What governance takes from this</h2><p class="read">The figure to govern is the worst condition, not the average: a model that misses one fault state will be trusted until that state arrives. Tier 2 components also need 98% recall on every fault, which decides whether each model may raise work orders alone.</p></div>
  <div><h2>Data and code</h2><p class="read">Condition Monitoring of Hydraulic Systems, Helwig and others, 2015, CC BY 4.0. A test rig with injected faults, not plant in service. Chapter 6, Section 6.4 and Appendix D. <span data-code="demo4_hydraulic_uci.py"></span></p></div></div>`;
  strip = new Chart($('#hyd-c'), () => ({ h: 250, left: 98, x: [0, D.n_cycles], y: [0, 4], yt: [], xl: 'Cycle, in the order the rig ran them', alt: 'Condition of each component over the experiment',
    draw: c => { c.rect(D.test_start, D.n_cycles, 'var(--blue)', .13);
      ks.forEach((k, j) => { const cl = T[k].classes, up = k !== 'pump_leakage', p = []; let last = null;
        D.profile_all.forEach((r, i) => { const v = r[j]; if (v !== last || i === D.n_cycles - 1) { const h = cl.indexOf(v) / (cl.length - 1), y = 4 - j - .82 + (up ? h : 1 - h) * .62; if (p.length) p.push([i, p[p.length - 1][1]]); p.push([i, y]); last = v; } });
        c.line(p, 'var(--ink)', 1.3); c.text(c.m.l - 10, c.Y(4 - j - .5) + 5, NAME[k], 'end'); });
      c.v(D.cycles[S.r], 'var(--rust)'); },
    click: v => { const i = Math.round(v) - D.test_start; if (i >= 0) { S.r = Math.min(D.cycles.length - 1, i); $('#hyd-r').value = S.r; paint(); } }, hover: v => { const i = Math.max(0, Math.min(D.n_cycles - 1, Math.round(v))); return { x: i, html: `Cycle ${i + 1}<br>` + ks.map((k, j) => `${NAME[k]}: ${T[k].labels[T[k].classes.indexOf(D.profile_all[i][j])]}`).join('<br>') }; } }));
  $('#hyd-form').onsubmit = e => e.preventDefault();
  $('#hyd-r').oninput = e => { S.r = +e.target.value; paint(); };
  $('#hyd-s').onclick = e => { const s = e.target.dataset.s; if (!s) return; S.dead.has(s) ? S.dead.delete(s) : S.dead.add(s); e.target.setAttribute('aria-pressed', S.dead.has(s)); paint(); };
  $('#hyd-t').onclick = e => { if (e.target.dataset.t) { S.t = e.target.dataset.t; paint(); } };
  paint();
}
function paint() {
  const T = D.targets, ks = Object.keys(NAME), n = D.cycles[S.r] + 1; let bad = 0;
  const rows = ks.map(k => { const t = T[k], p = predict(S.r, S.dead, k), i = p.indexOf(Math.max(...p)), a = actual(S.r, k); if (i !== a) bad++;
    const seen = t.defensible ? '' : '<br><span class="note">Its training may include this cycle</span>';
    return `<tr><td><b>${NAME[k]}</b><br><span class="note">Tier ${t.tier}, ${TIERS[t.tier].name}</span></td><td class="${i === a ? 'pass' : 'fail'}">${i === a ? '✓' : '✕'} ${words(t.labels[i])}${seen}</td><td>${words(t.labels[a])}</td><td class="n">${pct(p[i])}</td></tr>`; });
  $('#hyd-ro').textContent = num(n); $('#hyd-h').textContent = `Cycle ${num(n)}: ${bad ? `${bad} of 4 components misread` : 'all 4 components read correctly'}${S.dead.size ? `, with ${S.dead.size} sensor${S.dead.size > 1 ? 's' : ''} failed` : ''}`;
  $('#hyd-p').innerHTML = `<table><tr><th>Component</th><th>Model says</th><th>Rig setting</th><th class="n">Confidence</th></tr>${rows.join('')}</table>`;
  document.querySelectorAll('#hyd-t button').forEach(b => b.setAttribute('aria-pressed', b.dataset.t === S.t));
  $('#hyd-m').innerHTML = matrix(T[S.t].confusion, T[S.t].labels.map(words), `${NAME[S.t]}, block kept back: actual condition by row, predicted by column`); strip.draw();
}

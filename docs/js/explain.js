// Demonstration 3: explanations. SHAP and LIME values were computed in Python with the
// codebook's functions; the what-if test runs the network again in this page.
import { $, load, num, pct, words, bars, Chart } from './ui.js';
import * as bearing from './bearing.js';
import { zscore } from './nn.js';
import { rfft, irfft } from './dsp.js';
import { concordance } from './gov.js';

let D, B;
export async function ready() { await bearing.ready(); B = bearing.api; D ??= await load('explain.json'); }
export const api = { get D() { return D; } };
/** Re-run the network with one frequency band of a window made louder or quieter (dB). */
export function whatIf(item, b, db) {
  const x = zscore(B.sig[item.rec].slice(item.start, item.start + 1024)), f = rfft(x), g = 10 ** (db / 20), [lo, hi] = [D.edges[b], D.edges[b + 1]];
  for (let i = lo; i < hi; i++) { f.re[i] *= g; f.im[i] *= g; }
  return B.M.predict(irfft(f.re, f.im, 1024));
}
const S = { i: 0, th: .45, b: 0, db: 0, view: 'technician' }; let ch;
const VIEWS = ['technician', 'engineer', 'auditor'];
const cls = i => words(B.D.model.classes[i]);
const rank = it => it.shap.map((v, i) => [Math.abs(v), i]).sort((a, b) => b[0] - a[0]).map(p => p[1]);

export async function open(el) {
  await ready();
  S.th = D.threshold;
  const st = D.study;
  S.i = Math.max(0, D.items.findIndex(i => i.class === 1 && i.concordance));
  el.innerHTML = `<div class="top"><h1>Two explanation methods read the same alert, and they do not always agree</h1>
  <p class="read">SHAP and LIME each say which vibration frequencies pushed the network towards its answer. The book proposes comparing them as a check on the alert itself. That rule is experimental, and this page tests it.</p></div>
  <div class="bench"><form class="ctl" id="xai-form">
    <label for="xai-i" style="display:block">Alert to explain<select id="xai-i" style="margin-top:6px">${D.items.map((t, i) => `<option value="${i}">${bearing.recName(B.D.recordings[t.rec])}, ${num(t.start / B.D.fs * 1000)} ms</option>`).join('')}</select></label>
    <div><label for="xai-th">Agreement needed <output id="xai-tho"></output></label><input type="range" id="xai-th" min="0" max="0.95" step="0.05"><small>Rank correlation between the two methods. The book’s 0.45 is a proposal with no empirical basis.</small></div>
    <label for="xai-b" style="display:block">Frequency band to change<select id="xai-b" style="margin-top:6px">${D.labels.map((l, i) => `<option value="${i}">${l.replace('-', '–').replace('Hz', ' Hz')}</option>`).join('')}</select></label>
    <div><label for="xai-d">Change in that band <output id="xai-do"></output></label><input type="range" id="xai-d" min="-30" max="30" step="1" value="0"></div></form>
  <div class="stage"><div id="xai-v" class="verdict" aria-live="polite"></div>
    <figure><h3 id="xai-h"></h3><p class="note">Bars to the right push towards this answer, bars to the left push away. Each method is scaled to its own largest bar. Select a band to change it.</p><p style="margin-bottom:4px"><span style="color:var(--blue)">■</span> SHAP &nbsp; <span style="color:var(--rust)">■</span> LIME</p><div id="xai-c"></div></figure>
    <div class="two"><figure><h3>If that band were different</h3><p class="note" id="xai-wn"></p><div id="xai-w"></div></figure>
    <figure><h3>One record, a view for each reader</h3><div class="seg" id="xai-seg" style="margin:8px 0 12px">${VIEWS.map(v => `<button type="button" data-v="${v}">${words(v)}</button>`).join('')}</div><div id="xai-r"></div></figure></div>
  </div></div>
  <div class="gov"><div><h2>What governance takes from this</h2><p class="read">Keep the rule experimental. In a study of ${st.n_requested} test windows, ${st.n_requested - st.n_usable} could not be compared, because LIME and SHAP work on a simplified signal that the network read as a different condition. Among the ${st.n_usable} left, only ${st.n_incorrect} answers were wrong. Agreement ranked right answers above wrong ones ${st.auc_rho_predicts_correct == null ? 'in no measurable way' : pct(st.auc_rho_predicts_correct) + ' of the time, where 50% is chance'}. That is encouraging, and far too few cases to rely on.</p></div>
  <div><h2>Data and code</h2><p class="read">Uses the network and recordings of Demonstration 2. SHAP and LIME take minutes per batch, so their values were computed in Python; the change-a-band test is live. Chapter 5, Section 5.6, Chapter 8, Section 8.7 and Appendix C. <span data-code="demo3_xai_shap_lime.py"></span></p></div></div>`;
  ch = new Chart($('#xai-c'), () => {
    const it = D.items[S.i], top = rank(it).slice(0, 10), H = 10 * 34 + 58, a = Math.max(...it.shap.map(Math.abs)) || 1, b = Math.max(...it.lime.map(Math.abs)) || 1;
    return { h: H, left: 112, top: 6, x: [-1.05, 1.05], y: [0, 10], yt: [], xt: [], alt: 'SHAP and LIME attributions by frequency band',
      draw: c => { c.v(0, 'var(--grey)'); top.forEach((k, i) => { const y = c.m.t + i * 34;
        if (k === S.b) c.raw(`<rect x="0" y="${y}" width="${c.W}" height="32" fill="var(--blue)" opacity=".13"/>`);
        c.raw(`<text class="k" x="${c.m.l - 10}" y="${y + 21}" text-anchor="end">${D.labels[k].replace('-', '–').replace('Hz', ' Hz')}</text>`);
        for (const [v, col, dy] of [[it.shap[k] / a, 'var(--blue)', 5], [it.lime[k] / b, 'var(--rust)', 17]]) c.raw(`<rect x="${Math.min(c.X(0), c.X(v))}" y="${y + dy}" width="${Math.max(1, Math.abs(c.X(v) - c.X(0)))}" height="10" fill="${col}"/>`); });
        c.text(c.X(-1), c.H - 14, 'Away from this answer', 'start', ''); c.text(c.X(1), c.H - 14, 'Towards it', 'end', ''); },
      hover: (v, x, y) => { const i = Math.floor((y - 6) / 34), k = top[i]; return k == null ? null : { x: 0, y: 10 - (i + 1.2) * 10 / 10 * .98, html: `${D.labels[k]}<br>SHAP ${it.shap[k].toFixed(4)}<br>LIME ${it.lime[k].toFixed(4)}` }; },
      click: (v, x, y) => { const k = top[Math.floor((y - 6) / 34)]; if (k != null) { S.b = k; $('#xai-b').value = k; paint(); } } };
  });
  $('#xai-form').onsubmit = e => e.preventDefault();
  $('#xai-i').value = S.i; $('#xai-i').onchange = e => { S.i = +e.target.value; fresh(); };
  $('#xai-th').value = S.th; $('#xai-th').oninput = e => { S.th = +e.target.value; paint(); };
  $('#xai-b').onchange = e => { S.b = +e.target.value; paint(); };
  $('#xai-d').oninput = e => { S.db = +e.target.value; paint(); };
  $('#xai-seg').onclick = e => { const v = e.target.dataset.v; if (v) { S.view = v; paint(); } };
  fresh();
}
function fresh() { S.b = rank(D.items[S.i])[0]; S.db = 0; $('#xai-b').value = S.b; $('#xai-d').value = 0; paint(); }
export function verdict(it, th) {
  if (!it.concordance) return { state: 'none', title: 'No verdict: the methods explained different answers', text: `LIME’s simplified signal reads as ${cls(it.surrogate_class).toLowerCase()}, the network says ${cls(it.class).toLowerCase()}. The two explanations cannot be compared.` };
  const c = concordance(it.shap, it.lime, th);
  return { ...c, state: c.concordant ? 'ok' : 'bad', title: c.concordant ? '✓ The explanations agree' : '✕ The explanations diverge: flag for an engineer',
    text: `Rank correlation ${c.rho.toFixed(2)} against ${th.toFixed(2)} needed, same direction on ${pct(c.sign)} of the leading bands against 60% needed.` };
}
function paint() {
  const it = D.items[S.i], v = verdict(it, S.th), p = it.proba, k = it.class, top = rank(it), w = whatIf(it, S.b, S.db), nk = w.indexOf(Math.max(...w)), lab = D.labels[S.b].replace('-', '–').replace('Hz', ' Hz');
  $('#xai-tho').textContent = S.th.toFixed(2); $('#xai-do').textContent = (S.db > 0 ? '+' : '') + S.db + ' dB';
  const e = $('#xai-v'); e.className = 'verdict ' + (v.state === 'none' ? '' : v.state); e.innerHTML = `<strong>${v.title}</strong><span>${v.text}</span>`;
  $('#xai-h').textContent = `Why the network says ${cls(k).toLowerCase()}, at ${pct(p[k], 1)}`;
  $('#xai-wn').textContent = S.db === 0 ? `${lab}, unchanged. Move the slider to test it.` : nk === k ? `${lab} at ${S.db > 0 ? '+' : ''}${S.db} dB: the answer holds.` : `${lab} at ${S.db > 0 ? '+' : ''}${S.db} dB: the answer flips to ${cls(nk).toLowerCase()}.`;
  $('#xai-w').innerHTML = bars(w.map((q, i) => [cls(i), q, { at: p[i], color: i === nk ? 'var(--blue)' : 'var(--grey)', text: pct(q, 1) }])) + '<p class="note" style="margin-top:8px">Dark mark: before the change.</p>';
  document.querySelectorAll('#xai-seg button').forEach(b => b.setAttribute('aria-pressed', b.dataset.v === S.view));
  const names = top.slice(0, 3).map(i => D.labels[i].replace('-', '–').replace('Hz', ' Hz')), rows = {
    technician: `<p class="read">${k ? `${cls(k)} fault indicated at ${pct(p[k])} confidence. Inspect the drive-end bearing.` : `No fault indicated (${pct(p[k])} confidence).`} The answer rests mainly on vibration at ${names.join(', ')}.</p>`,
    engineer: `<table><tr><th>Band</th><th class="n">SHAP</th><th class="n">LIME</th></tr>${top.slice(0, 5).map(i => `<tr><td>${D.labels[i]}</td><td class="n">${it.shap[i].toFixed(4)}</td><td class="n">${it.lime[i].toFixed(4)}</td></tr>`).join('')}</table>`,
    auditor: `<table>${[['Model', 'PMGOV-DEMO2-CNN-CWRU 1.0.0'], ['Methods', 'KernelSHAP, 500 samples; LIME, 1,000 samples'], ['Random seed', '42, for both'], ['Base value', it.base.toFixed(4)], ['SHAP sum check', `off by ${it.residual.toExponential(1)}`], ['Verdict', v.title.replace(/^[✓✕] /, '')]].map(r => `<tr><th scope="row">${r[0]}</th><td>${r[1]}</td></tr>`).join('')}</table>` };
  $('#xai-r').innerHTML = rows[S.view]; ch.draw();
}

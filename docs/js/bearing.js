// Demonstration 2: bearing fault classification. The convolutional network runs in this page.
import { $, load, later, figs, bars, matrix, num, pct, words, Chart } from './ui.js';
import { BearingCnn, f32, rng } from './nn.js';
import { envelopeSpectrum, resonanceBand, bearingFrequencies } from './dsp.js';

let D, M, sig;
export async function ready() { if (D) return; D = await load('bearing.json'); M = new BearingCnn(D.model); sig = D.recordings.map(r => f32(r.signal)); }
export const api = { get D() { return D; }, get M() { return M; }, get sig() { return sig; } };
/** Add white noise at a stated signal-to-noise ratio. Seeded, so the result repeats. */
export function noisy(x, snr) {
  if (snr == null) return x;
  let p = 0; for (const v of x) p += v * v; const sd = Math.sqrt(p / x.length / 10 ** (snr / 10)), r = rng(42);
  return Float32Array.from(x, v => v + sd * Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()));
}
export const gateRows = () => D.card.per_class_metrics;
export const recName = r => `${words(D.model.classes[r.label])}, ${r.file.replace(/(_\d)?(_48k)?\.mat$/, '').replace('@6', '')}, ${r.load} hp`;

const S = { r: 0, s: 3, snr: null }; let x, wave, env, E, band;
export async function open(el) {
  await ready();
  S.r = Math.max(0, D.recordings.findIndex(r => r.label === 1));
  const g = gateRows(), acc = D.card.confusion_matrix.reduce((a, r, i) => a + r[i], 0) / D.card.confusion_matrix.flat().reduce((a, b) => a + b, 0), cc = D.card.cross_condition_experiment, cc2 = D.card.unseen_bearing_experiment;
  const U = cc2.per_class_metrics, worst = U.slice(1).reduce((p, q) => q.recall < p.recall ? q : p);
  el.innerHTML = `<div class="top"><h1>${pct(acc)} accurate, and ${D.gate_passed ? 'it passes the Tier 2 gate' : 'it still fails the Tier 2 gate'}</h1>
  <p class="read">A convolutional network reads 85 milliseconds of vibration and names the bearing’s condition. The gate looks at each fault separately. On bearings the network has never met, it finds only ${pct(worst.recall)} of ${words(worst.class).toLowerCase()} faults.</p></div>
  <div class="bench"><form class="ctl" id="brg-form">
    <label for="brg-r" style="display:block">Held-out recording<select id="brg-r" style="margin-top:6px">${D.recordings.map((r, i) => `<option value="${i}">${recName(r)}</option>`).join('')}</select></label>
    <div><label for="brg-s">Window <output id="brg-so"></output></label><input type="range" id="brg-s" min="0" max="14" value="${S.s}"></div>
    <div><label for="brg-n">Added sensor noise <output id="brg-no"></output></label><input type="range" id="brg-n" min="0" max="8" value="0"><small>Imitates poor mounting or electrical interference. The network was never trained on it.</small></div></form>
  <div class="stage"><div id="brg-v" class="verdict" aria-live="polite"></div>
    <figure><h3>Vibration, drive-end accelerometer</h3><p class="note">The shaded window is what the network reads.</p><div id="brg-w"></div></figure>
    <div class="two"><figure><h3>What the network says</h3><p class="note">Share of confidence by condition</p><div id="brg-b"></div></figure>
    <figure><h3>Envelope spectrum of the recording</h3><p class="note">Lines: where bearing geometry puts each defect at this shaft speed</p><div id="brg-e"></div></figure></div>
  </div></div>
  <div class="gov"><div><h2>The Tier 2 gate</h2><div class="scroll"><table><tr><th>Condition</th><th class="n">Found, new recordings</th><th class="n">Alarms that are right</th><th>Gate</th><th class="n">Found, new bearings</th></tr>${g.map((r, i) =>
    `<tr><td>${words(r.class)}</td><td class="n">${pct(r.recall, 1)}</td><td class="n">${pct(r.precision, 1)}</td><td class="${r.tier2_pass ? 'pass' : 'fail'}">${r.tier2_pass ? '✓ Pass' : '✕ Fail'}</td><td class="n">${i ? `<b>${pct(U[i].recall, 1)}</b>` : 'Not testable'}</td></tr>`).join('')}</table></div>
    <p class="note" style="margin-top:8px">Faults need ${pct(D.gate.min_recall_fault_classes)} found and ${pct(D.gate.min_precision_fault_classes)} of alarms right; healthy needs ${pct(D.gate.min_recall_healthy_class)} found. ${num(D.split.test)} test windows. The dataset has one healthy bearing, so “new healthy bearing” cannot be tested.</p></div>
  <div>${matrix(D.card.confusion_matrix, D.model.classes.map(words), 'New recordings: actual condition by row, predicted by column')}</div>
  <div><h2>What governance takes from this</h2><p class="read">Each fault in this dataset is one damaged bearing recorded at four motor loads. Test on another recording of it and the network can recognise the bearing, not the fault. Ask for a test on equipment the model has never seen before trusting any figure.</p></div>
  <div><h2>Data and code</h2><p class="read">Case Western Reserve University Bearing Data Center, ${D.n_recordings} drive-end recordings. Chapter 5, Section 5.2 and Appendix B. <span data-code="demo2_cnn_cwru.py"></span></p></div></div>`;
  wave = new Chart($('#brg-w'), () => { const mx = Math.max(...x.map(Math.abs)) * 1.08, fs = D.fs / 1000; return { h: 190, left: 52, x: [0, x.length / fs], y: [-mx, mx], fy: v => +v.toFixed(2), xl: 'Milliseconds', alt: 'Vibration waveform',
    draw: c => { c.rect(S.s * 512 / fs, (S.s * 512 + 1024) / fs, 'var(--blue)', .2);
      const n = Math.floor(c.W), q = x.length / n, p = []; for (let i = 0; i < n; i++) { let a = 1e9, b = -1e9; for (let j = Math.floor(i * q); j < (i + 1) * q && j < x.length; j++) { a = Math.min(a, x[j]); b = Math.max(b, x[j]); } p.push([i * q / fs, a], [i * q / fs, b]); }
      c.line(p, 'var(--ink)', .8); },
    click: v => { S.s = Math.max(0, Math.min(14, Math.round((v * fs - 512) / 512))); $('#brg-s').value = S.s; paint(); }, hover: null }; });
  env = new Chart($('#brg-e'), () => { const f = bearingFrequencies(D.recordings[S.r].rpm), P = E.f.map((v, i) => [v, E.s[i]]).filter(p => p[0] <= 400), top = Math.max(...P.map(p => p[1]).slice(4)) * 1.25;
    return { h: 250, left: 14, top: 26, x: [0, 400], y: [0, top], yt: [], xl: 'Hertz', alt: 'Envelope spectrum',
      draw: c => { for (const [k, l] of [['BPFO', 'Outer'], ['BDF', 'Ball'], ['BPFI', 'Inner']]) { c.v(f[k], 'var(--rust)', '3 3'); c.text(c.X(f[k]), k === 'BDF' ? 31 : 14, l, 'middle'); } c.line(P.map(p => [p[0], Math.min(p[1], top)]), 'var(--blue)', 1.6); },
      hover: v => { const i = Math.min(P.length - 1, Math.max(0, Math.round(v / E.f[1]))); return { x: P[i][0], html: `${P[i][0].toFixed(1)} Hz` }; } }; });
  $('#brg-form').onsubmit = e => e.preventDefault();
  $('#brg-r').value = S.r; $('#brg-r').onchange = e => { S.r = +e.target.value; signal(); };
  $('#brg-s').oninput = e => { S.s = +e.target.value; paint(); };
  $('#brg-n').oninput = e => { const v = +e.target.value; S.snr = v ? 27 - 3 * v : null; later0(); };
  signal();
}
const later0 = later(() => signal(), 40);
function signal() { x = noisy(sig[S.r], S.snr); band = resonanceBand(x, D.fs); E = envelopeSpectrum(x, D.fs, band.band); paint(); wave.draw(); env.draw(); }
function paint() {
  const r = D.recordings[S.r], C = D.model.classes, p = M.predict(x.slice(S.s * 512, S.s * 512 + 1024)), k = p.indexOf(Math.max(...p)), ok = k === r.label;
  $('#brg-so').textContent = `${S.s + 1} of 15`; $('#brg-no').textContent = S.snr == null ? 'none' : `${S.snr} dB SNR`;
  $('#brg-b').innerHTML = bars(C.map((c, i) => [words(c), p[i], { color: i === k ? 'var(--blue)' : 'var(--grey)', text: pct(p[i], 1) }]));
  const v = $('#brg-v'); v.className = 'verdict ' + (ok ? 'ok' : 'bad');
  v.innerHTML = `<strong>${ok ? '✓ Correct' : '✕ Wrong'}: ${words(C[k]).toLowerCase()} at ${pct(p[k], 1)} confidence</strong><span>The bearing ${r.label ? `has ${/^[aeiou]/.test(C[r.label]) ? 'an' : 'a'} ${words(C[r.label]).toLowerCase()} fault` : 'is healthy'}, running at ${r.load} hp and about ${num(r.rpm)} rpm.${!ok ? ' High confidence is not evidence of being right.' : ''}</span>`;
  wave.draw();
}

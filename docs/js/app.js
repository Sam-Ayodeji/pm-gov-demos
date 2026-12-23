import { $, load, pct } from './ui.js';
import { repo } from './config.js';
import * as rul from './rul.js';
import * as bearing from './bearing.js';
import * as explain from './explain.js';
import * as hydraulic from './hydraulic.js';
import * as quality from './quality.js';
import * as agent from './agent.js';

const VIEWS = { 'remaining-life': rul, bearings: bearing, explanations: explain, hydraulics: hydraulic, 'data-quality': quality, agent };
const opened = {};
/** Code links appear only once the repository address is known. */
export function codeLinks(root) {
  root.querySelectorAll('[data-code]').forEach(s => { const f = s.dataset.code; s.innerHTML = repo ? `Code: <a href="${repo}/blob/main/codebook/${f}">${f}</a>.` : `Code: ${f}.`; });
}
async function show() {
  const id = location.hash.slice(1), view = VIEWS[id] ? id : 'overview';
  document.querySelectorAll('main>section').forEach(s => { s.hidden = s.id !== 'v-' + view; });
  document.querySelectorAll('nav a').forEach(a => { const on = a.hash === '#' + (view === 'overview' ? 'overview' : view); on ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'); if (on) a.scrollIntoView({ block: 'nearest', inline: 'nearest' }); });
  scrollTo(0, 0);
  if (view === 'overview') { $('#load').hidden = true; return; }
  if (!opened[view]) {
    const el = $('#v-' + view);
    opened[view] = VIEWS[view].open(el).then(() => codeLinks(el));
    try { await opened[view]; el.dataset.ready = '1'; } catch (e) { delete opened[view]; console.error(e); }
  }
}
async function overview() {
  const d = await (await fetch('data/summary.json')).json(), n = { valve: 'valve', pump_leakage: 'pump', accumulator: 'accumulator', cooler: 'cooler' }[d.hyd_target];
  $('#ovr').innerHTML = [
    ['remaining-life', d.rmse.toFixed(1), 'Remaining engine life', `Typical error in cycles over 100 unseen engines. ${pct(d.late)} of the estimates run late, and the 80% interval holds only ${pct(d.coverage)} of the time.`, 'LSTM on NASA C-MAPSS'],
    ['bearings', pct(d.bearing_unseen), 'Bearing faults', `Share of faults named correctly on bearings the network has never met. With other recordings of the same bearings in training it is ${pct(d.bearing_seen)}, which still fails the Tier 2 gate.`, 'Convolutional network on CWRU'],
    ['explanations', `${d.agree} of ${d.alerts}`, 'Do the explanations agree?', `Windows where SHAP and LIME pass the book’s agreement rule.${d.no_verdict ? ` ${d.no_verdict} could not be compared at all.` : ''} Change a frequency band and watch the answer move.`, 'SHAP and LIME on demonstration 2'],
    ['hydraulics', pct(d.hyd_blocked), 'Hydraulic components', `Accuracy of the ${n} model on a block of cycles kept back. Shuffle the same cycles and it appears to score ${pct(d.hyd_shuffled)}.`, 'Random forests on UCI hydraulic data'],
    ['data-quality', pct(d.dq_failures), 'Damaged training data', `Failures found after losing 10% of the rows, most of the failure records among them. Lose 10% at random and it is ${pct(d.dq_random)}.`, 'Gradient boosting on AI4I 2020'],
    ['agent', '6 cases', 'Governance agent', 'It checks the data, runs the model, reads its validation record and drafts the paperwork. A person still has to approve it.', 'Rules over the four live models']
  ].map(([h, v, t, p, m]) => `<li><a href="#${h}"><b class="v">${v}</b><div><h2>${t}</h2><p class="read">${p}</p></div><span>${m}</span></a></li>`).join('');
}
addEventListener('hashchange', show);
overview().catch(e => console.error(e));
codeLinks(document);
if (repo) { const a = $('#repo'); a.href = repo; a.hidden = false; }
show();

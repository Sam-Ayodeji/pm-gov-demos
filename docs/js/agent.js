// The governance agent. It is a rule-based agent, not a language model: at each turn plan()
// looks at what is known so far, picks one tool, runs it, reads the result and plans again.
// It can recommend and draft. It cannot act: every run ends with a person's decision.
import { $, esc, num, pct, words } from './ui.js';
import * as rul from './rul.js';
import * as bearing from './bearing.js';
import * as xai from './explain.js';
import * as hyd from './hydraulic.js';
import { TIERS, PSI_TRIGGER, RUL_ALERT, NOMINAL } from './gov.js';

const lower = s => words(s).toLowerCase();
// ------------------------------------------------------------------------ the cases
const CASES = {
  engine: { label: 'Engine close to its limit', needs: rul,
    make() { const D = rul.api.D, u = rul.alerted(); return { kind: 'engine', u, sensor: -1, gain: 0, asset: `Engine ${D.units[u]}`, tier: 3 }; } },
  drift: { label: 'Same engine, sensor drifting', needs: rul,
    make() { return { ...CASES.engine.make(), sensor: rul.api.D.model.features.indexOf('sensor_11'), gain: -.4 }; } },
  bearing: { label: 'Motor bearing with a fault', needs: xai,
    make() { const it = xai.api.D.items, i = it.findIndex(t => t.class === 1 && t.concordance); return { kind: 'bearing', item: it[i], asset: 'Conveyor motor, drive end', tier: 2 }; } },
  healthy: { label: 'Motor bearing, healthy', needs: xai,
    make() { const it = xai.api.D.items, i = it.findIndex(t => t.class === 0); return { kind: 'bearing', item: it[i], asset: 'Assembly line motor, drive end', tier: 2 }; } },
  valve: { label: 'Hydraulic valve, slow to switch', needs: hyd,
    make() { return hydCase([]); } },
  blind: { label: 'Same valve, five sensors down', needs: hyd,
    make() { return hydCase(['PS1', 'PS2', 'FS1', 'EPS1', 'SE']); } }
};
function hydCase(dead) {
  const D = hyd.api.D, T = D.targets.valve; let r = -1;
  D.cycles.forEach((_, i) => { if (r >= 0) return; const p = hyd.predict(i, [], 'valve'), k = p.indexOf(Math.max(...p)); if (k === 0 && hyd.actual(i, 'valve') === 0) r = i; });
  return { kind: 'hydraulic', r, dead, target: 'valve', labels: T.labels, asset: 'Hydraulic circuit, main valve', tier: T.tier };
}

// ------------------------------------------------------------------------ the tools
const TOOLS = {
  check_inputs: { name: 'Check the sensor data', run(c, k) {
    if (c.kind === 'engine') { const d = c.gain ? rul.drift(c.sensor, c.gain) : { psi: 0 }; k.inputs = d.psi < PSI_TRIGGER; const f = c.gain ? rul.api.D.model.features[c.sensor].replace('_', ' ') : '';
      return c.gain ? `${words(f)} has shifted from its reference: PSI ${d.psi.toFixed(2)}, trigger ${PSI_TRIGGER.toFixed(2)}.` : 'All 14 sensor inputs match their reference distribution.'; }
    if (c.kind === 'hydraulic') { k.inputs = c.dead.length <= 2; return c.dead.length ? `${c.dead.length} of 17 sensors are not reporting: ${c.dead.join(', ')}.` : 'All 17 sensors are reporting.'; }
    k.inputs = true; return 'One 1,024-sample window at 12 kHz from the drive-end accelerometer. Complete, no gaps.'; } },
  predict: { name: 'Run the model', run(c, k) {
    if (c.kind === 'engine') { const n = rul.api.D.cycles[c.u], w = rul.windowAt(rul.record(c.u, c.sensor, c.gain), n); k.value = rul.api.M.predict(w); k.window = w; k.alert = k.value < RUL_ALERT; k.finding = `${k.value.toFixed(0)} cycles of life left`; return `Predicted remaining life: ${k.value.toFixed(0)} cycles. The alert line is ${RUL_ALERT}.`; }
    if (c.kind === 'bearing') { const B = bearing.api, it = c.item, p = B.M.predict(B.sig[it.rec].slice(it.start, it.start + 1024)), i = p.indexOf(Math.max(...p)); k.alert = i > 0; k.p = p[i]; k.finding = i ? `${lower(B.D.model.classes[i])} fault` : 'no fault'; return `${words(k.finding)}, at ${pct(p[i], 1)} confidence.`; }
    const p = hyd.predict(c.r, c.dead, c.target), i = p.indexOf(Math.max(...p)); k.p = p[i]; k.alert = i !== c.labels.length - 1; k.finding = `valve condition "${c.labels[i]}"`; return `Valve condition: ${c.labels[i]}, at ${pct(p[i])} confidence.`; } },
  measure_uncertainty: { name: 'Measure the uncertainty', run(c, k) { const iv = rul.api.M.interval(k.window), cov = rul.api.D.uncertainty.realised_coverage; k.uncertainty = true; k.calibrated = cov >= NOMINAL - .1; return `80% interval ${iv.lo.toFixed(0)} to ${iv.hi.toFixed(0)} cycles, but intervals like this contain the truth only ${pct(cov)} of the time.`; } },
  read_model_card: { name: 'Read the model’s validation record', run(c, k) {
    k.card = true;
    if (c.kind === 'engine') { k.cleared = false; k.why = 'the model’s interval is not calibrated'; return 'Authorised for Tier 3, advisory use only, and trained on simulated engines.'; }
    if (c.kind === 'bearing') { const u = bearing.api.D.card.unseen_bearing_experiment, ok = bearing.api.D.gate_passed && u.tier2_gate_passed; k.cleared = ok; k.why = 'the model fails the Tier 2 gate'; return `Tier 2 gate: ${bearing.api.D.gate_passed ? 'pass' : 'fail'} on held-out recordings, ${u.tier2_gate_passed ? 'pass' : 'fail'} on bearings it never met (${pct(u.per_class_metrics.slice(1).reduce((s, r) => s + r.recall, 0) / 3)} of faults named correctly).`; }
    const t = hyd.api.D.targets[c.target], w = t.worst_class_recall; k.cleared = w >= .98; k.why = `the model finds only ${pct(w)} of its worst condition`; return `Worst condition found ${pct(w)} of the time. Tier 2 needs 98%.`; } },
  compare_explanations: { name: 'Compare the explanations', run(c, k) { const v = xai.verdict(c.item, xai.api.D.threshold); k.explained = true; k.explain = v.state; return `${v.title.replace(/^[✓✕] /, '')}. ${v.text}`; } },
  match_escalation: { name: 'Look up the escalation matrix', run(c, k) { const t = TIERS[c.tier]; k.route = t; return `Tier ${c.tier}, ${t.name}: ${t.authority}, response time ${t.response.toLowerCase()}.`; } },
  open_data_ticket: { name: 'Draft a data-quality ticket', run(c, k) { k.draft = { type: 'Data-quality ticket', title: `${c.asset}, restore the sensors`, to: 'Model Review Committee and instrument technician', steps: 'Check calibration and wiring. Hold this model’s output for the asset until the inputs are back in range. Inspect the asset by the normal method meanwhile.' }; return 'Ticket drafted. No maintenance work is proposed from this data.'; } },
  draft_work_order: { name: 'Draft the work order', run(c, k) { const t = k.route, adv = !k.cleared; k.draft = { type: adv ? 'Inspection request' : 'Work order', title: `${c.asset}, ${k.finding}`, to: t.authority, steps: adv ? `Inspect and confirm the condition before any part is ordered, because ${k.why}. ${t.human}.` : `${t.action}. ${t.human}.` }; return adv ? 'Drafted as an inspection request, because the model is not cleared to raise work by itself.' : 'Work order drafted.'; } },
  log_no_action: { name: 'Draft a log entry', run(c, k) { k.draft = { type: 'Log entry', title: `${c.asset}, ${k.finding}`, to: 'Maintenance log', steps: 'No work proposed. Keep monitoring at the normal interval.' }; return 'Nothing crossed an alert line, so only a log entry is proposed.'; } }
};

/** One planning turn: what is still unknown decides the next tool. */
export function plan(c, k) {
  if (k.inputs === undefined) return ['check_inputs', 'A prediction is only as good as its inputs, so they come first.'];
  if (!k.inputs) return k.draft ? null : ['open_data_ticket', 'The inputs are not trustworthy, so the model is not run.'];
  if (!k.finding) return ['predict', 'The inputs are sound.'];
  if (!k.alert) return k.draft ? null : ['log_no_action', 'There is no alert to escalate.'];
  if (c.kind === 'engine' && !k.uncertainty) return ['measure_uncertainty', 'A life estimate needs a range before anyone acts on it.'];
  if (!k.card) return ['read_model_card', 'There is an alert. What is this model allowed to decide?'];
  if (c.kind === 'bearing' && !k.explained) return ['compare_explanations', 'A Tier 2 alert needs an explanation on record.'];
  if (!k.route) return ['match_escalation', 'The alert stands, so it needs an owner and a deadline.'];
  if (!k.draft) return ['draft_work_order', 'The owner needs something concrete to approve.'];
  return null;
}
export function run(c) { const k = {}, log = []; for (let i = 0; i < 12; i++) { const p = plan(c, k); if (!p) break; log.push({ tool: p[0], name: TOOLS[p[0]].name, reason: p[1], result: TOOLS[p[0]].run(c, k) }); } return { known: k, log }; }
export const cases = CASES;

const S = { id: 'engine', token: 0 };
export async function open(el) {
  el.innerHTML = `<div class="top"><h1>An agent does the checks, and a person makes the decision</h1>
  <p class="read">Pick a situation and run it. The agent works through the PM-GOV layers one tool at a time, using the live models from the other pages, and changes course when a check fails. It ends with a draft for a person to approve, change or refuse.</p></div>
  <div class="bench"><form class="ctl" id="agt-form"><label for="agt-c" style="display:block">Situation<select id="agt-c" style="margin-top:6px">${Object.entries(CASES).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join('')}</select></label>
    <button class="go" id="agt-go">Run the agent</button><small>This agent follows written rules and uses no language model, so the same situation always gives the same steps. Nothing leaves this page.</small></form>
  <div class="stage"><style>.trace{list-style:none;margin:0;padding:0;counter-reset:s}.trace li{counter-increment:s;display:grid;grid-template-columns:36px minmax(0,1fr);gap:2px 12px;padding:12px 0;border-bottom:1px solid var(--rule)}.trace li::before{content:counter(s);grid-row:1/4;font-size:24px;line-height:1.1;font-weight:700;color:var(--blue)}.trace em{color:var(--soft);font-style:normal}.draft{border:2px solid var(--ink);padding:18px 20px;display:grid;gap:8px}.draft .btn{display:flex;flex-wrap:wrap;gap:8px;margin-top:6px}</style>
    <ol class="trace" id="agt-l" aria-live="polite"></ol><div id="agt-d"></div></div></div>`;
  $('#agt-c').value = S.id; $('#agt-c').onchange = e => { S.id = e.target.value; go(); };
  $('#agt-form').onsubmit = e => { e.preventDefault(); go(); };
  await go(true);
}
async function go(instant) {
  const my = ++S.token, C = CASES[S.id], list = $('#agt-l'), box = $('#agt-d'); list.innerHTML = ''; box.innerHTML = '';
  await C.needs.ready(); if (my !== S.token) return;
  const c = C.make(), r = run(c), t0 = new Date(), quick = instant === true || matchMedia('(prefers-reduced-motion:reduce)').matches;
  for (const s of r.log) { if (!quick) await new Promise(f => setTimeout(f, 420)); if (my !== S.token) return;
    list.insertAdjacentHTML('beforeend', `<li><b>${s.name}</b><em>${s.reason}</em><span>${esc(s.result)}</span></li>`); }
  const d = r.known.draft;
  const rec = { record: 'PM-GOV decision record (demonstration)', asset: c.asset, tier: c.tier, opened: t0.toISOString(), steps: r.log.map(({ tool, reason, result }) => ({ tool, reason, result })), draft: d, decision: null };
  box.innerHTML = `<div class="draft"><div><span class="note">${esc(d.type)}, draft</span><h2>${esc(d.title)}</h2></div><p><b>To:</b> ${esc(d.to)}</p><p class="read">${esc(d.steps)}</p>
    <label for="agt-why"><b>Reason</b> <span class="note">(required to change or refuse)</span></label><input type="text" id="agt-why" autocomplete="off">
    <div class="btn"><button class="go" data-a="Approved">Approve</button><button data-a="Changed">Change it</button><button data-a="Refused">Refuse</button></div><p id="agt-m" role="status"></p></div>`;
  box.querySelector('.btn').onclick = e => {
    const a = e.target.dataset.a, why = $('#agt-why').value.trim(); if (!a) return;
    if (a !== 'Approved' && !why) { $('#agt-m').textContent = 'Give a reason first. Overrides without a reason cannot be reviewed later (Section 4.4).'; $('#agt-why').focus(); return; }
    rec.decision = { by: 'person', outcome: a, reason: why || null, at: new Date().toISOString() };
    const j = JSON.stringify(rec, null, 2);
    box.innerHTML = `<div class="draft"><h2>${a} by a person</h2><p class="read">The checks, the reasons, the draft and the decision are kept together in one record. This page does not store it: copy it if you want to keep it.</p><div class="btn"><button class="go" id="agt-copy">Copy the record</button><button id="agt-again">Run it again</button></div><p id="agt-m" role="status"></p><details><summary>Show the record</summary><pre class="scroll" style="font-size:13px">${esc(j)}</pre></details></div>`;
    $('#agt-again').onclick = () => go();
    $('#agt-copy').onclick = async () => { try { await navigator.clipboard.writeText(j); $('#agt-m').textContent = 'Copied.'; } catch { $('details', box).open = true; $('#agt-m').textContent = 'Copying is blocked here. Select the text below instead.'; } };
  };
}

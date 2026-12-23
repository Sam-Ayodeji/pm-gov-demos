// Small DOM and SVG helpers shared by the pages. No library.
export const $ = (s, r = document) => r.querySelector(s);
export const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const pct = (v, d = 0) => (v * 100).toFixed(d) + '%';
export const num = (v, d = 0) => v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
export const money = v => v >= 1e6 ? '$' + (v / 1e6).toFixed(2) + 'M' : '$' + num(v);
export const words = s => { s = s.replace(/_/g, ' '); return s[0].toUpperCase() + s.slice(1); };

const cache = {};
/** Fetch a JSON data file once, reporting progress in the page while it downloads. */
export function load(name) {
  return cache[name] ??= (async () => {
    const box = $('#load'), bar = $('progress', box), say = $('p', box);
    box.hidden = false; bar.removeAttribute('value'); say.textContent = 'Loading the trained model and its data…';
    try {
      const r = await fetch('data/' + name);
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      const rd = r.body.getReader(), parts = []; let got = 0;
      for (;;) {
        const { done, value } = await rd.read(); if (done) break;
        parts.push(value); got += value.length; say.textContent = `Loading the trained model and its data: ${(got / 1e6).toFixed(1)} MB`;
      }
      const j = JSON.parse(await new Blob(parts).text());
      box.hidden = true; return j;
    } catch (e) {
      delete cache[name]; bar.hidden = true;
      say.textContent = location.protocol === 'file:'
        ? 'This page has to be served, not opened as a file. In the docs folder run "python3 -m http.server", then open http://localhost:8000.'
        : `The data file did not load (${e.message}). Check the connection and reload the page.`;
      throw e;
    }
  })();
}
/** Let the browser paint, then run heavy work; later calls replace earlier ones. */
export function later(fn, ms = 0) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

export const figs = rows => `<div class="figs">${rows.map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join('')}</div>`;
export const bars = rows => `<div class="bars">${rows.map(([l, v, o = {}]) =>
  `<span>${l}</span><i style="--w:${(v * 100).toFixed(1)}%;${o.color ? `--c:${o.color};` : ''}">${o.at != null ? `<u style="--at:${o.at * 100}%"></u>` : ''}</i><span>${o.text ?? pct(v)}</span>`).join('')}</div>`;
export function matrix(cm, labels, title) {
  return `<div class="scroll"><table class="cm"><caption class="note" style="text-align:start;padding-bottom:6px">${title}</caption>
  <tr><th></th>${labels.map(l => `<th scope="col">${l}</th>`).join('')}</tr>${cm.map((r, i) => {
    const s = r.reduce((a, b) => a + b, 0) || 1;
    return `<tr><th scope="row">${labels[i]}</th>${r.map((v, j) => {
      const a = v / s, c = i === j ? 'var(--blue)' : 'var(--rust)';
      return `<td style="background:color-mix(in srgb,${c} ${v ? Math.round(12 + a * 48) : 0}%,var(--bg))">${v}</td>`;
    }).join('')}</tr>`;
  }).join('')}</table></div>`;
}

const ticks = (lo, hi, n) => {
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), m = raw / p;
  const s = (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p, o = [];
  for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + s * 1e-6; v += s) o.push(+v.toPrecision(12));
  return o;
};
/** A redrawn-on-resize SVG chart. `opt()` returns the spec, so state is read at draw time. */
export class Chart {
  constructor(el, spec) {
    this.el = el; this.spec = spec; el.classList.add('plot'); this.w = 0;
    this.ro = new ResizeObserver(() => { if (el.clientWidth && el.clientWidth !== this.w) this.draw(); }); this.ro.observe(el);
  }
  draw() {
    const W = this.w = this.el.clientWidth; if (!W) return;
    const o = this.spec(), H = o.h || 280, m = { t: o.top ?? 14, r: o.right ?? 14, b: 44, l: o.left ?? 48 };
    const lx = o.logx ? Math.log10 : v => v, x0 = lx(o.x[0]), x1 = lx(o.x[1]);
    const X = v => m.l + (lx(v) - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => H - m.b - (v - o.y[0]) / (o.y[1] - o.y[0]) * (H - m.t - m.b);
    const g = [], fx = o.fx || (v => num(v)), fy = o.fy || (v => num(v));
    for (const v of o.yt || ticks(o.y[0], o.y[1], 4)) g.push(`<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l - 8}" y="${Y(v) + 5}" text-anchor="end">${fy(v)}</text>`);
    const xt = o.xt || ticks(o.x[0], o.x[1], W < 460 ? 4 : 7);
    for (const v of xt) g.push(`<text x="${X(v)}" y="${H - m.b + 19}" text-anchor="middle">${fx(v)}</text>`);
    g.push(`<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>`);
    if (o.xl) g.push(`<text x="${(m.l + W - m.r) / 2}" y="${H - 5}" text-anchor="middle">${o.xl}</text>`);
    const c = {
      X, Y, W, H, m,
      line: (p, col, w = 2, dash = '') => g.push(`<path d="${p.map((q, i) => (i ? 'L' : 'M') + X(q[0]).toFixed(1) + ' ' + Y(q[1]).toFixed(1)).join('')}" fill="none" stroke="${col}" stroke-width="${w}" stroke-linejoin="round" ${dash && `stroke-dasharray="${dash}"`}/>`),
      band: (p, col, op = .2) => g.push(`<path d="${p.map((q, i) => (i ? 'L' : 'M') + X(q[0]).toFixed(1) + ' ' + Y(q[1]).toFixed(1)).join('')}${p.slice().reverse().map(q => 'L' + X(q[0]).toFixed(1) + ' ' + Y(q[2]).toFixed(1)).join('')}Z" fill="${col}" opacity="${op}"/>`),
      dot: (x, y, col, r = 5, extra = '') => g.push(`<circle cx="${X(x).toFixed(1)}" cy="${Y(y).toFixed(1)}" r="${r}" fill="${col}" stroke="var(--bg)" stroke-width="1.5" ${extra}/>`),
      v: (x, col, dash = '') => g.push(`<line x1="${X(x)}" x2="${X(x)}" y1="${m.t}" y2="${H - m.b}" stroke="${col}" stroke-width="1.5" ${dash && `stroke-dasharray="${dash}"`}/>`),
      hz: (y, col, dash = '4 4') => g.push(`<line x1="${m.l}" x2="${W - m.r}" y1="${Y(y)}" y2="${Y(y)}" stroke="${col}" stroke-width="1.5" stroke-dasharray="${dash}"/>`),
      rect: (a, b, col, op = .12) => g.push(`<rect x="${X(a)}" width="${Math.max(0, X(b) - X(a))}" y="${m.t}" height="${H - m.t - m.b}" fill="${col}" opacity="${op}"/>`),
      text: (x, y, s, a = 'start', cls = 'k') => g.push(`<text class="${cls}" x="${x}" y="${y}" text-anchor="${a}" style="paint-order:stroke;stroke:var(--bg);stroke-width:4px;stroke-linejoin:round">${s}</text>`),
      raw: s => g.push(s)
    };
    o.draw(c);
    this.el.innerHTML = `<svg height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(o.alt || '')}">${g.join('')}</svg>`;
    if (o.hover) {
      const inv = px => { const v = x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0); return o.logx ? 10 ** v : v; };
      const tip = document.createElement('div'); tip.className = 'tip'; tip.hidden = true; this.el.append(tip);
      const svg = this.el.firstChild;
      const move = e => {
        const b = svg.getBoundingClientRect(), px = e.clientX - b.left, py = e.clientY - b.top;
        const h = px < m.l - 6 || px > W - m.r + 6 ? null : o.hover(inv(px), px, py, c);
        tip.hidden = !h; if (!h) return;
        tip.innerHTML = h.html; const tx = X(h.x), tw = tip.offsetWidth;
        tip.style.left = Math.max(0, Math.min(W - tw, tx + 12 + tw > W ? tx - tw - 12 : tx + 12)) + 'px'; tip.style.top = (h.y != null ? Math.max(0, Y(h.y) - 40) : m.t) + 'px';
      };
      svg.addEventListener('pointermove', move); svg.addEventListener('pointerdown', move);
      svg.addEventListener('pointerleave', () => { tip.hidden = true; });
      if (o.click) { svg.style.cursor = 'pointer'; svg.addEventListener('click', e => { const b = svg.getBoundingClientRect(); o.click(inv(e.clientX - b.left), e.clientX - b.left, e.clientY - b.top, c); }); }
    }
  }
}

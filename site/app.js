import { $, $$, fmt, pct, slider, chart, legend, setStatus, rng, normPdf } from './kit.js';
import * as C from './credit.js';

const M = (v) => `$${fmt(v, v < 10 ? 2 : 1)}M`;
const K = (v) => `$${fmt(v / 1000, v < 10000 ? 1 : 0)}M`;
let book = null;

// ───────── Layer 1 ─────────
const E = slider('E', { fmt: K, onInput: drawFirm });
const SE = slider('sE', { fmt: (v) => pct(v, 0), onInput: drawFirm });
const D = slider('D', { fmt: K, onInput: drawFirm });
$$('#firms button').forEach((b) => b.addEventListener('click', () => { const [e, s, d] = b.dataset.f.split(',').map(Number); E.set(e); SE.set(s); D.set(d); drawFirm(); }));
function drawFirm() {
  const e = E.get(), s = SE.get(), d = D.get(), a = C.analyzeFirm(e, s, d);
  const bps = (x) => `${fmt(x * 1e4, x * 1e4 < 10 ? 1 : 0)} bps`;
  $('firm-kpis').innerHTML = `
    <div><dt>Hidden asset value</dt><dd>${K(a.V)}</dd><span>volatility ${pct(a.sV, 1)}</span></div>
    <div><dt>Distance to default</dt><dd>${a.dd.toFixed(2)} σ</dd><span>leverage ${pct(d / (e + d), 0)}</span></div>
    <div><dt>Merton default prob.</dt><dd>${a.pd < 1e-4 ? '< 0.01%' : pct(a.pd, 2)}</dd><span>default only at year-end</span></div>
    <div><dt>First-passage prob.</dt><dd>${a.fp < 1e-4 ? '< 0.01%' : pct(a.fp, 2)}</dd><span>${a.pd > 1e-6 ? `${(a.fp / a.pd).toFixed(1)}× Merton` : 'default any time'}</span></div>
    <div><dt>Merton spread</dt><dd>${bps(a.spread)}</dd><span>from equity alone</span></div>
    <div><dt>CDS spread</dt><dd>${bps(a.fpSpread)}</dd><span>first-passage PD, 40% recovery</span></div>`;
  const mu = 0.08, m = Math.log(a.V) + (mu - a.sV ** 2 / 2), sd = a.sV;
  const lo = Math.max(1, Math.exp(m - 4 * sd), d * 0.4), hi = Math.max(Math.exp(m + 3.5 * sd), d * 1.3);
  const xs = Array.from({ length: 240 }, (_, k) => lo + (hi - lo) * k / 239), pdf = xs.map((x) => normPdf((Math.log(x) - m) / sd) / (x * sd));
  const pk = Math.max(...pdf);
  chart($('firm-chart'), {
    title: 'Distribution of asset value in one year', x: { label: 'asset value in one year ($ thousands)', fmt: (v) => fmt(v / 1000, 0) + 'k' }, y: { min: 0, max: pk * 1.12, ticks: [], fmt: () => '' }, padL: 14,
    series: [
      { type: 'area', x: xs.filter((x) => x <= d), y: pdf.filter((_, k) => xs[k] <= d), color: 'var(--dn)', opacity: 0.35, width: 0 },
      { x: xs, y: pdf, color: 'var(--ice)', width: 2 },
    ],
    vlines: [{ x: d, color: 'var(--dn)', label: 'debt: default below here', dash: false }, { x: a.V, color: 'var(--ink-3)', label: 'assets today', right: true, dy: 16 }],
  });
  $('firm-legend').innerHTML = legend([['var(--ice)', 'where assets could be in a year'], ['var(--dn)', 'default zone (Merton)']]);
  $('firm-note').innerHTML = a.fp > 2 * a.pd && a.pd > 1e-4
    ? `Allowing default at any time multiplies the probability by <b>${(a.fp / a.pd).toFixed(1)}×</b>, the short-horizon understatement in Merton that the project corrects. Turned into a CDS spread, that is about <b>${bps(a.fpSpread)}</b> where raw Merton says ${bps(a.spread)}.`
    : a.pd < 1e-4 ? 'Assets sit so far above the debt that both models put default risk near zero, an investment-grade profile.' : `Merton and first-passage give ${pct(a.pd, 2)} and ${pct(a.fp, 2)}.`;
}

// ───────── Layer 2 ─────────
const RHO = slider('rho', { fmt: (v) => v.toFixed(2), onInput: () => schedule() });
const BUD = slider('bud', { fmt: (v) => pct(v, 0), onInput: () => drawHedge() });
let sim = null, stats = null, timer = 0;
function schedule() { clearTimeout(timer); timer = setTimeout(runPortfolio, 80); }
function runPortfolio() {
  const rho = RHO.get();
  sim = C.riskContributions(book, rho, 50000, rng(42 + Math.round(rho * 100)).n);
  stats = C.decompose(sim.losses);
  const s = stats.sorted, mx = s[s.length - 1], bins = 60, w = Math.max(mx, 1) / bins, cnt = new Array(bins).fill(0);
  for (const v of s) cnt[Math.min(bins - 1, Math.floor(v / w))]++;
  const xs = cnt.map((_, b) => (b + 0.5) * w);
  chart($('loss-chart'), {
    title: 'Portfolio loss distribution', x: { min: 0, max: Math.max(mx, stats.p999 * 1.05), label: 'portfolio loss ($ millions)', fmt: (v) => `$${fmt(v)}M` }, y: { log: true, min: 0.8, max: 60000, fmt: (v) => fmt(v) },
    series: [{ type: 'bars', x: xs, y: cnt.map((c) => (c > 0 ? c : NaN)), color: xs.map((x) => (x >= stats.var ? 'var(--dn)' : 'rgba(191,227,255,.45)')), gap: 0.9 }],
    vlines: [{ x: stats.el, color: 'var(--up)', label: `expected ${M(stats.el)}` }, { x: stats.var, color: 'var(--amber)', label: `99% VaR ${M(stats.var)}`, dy: 16 }, { x: stats.p999, color: 'var(--dn)', label: `99.9% ${M(stats.p999)}`, dy: 32, right: true }],
  });
  $('loss-legend').innerHTML = legend([['var(--dn)', 'worst 1% of scenarios'], ['var(--up)', 'expected loss', true]]);
  $('pf-kpis').innerHTML = `
    <div><dt>Expected loss</dt><dd>${M(stats.el)}</dd><span>covered by reserves</span></div>
    <div><dt>99% credit VaR</dt><dd>${M(stats.var)}</dd><span>unexpected ${M(stats.ul)}</span></div>
    <div><dt>99% Expected Shortfall</dt><dd>${M(stats.es)}</dd><span>average of the worst 1%</span></div>
    <div><dt>1-in-1,000 loss</dt><dd>${M(stats.p999)}</dd><span>${(stats.p999 / stats.el).toFixed(1)}× expected</span></div>`;
  drawRhoCurve();
  drawHedge();
}
let curve = null;
function drawRhoCurve() {
  if (!curve) {
    const rs = [], el = [], tail = [];
    for (let r = 0; r <= 0.6001; r += 0.05) { const L = C.simulateLosses(book, r, 12000, rng(900 + Math.round(r * 100)).n), d = C.decompose(L); rs.push(+r.toFixed(2)); el.push(d.el); tail.push(d.p999); }
    curve = { rs, el, tail };
  }
  const rho = RHO.get();
  chart($('rho-chart'), {
    title: 'Expected and 99.9th percentile loss against correlation', x: { label: 'default correlation ρ', fmt: (v) => v.toFixed(1) }, y: { min: 0, fmt: (v) => `$${fmt(v)}M` },
    series: [{ x: curve.rs, y: curve.tail, color: 'var(--dn)', width: 2.2 }, { x: curve.rs, y: curve.el, color: 'var(--up)', width: 2.2 }],
    marks: [{ x: rho, y: stats.p999, color: 'var(--dn)' }, { x: rho, y: stats.el, color: 'var(--up)' }],
    hover: (x) => { const k = Math.max(0, Math.min(curve.rs.length - 1, Math.round(x / 0.05))); return { x: curve.rs[k], html: `ρ ${curve.rs[k].toFixed(2)} · expected <b>${M(curve.el[k])}</b> · 99.9% <b>${M(curve.tail[k])}</b>` }; },
  });
  $('rho-legend').innerHTML = legend([['var(--dn)', '1-in-1,000 loss'], ['var(--up)', 'expected loss (flat)']]);
}
function drawConcentration() {
  const hhi = C.herfindahl(book.exposure), sec = C.sectorExposure(book.exposure, book.sectors), vals = Object.values(sec), shhi = C.herfindahl(vals), tot = vals.reduce((a, b) => a + b, 0);
  $('conc-text').innerHTML = `By name the book looks diversified: <b>${fmt(1 / hhi)}</b> effective names out of 100. By sector it isn't: <b>${(1 / shhi).toFixed(1)}</b> effective sectors, with Energy alone at ${pct(sec.Energy / tot, 0)}. If same-sector companies default together, name-level diversification hides the real tail.`;
  $('sectors').innerHTML = Object.entries(sec).sort((a, b) => b[1] - a[1]).map(([k, v]) => `<div><span>${k}</span><i class="${k === 'Energy' ? 'big' : ''}" style="width:${(v / tot) * 100 * 2}%"></i><span>${pct(v / tot, 0)}</span></div>`).join('');
}

// ───────── Layer 3 ─────────
let sp = null, fullCost = 0;
function hedgeAt(frac) { return C.greedyHedge(book, sp, frac * fullCost, sim.riskShare); }
function drawHedge() {
  if (!sim) return;
  const frac = BUD.get(), base = C.hedgedEs(book, sim, new Array(100).fill(0)), h = hedgeAt(frac), es = C.hedgedEs(book, sim, h.hedges);
  const n = h.hedges.filter((x) => x > 0).length;
  $('hedge-kpis').innerHTML = `
    <div><dt>Premium spent</dt><dd>${M(h.cost)}<small>/yr</small></dd><span>of ${M(fullCost)} to insure all</span></div>
    <div><dt>Names insured</dt><dd>${n}</dd><span>of 100</span></div>
    <div><dt>99% ES after hedging</dt><dd>${M(es)}</dd><span>from ${M(base)}: <b class="up-t">${pct(1 - es / base, 0)}</b> less</span></div>`;
  const xs = [], ys = [];
  for (let f = 0; f <= 1.0001; f += 0.05) { xs.push(f); ys.push(C.hedgedEs(book, sim, hedgeAt(f).hedges)); }
  const marks = [{ x: frac, y: es, color: 'var(--ice)' }];
  const rho = RHO.get();
  if (Math.abs(rho - 0.2) < 0.001) marks.push({ x: 0.2, y: base * 0.76, color: 'var(--up)', label: 'optimiser −24% (project)' });
  chart($('front-chart'), {
    title: 'Expected shortfall against hedging budget', x: { label: 'budget, share of insuring every name', fmt: (v) => pct(v, 0) }, y: { min: 0, fmt: (v) => `$${fmt(v)}M` },
    series: [{ type: 'area', x: xs, y: ys, color: 'var(--ice)', opacity: 0.1 }], marks,
    hover: (f) => { const k = Math.max(0, Math.min(xs.length - 1, Math.round(f / 0.05))); return { x: xs[k], html: `budget ${pct(xs[k], 0)} · ES <b>${M(ys[k])}</b> (${pct(1 - ys[k] / base, 0)} cut)` }; },
  });
  $('front-legend').innerHTML = legend([['var(--ice)', 'greedy hedge (live)'], ...(Math.abs(rho - 0.2) < 0.001 ? [['var(--up)', 'SLSQP optimiser at ρ = 0.20, 20% budget (project result)']] : [])]);
  drawBrief(base, es, h, n);
}

// ───────── Layer 4 ─────────
function drawBrief(base, es, h, n) {
  const sec = C.sectorExposure(book.exposure, book.sectors), tot = book.exposure.reduce((a, b) => a + b, 0);
  const excess = sim.riskShare.map((r, i) => [r - sim.expShare[i], i]).sort((a, b) => b[0] - a[0]).slice(0, 5).map(([, i]) => i);
  const paras = C.briefing({
    nNames: 100, total: tot, avgPd: book.pd.reduce((a, b) => a + b, 0) / 100, el: stats.el, es: stats.es, ul: stats.ul,
    sectorExp: sec, effSectors: 1 / C.herfindahl(Object.values(sec)), effNames: 1 / C.herfindahl(book.exposure),
    topRisk: excess, hedgeCost: h.cost, nHedged: n, baseEs: base, hedgedEs: es, esCut: (1 - es / base) * 100,
  });
  const bold = (t) => t.replace(/(\$[\d,.]+M(?:\/yr)?|\d+(?:\.\d+)?%|effective [\d.]+ sectors|\b\d+ names\b)/g, '<b>$1</b>');
  $('brief-text').innerHTML = paras.map((p) => `<p>${bold(p)}</p>`).join('');
  $('brief-src').textContent = `Generated from ρ = ${RHO.get().toFixed(2)} and a ${pct(BUD.get(), 0)} hedging budget, through the project's template_briefing().`;
}

(async () => {
  try {
    drawFirm();
    book = await (await fetch('book.json')).json();
    sp = C.spreads(book); fullCost = book.exposure.reduce((a, e, i) => a + e * sp[i], 0);
    drawConcentration();
    runPortfolio();
    setStatus('All four layers running in your browser · ported from the Python');
  } catch (e) { console.error(e); setStatus('Something went wrong loading the models.', false); }
})();

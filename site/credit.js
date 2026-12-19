// Port of the credit-system layers: merton_model.py, first_passage.py, copula.py, portfolio_risk.py,
// optimization.py (greedy hedge) and ai_agent.py's template briefing.
import { normCdf as N, normInv } from './kit.js';

// ───────── Layer 1 ─────────
export function mertonEquity(V, sV, D, r, T) {
  const d1 = (Math.log(V / D) + (r + 0.5 * sV * sV) * T) / (sV * Math.sqrt(T)), d2 = d1 - sV * Math.sqrt(T);
  return { E: V * N(d1) - D * Math.exp(-r * T) * N(d2), d1 };
}
// Solves E = call(V), sigma_E*E = N(d1)*sigma_V*V by damped Newton from fsolve's starting point.
export function solveAssets(E, sE, D, r, T) {
  let V = E + D * Math.exp(-r * T), s = sE * E / V;
  const f = (V, s) => { const m = mertonEquity(V, s, D, r, T); return [m.E - E, N(m.d1) * s * V - sE * E]; };
  for (let it = 0; it < 100; it++) {
    const F = f(V, s); if (Math.abs(F[0]) < 1e-9 * E && Math.abs(F[1]) < 1e-9 * E) break;
    const hV = V * 1e-7, hs = s * 1e-7, a = f(V + hV, s), b = f(V, s + hs);
    const J = [[(a[0] - F[0]) / hV, (b[0] - F[0]) / hs], [(a[1] - F[1]) / hV, (b[1] - F[1]) / hs]];
    const det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
    let dV = (F[0] * J[1][1] - F[1] * J[0][1]) / det, ds = (J[0][0] * F[1] - J[1][0] * F[0]) / det, lam = 1;
    while ((V - lam * dV <= 0 || s - lam * ds <= 0) && lam > 1e-6) lam /= 2;
    V -= lam * dV; s -= lam * ds;
  }
  return { V, sV: s };
}
export const distanceToDefault = (V, sV, D, mu, T) => (Math.log(V / D) + (mu - 0.5 * sV * sV) * T) / (sV * Math.sqrt(T));
export const creditSpread = (V, E, D, r, T) => -(1 / T) * Math.log((V - E) / (D * Math.exp(-r * T)));
export function firstPassagePd(V0, sV, B, mu, T) {
  const m = mu - 0.5 * sV * sV, a = Math.log(B / V0), sq = Math.sqrt(T);
  return N((a - m * T) / (sV * sq)) + Math.exp(2 * m * a / (sV * sV)) * N((a + m * T) / (sV * sq));
}
export function analyzeFirm(E, sE, D, r = 0.045, T = 1, mu = 0.08) {
  const { V, sV } = solveAssets(E, sE, D, r, T), dd = distanceToDefault(V, sV, D, mu, T);
  const pd = N(-dd), fp = firstPassagePd(V, sV, D, mu, T);
  return { V, sV, dd, pd, fp, spread: creditSpread(V, E, D, r, T), fpSpread: -Math.log(1 - Math.min(fp, 0.999999)) * 0.6 };
}

// ───────── Layer 2 ─────────
// Losses for each scenario; z() supplies standard normals in numpy's order (M first, then Z row by row).
export function simulateLosses(book, rho, n, z, hedges = null) {
  const k = book.pd.length, thr = book.pd.map((p) => normInv(p)), sr = Math.sqrt(rho), si = Math.sqrt(1 - rho);
  const lpn = book.exposure.map((e, i) => (e - (hedges ? hedges[i] : 0)) * (1 - book.recovery[i]));
  const M = new Float64Array(n); for (let s = 0; s < n; s++) M[s] = z();
  const L = new Float64Array(n);
  for (let s = 0; s < n; s++) { let l = 0; const m = sr * M[s]; for (let i = 0; i < k; i++) if (m + si * z() < thr[i]) l += lpn[i]; L[s] = l; }
  return L;
}
// Same simulation, also returning per-name losses in the tail (risk_contributions).
export function riskContributions(book, rho, n, z, alpha = 0.99) {
  const k = book.pd.length, thr = book.pd.map((p) => normInv(p)), sr = Math.sqrt(rho), si = Math.sqrt(1 - rho);
  const lpn = book.exposure.map((e, i) => e * (1 - book.recovery[i]));
  const M = new Float64Array(n); for (let s = 0; s < n; s++) M[s] = z();
  const D = new Uint8Array(n * k), L = new Float64Array(n);
  for (let s = 0; s < n; s++) { let l = 0; const m = sr * M[s]; for (let i = 0; i < k; i++) if (m + si * z() < thr[i]) { D[s * k + i] = 1; l += lpn[i]; } L[s] = l; }
  const v = percentile(Float64Array.from(L).sort(), alpha * 100), tail = new Float64Array(k); let cnt = 0;
  for (let s = 0; s < n; s++) if (L[s] >= v) { cnt++; for (let i = 0; i < k; i++) if (D[s * k + i]) tail[i] += lpn[i]; }
  const tot = tail.reduce((a, b) => a + b, 0), ex = book.exposure.reduce((a, b) => a + b, 0);
  return { riskShare: Array.from(tail, (t) => t / tot), expShare: book.exposure.map((e) => e / ex), losses: L, D, n, k };
}
export function percentile(sorted, q) { const h = (sorted.length - 1) * q / 100, lo = Math.floor(h), hi = Math.ceil(h); return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]); }
export function decompose(L, alpha = 0.99) {
  const s = Float64Array.from(L).sort(), el = s.reduce((a, b) => a + b, 0) / s.length, v = percentile(s, alpha * 100);
  let t = 0, c = 0; for (const x of s) if (x >= v) { t += x; c++; }
  return { el, var: v, es: t / c, ul: v - el, p999: percentile(s, 99.9), sorted: s };
}
export function herfindahl(x) { const t = x.reduce((a, b) => a + b, 0); return x.reduce((a, v) => a + (v / t) ** 2, 0); }
export function sectorExposure(exposure, sectors) { const m = {}; sectors.forEach((s, i) => { m[s] = (m[s] || 0) + exposure[i]; }); return m; }

// ───────── Layer 3 ─────────
// Flat-hazard CDS spread via the credit triangle: s = lambda * (1 - R), lambda = -ln(1 - PD).
export const spreads = (book, R = 0.4) => book.pd.map((p) => -Math.log(1 - p) * (1 - R));
export function greedyHedge(book, sp, budget, riskShare) {
  const order = riskShare.map((r, i) => [r / Math.max(sp[i], 1e-6), i]).sort((a, b) => b[0] - a[0]);
  const h = new Array(book.pd.length).fill(0); let spent = 0;
  for (const [, i] of order) { const c = book.exposure[i] * sp[i]; if (spent + c <= budget) { h[i] = book.exposure[i]; spent += c; } }
  return { hedges: h, cost: spent };
}

// ───────── Layer 4 (template_briefing) ─────────
export function briefing(s) {
  const top = Object.entries(s.sectorExp).sort((a, b) => b[1] - a[1])[0];
  const p = (x) => `${Math.round(x * 100)}%`;
  return [
    `Portfolio risk briefing: the book holds ${s.nNames} names totaling $${s.total.toFixed(0)}M with an average default probability of ${(s.avgPd * 100).toFixed(1)}%. Expected loss is $${s.el.toFixed(1)}M (covered by reserves), but the 99% expected shortfall is $${s.es.toFixed(1)}M, implying $${s.ul.toFixed(1)}M of unexpected loss that economic capital must absorb.`,
    `The dominant concentration is sector-based: ${top[0]} represents $${top[1].toFixed(0)}M (${p(top[1] / s.total)}) of the book, leaving an effective ${s.effSectors.toFixed(1)} sectors of diversification. While the book holds ${s.nNames} names (effective ${s.effNames.toFixed(0)}), same-sector names default together, so this concentration drives the tail.`,
    `Names ${s.topRisk.join(', ')} contribute disproportionately to tail risk relative to their exposure. The recommended hedge spends $${s.hedgeCost.toFixed(2)}M/yr on CDS protection across ${s.nHedged} names, cutting 99% ES from $${s.baseEs.toFixed(1)}M to $${s.hedgedEs.toFixed(1)}M — a ${s.esCut.toFixed(0)}% reduction in tail risk.`,
  ];
}

// Post-hedge losses on a fixed default matrix (common random numbers across hedge choices).
export function hedgedEs(book, sim, hedges, alpha = 0.99) {
  const { D, n, k } = sim, lpn = book.exposure.map((e, i) => (e - hedges[i]) * (1 - book.recovery[i])), L = new Float64Array(n);
  for (let s = 0; s < n; s++) { let l = 0; for (let i = 0; i < k; i++) if (D[s * k + i]) l += lpn[i]; L[s] = l; }
  return decompose(L, alpha).es;
}

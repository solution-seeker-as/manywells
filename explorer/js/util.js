/*
  Copyright (C) 2024 Solution Seeker AS
  Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
  Commercial use requires a license from Solution Seeker AS.

  Data access, derived quantities, colour maps and formatting. Classic script: it fills window.MWT.
*/
(function () {
  'use strict';
  const MWT = (window.MWT = window.MWT || {});
  const D = window.MW_DATA;
  if (!D) {
    document.addEventListener('DOMContentLoaded', () => {
      document.getElementById('loading-text').textContent =
        'data.js is missing: run  uv run python explorer/generate_data.py  from the project root.';
    });
    return;
  }
  MWT.D = D;
  const W = D.well;
  const N = D.meta.n_cells; // N + 1 grid points, index 0 at the bottomhole
  const G = D.meta.g;
  const CBAR = D.meta.c_bar; // Pa per bar
  const T0 = 273.15;

  // The distance from the bottomhole along the path, s = L - MD, at each grid point
  const S = W.md.map((md) => W.L - md);
  const TVD_BH = W.tvd[0];

  // --- Keys and lookups -------------------------------------------------------------------------------------------
  const key = (p_r, u, w_lg) => `${Number(p_r)}|${Number(u)}|${Number(w_lg)}`;

  function caseAt(p_r, u, w_lg) {
    return D.profiles.cases[key(p_r, u, w_lg)];
  }

  // The summary grid's entry nearest to (u, w_lg) at p_r
  function nearestIndex(arr, v) {
    let best = 0;
    for (let k = 1; k < arr.length; k++) if (Math.abs(arr[k] - v) < Math.abs(arr[best] - v)) best = k;
    return best;
  }

  function summaryAt(p_r, u, w_lg) {
    const sm = D.summary;
    return sm.grid[String(p_r)][nearestIndex(sm.u, u)][nearestIndex(sm.w_lg, w_lg)];
  }

  // --- Derived quantities of a root ----------------------------------------------------------------------------------
  const cosAt = (i) => W.cos_incl[Math.max(i - 1, 0)]; // The cell below the point; point 0 takes cell 1's

  function derive(root) {
    if (root._d) return root._d;
    const n = root.p.length;
    const A = W.A;
    const T_r = D.base.T_r;
    const T_s = D.base.T_s;
    const d = {
      rho_m: [], v_m: [], vsg: [], vsl: [], lambda: [], w_g: [], w_l: [], M: [], grav: [], dpdz: [],
      Ta: [], H: [], slip: [], Tc: [], Tac: [],
    };
    for (let i = 0; i < n; i++) {
      const a = root.alpha[i];
      const rho_m = a * root.rho_g[i] + (1 - a) * root.rho_l[i];
      const v_m = a * root.vg[i] + (1 - a) * root.vl[i];
      const vsg = a * root.vg[i];
      const vsl = (1 - a) * root.vl[i];
      d.rho_m.push(rho_m);
      d.v_m.push(v_m);
      d.vsg.push(vsg);
      d.vsl.push(vsl);
      d.lambda.push(vsg / v_m);
      d.w_g.push(A * a * root.rho_g[i] * root.vg[i]);
      d.w_l.push(A * (1 - a) * root.rho_l[i] * root.vl[i]);
      d.M.push(a * root.rho_g[i] * root.vg[i] ** 2 + (1 - a) * root.rho_l[i] * root.vl[i] ** 2);
      const grav = rho_m * G * cosAt(i); // Pa/m along the path
      d.grav.push(grav);
      d.dpdz.push(((grav + root.F[i]) / CBAR) * 100); // bar per 100 m of MD
      const Ta = T_s + (T_r - T_s) * (W.tvd[i] / TVD_BH); // THM-4
      d.Ta.push(Ta);
      d.Tac.push(Ta - T0);
      d.Tc.push(root.T[i] - T0);
      // dT/dMD = -H + Phi_f - Phi_g - Phi_JT (K/km in data.js)
      d.H.push(-(root.dTdmd[i] - root.Phi_f[i] + root.Phi_g[i] + root.Phi_jt[i]));
      d.slip.push(root.vg[i] - root.vl[i]);
    }
    // The pressure budget (bar): DISC-9 summed over the cells, p_0 - p_N = gravity + friction + acceleration
    let grav = 0;
    let fric = 0;
    for (let i = 1; i < n; i++) {
      grav += (W.delta_md[i - 1] * d.grav[i]) / CBAR;
      fric += (W.delta_md[i - 1] * root.F[i]) / CBAR;
    }
    d.budget = { grav, fric, acc: (d.M[n - 1] - d.M[0]) / CBAR };
    root._d = d;
    return d;
  }

  // The momentum row of cell i (DISC-9), its terms in bar
  function momentumCheck(root, i) {
    const d = derive(root);
    const dmd = W.delta_md[i - 1];
    const cos = W.cos_incl[i - 1];
    const dp = root.p[i - 1] - root.p[i];
    const grav = (dmd * d.rho_m[i] * G * cos) / CBAR;
    const fric = (dmd * root.F[i]) / CBAR;
    const acc = (d.M[i] - d.M[i - 1]) / CBAR;
    return { dp, grav, fric, acc, residual: dp - grav - fric - acc, dmd, cos };
  }

  // Linear interpolation of a grid-point array at s (m from the bottomhole)
  function atS(arr, s) {
    if (s <= 0) return arr[0];
    if (s >= W.L) return arr[N];
    const h = W.L / N; // Uniform in MD (GEO-4); refined below if not
    let k = Math.min(N - 1, Math.floor(s / h));
    while (k > 0 && S[k] > s) k--;
    while (k < N - 1 && S[k + 1] < s) k++;
    const f = (s - S[k]) / (S[k + 1] - S[k]);
    return arr[k] + f * (arr[k + 1] - arr[k]);
  }

  function nearestPoint(s) {
    let best = 0;
    for (let k = 1; k <= N; k++) if (Math.abs(S[k] - s) < Math.abs(S[best] - s)) best = k;
    return best;
  }

  // --- Colour maps -------------------------------------------------------------------------------------------------
  const MAPS = {
    viridis: ['#440154', '#482878', '#3e4989', '#31688e', '#26828e', '#1f9e89', '#35b779', '#6ece58', '#fde725'],
    inferno: ['#3b0f70', '#641a80', '#8c2981', '#b73779', '#de4968', '#f7705c', '#fe9f6d', '#fecf92', '#fcfdbf'],
    ice: ['#1e3a5f', '#1d4e89', '#2166ac', '#4393c3', '#74add1', '#92c5de', '#bde0f0', '#e0f3f8', '#ffffff'],
    plasma: ['#0d0887', '#46039f', '#7201a8', '#9c179e', '#bd3786', '#d8576b', '#ed7953', '#fb9f3a', '#f0f921'],
  };
  const hexToRgb = (h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16) / 255);
  const MAP_RGB = Object.fromEntries(Object.entries(MAPS).map(([k, v]) => [k, v.map(hexToRgb)]));

  function cmap(name, t) {
    const stops = MAP_RGB[name];
    const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
    const k = Math.min(stops.length - 2, Math.floor(x));
    const f = x - k;
    return stops[k].map((c, j) => c + f * (stops[k + 1][j] - c));
  }

  function cssGradient(name) {
    return `linear-gradient(90deg, ${MAPS[name].join(', ')})`;
  }

  const REGIME_COLORS = {
    annular: '#f472b6',
    churn: '#fb923c',
    'dispersed-bubbly': '#2dd4bf',
    slug: '#facc15',
    bubbly: '#60a5fa',
  };
  const REGIME_NAMES = {
    annular: 'Annular',
    churn: 'Churn',
    'dispersed-bubbly': 'Dispersed bubbly',
    slug: 'Slug',
    bubbly: 'Bubbly',
  };
  const REGIME_RGB = D.regimes.map((r) => hexToRgb(REGIME_COLORS[r]));

  // The colour of a point from its regime probabilities (percent), blended
  function regimeColor(probs) {
    const c = [0, 0, 0];
    let tot = 0;
    for (let k = 0; k < probs.length; k++) {
      const w = probs[k] ** 2; // Sharpen the blend so that a 60/40 mix leans to the leader
      tot += w;
      for (let j = 0; j < 3; j++) c[j] += w * REGIME_RGB[k][j];
    }
    return c.map((v) => v / (tot || 1));
  }

  // --- Variables the tubing can be coloured by --------------------------------------------------------------------
  const VARS = [
    { key: 'p', name: 'Pressure', sym: 'p', unit: 'bar', map: 'viridis', dec: 1, get: (r) => r.p },
    { key: 'T', name: 'Temperature', sym: 'T', unit: '°C', map: 'inferno', dec: 1, get: (r, d) => d.Tc },
    { key: 'alpha', name: 'Void fraction', sym: 'α', unit: '', map: 'ice', dec: 3, get: (r) => r.alpha },
    { key: 'rho_m', name: 'Mixture density', sym: 'ρm', unit: 'kg/m³', map: 'viridis', dec: 0, get: (r, d) => d.rho_m },
    { key: 'vg', name: 'Gas velocity', sym: 'vg', unit: 'm/s', map: 'plasma', dec: 2, get: (r) => r.vg },
    { key: 'vl', name: 'Liquid velocity', sym: 'vl', unit: 'm/s', map: 'plasma', dec: 2, get: (r) => r.vl },
    { key: 'slip', name: 'Slip, gas minus liquid velocity', sym: 'vg − vl', unit: 'm/s', map: 'plasma', dec: 2,
      get: (r, d) => d.slip },
    { key: 'rho_g', name: 'Gas density', sym: 'ρg', unit: 'kg/m³', map: 'viridis', dec: 1, get: (r) => r.rho_g },
    { key: 'rho_l', name: 'Liquid density', sym: 'ρl', unit: 'kg/m³', map: 'viridis', dec: 1, get: (r) => r.rho_l },
    { key: 'w_g', name: 'Free-gas mass rate', sym: 'wg', unit: 'kg/s', map: 'ice', dec: 2, get: (r, d) => d.w_g },
    { key: 'dpdz', name: 'Pressure gradient', sym: '−dp/dz', unit: 'bar/100 m', map: 'viridis', dec: 2,
      get: (r, d) => d.dpdz },
    { key: 'regime', name: 'Flow regime', sym: '', unit: '', categorical: true },
  ];
  const VAR = Object.fromEntries(VARS.map((v) => [v.key, v]));

  // Fixed ranges over every operating point, so that colours compare between settings
  function computeRanges() {
    for (const v of VARS) {
      if (v.categorical) continue;
      let lo = Infinity;
      let hi = -Infinity;
      for (const c of Object.values(D.profiles.cases)) {
        for (const r of c.roots) {
          for (const x of v.get(r, derive(r))) {
            if (x < lo) lo = x;
            if (x > hi) hi = x;
          }
        }
      }
      v.range = niceRange(lo, hi);
    }
  }

  function niceRange(lo, hi) {
    const step = niceStep((hi - lo) / 5);
    return [Math.floor(lo / step) * step, Math.ceil(hi / step) * step];
  }

  function niceStep(raw) {
    const p = 10 ** Math.floor(Math.log10(raw));
    const m = raw / p;
    return (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p;
  }

  // --- Formatting ---------------------------------------------------------------------------------------------------
  function fmt(v, dec = 2) {
    if (v === null || v === undefined || Number.isNaN(v)) return '–';
    const t = Number(v).toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
    return /^-[0.,]+$/.test(t) ? t.slice(1) : t; // no "-0.00"
  }

  // The stock-tank liquid's density: oil and water by the water-liquid ratio (kg/m³)
  const RHO_L_SC = (1 - W.wlr) * W.rho_o + W.wlr * W.rho_w;

  Object.assign(MWT, {
    W, N, G, CBAR, T0, S, TVD_BH, key, caseAt, summaryAt, nearestIndex, derive, momentumCheck, atS, nearestPoint,
    cmap, cssGradient, MAPS, REGIME_COLORS, REGIME_NAMES, regimeColor, VARS, VAR, computeRanges, niceStep, fmt,
    RHO_L_SC, cosAt,
  });
})();

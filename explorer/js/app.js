/*
  Copyright (C) 2024 Solution Seeker AS
  Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
  Commercial use requires a license from Solution Seeker AS.

  The tour: state, controls, chapters, charts, inspector and tooltips. MWT.start runs once three.js has loaded.
*/
(function () {
  'use strict';
  const MWT = window.MWT;
  const $ = (id) => document.getElementById(id);
  const fmt = (v, d) => MWT.fmt(v, d);

  const SPEEDS = [10, 20, 40, 80, 160];
  const TABS = [
    ['profile', 'Profile'],
    ['budget', 'Budget'],
    ['regimes', 'Regimes'],
    ['heat', 'Heat'],
    ['nodal', 'Nodal'],
    ['choke', 'Choke'],
    ['lift', 'Lift'],
  ];
  const PR_COLORS = { 130: '#f472b6', 145: '#a78bfa', 160: '#38bdf8' };

  const state = {
    ip: 2,
    iu: 6,
    iw: 2,
    rootIndex: null,
    color: 'p',
    tab: 'profile',
    chapter: 0,
    selected: null,
    hover: null,
  };

  let scene;
  let micro = null;
  let chart;
  let libs;

  // --- The current operating point --------------------------------------------------------------------------------
  const P = () => MWT.D.profiles;
  const p_r = () => P().p_r[state.ip];
  const u = () => P().u[state.iu];
  const w_lg = () => P().w_lg[state.iw];
  const currentCase = () => MWT.caseAt(p_r(), u(), w_lg());

  function currentRoot() {
    const c = currentCase();
    if (!c || !c.roots.length) return null;
    if (state.rootIndex !== null && c.roots[state.rootIndex]) return c.roots[state.rootIndex];
    return c.roots[c.op ?? 0];
  }

  function setOperatingPoint(values, keepRoot = false) {
    if (values.p_r !== undefined) state.ip = MWT.nearestIndex(P().p_r, values.p_r);
    if (values.u !== undefined) state.iu = MWT.nearestIndex(P().u, values.u);
    if (values.w_lg !== undefined) state.iw = MWT.nearestIndex(P().w_lg, values.w_lg);
    if (!keepRoot) state.rootIndex = null;
    refresh();
  }

  function refresh() {
    $('s-p_r').value = state.ip;
    $('s-u').value = state.iu;
    $('s-w_lg').value = state.iw;
    $('o-p_r').textContent = `${fmt(p_r(), 0)} bar`;
    $('o-u').textContent = fmt(u(), 1);
    $('o-w_lg').textContent = `${fmt(w_lg(), 1)} kg/s`;
    const root = currentRoot();
    scene.setRoot(root);
    scene.setLift(w_lg());
    scene.setChoke(u());
    scene.colorTubing(root, MWT.VAR[state.color]);
    renderRootPicker();
    renderStatus();
    renderLive();
    renderChart();
    renderColorbar();
    if (state.selected !== null) showInspector(state.selected);
  }

  // --- Live numbers in the text -----------------------------------------------------------------------------------
  function liveValues() {
    const c = currentCase();
    const r = currentRoot();
    const v = {
      p_r: fmt(p_r(), 0),
      u: fmt(u(), 1),
      w_lg: fmt(w_lg(), 1),
      T_lg: fmt(MWT.D.base.T_lg - MWT.T0, 0),
      n_unknowns: String(7 * (MWT.N + 1)),
      n_roots: ['no root', 'one root', 'two roots', 'three roots'][c.roots.length] || `${c.roots.length} roots`,
    };
    if (!r) {
      v.w_res_or_none = 'no operating point: the well does not flow';
      return v;
    }
    const d = MWT.derive(r);
    const n = MWT.N;
    const b = d.budget;
    Object.assign(v, {
      p0: fmt(r.p0, 1),
      pwh: fmt(r.p[n], 1),
      drawdown: fmt(p_r() - r.p0, 1),
      w_res: fmt(r.w_res, 2),
      w_res_or_none: `${fmt(r.w_res, 2)} kg/s of liquid`,
      q_liq: fmt((r.w_res / MWT.RHO_L_SC) * 86400, 0),
      w_g_res: fmt(r.w_g_res, 2),
      alpha_bot: fmt(r.alpha[0], 2),
      alpha_top: fmt(r.alpha[n], 2),
      lambda_bot: fmt(d.lambda[0], 2),
      rho_m_bot: fmt(d.rho_m[0], 0),
      rho_m_top: fmt(d.rho_m[n], 0),
      rho_g_ratio: fmt(r.rho_g[0] / r.rho_g[n], 1),
      total_dp: fmt(p_r() - MWT.D.base.p_s, 0),
      grav: fmt(b.grav, 1),
      fric: fmt(b.fric, 1),
      acc: fmt(b.acc, 1),
      choke_dp: fmt(r.p[n] - MWT.D.base.p_s, 1),
      regime_bot: MWT.REGIME_NAMES[MWT.D.regimes[r.regime[0]]].toLowerCase(),
      regime_top: MWT.REGIME_NAMES[MWT.D.regimes[r.regime[n]]].toLowerCase(),
      vg_top: fmt(r.vg[n], 1),
      vl_top: fmt(r.vl[n], 1),
      T_top: fmt(r.T[n] - MWT.T0, 1),
      choked_text: r.choked
        ? `${fmt(MWT.D.base.p_s / r.p[n], 2)} of the upstream pressure, below 0.54, so the flow is choked`
        : `${fmt(MWT.D.base.p_s / r.p[n], 2)} of the upstream pressure, above 0.54, so the flow is not choked`,
    });
    return v;
  }

  function renderLive() {
    const v = liveValues();
    for (const el of document.querySelectorAll('[data-live]')) el.textContent = v[el.dataset.live] ?? '–';
  }

  // --- Status bar -------------------------------------------------------------------------------------------------
  function renderStatus() {
    const r = currentRoot();
    const c = currentCase();
    const el = $('status');
    if (!r) {
      el.innerHTML = `<span class="pill none">No operating point</span>
        <span class="muted">The tubing-and-choke curve does not meet the inflow curve: the well cannot flow at
        ${fmt(p_r(), 0)} bar with ${fmt(w_lg(), 1)} kg/s of lift gas.</span>`;
      return;
    }
    const isOp = c.op !== null && c.roots[c.op] === r;
    const q = (r.w_res / MWT.RHO_L_SC) * 86400;
    el.innerHTML = `
      <span><span class="k">Bottomhole p<sub>0</sub></span><span class="v">${fmt(r.p0, 1)} bar</span></span>
      <span><span class="k">Wellhead p<sub>N</sub></span><span class="v">${fmt(r.p[MWT.N], 1)} bar</span></span>
      <span><span class="k">Liquid</span><span class="v">${fmt(r.w_res, 2)} kg/s</span>
        <span class="muted small">(${fmt(q, 0)} m³/d)</span></span>
      <span><span class="k">Gas</span><span class="v">${fmt(r.w_g_res, 2)} kg/s</span>
        <span class="muted small">+ ${fmt(w_lg(), 1)} lift</span></span>
      <span class="pill ${r.label}">${r.label}${isOp ? ' · operating point' : ''}</span>
      ${r.choked ? '<span class="pill choked">choked</span>' : ''}`;
  }

  function renderRootPicker() {
    const c = currentCase();
    const el = $('root-picker');
    if (c.roots.length === 0) {
      el.classList.remove('hidden');
      el.innerHTML = '<span class="bad">No root at these settings: the well does not flow.</span>';
      return;
    }
    if (c.roots.length === 1) {
      el.classList.add('hidden');
      return;
    }
    el.classList.remove('hidden');
    const cur = currentRoot();
    el.innerHTML = '<label>Roots</label>' + c.roots
      .map((r, k) => `<button data-k="${k}" class="${r === cur ? 'on' : ''}">
        <span class="${r.label === 'stable' ? 'good' : 'bad'}">${r.label}</span> p<sub>0</sub> ${fmt(r.p0, 1)}, ${fmt(r.w_res, 1)} kg/s</button>`)
      .join(' ');
    for (const b of el.querySelectorAll('button')) {
      b.onclick = () => {
        state.rootIndex = Number(b.dataset.k);
        refresh();
      };
    }
  }

  // --- Colour bar -----------------------------------------------------------------------------------------------------
  function renderColorbar() {
    const v = MWT.VAR[state.color];
    const el = $('colorbar');
    if (v.categorical) {
      el.innerHTML = `<div class="cats">${MWT.D.regimes
        .slice()
        .reverse()
        .map((k) => `<span style="--c:${MWT.REGIME_COLORS[k]}">${MWT.REGIME_NAMES[k]}</span>`)
        .join('')}</div>`;
      return;
    }
    const [lo, hi] = v.range;
    const dec = v.dec;
    el.innerHTML = `<div class="bar" style="background:${MWT.cssGradient(v.map)}"></div>
      <div class="ticks"><span>${fmt(lo, dec)}</span><span>${v.name}${v.unit ? ` (${v.unit})` : ''}</span>
      <span>${fmt(hi, dec)}</span></div>`;
  }

  // --- Charts -----------------------------------------------------------------------------------------------------------
  function renderChart() {
    const builders = { profile: profileChart, budget: budgetChart, regimes: regimeChart, heat: heatChart,
      nodal: nodalChart, choke: chokeChart, lift: liftChart };
    const { spec, caption } = builders[state.tab]();
    chart.set(spec);
    $('chart-caption').innerHTML = caption || '';
    for (const b of $('chart-tabs').children) b.classList.toggle('on', b.dataset.tab === state.tab);
  }

  const mdAxis = () => ({ label: 'Measured depth (m)', min: 0, max: MWT.W.L, invert: true });
  const valveLine = () => ({ v: MWT.W.injection_md, color: '#22d3ee', label: 'gas-lift valve', dash: [5, 4] });

  function nearestByMD(y) {
    let best = 0;
    for (let i = 1; i <= MWT.N; i++) if (Math.abs(MWT.W.md[i] - y) < Math.abs(MWT.W.md[best] - y)) best = i;
    return best;
  }

  function profileChart() {
    const v = MWT.VAR[state.color === 'regime' ? 'alpha' : state.color];
    const c = currentCase();
    const cur = currentRoot();
    const series = [];
    const legend = [];
    for (const r of c.roots) {
      const vals = v.get(r, MWT.derive(r));
      const main = r === cur;
      if (state.color === 'regime' && main) {
        for (let i = 0; i < MWT.N; i++) {
          series.push({ x: [vals[i], vals[i + 1]], y: [MWT.W.md[i], MWT.W.md[i + 1]], width: 3.5,
            color: MWT.REGIME_COLORS[MWT.D.regimes[r.regime[i]]] });
        }
      } else {
        series.push({ x: vals, y: MWT.W.md, color: main ? '#fde68a' : r.label === 'stable' ? '#34d399' : '#f87171',
          width: main ? 2.5 : 1.5, dash: main ? [] : [5, 4] });
      }
      if (c.roots.length > 1) legend.push({ label: `${r.label} root`, color: main ? '#fde68a' : '#f87171', dash: main ? [] : [5, 4] });
    }
    if (state.color === 'T' && cur) {
      series.unshift({ x: MWT.derive(cur).Tac, y: MWT.W.md, color: '#94a3b8', dash: [4, 4], width: 1.5 });
      legend.push({ label: 'fluid', color: '#fde68a' }, { label: 'rock', color: '#94a3b8', dash: [4, 4] });
    }
    const sel = state.selected;
    const markers = cur && sel !== null ? [{ x: v.get(cur, MWT.derive(cur))[sel], y: MWT.W.md[sel], color: '#38bdf8', r: 5, ring: true }] : [];
    return {
      spec: {
        x: { label: `${v.name}${v.unit ? ` (${v.unit})` : ''}`, min: v.range[0], max: v.range[1] },
        y: mdAxis(),
        series,
        markers,
        hlines: [valveLine()],
        legend: legend.length ? legend : null,
        hover: cur ? (x, y) => {
          const i = nearestByMD(y);
          const val = v.get(cur, MWT.derive(cur))[i];
          return { x: val, y: MWT.W.md[i], i, text: `point ${i} · MD ${fmt(MWT.W.md[i], 0)} m\n${v.name}: ${fmt(val, v.dec)} ${v.unit}` };
        } : null,
      },
      caption: state.color === 'regime'
        ? 'Void fraction along the well, coloured by the most probable flow regime. Hover to mark the point in 3D.'
        : `The ${v.name.toLowerCase()} along the well, from the wellhead (top) to the bottomhole. Hover to mark the point in 3D.`,
    };
  }

  function heatChart() {
    const cur = currentRoot();
    const series = [];
    if (cur) {
      const d = MWT.derive(cur);
      series.push({ x: d.Tac, y: MWT.W.md, color: '#94a3b8', dash: [4, 4], width: 1.8 });
      series.push({ x: d.Tc, y: MWT.W.md, color: '#fb923c', width: 2.8 });
    }
    return {
      spec: {
        x: { label: 'Temperature (°C)', min: 0, max: 100 },
        y: mdAxis(),
        series,
        hlines: [valveLine()],
        legend: [{ label: 'fluid in the tubing', color: '#fb923c' }, { label: 'rock (ambient)', color: '#94a3b8', dash: [4, 4] }],
        hover: cur ? (x, y) => {
          const i = nearestByMD(y);
          const d = MWT.derive(cur);
          return { x: d.Tc[i], y: MWT.W.md[i], i, text: `MD ${fmt(MWT.W.md[i], 0)} m\nfluid ${fmt(d.Tc[i], 1)} °C · rock ${fmt(d.Tac[i], 1)} °C` };
        } : null,
      },
      caption: cur ? `The fluid arrives at ${fmt(cur.T[MWT.N] - MWT.T0, 1)} °C, ${fmt(cur.T[MWT.N] - MWT.D.base.T_s, 0)} °C warmer than the rock at the surface.`
        : 'No operating point.',
    };
  }

  function budgetChart() {
    const r = currentRoot();
    if (!r) return { spec: null, caption: 'No operating point: nothing flows, so there is no pressure budget.' };
    const b = MWT.derive(r).budget;
    const ps = MWT.D.base.p_s;
    const bars = [
      { label: 'Reser- voir', value: p_r(), kind: 'total', color: '#64748b' },
      { label: 'Draw- down', value: p_r() - r.p0, color: '#f59e0b' },
      { label: 'Gravity', value: b.grav, color: '#38bdf8' },
      { label: 'Friction', value: b.fric, color: '#f472b6' },
      { label: 'Accel- eration', value: b.acc, color: '#a78bfa' },
      { label: 'Choke', value: r.p[MWT.N] - ps, color: '#fb923c' },
      { label: 'Sepa- rator', value: ps, kind: 'total', color: '#64748b' },
    ];
    const tubing = b.grav + b.fric + b.acc;
    const gap = Math.abs(r.p0 - r.p[MWT.N] - tubing);
    return {
      spec: { type: 'waterfall', bars, max: Math.ceil((p_r() * 1.12) / 20) * 20 },
      caption: `From the reservoir to the separator. In the tubing, gravity takes ${fmt((100 * b.grav) / tubing, 0)} %
        of the pressure drop, friction ${fmt((100 * b.fric) / tubing, 0)} %. The three terms add up to
        p<sub>0</sub> − p<sub>N</sub>${gap < 0.01 ? '' : ` to within ${fmt(gap, 2)} bar`}: the solution satisfies
        the momentum row of every cell.`,
    };
  }

  let regimeCanvas = null;

  function regimeChart() {
    const rm = MWT.D.regime_map;
    if (!regimeCanvas) {
      const rgb = MWT.D.regimes.map((k) => {
        const h = MWT.REGIME_COLORS[k];
        return [1, 3, 5].map((j) => Math.round(parseInt(h.slice(j, j + 2), 16) * 0.55 + 10));
      });
      regimeCanvas = MWT.labelCanvas(rm.label, rgb);
    }
    const dx = (rm.lg_sg[1] - rm.lg_sg[0]) / 2;
    const dy = (rm.lg_sl[1] - rm.lg_sl[0]) / 2;
    const cur = currentRoot();
    const series = [];
    const markers = [];
    if (cur) {
      const d = MWT.derive(cur);
      series.push({ x: d.vsg, y: d.vsl, color: '#ffffff', width: 2.5 });
      markers.push({ x: d.vsg[0], y: d.vsl[0], color: '#ffffff', r: 5, label: 'bottom' });
      markers.push({ x: d.vsg[MWT.N], y: d.vsl[MWT.N], color: '#ffffff', r: 6, shape: 'triangle', label: 'top' });
      if (state.selected !== null) markers.push({ x: d.vsg[state.selected], y: d.vsl[state.selected], color: '#38bdf8', r: 5, ring: true });
    }
    return {
      spec: {
        x: { label: 'Superficial gas velocity v_sg (m/s)', min: 10 ** (rm.lg_sg[0] - dx), max: 10 ** (rm.lg_sg.at(-1) + dx), log: true },
        y: { label: 'Superficial liquid velocity v_sl (m/s)', min: 10 ** (rm.lg_sl[0] - dy), max: 10 ** (rm.lg_sl.at(-1) + dy), log: true },
        heatmap: { canvas: regimeCanvas, x0: 10 ** (rm.lg_sg[0] - dx), x1: 10 ** (rm.lg_sg.at(-1) + dx),
          y0: 10 ** (rm.lg_sl[0] - dy), y1: 10 ** (rm.lg_sl.at(-1) + dy), alpha: 0.9 },
        series,
        markers,
        legend: MWT.D.regimes.slice().reverse().map((k) => ({ label: MWT.REGIME_NAMES[k], color: MWT.REGIME_COLORS[k], box: true })),
        hover: cur ? (x, y, ch) => {
          const d = MWT.derive(cur);
          let best = 0;
          let bd = Infinity;
          for (let i = 0; i <= MWT.N; i++) {
            const dd = Math.hypot(ch.sx(d.vsg[i]) - ch.sx(x), ch.sy(d.vsl[i]) - ch.sy(y));
            if (dd < bd) {
              bd = dd;
              best = i;
            }
          }
          if (bd > 30) return null;
          return { x: d.vsg[best], y: d.vsl[best], i: best,
            text: `point ${best} · MD ${fmt(MWT.W.md[best], 0)} m\nv_sg ${fmt(d.vsg[best], 2)}, v_sl ${fmt(d.vsl[best], 2)} m/s\n${MWT.REGIME_NAMES[MWT.D.regimes[cur.regime[best]]]}` };
        } : null,
      },
      caption: `The map is drawn for the fluid at the well's middle (${fmt(rm.at.p, 0)} bar, ${fmt(rm.at.T - MWT.T0, 0)} °C,
        45° from vertical); each point of the well is classified with its own properties and inclination.`,
    };
  }

  function nodalChart() {
    const tb = MWT.D.tubing;
    const curve = tb.p0[`${u()}|${w_lg()}`];
    const c = currentCase();
    const series = [];
    for (const pr of P().p_r) {
      const main = pr === p_r();
      series.push({ x: [0, 30], y: [pr, pr - 30 * MWT.W.k_l], color: '#f59e0b', width: main ? 2.5 : 1, alpha: main ? 1 : 0.35,
        dash: main ? [] : [4, 4] });
    }
    series.push({ x: tb.rates, y: curve, color: '#e2e8f0', width: 2.5 });
    const cur = currentRoot();
    const markers = c.roots.map((r) => ({ x: r.w_res, y: r.p0, color: r.label === 'stable' ? '#34d399' : '#f87171',
      hollow: r.label !== 'stable', r: 6, ring: r === cur, label: r.label }));
    return {
      spec: {
        x: { label: 'Liquid rate w (kg/s)', min: 0, max: 30 },
        y: { label: 'Bottomhole pressure p₀ (bar)', min: 40, max: 200 },
        series,
        markers,
        legend: [{ label: `inflow at ${fmt(p_r(), 0)} bar`, color: '#f59e0b' }, { label: `tubing and choke, u = ${fmt(u(), 1)}, w_lg = ${fmt(w_lg(), 1)}`, color: '#e2e8f0' }],
        hover: (x) => {
          let k = 0;
          for (let j = 1; j < tb.rates.length; j++) if (Math.abs(tb.rates[j] - x) < Math.abs(tb.rates[k] - x)) k = j;
          if (curve[k] === null) return null;
          return { x: tb.rates[k], y: curve[k], text: `${fmt(tb.rates[k], 2)} kg/s needs p₀ = ${fmt(curve[k], 1)} bar\nthe reservoir gives ${fmt(p_r() - tb.rates[k] / MWT.W.k_l, 1)} bar there` };
        },
      },
      caption: 'Each point of the white curve is a ManyWells solve at a fixed liquid rate (FixedFlowRate). Faint lines: the inflow at the other reservoir pressures.',
    };
  }

  function summaryCurve(pr, along) {
    const sm = MWT.D.summary;
    const grid = sm.grid[String(pr)];
    const iu = MWT.nearestIndex(sm.u, u());
    const iw = MWT.nearestIndex(sm.w_lg, w_lg());
    const xs = along === 'u' ? sm.u : sm.w_lg;
    const ys = [];
    const choked = [];
    xs.forEach((x, k) => {
      const e = along === 'u' ? grid[k][iw] : grid[iu][k];
      const y = e.op === null ? null : e.roots[e.op][1];
      ys.push(y);
      if (y !== null && e.choked) choked.push([x, y]);
    });
    return { xs, ys, choked };
  }

  function liftChart() {
    const series = [];
    const markers = [];
    for (const pr of P().p_r) {
      const main = pr === p_r();
      const s = summaryCurve(pr, 'w_lg');
      series.push({ x: s.xs, y: s.ys, color: PR_COLORS[pr], width: main ? 3 : 1.5, alpha: main ? 1 : 0.6, dots: main ? 2.5 : 0 });
    }
    const r = currentRoot();
    if (r) markers.push({ x: w_lg(), y: r.w_res, color: '#fde68a', r: 6, ring: true });
    const cur = summaryCurve(p_r(), 'w_lg');
    return {
      spec: {
        x: { label: 'Lift-gas rate w_lg (kg/s)', min: 0, max: 4 },
        y: { label: 'Liquid rate (kg/s)', min: 0, max: 20 },
        series,
        markers,
        legend: P().p_r.map((pr) => ({ label: `p_r = ${pr} bar`, color: PR_COLORS[pr] })),
        hover: (x) => {
          const k = MWT.nearestIndex(cur.xs, x);
          if (cur.ys[k] === null) return { x: cur.xs[k], y: 0.5, text: `${fmt(cur.xs[k], 2)} kg/s of lift gas\nno operating point` };
          return { x: cur.xs[k], y: cur.ys[k], text: `${fmt(cur.xs[k], 2)} kg/s of lift gas\n→ ${fmt(cur.ys[k], 2)} kg/s of liquid` };
        },
      },
      caption: `Lift curves at choke opening ${fmt(MWT.D.summary.u[MWT.nearestIndex(MWT.D.summary.u, u())], 2)}. A gap is a
        lift-gas rate with no operating point.`,
    };
  }

  function chokeChart() {
    const series = [];
    const markers = [];
    for (const pr of P().p_r) {
      const main = pr === p_r();
      const s = summaryCurve(pr, 'u');
      series.push({ x: s.xs, y: s.ys, color: PR_COLORS[pr], width: main ? 3 : 1.5, alpha: main ? 1 : 0.6 });
      if (main) for (const [x, y] of s.choked) markers.push({ x, y, color: '#c4b5fd', r: 3 });
    }
    const r = currentRoot();
    if (r) markers.push({ x: u(), y: r.w_res, color: '#fde68a', r: 6, ring: true });
    const cur = summaryCurve(p_r(), 'u');
    return {
      spec: {
        x: { label: 'Choke opening u', min: 0, max: 1 },
        y: { label: 'Liquid rate (kg/s)', min: 0, max: 20 },
        series,
        markers,
        legend: [...P().p_r.map((pr) => ({ label: `${pr} bar`, color: PR_COLORS[pr] })), { label: 'choked', color: '#c4b5fd', box: true }],
        hover: (x) => {
          const k = MWT.nearestIndex(cur.xs, x);
          if (cur.ys[k] === null) return { x: cur.xs[k], y: 0.5, text: `u = ${fmt(cur.xs[k], 2)}: no operating point` };
          return { x: cur.xs[k], y: cur.ys[k], text: `u = ${fmt(cur.xs[k], 2)} → ${fmt(cur.ys[k], 2)} kg/s` };
        },
      },
      caption: `Liquid rate against the choke's opening, with ${fmt(MWT.D.summary.w_lg[MWT.nearestIndex(MWT.D.summary.w_lg, w_lg())], 2)} kg/s
        of lift gas. Violet dots: the flow through the choke is critical.`,
    };
  }

  // --- Inspector -----------------------------------------------------------------------------------------------------
  function showInspector(i) {
    const r = currentRoot();
    state.selected = i;
    scene.select(i);
    const el = $('inspector');
    el.classList.remove('hidden');
    if (!r) {
      $('insp-title').textContent = `Grid point ${i}`;
      $('insp-sub').textContent = 'No operating point at these settings';
      $('insp-data').innerHTML = '<p class="muted">Nothing flows: there is no state to show.</p>';
      return;
    }
    if (!micro) micro = new MWT.Microscope($('micro'), libs.THREE);
    micro.set(r, i);
    const d = MWT.derive(r);
    const W = MWT.W;
    const theta = (Math.acos(Math.min(1, MWT.cosAt(i))) * 180) / Math.PI;
    const regime = MWT.D.regimes[r.regime[i]];
    $('insp-title').innerHTML = `Grid point ${i} of ${MWT.N} <span class="muted small">· ${MWT.REGIME_NAMES[regime]} flow</span>`;
    $('insp-sub').textContent = `MD ${fmt(W.md[i], 0)} m · TVD ${fmt(W.tvd[i], 0)} m · inclination ${fmt(theta, 0)}°` +
      (i === 0 ? ' · the bottomhole' : i === MWT.N ? ' · the wellhead' : i === W.injection_point ? ' · the lift gas enters here' : '');
    $('micro-note').textContent = `Inside the pipe, ${MWT.SLOWMO}× slower than real time. Amber: liquid; white: gas.` +
      (regime === 'annular' ? ' The film on the wall is drawn as a section, at the left and right.' : '');
    const row = (name, val, unit, dec) => `<tr><td>${name}</td><td>${fmt(val, dec)}</td><td>${unit}</td></tr>`;
    const probs = MWT.D.regimes
      .map((k, j) => ({ k, p: r.probs[i][j] }))
      .sort((a, b) => b.p - a.p)
      .map(({ k, p }) => `<div class="pr"><span>${MWT.REGIME_NAMES[k]}</span><div class="track"><div class="fill"
        style="width:${p}%;background:${MWT.REGIME_COLORS[k]}"></div></div><span>${p}%</span></div>`)
      .join('');
    const pred = r.C0[i] * d.v_m[i] + r.vinf[i];
    let mom = '';
    if (i >= 1) {
      const m = MWT.momentumCheck(r, i);
      scene.showCell(scene.gridOn ? i : null);
      mom = `<div class="check"><b>Momentum row of cell ${i}</b> (DISC-9), between points ${i - 1} and ${i}:<br>
        p<sub>${i - 1}</sub> − p<sub>${i}</sub> = ${fmt(m.dp, 3)} bar = gravity ${fmt(m.grav, 3)} + friction ${fmt(m.fric, 3)}
        + acceleration ${fmt(m.acc, 3)}<br><span class="muted">residual ${fmt(m.residual, 3)} bar (the data's rounding)</span></div>`;
    } else scene.showCell(null);
    $('insp-data').innerHTML = `
      <table>
        ${row('Pressure p', r.p[i], 'bar', 2)}
        ${row('Temperature T', r.T[i] - MWT.T0, '°C', 1)}
        ${row('Void fraction α', r.alpha[i], '', 3)}
        ${row('Gas velocity v<sub>g</sub>', r.vg[i], 'm/s', 2)}
        ${row('Liquid velocity v<sub>l</sub>', r.vl[i], 'm/s', 2)}
        ${row('Gas density ρ<sub>g</sub>', r.rho_g[i], 'kg/m³', 1)}
        ${row('Liquid density ρ<sub>l</sub>', r.rho_l[i], 'kg/m³', 1)}
        ${row('Mixture density ρ<sub>m</sub>', d.rho_m[i], 'kg/m³', 0)}
        ${row('No-slip gas fraction λ', d.lambda[i], '', 3)}
      </table>
      <div class="probs">${probs}</div>
      <div class="check"><b>Slip law</b> (SLIP-1): C<sub>0</sub> v<sub>m</sub> + v<sub>∞</sub> = ${fmt(r.C0[i], 3)} × ${fmt(d.v_m[i], 2)}
        + ${fmt(r.vinf[i], 3)} = ${fmt(pred, 2)} m/s; the solution's v<sub>g</sub> = ${fmt(r.vg[i], 2)} m/s
        ${Math.abs(pred - r.vg[i]) < 0.02 ? '✓' : ''}</div>
      ${mom}
      <div class="check"><b>Temperature gradient</b> up the well (K/km): heat loss ${fmt(-d.H[i], 1)}, friction
        ${fmt(r.Phi_f[i], 2)}, gravity ${fmt(-r.Phi_g[i], 2)}, Joule–Thomson ${fmt(-r.Phi_jt[i], 2)}; total ${fmt(r.dTdmd[i], 1)}</div>`;
    if (state.tab === 'profile' || state.tab === 'regimes') renderChart();
  }

  function hideInspector() {
    state.selected = null;
    scene.select(null);
    scene.showCell(null);
    $('inspector').classList.add('hidden');
    renderChart();
  }

  // --- Tooltips -------------------------------------------------------------------------------------------------------
  let tipPinned = 0;

  function showTip(html, x, y) {
    const t = $('tooltip');
    t.innerHTML = html;
    t.classList.remove('hidden');
    const w = t.offsetWidth;
    const h = t.offsetHeight;
    t.style.left = `${Math.min(window.innerWidth - w - 8, x + 14)}px`;
    t.style.top = `${Math.max(8, Math.min(window.innerHeight - h - 8, y + 14))}px`;
  }

  function hideTip() {
    if (Date.now() < tipPinned) return;
    $('tooltip').classList.add('hidden');
  }

  function onSceneHover(hit, e) {
    if (!hit || !e) return hideTip();
    if (hit.i !== undefined) {
      const r = currentRoot();
      if (!r) return showTip('No operating point: nothing flows.', e.clientX, e.clientY);
      const i = hit.i;
      const d = MWT.derive(r);
      showTip(`<b>Point ${i}</b> <span class="muted">MD ${fmt(MWT.W.md[i], 0)} m · TVD ${fmt(MWT.W.tvd[i], 0)} m</span><br>
        p ${fmt(r.p[i], 1)} bar · T ${fmt(d.Tc[i], 1)} °C · α ${fmt(r.alpha[i], 2)}<br>
        v<sub>g</sub> ${fmt(r.vg[i], 2)} · v<sub>l</sub> ${fmt(r.vl[i], 2)} m/s · ${MWT.REGIME_NAMES[MWT.D.regimes[r.regime[i]]]}<br>
        <span class="muted">Click to look inside</span>`, e.clientX, e.clientY);
      return;
    }
    if (hit.part === 'rock') return showTip(`${hit.layer}`, e.clientX, e.clientY);
    const p = MWT.PARTS[hit.part];
    if (p) showTip(`<b>${p[0]}</b><br><span class="muted">Click for more</span>`, e.clientX, e.clientY);
    else hideTip();
  }

  function onScenePart(part, e) {
    const p = MWT.PARTS[part];
    if (!p) return;
    tipPinned = Date.now() + 6000;
    showTip(`<b>${p[0]}</b><br>${p[1]}`, e.clientX, e.clientY);
  }

  // --- Chapters --------------------------------------------------------------------------------------------------------
  function expand(html) {
    return html
      .replace(/\{\{meta:(\w+)\}\}/g, (m, key) => MWT.D.meta[key]) // fixed facts of the data, such as its version
      .replace(/\{\{(\w+)\}\}/g, '<span class="live" data-live="$1"></span>')
      .replace(/\[\[([^\]|]+)(?:\|([^\]]+))?\]\]/g, (m, term, shown) => {
        const key = Object.keys(MWT.GLOSSARY).find((k) => k.toLowerCase() === term.toLowerCase()) || term;
        return `<span class="term" data-term="${key}">${shown || term}</span>`;
      });
  }

  function goChapter(k) {
    const chs = MWT.CHAPTERS;
    k = Math.max(0, Math.min(chs.length - 1, k));
    state.chapter = k;
    const ch = chs[k];
    $('chapter-kicker').textContent = `${k + 1} / ${chs.length} · ${ch.kicker}`;
    $('chapter-title').textContent = ch.title;
    const body = $('chapter-body');
    body.innerHTML = expand(ch.html);
    if (window.renderMathInElement) {
      window.renderMathInElement(body, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '$', right: '$', display: false },
        ],
        throwOnError: false,
      });
    }
    $('lesson-scroll').scrollTop = 0;
    $('chapter-count').textContent = `${k + 1} of ${chs.length}`;
    $('btn-prev').disabled = k === 0;
    $('btn-next').disabled = k === chs.length - 1;
    for (const [j, b] of [...$('progress').children].entries()) {
      b.classList.toggle('active', j === k);
      b.classList.toggle('done', j < k);
    }
    // The chapter's view of the scene
    state.color = ch.color || 'p';
    $('sel-color').value = state.color;
    state.tab = ch.tab || 'profile';
    scene.flyTo(ch.view || 'overview');
    scene.geothermOn = !!ch.geotherm;
    scene.surveyOn = !!ch.survey;
    scene.gridOn = !!ch.grid || $('t-grid').checked;
    $('t-grid').checked = scene.gridOn;
    const flow = ch.flow !== false;
    $('t-flow').checked = flow;
    scene.setFlow(flow);
    scene.highlight(ch.highlight || null);
    scene.setLabels(ch.labels || [], ch.hot || []);
    for (const el of document.querySelectorAll('.slider-row')) el.classList.remove('pulse');
    for (const p of ch.pulse || []) {
      const el = document.querySelector(`.slider-row[data-param="${p}"]`);
      void el.offsetWidth;
      el.classList.add('pulse');
    }
    // A chapter that asks for the sliders points at the Controls button when the panel is hidden
    if (ch.pulse && document.body.classList.contains('no-side')) {
      $('btn-side').classList.remove('attn');
      void $('btn-side').offsetWidth;
      $('btn-side').classList.add('attn');
    }
    if (ch.set) setOperatingPoint(ch.set);
    else refresh();
    if (ch.pick) {
      const i = { middle: Math.round(MWT.N / 2), top: MWT.N - 2, cell: 30 }[ch.pick];
      showInspector(i);
    } else if (state.selected !== null) hideInspector();
    bindChapterWidgets();
    renderChart();
    try {
      history.replaceState(null, '', `#${ch.id}`);
    } catch (e) {
      // file:// may refuse; the hash is a convenience
    }
  }

  function bindChapterWidgets() {
    for (const el of document.querySelectorAll('#chapter-body .term')) {
      el.addEventListener('mouseenter', (e) => showTip(`<b>${el.dataset.term}</b><br>${MWT.GLOSSARY[el.dataset.term] || ''}`, e.clientX, e.clientY));
      el.addEventListener('mouseleave', hideTip);
    }
    for (const el of document.querySelectorAll('#chapter-body .mod')) {
      el.addEventListener('mouseenter', () => {
        scene.highlight(el.dataset.part);
        el.classList.add('on');
      });
      el.addEventListener('mouseleave', () => {
        scene.highlight(MWT.CHAPTERS[state.chapter].highlight || null);
        el.classList.remove('on');
      });
      el.addEventListener('click', () => scene.flyTo(el.dataset.view));
    }
  }

  // --- Modal ------------------------------------------------------------------------------------------------------------
  function openModal(title, html) {
    $('modal-title').textContent = title;
    $('modal-body').innerHTML = html;
    $('modal').classList.remove('hidden');
  }

  function glossaryHtml() {
    const keys = Object.keys(MWT.GLOSSARY).sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase()));
    return `<dl>${keys.map((k) => `<dt>${k}</dt><dd>${MWT.GLOSSARY[k]}</dd>`).join('')}</dl>`;
  }

  // --- Layout: tell the scene which part of the window is free -------------------------------------------------------
  function updateFrame() {
    const hidden = (id) => document.body.classList.contains(id);
    const left = hidden('no-lesson') ? 0 : $('lesson').getBoundingClientRect().right;
    const right = hidden('no-side') ? 0 : window.innerWidth - $('side').getBoundingClientRect().left;
    scene.setFrame({ left, right });
  }

  // Hide or show a panel (cls is no-lesson or no-side), and refit the 3D view to the space it leaves
  function togglePanel(cls, show) {
    const on = show === undefined ? document.body.classList.contains(cls) : show;
    document.body.classList.toggle(cls, !on);
    const btn = $(cls === 'no-lesson' ? 'btn-lesson' : 'btn-side');
    btn.classList.toggle('on', on);
    btn.setAttribute('aria-pressed', String(on));
    if (on) btn.classList.remove('attn');
    updateFrame();
    scene.refit();
  }

  // --- Start ------------------------------------------------------------------------------------------------------------
  function buildUI() {
    // The version of ManyWells that computed the data
    const meta = MWT.D.meta;
    const backend = meta.backend === 'rust' ? 'Rust core' : meta.backend;
    $('model-badge').innerHTML = `Model: <b>ManyWells ${meta.version}</b> · ${backend} · ${meta.n_cells} cells`;
    // Chapter buttons
    MWT.CHAPTERS.forEach((ch, k) => {
      const b = document.createElement('button');
      b.textContent = String(k + 1);
      b.title = ch.title;
      b.onclick = () => goChapter(k);
      $('progress').appendChild(b);
    });
    $('btn-prev').onclick = () => goChapter(state.chapter - 1);
    $('btn-next').onclick = () => goChapter(state.chapter + 1);
    // Colour selector
    for (const v of MWT.VARS) {
      const o = document.createElement('option');
      o.value = v.key;
      o.textContent = v.unit ? `${v.name} (${v.unit})` : v.name;
      $('sel-color').appendChild(o);
    }
    $('sel-color').onchange = (e) => {
      state.color = e.target.value;
      refresh();
    };
    // Sliders
    $('s-p_r').max = P().p_r.length - 1;
    $('s-u').max = P().u.length - 1;
    $('s-w_lg').max = P().w_lg.length - 1;
    $('s-p_r').oninput = (e) => {
      state.ip = Number(e.target.value);
      state.rootIndex = null;
      refresh();
    };
    $('s-u').oninput = (e) => {
      state.iu = Number(e.target.value);
      state.rootIndex = null;
      refresh();
    };
    $('s-w_lg').oninput = (e) => {
      state.iw = Number(e.target.value);
      state.rootIndex = null;
      refresh();
    };
    $('s-speed').oninput = (e) => {
      scene.lapse = SPEEDS[Number(e.target.value)];
      $('o-speed').textContent = `×${scene.lapse}`;
    };
    $('o-speed').textContent = `×${SPEEDS[2]}`;
    // Toggles
    $('t-flow').onchange = (e) => scene.setFlow(e.target.checked);
    $('t-labels').onchange = (e) => scene.setLabelsOn(e.target.checked);
    $('t-earth').onchange = (e) => {
      scene.earth.visible = e.target.checked;
    };
    $('t-grid').onchange = (e) => {
      scene.gridOn = e.target.checked;
      scene.highlight(scene.highlighted);
    };
    // Chart tabs
    for (const [k, name] of TABS) {
      const b = document.createElement('button');
      b.textContent = name;
      b.dataset.tab = k;
      b.onclick = () => {
        state.tab = k;
        renderChart();
      };
      $('chart-tabs').appendChild(b);
    }
    chart = new MWT.Chart($('chart'));
    chart.onHover = (hit) => {
      if (hit && hit.i !== undefined && currentRoot()) {
        scene.orient(scene.hoverRing, MWT.S[hit.i], 'z');
        scene.hoverRing.visible = true;
      } else scene.hoverRing.visible = false;
    };
    // Inspector, modal, keys
    $('insp-close').onclick = hideInspector;
    $('btn-glossary').onclick = () => openModal('Glossary', glossaryHtml());
    $('btn-help').onclick = () => openModal('Help', MWT.HELP);
    $('btn-lesson').onclick = () => togglePanel('no-lesson');
    $('btn-side').onclick = () => togglePanel('no-side');
    $('modal-close').onclick = () => $('modal').classList.add('hidden');
    $('modal').onclick = (e) => {
      if (e.target.id === 'modal') $('modal').classList.add('hidden');
    };
    document.addEventListener('keydown', (e) => {
      const tag = e.target.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.key === 'ArrowRight') goChapter(state.chapter + 1);
      else if (e.key === 'ArrowLeft') goChapter(state.chapter - 1);
      else if (e.key === 'l' || e.key === 'L') togglePanel('no-lesson');
      else if (e.key === 'c' || e.key === 'C') togglePanel('no-side');
      else if (e.key === 'Escape') {
        $('modal').classList.add('hidden');
        hideInspector();
      }
    });
  }

  MWT.start = function (L) {
    if (!MWT.D) return;
    libs = L;
    MWT.computeRanges();
    scene = new MWT.WellScene($('viewport'), $('labels'), L);
    MWT.scene = scene;
    scene.onHover = onSceneHover;
    scene.onPick = (i) => showInspector(i);
    scene.onPart = onScenePart;
    buildUI();
    // In a narrow window the controls and charts start hidden, so that the 3D view keeps some room
    if (window.innerWidth < 1000) togglePanel('no-side', false);
    updateFrame();
    window.addEventListener('resize', () => {
      updateFrame();
      scene.refit(0);
    });
    const fromHash = () => MWT.CHAPTERS.findIndex((c) => `#${c.id}` === location.hash);
    goChapter(Math.max(0, fromHash()));
    // A link to a chapter (#heat, say) opens it
    window.addEventListener('hashchange', () => {
      const k = fromHash();
      if (k >= 0 && k !== state.chapter) goChapter(k);
    });
    MWT.started = true;
    $('loading').classList.add('hidden');
    let last = performance.now();
    const loop = (now) => {
      const dt = Math.max(0, Math.min(0.05, (now - last) / 1000));
      last = now;
      scene.render(dt);
      if (micro && state.selected !== null) micro.render(dt);
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  };
})();

"""
Copyright (C) 2024 Solution Seeker AS
Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
Commercial use requires a license from Solution Seeker AS.

The data of the ManyWells explorer (explorer/index.html): real ManyWells solutions of one example well, written
to explorer/data.js, which the page loads.

The well is the example well of the README's figure (scripts/figures/main_figure.py): a build-and-hold trajectory
to 45 degrees, a black oil with water, a productivity-index inflow and a gas-lift valve at 1700 m of measured depth.
It is solved with the Rust core on a grid of operating points:

- profiles: the full state of every root at each reservoir pressure, choke opening and lift-gas rate of the sliders
- summary: the roots' bottomhole pressures, rates and labels on a finer grid, for the charts
- tubing: the bottomhole pressure that the tubing and the choke need at each fixed liquid rate (nodal analysis)
- regime map: the most probable flow regime over the superficial velocities, at the conditions of the well's middle

Run from the project root (a few minutes; --processes 1 runs it in one process):

    uv run python explorer/generate_data.py
"""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from manywells.discretization import PointState
from manywells.geometry import WellGeometry
from manywells.inflow import FixedFlowRate, ProductivityIndex
from manywells.pvt.fluid import FluidModel
from manywells.simulator import BoundaryConditions, SimError, SSDFSimulator, WellProperties
from manywells.slip import hasan_probabilities
from manywells.units import CF_BAR, STD_GRAVITY

OUT = Path(__file__).resolve().parent / 'data.js'

N_CELLS = 50  # The default is 100; 50 keeps data.js small and moves p_0 by about 0.1 bar

# The sliders' operating points: every combination is a profile in data.js
PROFILE_P_R = (130.0, 145.0, 160.0)  # bar
PROFILE_U = tuple(round(0.1 * k, 1) for k in range(1, 11))  # choke opening, 0.1 to 1.0
PROFILE_W_LG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)  # kg/s

# The charts' finer grid of operating points: roots only
SUMMARY_U = tuple(round(0.05 * k, 2) for k in range(1, 21))  # 0.05 to 1.0
SUMMARY_W_LG = tuple(round(0.25 * k, 2) for k in range(0, 17))  # 0 to 4 kg/s

# The tubing curves: the liquid rates (kg/s) at which the tubing and the choke are solved with a fixed rate
TUBING_RATES = tuple(np.round(np.concatenate([np.linspace(0.25, 3.0, 12), np.linspace(3.5, 30.0, 32)]), 3).tolist())

REGIMES = ('annular', 'churn', 'dispersed-bubbly', 'slug', 'bubbly')  # The order of SlipModel.regimes (five regimes)
LABELS = ('stable', 'unstable', 'indeterminate')


def example_well(n_cells: int = N_CELLS):
    """The README figure's example well, and its base operating point."""
    kickoff, radius, inclination, hold = 600.0, 700.0, math.radians(45.0), 1500.0  # m, m, rad, m
    md, tvd = [0.0, kickoff], [0.0, kickoff]
    for theta in np.linspace(0.0, inclination, 20)[1:]:
        md.append(kickoff + radius * theta)
        tvd.append(kickoff + radius * math.sin(theta))
    md.append(md[-1] + hold)
    tvd.append(tvd[-1] + hold * math.cos(inclination))
    wp = WellProperties(
        geometry=WellGeometry.from_survey(md, tvd, n_cells=n_cells, D=0.124),
        fluid=FluidModel(gor=80.0, wlr=0.3),
        inflow=ProductivityIndex(k_l=1.0),
        injection_md=1700.0,
    )
    bc = BoundaryConditions(p_r=160.0, p_s=15.0, T_r=368.15, T_s=280.15, u=0.7, w_lg=1.0, T_lg=310.0)
    return wp, bc, (md, tvd)


def rounded(values, digits):
    return [round(float(v), digits) for v in values]


def point_details(wp, bc, state):
    """Per grid point: the regime probabilities, the friction gradient, the slip parameters and the terms of the
    temperature gradient (K/m), each from the model's own components."""
    geo, fluid, slip, thermal = wp.geometry, wp.fluid, wp.slip, wp.thermal
    no_f = replace(thermal, frictional_heating=False)
    no_g = replace(thermal, gravity_term=False)
    no_jt = replace(thermal, joule_thomson=False)
    out = dict(probs=[], F=[], C0=[], vinf=[], dTdmd=[], Phi_f=[], Phi_g=[], Phi_jt=[], T_a=[])
    for i, x in enumerate(state):
        s = PointState.of(x)
        cos_incl = geo.cos_incl[max(i - 1, 0)]  # The cell below the point; point 0 takes cell 1's (DISC-11)
        sigma = float(fluid.surface_tension(s.p, s.T, s.rho_l))
        probs = slip.classify(s.v_g, s.v_l, s.alpha, s.rho_g, s.rho_l, sigma, geo.D, cos_incl)
        C0, vinf = slip.identify_parameters(s.v_g, s.v_l, s.alpha, s.rho_g, s.rho_l, sigma, geo.D, cos_incl)
        F = float(wp.friction.pressure_gradient(s, fluid, geo.D))
        T_a = float(thermal.ambient_temperature(geo.tvd_frac[i], bc.T_r, bc.T_s))

        def grad(model):
            return float(model.temperature_gradient(s, fluid, T_a, F, 0.0, cos_incl, geo.D))

        total = grad(thermal)
        out['probs'].append([int(round(100 * v)) for v in np.asarray(probs, dtype=float).ravel()])  # Percent
        out['F'].append(float(F))
        out['C0'].append(float(C0))
        out['vinf'].append(float(vinf))
        out['T_a'].append(T_a)
        out['dTdmd'].append(total)
        # Each term as the change in dT/dMD when it is switched off: dT/dMD = -H + Phi_f - Phi_g - Phi_JT (BAL-13)
        out['Phi_f'].append(total - grad(no_f))
        out['Phi_g'].append(grad(no_g) - total)
        out['Phi_jt'].append(grad(no_jt) - total)
    return out


def root_record(wp, bc, root):
    """A root with its profile, compact."""
    st = root.state
    d = point_details(wp, bc, st)
    km = 1000.0  # The temperature gradient's terms in K/km
    return dict(
        p0=round(root.p_0, 4),
        w_res=round(root.w_res, 4),
        w_g_res=round(root.w_g_res, 5),
        label=root.label,
        choked=bool(root.choked),
        slope=round(float(root.slope), 5),
        regime=[REGIMES.index(r) for r in root.flow_regime],
        p=rounded(st[:, 0], 3),
        vg=rounded(st[:, 1], 4),
        vl=rounded(st[:, 2], 4),
        alpha=rounded(st[:, 3], 4),
        rho_g=rounded(st[:, 4], 3),
        rho_l=rounded(st[:, 5], 2),
        T=rounded(st[:, 6], 3),
        probs=d['probs'],
        F=rounded(d['F'], 2),
        C0=rounded(d['C0'], 3),
        vinf=rounded(d['vinf'], 3),
        dTdmd=rounded(np.array(d['dTdmd']) * km, 3),
        Phi_f=rounded(np.array(d['Phi_f']) * km, 3),
        Phi_g=rounded(np.array(d['Phi_g']) * km, 3),
        Phi_jt=rounded(np.array(d['Phi_jt']) * km, 3),
    )


def key(p_r, u, w_lg):
    return f'{p_r:g}|{u:g}|{w_lg:g}'


# --- Work items, run in worker processes --------------------------------------------------------------------------
def solve_profiles(p_r):
    wp, bc, _ = example_well()
    sim = SSDFSimulator(wp, backend='rust')
    out = {}
    for u in PROFILE_U:
        for w_lg in PROFILE_W_LG:
            b = replace(bc, p_r=p_r, u=u, w_lg=w_lg)
            rs = sim.root_set(b)
            roots = [root_record(wp, b, r) for r in rs.roots]
            op = rs.operating_point
            op_index = None if op is None else next(k for k, r in enumerate(rs.roots) if r is op)
            out[key(p_r, u, w_lg)] = dict(roots=roots, op=op_index)
    return out


def solve_summary(p_r):
    wp, bc, _ = example_well()
    sim = SSDFSimulator(wp, backend='rust')
    grid = []
    for u in SUMMARY_U:
        row = []
        for w_lg in SUMMARY_W_LG:
            rs = sim.root_set(replace(bc, p_r=p_r, u=u, w_lg=w_lg))
            op = rs.operating_point
            row.append(
                dict(
                    roots=[[round(r.p_0, 3), round(r.w_res, 4), LABELS.index(r.label)] for r in rs.roots],
                    op=None if op is None else next(k for k, r in enumerate(rs.roots) if r is op),
                    choked=None if op is None else bool(op.choked),
                    p_wh=None if op is None else round(float(op.state[-1, 0]), 3),
                )
            )
        grid.append(row)
    return p_r, grid


def solve_tubing(args):
    """The bottomhole pressure at each fixed liquid rate, NaN where there is no root, for one choke opening and
    lift-gas rate. The reservoir pressure is set above every curve: a fixed rate does not depend on it."""
    u, w_lg = args
    wp, bc, _ = example_well()
    p_0 = []
    for w_l in TUBING_RATES:
        fixed = replace(wp, inflow=FixedFlowRate(w_l_const=float(w_l)))
        try:
            p_0.append(
                round(SSDFSimulator(fixed, backend='rust').simulate(replace(bc, p_r=400.0, u=u, w_lg=w_lg)).p_0, 3)
            )
        except SimError:
            p_0.append(None)
    return (u, w_lg), p_0


def regime_map(wp, state):
    """The most probable regime over log10 of the superficial velocities, with the fluid properties and the
    inclination of the well's middle point."""
    i = len(state) // 2
    p, _v_g, _v_l, _alpha, rho_g, rho_l, T = state[i]
    sigma = float(wp.fluid.surface_tension(p, T, rho_l))
    slip, cos_incl = wp.slip, wp.geometry.cos_incl[i - 1]
    lg_sg, lg_sl = np.linspace(-2.0, 1.6, 145), np.linspace(-2.0, 1.2, 129)
    v_gs, v_ls = np.meshgrid(10.0**lg_sg, 10.0**lg_sl)
    probs = hasan_probabilities(
        v_gs.ravel(),
        v_ls.ravel(),
        rho_g,
        rho_l,
        sigma,
        wp.geometry.D,
        cos_incl,
        slip.f_ms,
        slip.transition_width,
        slip.lambda_floor,
        blends=slip.blends,
    )
    probs = np.asarray(probs, dtype=float).reshape(len(REGIMES), *v_gs.shape)
    label = probs.argmax(axis=0)
    return dict(
        lg_sg=rounded(lg_sg, 4),
        lg_sl=rounded(lg_sl, 4),
        label=label.tolist(),
        at=dict(index=i, p=round(float(p), 2), T=round(float(T), 2), cos_incl=round(cos_incl, 4)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[1])
    parser.add_argument(
        '--processes', type=int, default=max(1, (os.cpu_count() or 2) - 2), help='worker processes; 1 runs serially'
    )
    args = parser.parse_args()

    wp, bc, (md_survey, tvd_survey) = example_well()
    geo, fluid = wp.geometry, wp.fluid

    pool = ProcessPoolExecutor(args.processes) if args.processes > 1 else None
    run = pool.map if pool else map
    print(f'Solving {len(PROFILE_P_R) * len(PROFILE_U) * len(PROFILE_W_LG)} operating points with profiles ...')
    profiles = {}
    for part in run(solve_profiles, PROFILE_P_R):
        profiles.update(part)
    print(f'Solving {len(PROFILE_P_R) * len(SUMMARY_U) * len(SUMMARY_W_LG)} operating points for the charts ...')
    summary = {f'{p_r:g}': grid for p_r, grid in run(solve_summary, PROFILE_P_R)}
    print(f'Solving {len(PROFILE_U) * len(PROFILE_W_LG)} tubing curves of {len(TUBING_RATES)} rates ...')
    tubing = dict(run(solve_tubing, [(u, w) for u in PROFILE_U for w in PROFILE_W_LG]))
    if pool:
        pool.shutdown()

    base = profiles[key(bc.p_r, bc.u, bc.w_lg)]
    base_state = np.array(
        [base['roots'][base['op']][k] for k in ('p', 'vg', 'vl', 'alpha', 'rho_g', 'rho_l', 'T')], dtype=float
    ).T

    data = dict(
        meta=dict(
            version=version('manywells'),
            backend='rust',
            n_cells=geo.n_cells,
            generator='explorer/generate_data.py',
            g=STD_GRAVITY,
            c_bar=CF_BAR,
        ),
        well=dict(
            survey=dict(md=rounded(md_survey, 3), tvd=rounded(tvd_survey, 3)),
            md=rounded(geo.md, 3),
            tvd=rounded(geo.tvd, 3),
            delta_md=rounded(geo.delta_md, 4),
            cos_incl=rounded(geo.cos_incl, 6),
            D=geo.D,
            A=geo.A,
            L=geo.L,
            injection_md=wp.injection_md,
            injection_point=wp.injection_point,
            k_l=wp.inflow.k_l,
            gor=fluid.gor,
            wlr=fluid.wlr,
            rho_o=round(fluid.rho_o, 3),
            rho_w=fluid.rho_w,
            rho_g_sc=round(fluid.rho_g, 5),
            f_g=round(fluid.f_g, 6),
            cp_g=fluid.cp_g,
            cp_l=round(fluid.cp_l, 3),
            h=wp.thermal.h,
            roughness=getattr(wp.friction, 'roughness', None),
            K_c=getattr(wp.choke, 'K_c', None),
            choke_model=type(wp.choke).__name__,
            friction_model=type(wp.friction).__name__,
            inflow_model=type(wp.inflow).__name__,
        ),
        base=dict(p_r=bc.p_r, p_s=bc.p_s, T_r=bc.T_r, T_s=bc.T_s, T_lg=bc.T_lg, u=bc.u, w_lg=bc.w_lg),
        regimes=list(REGIMES),
        profiles=dict(p_r=list(PROFILE_P_R), u=list(PROFILE_U), w_lg=list(PROFILE_W_LG), cases=profiles),
        summary=dict(p_r=list(PROFILE_P_R), u=list(SUMMARY_U), w_lg=list(SUMMARY_W_LG), grid=summary),
        tubing=dict(
            u=list(PROFILE_U),
            w_lg=list(PROFILE_W_LG),
            rates=list(TUBING_RATES),
            p0={f'{u:g}|{w:g}': p for (u, w), p in tubing.items()},
        ),
        regime_map=regime_map(wp, base_state),
    )
    text = json.dumps(data, separators=(',', ':'), allow_nan=False)
    OUT.write_text(
        f'// Generated by explorer/generate_data.py from ManyWells solutions; do not edit.\nwindow.MW_DATA = {text};\n'
    )
    print(f'Wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()

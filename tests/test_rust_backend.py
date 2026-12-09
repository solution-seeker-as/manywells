"""
Copyright (C) 2024 Solution Seeker AS
Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
Commercial use requires a license from Solution Seeker AS.

Created 01 October 2026
Bjarne Grimstad, bjarne.grimstad@solutionseeker.no

The Rust core as the simulator's backend (manywells.solvers.rust, rust/). The verifier checks it on the case set
in the v1.0.0 configuration (scripts/verification/develop_candidate.py --backend rust); these tests check it against
the CasADi backend, which is independent code, on v1.0.0's wells: the same roots, and every CasADi row zero at the
core's roots. The core's rows are checked against v1.0.0's row vectors and its components against the vector tables
in test_spec_vectors.py, and both against the CasADi backend in every configuration in test_backend_comparison.py.
"""

import logging
from pathlib import Path

import casadi as ca
import numpy as np
import pytest

from dataclasses import replace

from manywells.choke import BernoulliChokeModel, SimpsonChokeModel
from manywells.configurations import v1_well
from manywells.geometry import WellGeometry
from manywells.inflow import InflowModel, ProductivityIndex, Vogel
from manywells.pvt import density_from_api
from manywells.pvt.dead_oil import dead_oil_surface_tension
from manywells.simulator import BoundaryConditions, NoOperatingPoint, SSDFSimulator, WellProperties
from manywells.slip import SlipModel
from manywells.thermal import ThermalModel
from manywells.solvers.roots import TOL_X, state_distance

DATA = Path(__file__).resolve().parents[1] / 'verification' / 'data'


def well_977():
    """Well 977 of manywells-sol-1 (the public config) at u = 0.5. v1.0.0 has its stable root at p_0 = 169.00 bar and
    the trickle root at 208.02 bar (plans/evidence/README.md); the port put the stable root at 169.13 bar."""
    wp = v1_well(
        L=2113.295350541874,
        D=0.1016,
        rho_l=989.4990880705913,
        R_s=414.3821670270195,
        cp_g=2225,
        cp_l=3962.1236794293,
        f_D=0.0272533546952829,
        h=32.95930831622784,
        f_g=0.2090894400617591,
        inflow=Vogel(w_l_max=23.864413094825),
        choke=SimpsonChokeModel(K_c=0.0016739098450736, chk_profile='concave'),
        n_cells=100,
    )
    bc = BoundaryConditions(p_r=210.7407624097664, p_s=69.43649798000607, T_r=351.5488605162562, T_s=277.15, u=0.5)
    return wp, bc


# The three wells of the port's own tests (rust_implementation, manywells_rs/tests/test_simulator.py), with the
# number of roots and their bottomhole pressures there (to 2%), highest first
PORT_WELLS = {
    'pi_bernoulli_u0.5': (
        dict(
            L=2000,
            D=0.1554,
            rho_l=850,
            R_s=518.3,
            cp_g=2225,
            cp_l=4180,
            f_D=0.05,
            h=20.0,
            f_g=0.1379,
            inflow=ProductivityIndex(k_l=0.5),
            choke=BernoulliChokeModel(K_c=0.0018966705911591126),
        ),
        dict(p_r=170, p_s=20, T_r=373.15, T_s=277.15, u=0.5, w_lg=0.0),
        [169.732375, 130.565907],
    ),
    'vogel_simpson_u0.63': (
        dict(
            L=1721.9603339481268,
            D=0.1397,
            rho_l=930.743487963018,
            R_s=363.4427150793591,
            cp_g=2225,
            cp_l=3156.504075437806,
            f_D=0.05,
            h=12.67595099338305,
            f_g=0.2599255592113066,
            inflow=Vogel(w_l_max=106.717070619435),
            choke=SimpsonChokeModel(K_c=0.0014075302875897, chk_profile='convex'),
        ),
        dict(
            p_r=115.18137045160027,
            p_s=18.19728485632093,
            T_r=339.8088100184438,
            T_s=277.15,
            u=0.6323478195871421,
            w_lg=4.802525514813793,
        ),
        [109.94],
    ),
    'no_solution': (
        dict(
            L=3464.592636891714,
            D=0.0761999999999999,
            rho_l=972.9309195918396,
            R_s=355.44652560268554,
            cp_g=2225,
            cp_l=3828.209929393251,
            f_D=0.05,
            h=22.77347807279142,
            f_g=0.2052894249538803,
            inflow=Vogel(w_l_max=24.759037189495423),
            choke=SimpsonChokeModel(K_c=0.0009286106405242),
        ),
        dict(
            p_r=222.35772124368995,
            p_s=42.0459274200113,
            T_r=392.0877791067514,
            T_s=277.15,
            u=0.3594533898306623,
            w_lg=0.0,
        ),
        [],
    ),
}


def port_well(name):
    well, bc, _ = PORT_WELLS[name]
    return v1_well(**well, n_cells=100), BoundaryConditions(**bc)


WELLS = {'977': well_977, **{name: (lambda name=name: port_well(name)) for name in PORT_WELLS}}


def test_well_977_has_v1s_roots():
    wp, bc = well_977()
    rs = SSDFSimulator(wp, backend='rust').root_set(bc)
    assert [r.label for r in rs.roots] == ['stable', 'unstable']
    assert [r.p_0 for r in rs.roots] == pytest.approx([169.0004, 208.0218], abs=1e-3)
    assert rs.operating_point is rs.roots[0]


@pytest.mark.parametrize('name', PORT_WELLS)
def test_the_ports_wells(name):
    wp, bc = port_well(name)
    sim = SSDFSimulator(wp, backend='rust')
    rs = sim.root_set(bc)
    expected = PORT_WELLS[name][2]
    assert sorted((r.p_0 for r in rs.roots), reverse=True) == pytest.approx(expected, rel=0.02)
    if not expected:
        with pytest.raises(NoOperatingPoint):
            sim.simulate(bc)


@pytest.mark.parametrize('name', ['977', 'pi_bernoulli_u0.5'])
def test_casadi_rows_vanish_at_the_cores_roots(name):
    """Every row of the CasADi system, which is independent code, is zero at each root the core finds."""
    wp, bc = WELLS[name]()
    roots = SSDFSimulator(wp, backend='rust').root_set(bc).roots
    assert len(roots) == 2
    casadi = SSDFSimulator(wp)
    params = casadi.system.params(bc)
    ids = np.array(casadi.system.row_ids)
    for r in roots:
        rows = np.asarray(casadi.system.residual(r.x, params)).ravel()
        p, v_g, v_l, alpha, rho_g, rho_l, T = r.state[-1]
        w_m = wp.geometry.A * (alpha * rho_g * v_g + (1 - alpha) * rho_l * v_l)
        assert np.max(np.abs(rows[ids != 'CHK-1'])) < 1e-8
        assert abs(rows[ids == 'CHK-1'][0]) < 1e-6 * w_m  # p_0's resolution times dR/dp_0, steep at a trickle root


class LinearInflow(InflowModel):
    """A user's inflow model: the core cannot run Python code, so the CasADi backend solves such a well."""

    def liquid_mass_flow_rate(self, p, p_r, fluid=None):
        return 0.5 * (p_r - p)


def test_the_rust_backend_refuses_what_it_does_not_cover():
    wp = well_977()[0]
    with pytest.raises(ValueError, match='inflow: LinearInflow is not one of the core'):
        SSDFSimulator(replace(wp, inflow=LinearInflow()), backend='rust')
    with pytest.raises(ValueError, match='C_0 >= 1 and v_inf_annular >= 0'):
        SSDFSimulator(replace(wp, slip=SlipModel(regime_model='fitted', v_inf_annular=-0.1)), backend='rust')
    with pytest.raises(ValueError, match='f_g > 0'):  # a well whose only gas is lift gas
        SSDFSimulator(replace(wp, fluid=replace(wp.fluid, gor=0.0)), backend='rust')
    with pytest.raises(ValueError, match='backend'):
        SSDFSimulator(wp, backend='fortran')


def test_integer_switches_solve_on_the_core():
    """ThermalModel stores 0 and 1 as bools, which the core takes, as the CasADi backend took 0 and 1."""
    wp, bc = well_977()
    thermal = ThermalModel(h=wp.thermal.h, frictional_heating=0, gravity_term=0, lift_gas_mixing=0, joule_thomson=0)
    assert SSDFSimulator(replace(wp, thermal=thermal), backend='rust').simulate(bc).p_0 == pytest.approx(
        SSDFSimulator(wp, backend='rust').simulate(bc).p_0, abs=0
    )


def test_the_core_refuses_what_the_dataclasses_refuse():
    """
    specs/model/validity.md: BlackOil and WellProperties refuse API gravities outside 16 to 58 and relative roughnesses
    above 0.05, and the core checks both again (WellSpec::check), on its parameters given directly.
    """
    from manywells import _core
    from manywells.solvers.rust import core_inputs

    D = 0.1
    inputs = core_inputs(WellProperties(geometry=WellGeometry.vertical(2000.0, 10, D=D), inflow=Vogel(w_l_max=40.0)))
    assert inputs['oil_model'] == 'black_oil' and inputs['friction'] == 'roughness'
    for api in (16.0, 58.0):
        _core.Well(**{**inputs, 'rho_o': density_from_api(api)})
    for api in (15.9, 58.1):
        with pytest.raises(ValueError, match='API gravities from 16 to 58'):
            _core.Well(**{**inputs, 'rho_o': density_from_api(api)})
    _core.Well(**{**inputs, 'roughness': 0.05 * D})
    for roughness in (0.0051, 143.0):
        with pytest.raises(ValueError, match=r'relative roughness .* exceeds 0\.05'):
            _core.Well(**{**inputs, 'roughness': roughness})
    # The v1.0.0 configuration's dead oil and fixed friction factor have neither to refuse
    _core.Well(
        **{**inputs, 'oil_model': 'dead_oil', 'rho_o': 1050.0, 'friction': 'fixed', 'f_D': 0.03, 'roughness': None}
    )


def test_the_core_takes_the_injection_point_and_refuses_one_off_the_grid():
    """INF-9: the core takes the injection point as its grid index, 0 to N."""
    from manywells import _core
    from manywells.solvers.rust import core_inputs

    wp = WellProperties(geometry=WellGeometry.vertical(2000.0, 10), injection_md=1000.0)
    inputs = core_inputs(wp)
    assert inputs['injection_point'] == wp.injection_point == 5
    assert core_inputs(replace(wp, injection_md=None))['injection_point'] == 0
    _core.Well(**{**inputs, 'injection_point': 10})
    with pytest.raises(ValueError, match='injection point must be a grid point, 0 to 10'):
        _core.Well(**{**inputs, 'injection_point': 11})


def test_the_v1_configuration_refuses_nothing_v1_accepts():
    """A v1.0.0 well of a liquid heavier than API 16 (well 977's is API 11.4) builds in both backends."""
    wp, bc = well_977()
    assert wp.fluid.api < 16
    wp = replace(wp, fluid=replace(wp.fluid, pvt=replace(wp.fluid.pvt, rho_o=1050.0)))  # API 3
    for backend in ('casadi', 'rust'):
        SSDFSimulator(wp, backend=backend)


@pytest.mark.parametrize('regime_model', ['fitted', 'hasan'])
def test_the_slip_law_brackets_the_void_fraction(regime_model):
    """
    The core solves the slip law for α by Brent on [0, 1]: h(α) = α (C_0 j_m + v_inf) - j_g needs h(0) < 0 < h(1),
    which holds because C_0 >= 1 and v_inf >= 0 for every mix of the regimes and every inclination in [0, 1]. Checked
    on random states, with the slip constants the core accepts, for both classifiers.
    """
    rng = np.random.default_rng(20261002)
    h = void_fraction_residual(SlipModel(regime_model=regime_model))
    n = 10_000
    j_g, j_l = 10 ** rng.uniform(-3, 1.5, n), 10 ** rng.uniform(-3, 1, n)
    rho_l = rng.uniform(600, 1050, n)
    rho_g = rho_l * 10 ** rng.uniform(-4, -0.05, n)
    sigma, D = rng.uniform(0.005, 0.04, n), rng.uniform(0.05, 0.2, n)
    cos_incl = np.concatenate([[0.0, 1.0], rng.uniform(0, 1, n - 2)])
    args = [j_g, j_l, rho_g, rho_l, sigma, D, cos_incl]

    def at(alpha):
        return np.asarray(h.map(n)(np.full((1, n), alpha), *(a.reshape(1, -1) for a in args))).ravel()

    assert np.all(at(1e-12) < 0) and np.all(at(1 - 1e-12) > 0)  # α = 0 and 1 divide by zero in v_g or v_l


def test_the_debug_log_reports_only_failed_searches(caplog):
    """The core's one attempt failed only if it found no root, whatever its outcome reads."""
    caplog.set_level(logging.DEBUG, logger='manywells')
    wp, bc = well_977()
    rs = SSDFSimulator(wp, backend='rust').root_set(bc)
    assert rs.search[0].found == len(rs.roots) == 2
    assert 'found no root' not in caplog.text
    wp, bc = port_well('no_solution')
    SSDFSimulator(wp, backend='rust').root_set(bc)
    assert '1 of 1 starts found no root' in caplog.text


def test_solution_as_df_with_the_rust_backend():
    wp, bc = well_977()
    sim = SSDFSimulator(wp, backend='rust')
    op = sim.simulate(bc)
    df = sim.solution_as_df(op)
    assert len(df) == wp.geometry.n_cells + 1
    assert tuple(df['flow-regime']) == op.flow_regime == tuple(sim.solution_as_df(op.x.tolist())['flow-regime'])


@pytest.mark.slow
@pytest.mark.parametrize('name', WELLS)
def test_rust_and_casadi_find_the_same_roots(name):
    wp, bc = WELLS[name]()
    rust = SSDFSimulator(wp, backend='rust').root_set(bc).roots
    casadi = SSDFSimulator(wp).root_set(bc).roots
    assert len(rust) == len(casadi)
    for r, c in zip(rust, casadi):
        assert r.label == c.label
        assert r.choked == c.choked
        assert r.flow_regime == c.flow_regime
        assert state_distance(r.x, c.x, bc) <= TOL_X


def case_set():
    from manywells_verify.cases import read_cases
    from scripts.verification.develop_candidate import well_of

    return {cid: well_of(case) for cid, case in read_cases(DATA / 'cases.parquet').items()}


@pytest.mark.slow
def test_the_slope_has_the_sign_of_the_bracket_on_the_case_set():
    """The label comes from a central difference of R; the core also reports which way R crossed zero in the
    bracket the root came from. With one crossing per bracket the two agree."""
    from manywells.solvers.rust import RustRootFinder, operating_point

    n = 0
    for cid, (wp, bc) in case_set().items():
        found, _ = RustRootFinder(wp).core.root_set(operating_point(wp, bc))
        for r in found:
            assert (r.slope > 0) == r.rising, (cid, r.x[0])
            n += 1
    assert n >= 200


def void_fraction_residual(slip=SlipModel(regime_model='fitted')):
    """h(α) = α (C_0 j_m + v_inf) - j_g, the slip row times -α at fixed superficial velocities, as a CasADi function
    of (α, j_g, j_l, rho_g, rho_l, sigma, D, cos_incl) on a slip model, by default the v1.0.0 configuration's."""
    alpha, j_g, j_l, rho_g, rho_l, sigma, D, cos_incl = (
        ca.SX.sym(n) for n in ('alpha', 'j_g', 'j_l', 'rho_g', 'rho_l', 'sigma', 'D', 'cos_incl')
    )
    C_0, v_inf = slip.identify_parameters(j_g / alpha, j_l / (1 - alpha), alpha, rho_g, rho_l, sigma, D, cos_incl)
    return ca.Function(
        'h', [alpha, j_g, j_l, rho_g, rho_l, sigma, D, cos_incl], [alpha * (C_0 * (j_g + j_l) + v_inf) - j_g]
    )


@pytest.mark.slow
def test_the_slip_row_has_one_root_in_alpha_at_every_reference_point():
    """
    A property of the model that the core's void-fraction solve relies on to return the reference's α: at fixed
    superficial velocities, h(α) changes sign once on (0, 1), at every point of every reference root. If this ever
    fails, it is a question about the model, not the solver.
    """
    import pandas as pd
    from manywells_verify.cases import read_cases

    cases = read_cases(DATA / 'cases.parquet')
    ref = pd.read_parquet(DATA / 'reference_roots.parquet')
    X = np.vstack([np.reshape(x, (-1, 7)) for x in ref.x])
    D = np.concatenate([np.full(len(x) // 7, cases[cid].params['D']) for cid, x in zip(ref.case_id, ref.x)])
    p, v_g, v_l, alpha, rho_g, rho_l, T = X.T
    sigma = np.array([dead_oil_surface_tension(r, t) for r, t in zip(rho_l, T)], dtype=float)
    inputs = np.vstack([alpha * v_g, (1 - alpha) * v_l, rho_g, rho_l, sigma, D, np.ones_like(D)])
    grid = np.linspace(1e-9, 1 - 1e-9, 201)
    h = void_fraction_residual().map(len(grid) * X.shape[0])
    args = [np.repeat(grid, X.shape[0])] + list(np.tile(inputs, len(grid)))
    values = np.asarray(h(*(a.reshape(1, -1) for a in args))).reshape(len(grid), -1)
    sign_changes = np.sum(np.diff(np.sign(values), axis=0) != 0, axis=0)
    assert np.all(sign_changes == 1), f'{np.sum(sign_changes != 1)} points with {set(sign_changes[sign_changes != 1])}'


# Gas wells of develop's sampler where Joule-Thomson cooling (THM-8) breaks the core's assumptions, and the CasADi
# backend's operating point (specs/features/016-joule-thomson.md, design choice 5), with the fitted classifier:
# (well, sample, p_0 in bar), with
# the seed and the samples of plans/evidence/dak_jt_default.py, re-solved when PVT-MIX-6 came to mix oil and water by
# in-situ volume (issue #8), and when PVT-MIX-9 came to take the gas mass fraction of the flow (2026-10-29). At 44 the
# state at p_s cannot be computed and R is finite only just below the root; at 22 the energy row is U-shaped in T near
# the choked wellhead.
GAS_WELLS = ((44, 0, 225.681), (22, 1, 156.201), (22, 2, 117.949))


def _gas_well(well, sample):
    from manywells.configurations import DEVELOP
    from manywells.sampling.conditions import nominal_conditions, sample_conditions
    from manywells.sampling.wells import rng_for, sample_well, well_properties

    draw = sample_well(2026, well)
    rng = rng_for(2026, well, 'jt')
    bc, fractions = nominal_conditions(draw), draw.fractions
    for _ in range(sample):
        bc, fractions = sample_conditions(draw, rng)
    # The operating points were found with the fitted classifier, develop's default before feature 019, and without
    # the large-pipe factor (feature 024)
    return replace(
        well_properties(draw, fractions, DEVELOP), slip=SlipModel(regime_model='fitted', large_pipe=False)
    ), bc


@pytest.mark.parametrize('well, sample, p_0', GAS_WELLS)
def test_the_core_finds_the_operating_point_of_a_gas_well_with_joule_thomson_cooling(well, sample, p_0):
    wp, bc = _gas_well(well, sample)
    assert wp.thermal.joule_thomson and wp.fluid.f_g > 0.8
    sim = SSDFSimulator(wp, backend='rust')
    op = sim.simulate(bc)
    assert op.label == 'stable' and op.p_0 == pytest.approx(p_0, abs=1e-3)
    counts = sim._roots.counts
    assert counts['edge_refinements'] > 0 and counts['lower_step_outs'] > 0
    assert well != 22 or counts['temperature_minima'] > 0
    from manywells.discretization import build_system

    system = build_system(wp)
    assert system.energy_rows_rise(op.x, system.params(bc))  # SOL-9: the upper root where the row is U-shaped


def _table_well_with_every_column():
    """
    A hot volatile-oil well whose PVT is a table with the viscosity and surface-tension columns, as tables from an
    equation of state have them: a DAK black oil (draw 162 of the sampler redesign's sol pilot, rounded) tabulated on
    1 to 400 bar and 260 to 450 K. Every property is clamped outside the grid (PVT-TAB-2), so a state exists at any
    temperature, and only DAK's Joule-Thomson factor has a pole (specs/features/018-pvt-tables.md, Findings).
    """
    from manywells.friction import RoughnessFriction
    from manywells.pvt.black_oil import BlackOil
    from manywells.pvt.fluid import FluidModel
    from manywells.pvt.table import PVTTable

    bo = BlackOil(rho_o=792.0, rho_g=1.02, gas_law='dak')
    fluid = FluidModel(pvt=bo, rho_w=1030.0, gor=466.0, wlr=0.3, surface_tension_model='oil')  # pinned before 023
    p, T = np.r_[1.0, np.arange(10.0, 410.0, 10.0)], np.arange(260.0, 460.0, 10.0)
    P, TT = np.meshgrid(p, T, indexing='ij')
    columns = {
        'R_so': fluid.rs,
        'B_o': fluid.bo,
        'Z': fluid.z_factor,
        'mu_o': bo.oil_viscosity,
        'mu_g': lambda p, T: bo.gas_viscosity(p, T, fluid.gas_density(p, T)),
        'sigma': bo.oil_surface_tension,
    }
    table = PVTTable(
        p=p,
        T=T,
        rho_o=bo.rho_o,
        rho_g=bo.rho_g,
        gor=fluid.gor,
        **{k: np.vectorize(lambda a, b, f=f: float(f(a, b)))(P, TT) for k, f in columns.items()},
    )
    wp = WellProperties(
        geometry=WellGeometry.vertical(3000.0, 20, D=0.1571),
        fluid=replace(fluid, pvt=table),
        friction=RoughnessFriction(roughness=2.8e-5),
        thermal=ThermalModel(h=23.0),
        inflow=Vogel(w_l_max=1700.0),
        choke=SimpsonChokeModel(K_c=1e-3),
        slip=SlipModel(blends=False, large_pipe=False),  # the five regimes of feature 019, as found
    )
    return wp, BoundaryConditions(p_r=345.0, p_s=1.5, T_r=447.0, T_s=279.0, u=1.0)


def test_the_temperature_solve_does_not_converge_onto_the_joule_thomson_factors_pole():
    """
    At large drawdowns the first cell chokes, and at its sonic pressure the Joule-Thomson cooling keeps the energy row
    positive down to the pole of DAK's J, below the table's grid (PVT-GAS-10, Safeguards). The row changed sign
    only across the pole, the temperature solve converged onto it, and the march went on there through every cell,
    which made such wells 10 to 80 times slower. J is now NaN beyond the pole, so the state fails, as a black oil's
    DAK density does there, and no march holds a point at the pole.
    """
    from manywells.solvers.rust import core_well, operating_point

    wp, bc = _table_well_with_every_column()
    assert wp.thermal.joule_thomson
    core, op = core_well(wp), operating_point(wp, bc)
    for p_0 in np.linspace(bc.p_s, bc.p_r, 41)[1:-1]:
        x = np.asarray(core.march(op, p_0)[0]).reshape(-1, 7)
        for s in x[np.isfinite(x[:, 0])]:
            j = core._component('jt_factor', [s[6], s[4]])[0]
            assert abs(j) < 1e3, f'p_0 = {p_0}: J = {j} at T = {s[6]}'
    sim = SSDFSimulator(wp, backend='rust')
    op_root = sim.simulate(bc)
    assert op_root.label == 'stable' and op_root.p_0 == pytest.approx(339.105, abs=1e-3)
    assert sim._roots.counts['edge_refinements'] <= 2

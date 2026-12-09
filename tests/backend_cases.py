"""
Copyright (C) 2024 Solution Seeker AS
Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
Commercial use requires a license from Solution Seeker AS.

Created 02 October 2026
Bjarne Grimstad, bjarne.grimstad@solutionseeker.no

Wells and checks for comparing the Rust core with the CasADi backend (plans/manywells-v2-plan.md, Step 9;
specs/features/015-rust-develop-model.md). develop's model has no reference root sets, so the core is checked
against the CasADi backend, which is independent code:

- the rows at the same states, in every configuration of the matrix (test_backend_comparison.py, fast);
- the root sets on the comparison set, wells drawn with the ported sampler with each option switched on by an
  overlay (test_backend_comparison.py, slow; scripts/verification/compare_backends.py for larger runs).

A configuration is a base well with overlays, each of which switches one option on or off. The sampler draws
deviated and L-shaped wells, black oil, real gas and friction from roughness (SMP-40 to SMP-44), but not the others,
so the overlays add them: lift-gas temperature, a valve above the bottomhole, a fixed rate, PI inflow, Forchheimer's
gas inflow and a gas well, a Bernoulli choke, the slip law's blends and large-pipe factor, and the options of
develop's model switched off one at a time.

This module is a helper, not a test module: test_backend_comparison.py and the script import it.
"""

import time
import traceback
import warnings
from dataclasses import dataclass, field, replace

import casadi as ca
import numpy as np

from manywells.choke import BernoulliChokeModel, SimpsonChokeModel
from manywells.configurations import DEVELOP, V1, v1_well
from manywells.discretization import DIM_X, build_system, lifts
from manywells.friction import FixedFrictionFactor, RoughnessFriction
from manywells.geometry import WellGeometry
from manywells.inflow import FixedFlowRate, Forchheimer, ProductivityIndex, Vogel
from manywells.pvt import api_from_density, density_from_api
from manywells.pvt.black_oil import API_RANGE, BlackOil
from manywells.pvt.dead_oil import DeadOil
from manywells.pvt.table import PVTTable, PVTTableSet
from manywells.sampling.conditions import sample_conditions
from manywells.sampling.wells import rng_for, sample_well, well_properties
from manywells.simulator import BoundaryConditions, SSDFSimulator, WellProperties
from manywells.slip import SlipModel
from manywells.solvers.roots import TOL_X, state_distance

ROW_REL = 1e-10  # rows at the same state, relative to each row's scale: the same arithmetic, to rounding
ROOT_ROW = 1e-8  # a core-only root zeroes every CasADi row but the choke row to this (bar, K, kg/(m² s), m/s)
ROOT_CHOKE_REL = 1e-6  # and the choke row to this fraction of the wellhead rate, or to what p_0's resolution allows,
ROOT_P0_ULPS = 8  # this many ulp of p_r times |dR/dp_0|, if more (steep at the trickle roots next to p_r)
SEED = 20261002  # the comparison set's seed (SMP-31)
FEATURES = (
    '001',
    '002',
    '003',
    '004',
    '005',
    '006',
    '007',
    '008',
    '009',
    '010',
    '011',
    '016',
    '018',
    '019',
    '020',
    '021',
    '022',
    '023',
    '024',
)


def features(wp) -> frozenset:
    """The feature specs (specs/features/) whose options a well uses beyond the v1.0.0 configuration's."""
    geo, fluid, thermal, out = wp.geometry, wp.fluid, wp.thermal, set()
    if not np.allclose(geo.delta_md, geo.L / geo.n_cells, rtol=1e-9, atol=0):
        out.add('001')
    if not np.allclose(geo.cos_incl, 1.0, rtol=0, atol=1e-12):
        out |= {'001', '002'}
    slip, fitted = wp.slip, SlipModel(regime_model='fitted')
    if (slip.C_0_annular, slip.C_0_slug, slip.C_0_bubbly, slip.v_inf_annular) != (
        fitted.C_0_annular,
        fitted.C_0_slug,
        fitted.C_0_bubbly,
        fitted.v_inf_annular,
    ):
        out.add('002')
    if slip.regime_model == 'hasan':
        out.add('019')
    if slip.profile_scale != 1.0:
        out.add('020')
    if (slip.regime_model == 'hasan' and slip.blends) or slip.large_pipe:
        out.add('024')
    if fluid.surface_tension_model != 'liquid':
        out.add('003')
    if fluid.surface_tension_model == 'mixed' and fluid.wlr > 0:
        out.add('023')
    if type(wp.friction) is RoughnessFriction:
        out.add('004')
    if fluid.pvt.gas_law != 'ideal':
        out.add('006')
    if fluid.pvt.dissolves_gas:
        out |= {'007', '008'}
    if thermal.frictional_heating or thermal.gravity_term:
        out.add('009')
    if thermal.lift_gas_mixing:
        out.add('010')
    if type(wp.inflow) is FixedFlowRate:
        out.add('011')
    if fluid.pvt.gas_law != 'ideal' and (fluid.pvt.gas_law == 'dak' or thermal.joule_thomson):
        out.add('016')
    if type(fluid.pvt) in (PVTTable, PVTTableSet):
        out.add('018')
    if wp.injection_point > 0:
        out.add('021')
    if type(wp.inflow) is Forchheimer:
        out.add('022')
    return frozenset(out)


# ---------------------------------------------------------------------------------------------
# Overlays: one option each, as fn(wp, bc) -> (wp, bc)


def _survey(md, tvd, wp):
    return WellGeometry.from_survey(md, tvd, n_cells=wp.geometry.n_cells, D=wp.geometry.D)


def _depth(wp):
    return wp.geometry.tvd[0]


def non_uniform(wp, bc):
    """A vertical well on a grid whose cells grow towards the bottomhole."""
    s = np.linspace(0.0, 1.0, wp.geometry.n_cells + 1) ** 1.3 * _depth(wp)
    return replace(wp, geometry=WellGeometry(md_survey=s, tvd_survey=s, D=wp.geometry.D)), bc


def deviated(wp, bc, kickoff=0.3, theta=40.0):
    """Vertical to the kickoff, then straight at theta degrees to the same true vertical depth."""
    L = _depth(wp)
    k = kickoff * L
    return replace(wp, geometry=_survey([0.0, k, k + (L - k) / np.cos(np.radians(theta))], [0.0, k, L], wp)), bc


def l_shaped(wp, bc, horizontal=600.0):
    """Vertical to the bottomhole's depth, then horizontal."""
    L = _depth(wp)
    return replace(wp, geometry=_survey([0.0, L, L + horizontal], [0.0, L, L], wp)), bc


def fluid(**kw):
    return lambda wp, bc: (replace(wp, fluid=replace(wp.fluid, **kw)), bc)


def with_pvt(wp, pvt):
    return replace(wp, fluid=replace(wp.fluid, pvt=pvt))


def gas_law(name):
    """The fluid's PVT model with another gas law; 'real' makes an ideal gas DAK's and leaves a real one as it is."""

    def overlay(wp, bc):
        law = wp.fluid.pvt.gas_law
        return with_pvt(
            wp, replace(wp.fluid.pvt, gas_law=('dak' if law == 'ideal' else law) if name == 'real' else name)
        ), bc

    return overlay


def black_oil(wp, bc):
    """Black oil with dissolved gas; an oil outside the API gravities the black oil takes (API_RANGE) becomes API 30."""
    pvt = wp.fluid.pvt
    rho_o = pvt.rho_o if API_RANGE[0] <= api_from_density(pvt.rho_o) <= API_RANGE[1] else density_from_api(30.0)
    if type(pvt) is BlackOil:
        return with_pvt(wp, replace(pvt, rho_o=rho_o)), bc
    return with_pvt(wp, BlackOil(rho_o=rho_o, rho_g=pvt.rho_g, gas_law=pvt.gas_law)), bc


def dead_oil(wp, bc):
    """Dead oil, with the fluid's densities and gas law."""
    pvt = wp.fluid.pvt
    return with_pvt(wp, DeadOil(rho_o=pvt.rho_o, rho_g=pvt.rho_g, gas_law=pvt.gas_law)), bc


def bubble_point(wp, bc):
    """Black oil whose solution gas-oil ratio is capped at a bubble point halfway between p_s and p_r."""
    wp, bc = black_oil(wp, bc)
    return with_pvt(wp, replace(wp.fluid.pvt, p_bubble=bc.p_s + 0.5 * (bc.p_r - bc.p_s))), bc


def pvt_table(one_temperature=False):
    """
    The fluid's own PVT as a table (018): its R_so, B_o and Z at the nodes of a grid from 1 bar to p_r by 10 and from
    260 K to T_r by 10, or at T_r alone.
    """

    def overlay(wp, bc):
        fl = wp.fluid
        p = np.unique(np.r_[1.0, np.arange(10.0, bc.p_r + 10.0, 10.0)])
        T = np.array([bc.T_r]) if one_temperature else np.arange(260.0, bc.T_r + 10.0, 10.0)
        P, TT = np.meshgrid(p, T, indexing='ij')
        columns = {
            c: np.vectorize(lambda a, b, f=f: float(f(a, b)))(P, TT)
            for c, f in (('R_so', fl.rs), ('B_o', fl.bo), ('Z', fl.z_factor))
        }
        return with_pvt(wp, PVTTable(p=p, T=T, rho_o=fl.rho_o, rho_g=fl.rho_g, gor=fl.gor, **columns)), bc

    return overlay


def thermal(**kw):
    return lambda wp, bc: (replace(wp, thermal=replace(wp.thermal, **kw)), bc)


def joule_thomson(wp, bc):
    """The Joule-Thomson term on, with a real gas: with an ideal gas the term is zero."""
    wp, bc = gas_law('real')(wp, bc)
    return replace(wp, thermal=replace(wp.thermal, joule_thomson=True)), bc


def lift_gas_temperature(wp, bc):
    """Lift gas at least 1 kg/s, injected cold (30% of the way from T_s to T_r), mixing with the inflow."""
    wp = replace(wp, thermal=replace(wp.thermal, lift_gas_mixing=True))
    return wp, replace(bc, w_lg=max(bc.w_lg, 1.0), T_lg=bc.T_s + 0.3 * (bc.T_r - bc.T_s))


def valve(share):
    """Lift gas at least 1 kg/s, injected at a valve at share of the measured depth from the surface (021)."""
    return lambda wp, bc: (replace(wp, injection_md=share * wp.geometry.L), replace(bc, w_lg=max(bc.w_lg, 1.0)))


def fixed_rate(wp, bc):
    """The liquid rate the inflow gives at 85% of the way from p_s to p_r, fixed: a rate the well can lift."""
    w = float(wp.inflow.liquid_mass_flow_rate(bc.p_s + 0.85 * (bc.p_r - bc.p_s), bc.p_r, wp.fluid))
    return replace(wp, inflow=FixedFlowRate(w_l_const=w)), bc


def productivity_index(wp, bc):
    """Linear inflow with the same rate as the inflow at half the drawdown."""
    d = 0.5 * (bc.p_r - bc.p_s)
    k_l = float(wp.inflow.liquid_mass_flow_rate(bc.p_r - d, bc.p_r, wp.fluid)) / d
    return replace(wp, inflow=ProductivityIndex(k_l=k_l)), bc


def vogel(wp, bc):
    """Vogel inflow with the same rate as the inflow at half the drawdown."""
    p = bc.p_s + 0.5 * (bc.p_r - bc.p_s)
    r = p / bc.p_r
    w_l_max = float(wp.inflow.liquid_mass_flow_rate(p, bc.p_r, wp.fluid)) / (1 - 0.2 * r - 0.8 * r**2)
    return replace(wp, inflow=Vogel(w_l_max=w_l_max)), bc


def forchheimer(wp, bc):
    """
    Forchheimer's gas inflow (022) with the same gas rate w_h as the inflow at half the drawdown, half of its drop
    non-Darcy there: a = Δ_h / (2 w_h), b = Δ_h / (2 w_h²), with Δ_h = p_r² - p_h². INF-11 then gives the liquid in
    the fluid's ratios, the same rate as the inflow's at p_h.
    """
    p_h = bc.p_r - 0.5 * (bc.p_r - bc.p_s)
    w_h = float(wp.fluid.reservoir_gas_rate(wp.inflow.liquid_mass_flow_rate(p_h, bc.p_r, wp.fluid)))
    delta = (bc.p_r - p_h) * (bc.p_r + p_h)
    return replace(wp, inflow=Forchheimer(a=delta / (2 * w_h), b=delta / (2 * w_h**2))), bc


def gas_well(wp, bc):
    """
    A gas well (022): Forchheimer's inflow fitted to the well's own (forchheimer), then the fluid at a gas-oil ratio of
    3000 Sm³/Sm³ and a water-liquid ratio of 0.3. The gas rate is the oil well's, at half the drawdown, and the liquid
    a gas well's share of it; an oil fluid of API gravity outside the black oil's range becomes API 50.
    """
    wp, bc = forchheimer(wp, bc)
    pvt = wp.fluid.pvt
    if type(pvt) is BlackOil and not API_RANGE[0] <= api_from_density(pvt.rho_o) <= API_RANGE[1]:
        wp = with_pvt(wp, replace(pvt, rho_o=density_from_api(50.0)))
    return replace(wp, fluid=replace(wp.fluid, gor=3000.0, wlr=0.3)), bc


def choke(model):
    return lambda wp, bc: (replace(wp, choke=model(K_c=wp.choke.K_c, chk_profile=wp.choke.chk_profile)), bc)


OVERLAYS = {
    'non-uniform grid': non_uniform,
    'deviated': deviated,
    'L-shaped': l_shaped,
    'slip constants': lambda wp, bc: (
        replace(
            wp,
            slip=SlipModel(regime_model='fitted', C_0_annular=1.02, C_0_slug=1.15, C_0_bubbly=1.25, v_inf_annular=0.02),
        ),
        bc,
    ),
    'five regimes': lambda wp, bc: (replace(wp, slip=SlipModel(blends=False, large_pipe=False)), bc),  # 019's
    'blends': lambda wp, bc: (replace(wp, slip=replace(wp.slip, blends=True)), bc),
    'large pipe': lambda wp, bc: (replace(wp, slip=replace(wp.slip, large_pipe=True)), bc),
    'profile scale': lambda wp, bc: (replace(wp, slip=replace(wp.slip, profile_scale=0.5)), bc),
    'no profile slip': lambda wp, bc: (replace(wp, slip=replace(wp.slip, profile_scale=0.0)), bc),
    'water': fluid(wlr=0.3),
    'frictional heating': thermal(frictional_heating=True),
    'gravity term': thermal(gravity_term=True),
    'energy terms': thermal(frictional_heating=True, gravity_term=True),
    'real gas': gas_law('real'),
    'papay': gas_law('papay'),
    'joule-thomson': joule_thomson,
    'black oil': black_oil,
    'bubble point': bubble_point,
    'oil surface tension': fluid(surface_tension_model='oil'),
    'mixed surface tension': fluid(surface_tension_model='mixed'),
    'chen': lambda wp, bc: (replace(wp, friction=RoughnessFriction(roughness=4.5e-5, correlation='chen')), bc),
    'haaland': lambda wp, bc: (replace(wp, friction=RoughnessFriction(roughness=4.5e-5, correlation='haaland')), bc),
    'lift-gas temperature': lift_gas_temperature,
    'valve at 50%': valve(0.5),
    'valve at 75%': valve(0.75),
    'fixed rate': fixed_rate,
    'productivity index': productivity_index,
    'vogel': vogel,
    'forchheimer': forchheimer,
    'gas well': gas_well,
    'bernoulli': choke(BernoulliChokeModel),
    'simpson': choke(SimpsonChokeModel),
    # develop's options switched off one at a time
    'dead oil': dead_oil,
    'ideal gas': gas_law('ideal'),
    'liquid surface tension': fluid(surface_tension_model='liquid'),
    'fixed f_D': lambda wp, bc: (replace(wp, friction=FixedFrictionFactor(f_D=0.03)), bc),
    'no frictional heating': thermal(frictional_heating=False),
    'no gravity term': thermal(gravity_term=False),
    'no lift-gas mixing': thermal(lift_gas_mixing=False),
    'no joule-thomson': thermal(joule_thomson=False),
    'fitted': lambda wp, bc: (replace(wp, slip=SlipModel(regime_model='fitted')), bc),
    'no blends': lambda wp, bc: (replace(wp, slip=replace(wp.slip, blends=False)), bc),
    'no large pipe': lambda wp, bc: (replace(wp, slip=replace(wp.slip, large_pipe=False)), bc),
    'pvt table': pvt_table(),
    'pvt table, one temperature': pvt_table(one_temperature=True),
}


# ---------------------------------------------------------------------------------------------
# The configuration matrix of the row comparison: small wells, built without the sampler


def _row_vector_well(k, n_cells):
    """Well W1 or W2 of specs/model/vectors/v1_rows.json, the v1.0.0 wells of the row vectors, on n_cells."""
    from .spec_parse import row_vectors

    w = row_vectors()['wells'][k]['params']
    inflow = Vogel(w['w_l_max']) if w['inflow'] == 'vogel' else ProductivityIndex(w['k_l'])
    model = SimpsonChokeModel if w['choke'] == 'simpson' else BernoulliChokeModel
    wp = v1_well(
        L=w['L'],
        D=w['D'],
        rho_l=w['rho_l'],
        R_s=w['R_s'],
        cp_g=w['cp_g'],
        cp_l=w['cp_l'],
        f_D=w['f_D'],
        h=w['h'],
        f_g=w['f_g'],
        inflow=inflow,
        choke=model(K_c=w['K_c'], chk_profile=w['profile']),
        n_cells=n_cells,
    )
    return wp, BoundaryConditions(p_r=w['p_r'], p_s=w['p_s'], T_r=w['T_r'], T_s=w['T_s'], u=w['u'], w_lg=w['w_lg'])


BASES = {
    'W1': lambda n: _row_vector_well(0, n),  # Vogel, Simpson choke with the sigmoid profile, lift gas
    'W2': lambda n: _row_vector_well(1, n),  # productivity index, Bernoulli choke, choked at its root
    'develop': lambda n: (
        WellProperties(geometry=WellGeometry.vertical(length=2000.0, n_cells=n)),
        BoundaryConditions(p_r=200.0, p_s=20.0, u=0.6, w_lg=0.5),
    ),
}

V1_OVERLAYS = (
    'non-uniform grid',
    'deviated',
    'L-shaped',
    'slip constants',
    'water',
    'frictional heating',
    'gravity term',
    'energy terms',
    'real gas',
    'papay',
    'joule-thomson',
    'black oil',
    'bubble point',
    'oil surface tension',
    'chen',
    'haaland',
    'lift-gas temperature',
    'fixed rate',
    'five regimes',
    'valve at 50%',
    'valve at 75%',
    'forchheimer',
    'large pipe',
)
DEVELOP_OVERLAYS = (
    'dead oil',
    'ideal gas',
    'liquid surface tension',
    'oil surface tension',
    'fixed f_D',
    'haaland',
    'no frictional heating',
    'no gravity term',
    'no lift-gas mixing',
    'no joule-thomson',
    'fitted',
    'papay',
    'deviated',
    'L-shaped',
    'non-uniform grid',
    'slip constants',
    'water',
    'bubble point',
    'lift-gas temperature',
    'fixed rate',
    'vogel',
    'simpson',
    'pvt table',
    'pvt table, one temperature',
    'profile scale',
    'no profile slip',
    'valve at 50%',
    'valve at 75%',
    'forchheimer',
    'gas well',
    'no blends',
    'no large pipe',
)


@dataclass(frozen=True)
class Configuration:
    base: str
    overlays: tuple = ()

    @property
    def name(self) -> str:
        return '+'.join((self.base,) + self.overlays)

    def inputs(self, n_cells=10):
        """(wp, bc) of the configuration on its base well of the matrix"""
        wp, bc = BASES[self.base](n_cells)
        for o in self.overlays:
            wp, bc = OVERLAYS[o](wp, bc)
        return wp, bc


def matrix() -> list:
    out = []
    for base in ('W1', 'W2'):
        out += [Configuration(base)] + [Configuration(base, (o,)) for o in V1_OVERLAYS]
    out += [Configuration('develop')] + [Configuration('develop', (o,)) for o in DEVELOP_OVERLAYS]
    out += [Configuration('develop', ('deviated', 'fixed rate')), Configuration('develop', ('L-shaped', 'haaland'))]
    out += [Configuration('W1', ('papay', 'joule-thomson')), Configuration('W2', ('energy terms', 'joule-thomson'))]
    out += [Configuration('W1', ('deviated', 'five regimes')), Configuration('W2', ('L-shaped', 'five regimes'))]
    out += [
        Configuration('W1', ('deviated', 'five regimes', 'profile scale')),
        Configuration('W2', ('L-shaped', 'no profile slip')),
    ]
    out += [
        Configuration('W1', ('lift-gas temperature', 'valve at 75%')),
        Configuration('W2', ('energy terms', 'joule-thomson', 'lift-gas temperature', 'valve at 50%')),
        Configuration('develop', ('lift-gas temperature', 'valve at 50%')),
        Configuration('develop', ('deviated', 'valve at 75%')),
        Configuration('develop', ('no lift-gas mixing', 'valve at 50%')),
    ]
    out += [
        Configuration('develop', ('gas well', 'joule-thomson')),
        Configuration('develop', ('gas well', 'valve at 50%')),
        Configuration('develop', ('gas well', 'pvt table')),
        Configuration('develop', ('deviated', 'gas well')),
    ]
    out += [
        Configuration('W1', ('water', 'mixed surface tension')),
        Configuration('W2', ('black oil', 'water', 'mixed surface tension')),
        Configuration('develop', ('water', 'oil surface tension')),
        Configuration('develop', ('gas well', 'oil surface tension')),
    ]
    out += [
        Configuration('W1', ('five regimes', 'blends')),
        Configuration('W1', ('deviated', 'five regimes', 'blends', 'large pipe')),
        Configuration('W2', ('L-shaped', 'five regimes', 'blends', 'large pipe')),
        Configuration('W1', ('water', 'mixed surface tension', 'five regimes', 'blends', 'large pipe')),
        Configuration('develop', ('gas well', 'no large pipe')),
        Configuration('develop', ('deviated', 'no blends')),
        Configuration('develop', ('fitted', 'no large pipe')),
    ]
    return out


def perturb(X):
    """A few per cent off a state, deterministic, alpha kept inside (0, 1) (make_v1_vectors.perturb)."""
    s = np.sin(np.arange(X.size).reshape(X.shape) + 1.0)
    Y = X * (1 + 0.05 * s)
    Y[:, 3] = np.clip(X[:, 3] + 0.02 * s[:, 3], 0.01, 0.99)
    return Y


def trial_state(wp, bc) -> np.ndarray:
    """
    A state far from every root but physically plausible, so that every row is far from zero: the pressure falling
    from 80% to 30% of the way from p_s to p_r, the temperature from the inflow's halfway to T_s, the void fraction
    from 0.15 to 0.85 across the three regimes, the densities and the velocities that carry the phase rates at each
    point, then perturbed.
    """
    system, fl, A = build_system(wp), wp.fluid, wp.geometry.A
    params = system.params(bc)
    n = wp.geometry.n_cells + 1
    d = bc.p_r - bc.p_s
    p = np.linspace(bc.p_s + 0.8 * d, bc.p_s + 0.3 * d, n)
    T_in = float(np.asarray(system.bottom_guess(p[0], params)).ravel()[6])
    T = np.linspace(T_in, 0.5 * (T_in + bc.T_s), n)
    alpha = np.linspace(0.15, 0.85, n)
    w_res = float(system.reservoir_rate(p[0], params))
    lift = lifts(wp)  # The lift gas from the injection point up (INF-9)
    X = np.zeros((n, DIM_X))
    for i in range(n):
        rho_g, rho_l = float(fl.gas_density(p[i], T[i])), float(fl.liquid_density(p[i], T[i]))
        w_g, w_l = (float(ca.DM(w)) for w in fl.phase_rates(p[i], T[i], w_res, lift[i] * bc.w_lg))
        X[i] = p[i], w_g / (A * alpha[i] * rho_g), w_l / (A * (1 - alpha[i]) * rho_l), alpha[i], rho_g, rho_l, T[i]
    return perturb(X)


def casadi_rows(system, bc, x) -> tuple:
    return system.row_ids, np.asarray(system.residual(np.ravel(x), system.params(bc))).ravel()


def row_difference(ids, rust, casadi) -> tuple:
    """
    The largest difference between two backends' rows, relative to the row's scale, and where: (difference, index,
    ID). A row's scale is its largest |value| along the well: at a single point a row can be small where its terms
    cancel, as the mass rows can with dissolved gas, and a difference at rounding of the terms is then large relative
    to the row itself.
    """
    ids = np.asarray(ids)
    scale = np.zeros(len(casadi))
    for eq_id in set(ids):
        at = ids == eq_id
        scale[at] = np.max(np.abs(casadi[at]))
    rel = np.abs(rust - casadi) / np.maximum(scale, np.finfo(float).tiny)
    k = int(np.argmax(rel))
    return float(rel[k]), k, str(ids[k])


# ---------------------------------------------------------------------------------------------
# The comparison set: sampled wells with overlays

COMPARISON = {
    V1: (
        '',
        'deviated',
        'L-shaped',
        'real gas',
        'papay',
        'joule-thomson',
        'black oil',
        'bubble point',
        'oil surface tension',
        'chen',
        'haaland',
        'frictional heating',
        'gravity term',
        'lift-gas temperature',
        'fixed rate',
        'five regimes',
        'valve at 50%',
        'forchheimer',
        'large pipe',
    ),
    DEVELOP: (
        '',
        'dead oil',
        'ideal gas',
        'papay',
        'liquid surface tension',
        'oil surface tension',
        'haaland',
        'fixed f_D',
        'no frictional heating',
        'no gravity term',
        'no joule-thomson',
        'lift-gas temperature',
        'fixed rate',
        'productivity index',
        'bernoulli',
        'bubble point',
        'fitted',
        'pvt table',
        'pvt table, one temperature',
        'profile scale',
        'no profile slip',
        'valve at 50%',
        'valve at 75%',
        'forchheimer',
        'gas well',
        'no blends',
        'no large pipe',
    ),
}


@dataclass(frozen=True)
class Case:
    """One sampled well and operating point of the comparison set, with an overlay (or none)."""

    configuration: str  # V1 or DEVELOP, the sampler's configuration of the base well (SMP-40)
    overlay: str  # one of COMPARISON[configuration]; '' for none
    well: int
    seed: int = SEED
    n_cells: int = 100

    @property
    def group(self) -> str:
        return f'{self.configuration}{"+" + self.overlay if self.overlay else ""}'

    @property
    def name(self) -> str:
        return f'{self.group}#{self.well}'

    def inputs(self):
        """(wp, bc): the well's draws and one stationary sample (SMP-18 to SMP-22), then the overlay."""
        draw = sample_well(self.seed, self.well)
        bc, fractions = sample_conditions(draw, rng_for(self.seed, self.well, 0, 'sample'))
        wp = well_properties(draw, fractions, self.configuration, self.n_cells)
        return OVERLAYS[self.overlay](wp, bc) if self.overlay else (wp, bc)


def comparison_set(per_configuration=2, seed=SEED, configurations=None) -> list:
    """
    The comparison set: per_configuration wells for each overlay of each base configuration, from the well indices
    whose draws the configuration can take (the develop configuration needs oil, SMP-43). Well indices are taken in
    order, so a larger set contains the smaller.
    """
    out = []
    for conf, overlays in COMPARISON.items():
        for overlay in overlays:
            name = f'{conf}{"+" + overlay if overlay else ""}'
            if configurations and name not in configurations:
                continue
            k, found = 0, 0
            while found < per_configuration:
                case = Case(conf, overlay, k, seed)
                try:
                    case.inputs()
                    out.append(case)
                    found += 1
                except ValueError:
                    pass
                k += 1
    return out


@dataclass
class Comparison:
    """The comparison of the two backends' root sets for one case."""

    case: str
    casadi: list = field(default_factory=list)  # p_0 and label of each CasADi root
    rust: list = field(default_factory=list)  # p_0 and label of each core root
    missed: list = field(default_factory=list)  # CasADi roots the core does not find, by p_0
    labels: list = field(default_factory=list)  # matched roots whose labels differ, by p_0
    core_only: list = field(default_factory=list)  # core roots no CasADi root matches: (p_0, zeroes the rows)
    several_alpha: bool = False  # the slip law has several void fractions at a root's point
    other_branch: list = field(default_factory=list)  # roots (p_0) on another branch of a point's rows
    row_rel: float = 0.0  # largest relative row difference at the perturbed roots
    row_at: str = ''
    seconds: dict = field(default_factory=dict)  # build + search per backend
    marches: int = 0  # the core's marches
    counts: dict = field(default_factory=dict)  # the core's work (march.rs, Counts)
    choked_differs: int = 0  # matched roots whose CHOKED flags differ (information)
    error: str = ''  # a backend raised

    @property
    def ok(self) -> bool:
        """The pass rule (Step 9): every CasADi root found by the core with its label, every core-only root a root of
        the CasADi rows, and the rows equal at the perturbed roots; where the slip law has several void fractions or a
        root lies on another branch of a point's rows, the rows only."""
        if self.error:
            return False
        if self.several_alpha or self.other_branch:
            return self.row_rel <= ROW_REL
        return (
            self.row_rel <= ROW_REL
            and all(zeroes for _, zeroes in self.core_only)
            and not self.missed
            and not self.labels
        )


def void_fractions(slip, D):
    """h(α) = α (C_0 j_m + v_inf) - j_g of the slip law at fixed superficial velocities, as a CasADi function of
    (α, j_g, j_l, rho_g, rho_l, sigma, cos_incl)."""
    alpha, j_g, j_l, rho_g, rho_l, sigma, cos = (ca.SX.sym(n) for n in ('a', 'jg', 'jl', 'rg', 'rl', 's', 'c'))
    C_0, v_inf = slip.identify_parameters(j_g / alpha, j_l / (1 - alpha), alpha, rho_g, rho_l, sigma, D, cos)
    return ca.Function('h', [alpha, j_g, j_l, rho_g, rho_l, sigma, cos], [alpha * (C_0 * (j_g + j_l) + v_inf) - j_g])


def several_void_fractions(wp, x, grid=2001) -> bool:
    """Whether the slip law has more than one void fraction, at fixed superficial velocities, at a point of state x."""
    X = np.reshape(x, (-1, DIM_X))
    p, v_g, v_l, alpha, rho_g, rho_l, T = X.T
    sigma = np.array([float(wp.fluid.surface_tension(p[i], T[i], rho_l[i])) for i in range(len(X))])
    cos = np.array([wp.geometry.cos_incl[max(i - 1, 0)] for i in range(len(X))])
    inputs = np.vstack([alpha * v_g, (1 - alpha) * v_l, rho_g, rho_l, sigma, cos])
    a = np.linspace(1e-9, 1 - 1e-9, grid)
    h = void_fractions(wp.slip, wp.geometry.D).map(grid * len(X))
    values = np.asarray(
        h(np.repeat(a, len(X)).reshape(1, -1), *(np.tile(inputs, grid)[k].reshape(1, -1) for k in range(6)))
    ).reshape(grid, -1)
    return bool(np.any(np.sum(np.diff(np.sign(values), axis=0) != 0, axis=0) > 1))


def point_jacobians(system):
    """det(∂ rows of point i / ∂ x_i) for a point i > 0, as a CasADi function of point_rows' arguments."""
    args = [
        ca.SX.sym(n, k)
        for n, k in (
            ('x_i', DIM_X),
            ('x_prev', DIM_X),
            ('w_res', 1),
            ('params', 7),
            ('delta_md', 1),
            ('cos_incl', 1),
            ('tvd_frac', 1),
            ('lift', 1),
            ('lift_prev', 1),
        )
    ]
    return ca.Function('det', args, [ca.det(ca.jacobian(system.point_rows(*args), args[0]))])


def other_branch(system, det, bc, x) -> list:
    """
    The points of state x whose rows are on another branch than the rest of the well's: where the sign of
    det(∂ rows of point i / ∂ x_i) differs from most points'. The determinant changes sign only where the point's
    rows are singular, at a fold: past the sonic point of the cell's momentum row, which is U-shaped in p_i, or across
    a fold of the slip law. The core's march takes the subsonic root of each cell.
    """
    X, params = np.reshape(x, (-1, DIM_X)), system.params(bc)
    w_res = float(system.reservoir_rate(X[0, 0], params))
    cells = np.vstack([np.asarray(v).ravel() for v in system.cell_inputs()])  # One column per cell
    sign = np.sign([float(det(X[i], X[i - 1], w_res, params, *cells[:, i - 1])) for i in range(1, len(X))])
    most = 1.0 if np.sum(sign > 0) >= np.sum(sign < 0) else -1.0
    return [i + 1 for i in np.flatnonzero(sign != most)]


def compare_root_sets(wp, bc, system, casadi_roots, rust_roots, rust_rows) -> Comparison:
    """Compare the backends' roots for one well; rust_rows(x) gives the core's rows at x."""
    c = Comparison(case='')
    c.casadi = [(r.p_0, r.label) for r in casadi_roots]
    c.rust = [(r.p_0, r.label) for r in rust_roots]
    matched = set()
    for cr in casadi_roots:
        k = next((k for k, rr in enumerate(rust_roots) if state_distance(rr.x, cr.x, bc) <= TOL_X), None)
        if k is None:
            c.missed.append(cr.p_0)
            continue
        matched.add(k)
        if rust_roots[k].label != cr.label:
            c.labels.append(cr.p_0)
        c.choked_differs += rust_roots[k].choked != cr.choked
    for k, rr in enumerate(rust_roots):
        if k in matched:
            continue
        ids, rows = casadi_rows(system, bc, rr.x)
        ids = np.array(ids)
        p, v_g, v_l, alpha, rho_g, rho_l, T = rr.state[-1]
        w_m = wp.geometry.A * (alpha * rho_g * v_g + (1 - alpha) * rho_l * v_l)
        slope = abs(rr.slope) * max(w_m, 1e-3) / (bc.p_r - bc.p_s)  # dR/dp_0 (kg/s per bar), undoing normalized_slope
        choke_bound = max(ROOT_CHOKE_REL * w_m, ROOT_P0_ULPS * np.finfo(float).eps * bc.p_r * slope)
        zeroes = np.max(np.abs(rows[ids != 'CHK-1'])) < ROOT_ROW and abs(rows[ids == 'CHK-1'][0]) <= choke_bound
        c.core_only.append((rr.p_0, bool(zeroes)))
    roots = list(casadi_roots) + list(rust_roots)
    c.several_alpha = any(several_void_fractions(wp, r.x) for r in roots)
    det = point_jacobians(system)
    c.other_branch = [(r.p_0, points) for r in roots if (points := other_branch(system, det, bc, r.x))]
    for r in roots:
        X = perturb(r.state)
        ids, casadi = casadi_rows(system, bc, X)
        rel, k, eq_id = row_difference(ids, rust_rows(X), casadi)
        if rel > c.row_rel:
            c.row_rel, c.row_at = rel, f'{eq_id} at row {k} of the root at {r.p_0:.4f} bar'
    return c


def compare_case(case: Case) -> Comparison:
    """Solve one case with both backends, timed, and compare their root sets."""
    try:
        wp, bc = case.inputs()
        t0 = time.perf_counter()
        casadi = SSDFSimulator(wp)
        casadi_roots = casadi.root_set(bc).roots
        t1 = time.perf_counter()
        rust = SSDFSimulator(wp, backend='rust')
        rs = rust.root_set(bc)
        t2 = time.perf_counter()
        c = compare_root_sets(wp, bc, casadi.system, casadi_roots, rs.roots, lambda x: rust._roots.rows(bc, x)[1])
        c.seconds = {'casadi': t1 - t0, 'rust': t2 - t1}
        c.marches, c.counts = rs.search[0].iterations, dict(rust._roots.counts)
    except Exception as e:
        c = Comparison(case='', error=f'{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}')
    c.case = case.name
    return c


def report(comparisons) -> None:
    """Warn about what does not fail the pass rule but is worth Bjarne's look: core-only roots and the cases with
    several void fractions."""
    for c in comparisons:
        if c.core_only:
            warnings.warn(
                f'{c.case}: the core finds roots the CasADi search misses, at p_0 = '
                + ', '.join(
                    f'{p:.4f} bar' + ('' if zeroes else ' (not a root of the CasADi rows)') for p, zeroes in c.core_only
                )
            )
        if c.several_alpha:
            warnings.warn(f'{c.case}: the slip law has several void fractions at a root; compared on rows only')
        if c.other_branch:
            warnings.warn(
                f"{c.case}: roots on another branch of a point's rows, compared on rows only: "
                + ', '.join(f'{p:.4f} bar (points {pts})' for p, pts in c.other_branch)
            )

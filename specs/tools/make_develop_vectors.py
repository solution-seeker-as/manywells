"""
Copyright (C) 2024 Solution Seeker AS
Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
Commercial use requires a license from Solution Seeker AS.

Created 01 October 2026
Bjarne Grimstad, bjarne.grimstad@solutionseeker.no

Test vectors for develop's options in specs/model/ (specs/model/README.md, "Test vectors").

They pin each option as specified and implemented, so that a later change or a port, such as the Rust core,
that alters a value is caught; they do not show that the implementation is right. Writes the tables into the
develop blocks of the spec files, between <!-- vectors:begin develop --> and <!-- vectors:end develop -->,
creating the block at the end of the file's "Test vectors" section if there is none. From the repository root:

    uv run python specs/tools/make_develop_vectors.py

TABLES is also the adapter that tests/test_spec_vectors.py checks the tables with: each entry's function is
the call of develop's code that the vectors pin.
"""

import pathlib
from dataclasses import dataclass

import casadi as ca
import numpy as np

from manywells.configurations import v1_fluid
from manywells.discretization import OperatingPoint, PointState, cell_rows, lift_gas_rate, lifts
from manywells.friction import RoughnessFriction, chen_friction_factor, friction_factor, haaland_friction_factor
from manywells.geometry import WellGeometry
from manywells.inflow import Forchheimer
from manywells.pvt import density_from_api, gas_density_from_sg, mixture_viscosity
from manywells.pvt.black_oil import BlackOil, BlackOilPVT, live_oil_surface_tension, live_oil_viscosity
from manywells.pvt.dead_oil import DeadOil, dead_oil_viscosity
from manywells.pvt.fluid import FluidModel
from manywells.pvt.gas import dak_jt_factor, dak_z_factor, gas_viscosity, sutton_pseudo_critical
from manywells.pvt.table import PVTTable
from manywells.pvt.water import water_fvf, water_viscosity
from manywells.simulator import WellProperties
from manywells.slip import (
    SlipModel,
    classify_flow_regime,
    hasan_probabilities,
    hasan_rule_quantities,
    hasan_weight,
    large_pipe_factor,
)
from manywells.thermal import ThermalModel
from manywells.units import CF_BAR, CF_RS, P_REF, T_REF

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC = ROOT / 'specs' / 'model'
BEGIN, END = '<!-- vectors:begin develop -->', '<!-- vectors:end develop -->'


def num(x):
    return float(np.asarray(ca.DM(x)).item()) if isinstance(x, (ca.DM, ca.SX)) else float(x)


@dataclass(frozen=True)
class Table:
    file: str  # spec file, relative to specs/model
    heading: str  # the IDs it exercises
    inputs: tuple
    outputs: tuple
    cases: tuple  # input values, in the order of inputs
    fn: object  # fn(**inputs) -> outputs, in order

    def rows(self):
        for case in self.cases:
            kwargs = dict(zip(self.inputs, case))
            out = self.fn(**kwargs)
            yield (
                kwargs,
                tuple(v if isinstance(v, str) else num(v) for v in (out if isinstance(out, tuple) else (out,))),
            )


# ---------------------------------------------------------------------------------------------
# Develop's calls that the tables pin


def fluid(api=35.0, sg_gas=0.65, gor=150.0, wlr=0.0, p_bubble=None, surface_tension_model='mixed'):
    return FluidModel(
        pvt=BlackOil(rho_o=density_from_api(api), rho_g=gas_density_from_sg(sg_gas), p_bubble=p_bubble),
        gor=gor,
        wlr=wlr,
        surface_tension_model=surface_tension_model,
    )


def mixed_surface_tension(api, sg_gas, gor, wlr, p, T):
    """PVT-MIX-11 at (p, T), the liquid density the fluid's own there (PVT-MIX-11 does not use it)."""
    fl = fluid(api, sg_gas, gor=gor, wlr=wlr)
    return fl.surface_tension(p, T, fl.liquid_density(p, T))


def state(alpha, v_g, v_l, rho_g, rho_l, p=100.0, T=350.0):
    return PointState(p=p, v_g=v_g, v_l=v_l, alpha=alpha, rho_g=rho_g, rho_l=rho_l, T=T)


def thermal_term(alpha, rho_g, v_g, rho_l, v_l, F, cos_incl, cp_g, cp_l, frictional_heating, gravity_term):
    m = ThermalModel(
        h=0.0,
        frictional_heating=frictional_heating,
        gravity_term=gravity_term,
        lift_gas_mixing=False,
        joule_thomson=False,
    )
    fl = FluidModel(pvt=DeadOil(), cp_g=cp_g, cp_o=cp_l)
    return m.temperature_gradient(
        state(alpha, v_g, v_l, rho_g, rho_l), fl, T_a=350.0, F=F, dp_dmd=0.0, cos_incl=cos_incl, D=0.1
    )


def joule_thomson_term(alpha, rho_g, v_g, rho_l, v_l, F, cos_incl, T, sg_gas, cp_g, cp_l):
    """THM-8, Phi_JT, the cooling of the real (DAK) gas: minus the temperature gradient with that term alone."""
    m = ThermalModel(h=0.0, frictional_heating=False, gravity_term=False, lift_gas_mixing=False, joule_thomson=True)
    fl = FluidModel(pvt=DeadOil(rho_g=gas_density_from_sg(sg_gas)), cp_g=cp_g, cp_o=cp_l)
    return -m.temperature_gradient(
        state(alpha, v_g, v_l, rho_g, rho_l, T=T), fl, T_a=T, F=F, dp_dmd=0.0, cos_incl=cos_incl, D=0.1
    )


def lift_gas_mixing(w_res, w_lg, T_r, T_lg, f_g, cp_g, cp_l):
    fl = v1_fluid(rho_l=850.0, R_s=420.0, cp_g=cp_g, cp_l=cp_l, f_g=f_g)
    return ThermalModel().inflow_temperature(w_res, w_lg, T_r, T_lg, fl)


def injection_mixing(T_tilde, w_g, w_l, w_lg, T_lg, cp_g, cp_l):
    fl = v1_fluid(rho_l=850.0, R_s=420.0, cp_g=cp_g, cp_l=cp_l, f_g=0.1)
    return ThermalModel.injection_temperature(T_tilde, w_g, w_l, w_lg, T_lg, fl)


def injection_grid(L, n_cells, exponent):
    """A vertical grid of n_cells to L (m): uniform, as WellGeometry.vertical, or with points at L x^exponent for x
    uniform on [0, 1], so that the cells grow towards the bottomhole."""
    if exponent == 1.0:
        return WellGeometry.vertical(L, int(n_cells))
    s = L * np.linspace(0.0, 1.0, int(n_cells) + 1) ** exponent
    return WellGeometry(md_survey=s, tvd_survey=s)


def injection_point(L, n_cells, exponent, z_inj):
    return WellProperties(geometry=injection_grid(L, n_cells, exponent), injection_md=z_inj).injection_point


# INF-9's phase rates: a vertical well of 1000 m on 10 cells with the black oil of fluid(), the injection point k at
# 1000 - 100 k m of measured depth
def injection_well(k):
    return WellProperties(geometry=WellGeometry.vertical(1000.0, 10), fluid=fluid(), injection_md=1000.0 - 100.0 * k)


def point_phase_rates(k, i, p, T, w_res, w_lg):
    wp = injection_well(int(k))
    return wp.fluid.phase_rates(p, T, w_res, lift_gas_rate(w_lg, lifts(wp)[int(i)]))


# INF-10's coefficients (bar2 s/kg, bar2 s2/kg2) at about the 5th, 50th and 95th percentiles of the sampler draft's
# gas and condensate wells (plans/evidence/gas_inflow_wells.py), with reservoir pressures (bar) at the same percentiles
FORCHHEIMER_P5, FORCHHEIMER_P50, FORCHHEIMER_P95 = (90.0, 17.0, 60.0), (3500.0, 810.0, 270.0), (1.1e5, 3.2e4, 660.0)


def gas_inflow(a, b, p, p_r):
    return Forchheimer(a=a, b=b).gas_mass_flow_rate(p, p_r)


def liquid_with_gas(gor, wlr, rho_o, rho_g, rho_w, w_g):
    """INF-11 in a gas well's terms: the liquid with the gas of a black oil at the gas-oil ratio gor (1/CGR) and the
    water-liquid ratio wlr (WGR / (WGR + CGR))."""
    return FluidModel(pvt=BlackOil(rho_o=rho_o, rho_g=rho_g), rho_w=rho_w, gor=gor, wlr=wlr).reservoir_liquid_rate(w_g)


# DISC-12's well: vertical, 1000 m on 10 cells of D = 0.1 m, the black oil of fluid() with DAK's gas law, develop's
# thermal model and friction, and the lift gas injected at 500 m, point 5; T_r = 370 K, T_s = 280 K
DISC12_COMPONENTS = dict(
    geometry=WellGeometry.vertical(1000.0, 10, D=0.1),
    fluid=fluid(),
    friction=RoughnessFriction(),
    thermal=ThermalModel(),
    injection_md=500.0,
)
DISC12_T_R, DISC12_T_S = 370.0, 280.0


def injection_energy_row(T_prev, p, v_g, v_l, alpha, rho_g, rho_l, T, w_res, w_lg, T_lg):
    """Cell k's energy row (DISC-12) at the state of point k, with T_prev at point k - 1."""
    wp = WellProperties(**DISC12_COMPONENTS)
    k, geo, nan = wp.injection_point, wp.geometry, float('nan')
    op = OperatingPoint(p_r=nan, p_s=nan, T_r=DISC12_T_R, T_s=DISC12_T_S, T_lg=T_lg, u=nan, w_lg=w_lg)
    s = state(alpha, v_g, v_l, rho_g, rho_l, p, T)
    s_prev = PointState(p=p, v_g=v_g, v_l=v_l, alpha=alpha, rho_g=rho_g, rho_l=rho_l, T=T_prev)
    return cell_rows(wp, s, s_prev, w_res, op, geo.delta_md[k - 1], geo.cos_incl[k - 1], geo.tvd_frac[k], 1, 0)[3]


def rough_pipe(p, T, alpha, v_g, v_l, rho_g, rho_l, D, roughness):
    s, fl = state(alpha, v_g, v_l, rho_g, rho_l, p, T), FluidModel()
    model = RoughnessFriction(roughness=roughness)
    return model.friction_factor(s, fl, D), model.pressure_gradient(s, fl, D)


def pseudo_critical_and_z(p, T, sg_gas):
    ppc, tpc = sutton_pseudo_critical(sg_gas)
    fl = FluidModel(pvt=BlackOil(rho_g=gas_density_from_sg(sg_gas), gas_law='papay'))
    return ppc / CF_BAR, tpc, fl.z_factor(p, T)


def gas_parameters(rho_g_sc):
    fl = FluidModel(pvt=BlackOil(rho_g=rho_g_sc))
    return fl.sg_gas, fl.M_g, fl.R_s


def separator_gravity(api, sg_gas, p_sep, T_sep):
    return BlackOilPVT(api=api, sg_gas=sg_gas, p_sep=p_sep * CF_BAR, T_sep=T_sep).sg_gas_corr


def black_oil(api, sg_gas, p, T):
    """The correlations alone: the fluid's PVT model, without the cap at the fluid's gas-oil ratio (PVT-OIL-15)."""
    pvt = fluid(api, sg_gas).pvt
    return pvt.rs(p, T), pvt.bo(p, T)


def gor_cap(api, sg_gas, gor, p, T):
    fl = fluid(api, sg_gas, gor=gor)
    return fl.rs(p, T), fl.bo(p, T)


def fluid_parameters(rho_o, rho_g_sc, rho_w, gor, wlr, cp_o, cp_w):
    fl = FluidModel(pvt=BlackOil(rho_o=rho_o, rho_g=rho_g_sc), rho_w=rho_w, gor=gor, wlr=wlr, cp_o=cp_o, cp_w=cp_w)
    return fl.f_g, fl.rho_l, fl.cp_l, fl.f_o_in_liquid


# pvt/table.md's tables: 3 x 3 nodes with all six columns, R_so below 0 at low pressure and high temperature as a
# flash gives it (PVT-TAB-6); and its R_so, B_o and Z at 350 K alone. The first nine rows of PVT-TAB-2 are TAB's nodes.
TAB = PVTTable(
    p=(50.0, 150.0, 300.0),
    T=(300.0, 350.0, 400.0),
    rho_o=850.0,
    rho_g=0.9,
    gor=120.0,
    R_so=((22.0, 15.5, -2.0), (78.0, 66.0, 54.0), (120.0, 120.0, 112.0)),
    B_o=((1.09, 1.11, 0.99), (1.21, 1.23, 1.24), (1.29, 1.32, 1.33)),
    Z=((0.90, 0.93, 0.95), (0.78, 0.85, 0.90), (0.85, 0.89, 0.93)),
    mu_o=((4.0e-3, 2.2e-3, 1.6e-3), (2.4e-3, 1.4e-3, 1.0e-3), (1.9e-3, 1.1e-3, 0.8e-3)),
    mu_g=((1.2e-5, 1.3e-5, 1.45e-5), (1.6e-5, 1.6e-5, 1.7e-5), (2.5e-5, 2.2e-5, 2.1e-5)),
    sigma=((0.020, 0.017, 0.014), (0.011, 0.009, 0.007), (0.006, 0.005, 0.004)),
)
TAB_350 = PVTTable(
    p=TAB.p,
    T=(350.0,),
    rho_o=TAB.rho_o,
    rho_g=TAB.rho_g,
    gor=TAB.gor,
    **{c: [row[1] for row in getattr(TAB, c)] for c in ('R_so', 'B_o', 'Z')},
)
TAB_NODES = tuple((p, T) for p in TAB.p for T in TAB.T)
# Between the nodes, on a grid line, and clamped: below and above the pressures, below the temperatures, a corner
TAB_POINTS = (
    (100.0, 325.0),
    (225.0, 380.0),
    (60.0, 390.0),
    (150.0, 375.0),
    (20.0, 325.0),
    (450.0, 360.0),
    (225.0, 250.0),
    (10.0, 420.0),
)


def table_columns(table, p, T):
    return tuple(table.interpolate(c, p, T) for c in table.columns)


def table_properties(table, p, T, rho_g):
    return table.oil_viscosity(p, T), table.gas_viscosity(p, T, rho_g), table.oil_surface_tension(p, T)


def table_fluid(gor, wlr, p, T, w_res, w_lg):
    fl = FluidModel(pvt=TAB, gor=gor, wlr=wlr)
    return (*fl.phase_rates(p, T, w_res, w_lg), fl.liquid_density(p, T))


# (v_g, v_l, alpha, rho_g, rho_l, sigma): bubbly, slug, annular, and near the bubbly-slug threshold
SLIP_STATES = (
    (1.2, 1.0, 0.15, 60.0, 780.0, 0.022),
    (6.0, 2.0, 0.4, 80.0, 800.0, 0.02),
    (25.0, 3.0, 0.85, 40.0, 820.0, 0.018),
    (3.0, 1.5, 0.27, 100.0, 750.0, 0.025),
)

# (v_gs, v_ls, rho_g, rho_l, sigma, D): bubbly, slug, dispersed bubbly, churn and annular flow in a vertical cell, and
# a state near the annular boundary (lambda_g = 0.71)
HASAN_STATES = (
    (0.05, 1.0, 80.0, 780.0, 0.018, 0.127),
    (0.6, 0.5, 80.0, 780.0, 0.018, 0.127),
    (1.0, 4.0, 15.0, 820.0, 0.025, 0.1),
    (4.0, 3.0, 80.0, 780.0, 0.018, 0.127),
    (10.0, 0.3, 40.0, 820.0, 0.02, 0.15),
    (2.45, 1.0, 80.0, 780.0, 0.018, 0.127),
)
# The five regimes of feature 019, without the blends and the large-pipe factor (feature 024), whose tables pin
# develop's default as it was
HASAN = SlipModel(blends=False, large_pipe=False)
BLENDED = SlipModel(blends=True, large_pipe=False)  # the blends alone (SLIP-19 to SLIP-21)
SLIP_024 = SlipModel(blends=True, large_pipe=True)  # develop's default since feature 024


def hasan_slip(**kw):
    """C_0, v_inf and the label of the five regimes of feature 019."""
    return tuple(HASAN.identify_parameters(**kw)) + (HASAN.flow_regime(**kw),)


def blended_slip(**kw):
    """The five regimes with the blends alone: C_0a, C_0c and v_inf_T, the five probabilities, C_0, v_inf, label."""
    probs = np.asarray(ca.DM(BLENDED.classify(**kw))).ravel()
    return (
        tuple(BLENDED.blended_terms(**kw))
        + tuple(probs)
        + tuple(BLENDED.identify_parameters(**kw))
        + (BLENDED.flow_regime(**kw),)
    )


def large_pipe(rho_g, rho_l, sigma, D):
    """The large-pipe factor, and the Taylor-bubble rise velocity with it in a vertical cell."""
    model = SlipModel(blends=False, large_pipe=True)
    return large_pipe_factor(rho_g, rho_l, sigma, D), model.taylor_drift_velocity(rho_g, rho_l, sigma, D, 1.0)


def slip_024(**kw):
    """C_0, v_inf and the label of develop's default since feature 024: the blends and the large-pipe factor."""
    return tuple(SLIP_024.identify_parameters(**kw)) + (SLIP_024.flow_regime(**kw),)


# (rho_g, rho_l, sigma) and D at D* = 20, 70 and 160: below the limit, on Bhagwat and Ghajar's factor and on the floor
LARGE_PIPE_FLUIDS = ((80.0, 780.0, 0.018), (15.0, 820.0, 0.025), (40.0, 900.0, 0.06))


def laplace_diameters(rho_g, rho_l, sigma):
    laplace = float(np.sqrt(sigma / (9.81 * (rho_l - rho_g))))
    return tuple(round(d_star * laplace, 6) for d_star in (20.0, 70.0, 160.0))


# (v_g, v_l, alpha, rho_g, rho_l, sigma, D) by classifier: the five regimes' states of HASAN_STATES at alpha = 0.3,
# and the fitted classifier's bubbly, slug and annular states of SLIP_STATES
PROFILE_STATES = {
    'hasan': tuple((s[0] / 0.3, s[1] / 0.7, 0.3) + s[2:] for s in HASAN_STATES[:5]),
    'fitted': tuple(s + (0.1524,) for s in SLIP_STATES[:3]),
}
PROFILE_SCALES = (0.0, 0.5, 1.0, 1.5)


def scaled_slip(regime_model):
    """C_0 and v_inf of a classifier with its profile parameter scaled (SLIP-18), as a function of the table's inputs."""
    return lambda profile_scale, **kw: tuple(
        SlipModel(
            regime_model=regime_model, profile_scale=profile_scale, blends=False, large_pipe=False
        ).identify_parameters(**kw)
    )


TABLES = [
    # inflow.md
    Table(
        'inflow.md',
        'INF-9',
        ('L', 'n_cells', 'exponent', 'z_inj'),
        ('k',),
        (
            (2000.0, 100.0, 1.0, 1000.0),
            (2000.0, 100.0, 1.0, 1234.5),
            (2000.0, 100.0, 1.0, 1990.0),
            (2000.0, 100.0, 1.0, 1970.0),
            (2000.0, 100.0, 1.0, 2000.0),
            (2000.0, 100.0, 1.0, 0.0),
            (3000.0, 20.0, 1.3, 1500.0),
            (3000.0, 20.0, 1.3, 2900.0),
            (3000.0, 20.0, 1.3, 50.0),
        ),
        injection_point,
    ),
    Table(
        'inflow.md',
        'INF-9 (phase rates)',
        ('k', 'i', 'p', 'T', 'w_res', 'w_lg'),
        ('w_g', 'w_l'),
        (
            (5.0, 4.0, 150.0, 350.0, 20.0, 2.0),
            (5.0, 5.0, 150.0, 350.0, 20.0, 2.0),
            (5.0, 9.0, 60.0, 320.0, 20.0, 2.0),
            (0.0, 0.0, 200.0, 360.0, 15.0, 1.0),
            (8.0, 3.0, 250.0, 370.0, 10.0, 3.0),
            (8.0, 8.0, 100.0, 340.0, 10.0, 3.0),
        ),
        point_phase_rates,
    ),
    # At p_r, a drawdown of 0.1 bar, a typical one and the AOF (1.01325 bar); the linear limit b = 0; the 5th and 95th
    # percentiles; b w >> a; and above p_r, the odd extension
    Table(
        'inflow.md',
        'INF-10',
        ('a', 'b', 'p', 'p_r'),
        ('w_g',),
        (
            (*FORCHHEIMER_P50[:2], 270.0, 270.0),
            (*FORCHHEIMER_P50[:2], 269.9, 270.0),
            (*FORCHHEIMER_P50[:2], 200.0, 270.0),
            (*FORCHHEIMER_P50[:2], 1.01325, 270.0),
            (FORCHHEIMER_P50[0], 0.0, 200.0, 270.0),
            (*FORCHHEIMER_P5[:2], 30.0, 60.0),
            (*FORCHHEIMER_P95[:2], 500.0, 660.0),
            (FORCHHEIMER_P5[0], FORCHHEIMER_P95[1], 1.01325, 270.0),
            (*FORCHHEIMER_P50[:2], 270.1, 270.0),
            (*FORCHHEIMER_P50[:2], 300.0, 270.0),
        ),
        gas_inflow,
    ),
    Table(
        'inflow.md',
        'INF-11',
        ('f_g', 'w_g'),
        ('w_l',),
        ((0.05, 3.8), (0.5, 3.8), (0.9, 3.8), (0.99, 30.0)),
        lambda f_g, w_g: v1_fluid(rho_l=850.0, R_s=420.0, cp_g=2225.0, cp_l=2000.0, f_g=f_g).reservoir_liquid_rate(w_g),
    ),
    # A wet gas (CGR 50 and WGR 50 Sm3 per 1e6 Sm3), a condensate-like fluid with water, and a gas with little
    # condensate and much water
    Table(
        'inflow.md',
        'INF-11 (gas well)',
        ('gor', 'wlr', 'rho_o', 'rho_g', 'rho_w', 'w_g'),
        ('w_l',),
        (
            (20000.0, 0.5, 760.0, 0.75, 1025.0, 3.8),
            (3000.0, 0.3, 780.0, 0.85, 1025.0, 3.8),
            (100000.0, 0.9, 750.0, 0.7, 1025.0, 30.0),
        ),
        liquid_with_gas,
    ),
    # thermal.md
    Table(
        'thermal.md',
        'THM-4',
        ('tvd_frac', 'T_r', 'T_s'),
        ('T_a',),
        ((1.0, 370.0, 277.15), (0.0, 370.0, 277.15), (0.37, 360.0, 280.0), (0.9, 400.0, 270.0)),
        ThermalModel.ambient_temperature,
    ),
    Table(
        'thermal.md',
        'THM-5',
        ('w_res', 'w_lg', 'T_r', 'T_lg', 'f_g', 'cp_g', 'cp_l'),
        ('T_in',),
        (
            (10.0, 1.0, 373.15, 300.0, 0.1, 2225.0, 3000.0),
            (10.0, 0.0, 373.15, 300.0, 0.1, 2225.0, 3000.0),
            (2.0, 3.0, 380.0, 290.0, 0.3, 2225.0, 2500.0),
            (30.0, 0.5, 350.0, 360.0, 0.05, 2225.0, 4000.0),
        ),
        lift_gas_mixing,
    ),
    Table(
        'thermal.md',
        'THM-9',
        ('T_tilde', 'w_g', 'w_l', 'w_lg', 'T_lg', 'cp_g', 'cp_l'),
        ('T_k',),
        (
            (350.0, 3.0, 20.0, 1.0, 300.0, 2225.0, 3000.0),
            (350.0, 3.0, 20.0, 0.0, 300.0, 2225.0, 3000.0),
            (330.0, 2.5, 5.0, 2.0, 360.0, 2225.0, 2500.0),
            (360.0, 10.0, 30.0, 5.0, 290.0, 2225.0, 4000.0),
            (340.0, 1.0, 0.0, 1.0, 300.0, 2225.0, 3000.0),
        ),
        injection_mixing,
    ),
    Table(
        'thermal.md',
        'THM-6',
        ('alpha', 'rho_g', 'v_g', 'rho_l', 'v_l', 'F', 'cp_g', 'cp_l'),
        ('Phi_f',),
        (
            (0.0, 50.0, 10.0, 850.0, 2.0, 500.0, 2225.0, 4180.0),
            (0.4, 80.0, 6.0, 800.0, 2.5, 900.0, 2225.0, 3000.0),
            (0.9, 30.0, 20.0, 820.0, 4.0, 2000.0, 2225.0, 2500.0),
        ),
        lambda F, **kw: thermal_term(F=F, cos_incl=1.0, frictional_heating=True, gravity_term=False, **kw),
    ),
    Table(
        'thermal.md',
        'THM-7',
        ('alpha', 'rho_g', 'v_g', 'rho_l', 'v_l', 'cos_incl', 'cp_g', 'cp_l'),
        ('Phi_g',),
        (
            (1.0, 50.0, 10.0, 850.0, 2.0, 1.0, 2225.0, 4180.0),
            (0.4, 80.0, 6.0, 800.0, 2.5, 1.0, 2225.0, 3000.0),
            (0.6, 60.0, 8.0, 820.0, 3.0, 0.5, 2225.0, 2500.0),
            (0.5, 60.0, 8.0, 820.0, 3.0, 0.0, 2225.0, 2500.0),
        ),
        lambda cos_incl, **kw: (
            -thermal_term(F=0.0, cos_incl=cos_incl, frictional_heating=False, gravity_term=True, **kw)
        ),
    ),
    Table(
        'thermal.md',
        'THM-8',
        ('alpha', 'rho_g', 'v_g', 'rho_l', 'v_l', 'F', 'cos_incl', 'T', 'sg_gas', 'cp_g', 'cp_l'),
        ('Phi_JT',),
        (
            (1.0, 60.0, 10.0, 850.0, 2.0, 300.0, 1.0, 350.0, 0.65, 2225.0, 4180.0),
            (0.5, 80.0, 6.0, 800.0, 2.5, 900.0, 0.7, 330.0, 0.7, 2225.0, 3000.0),
            (0.9, 300.0, 3.0, 820.0, 1.0, 1500.0, 1.0, 300.0, 0.65, 2225.0, 2500.0),
            (0.0, 50.0, 10.0, 850.0, 2.0, 500.0, 1.0, 350.0, 0.65, 2225.0, 4180.0),
        ),
        joule_thomson_term,
    ),
    # discretization.md
    Table(
        'discretization.md',
        'DISC-12',
        ('T_prev', 'p', 'v_g', 'v_l', 'alpha', 'rho_g', 'rho_l', 'T', 'w_res', 'w_lg', 'T_lg'),
        ('r',),
        (
            (350.0, 120.0, 3.0, 1.5, 0.3, 90.0, 780.0, 345.0, 20.0, 2.0, 300.0),
            (350.0, 120.0, 3.0, 1.5, 0.3, 90.0, 780.0, 345.0, 20.0, 0.0, 300.0),
            (340.0, 60.0, 8.0, 2.5, 0.6, 45.0, 790.0, 338.0, 15.0, 4.0, 360.0),
            (355.0, 180.0, 1.0, 1.2, 0.1, 140.0, 760.0, 352.0, 25.0, 1.0, 330.0),
        ),
        injection_energy_row,
    ),
    # slip.md
    Table(
        'slip.md',
        'SLIP-10, SLIP-11',
        ('v_g', 'v_l', 'alpha', 'rho_g', 'rho_l', 'sigma', 'D', 'cos_incl'),
        ('C_0', 'v_inf'),
        tuple(s + (0.1524, c) for s in SLIP_STATES for c in (1.0, 0.7, 0.0)),
        lambda **kw: SlipModel(regime_model='fitted', blends=False, large_pipe=False).identify_parameters(**kw),
    ),
    Table(
        'slip.md',
        'SLIP-11 (classifier)',
        ('v_g', 'v_l', 'alpha', 'rho_g', 'rho_l', 'sigma', 'cos_incl'),
        ('p_annular', 'p_slug', 'p_bubbly'),
        tuple(s + (c,) for s in SLIP_STATES for c in (0.7, 0.2)),
        lambda **kw: tuple(np.asarray(ca.DM(classify_flow_regime(**kw))).ravel()),
    ),
    Table(
        'slip.md',
        'SLIP-12',
        ('v_gs', 'v_ls', 'rho_g', 'rho_l', 'sigma', 'D', 'cos_incl'),
        ('lambda_g', 'alpha_b', 'alpha_t', 'v_gc', 'v_ms'),
        tuple(s + (c,) for s in HASAN_STATES for c in (1.0, 0.5, 0.0)),
        lambda **kw: hasan_rule_quantities(**kw, f_ms=HASAN.f_ms, lambda_floor=HASAN.lambda_floor),
    ),
    Table(
        'slip.md',
        'SLIP-13, SLIP-14',
        ('v_gs', 'v_ls', 'rho_g', 'rho_l', 'sigma', 'D', 'cos_incl'),
        ('p_annular', 'p_churn', 'p_dispersed', 'p_slug', 'p_bubbly'),
        tuple(s + (c,) for s in HASAN_STATES for c in (1.0, 0.5, 0.0)),
        lambda **kw: tuple(
            np.asarray(
                ca.DM(
                    hasan_probabilities(
                        **kw, f_ms=HASAN.f_ms, transition_width=HASAN.transition_width, lambda_floor=HASAN.lambda_floor
                    )
                )
            ).ravel()
        ),
    ),
    Table(
        'slip.md',
        'SLIP-15, SLIP-16',
        ('v_g', 'v_l', 'alpha', 'rho_g', 'rho_l', 'sigma', 'D', 'cos_incl'),
        ('C_0', 'v_inf', 'regime'),
        tuple(
            (s[0] / a, s[1] / (1 - a), a) + s[2:] + (c,) for s in HASAN_STATES for a in (0.2, 0.5) for c in (1.0, 0.0)
        ),
        hasan_slip,
    ),
    Table(
        'slip.md',
        'SLIP-18',
        ('profile_scale', 'v_g', 'v_l', 'alpha', 'rho_g', 'rho_l', 'sigma', 'D', 'cos_incl'),
        ('C_0', 'v_inf'),
        tuple((k,) + s + (1.0,) for s in PROFILE_STATES['hasan'] for k in PROFILE_SCALES),
        scaled_slip('hasan'),
    ),
    Table(
        'slip.md',
        'SLIP-18 (fitted)',
        ('profile_scale', 'v_g', 'v_l', 'alpha', 'rho_g', 'rho_l', 'sigma', 'D', 'cos_incl'),
        ('C_0', 'v_inf'),
        tuple((k,) + s + (1.0,) for s in PROFILE_STATES['fitted'] for k in PROFILE_SCALES),
        scaled_slip('fitted'),
    ),
    Table(
        'slip.md',
        'SLIP-19',
        ('v', 'v_x'),
        ('E',),
        tuple((f * v_x, v_x) for v_x in (0.06, 0.5, 2.0) for f in (0.0, 0.5, 1.0, 1.1, 2.0, 10.0))
        + ((0.0, 0.0), (0.5, 0.0), (2.0, 0.0)),
        hasan_weight,
    ),
    Table(
        'slip.md',
        'SLIP-20, SLIP-21',
        ('v_g', 'v_l', 'alpha', 'rho_g', 'rho_l', 'sigma', 'D', 'cos_incl'),
        (
            'C_0a',
            'C_0c',
            'v_inf_T',
            'p_annular',
            'p_churn',
            'p_dispersed',
            'p_slug',
            'p_bubbly',
            'C_0',
            'v_inf',
            'regime',
        ),
        tuple(
            (s[0] / a, s[1] / (1 - a), a) + s[2:] + (c,) for s in HASAN_STATES for a in (0.2, 0.5) for c in (1.0, 0.0)
        ),
        blended_slip,
    ),
    Table(
        'slip.md',
        'SLIP-22',
        ('rho_g', 'rho_l', 'sigma', 'D'),
        ('F_LP', 'v_inf_T'),
        tuple(f + (D,) for f in LARGE_PIPE_FLUIDS for D in laplace_diameters(*f)),
        large_pipe,
    ),
    Table(
        'slip.md',
        'SLIP-20, SLIP-22',
        ('v_g', 'v_l', 'alpha', 'rho_g', 'rho_l', 'sigma', 'D', 'cos_incl'),
        ('C_0', 'v_inf', 'regime'),
        tuple(
            (s[0] / a, s[1] / (1 - a), a) + s[2:] + (c,) for s in HASAN_STATES for a in (0.2, 0.5) for c in (1.0, 0.0)
        ),
        slip_024,
    ),
    # friction.md
    Table(
        'friction.md',
        'FRIC-3',
        ('p', 'T', 'alpha', 'v_g', 'v_l', 'rho_g', 'rho_l', 'D', 'roughness'),
        ('f_D', 'F'),
        (
            (150.0, 360.0, 0.2, 3.0, 2.0, 120.0, 780.0, 0.1524, 4.5e-5),
            (40.0, 320.0, 0.8, 15.0, 3.0, 30.0, 800.0, 0.1016, 1.5e-6),
            (200.0, 380.0, 0.05, 0.05, 0.02, 160.0, 760.0, 0.1524, 4.5e-5),
        ),
        rough_pipe,
    ),
    Table(
        'friction.md',
        'FRIC-4',
        ('Re', 'eps_D'),
        ('f_t',),
        ((4.0e3, 1e-4), (1.0e5, 3e-4), (1.0e7, 1e-5), (5.0e5, 1e-2)),
        chen_friction_factor,
    ),
    Table(
        'friction.md',
        'FRIC-5',
        ('Re', 'eps_D'),
        ('f_t',),
        ((4.0e3, 1e-4), (1.0e5, 3e-4), (1.0e7, 1e-5), (5.0e5, 1e-2)),
        haaland_friction_factor,
    ),
    Table(
        'friction.md',
        'FRIC-6',
        ('Re', 'eps_D'),
        ('f_D',),
        ((0.5, 3e-4), (500.0, 3e-4), (2500.0, 3e-4), (3000.0, 3e-4), (4000.0, 3e-4), (1.0e5, 3e-4)),
        friction_factor,
    ),
    # pvt/gas.md
    Table(
        'pvt/gas.md',
        'PVT-GAS-3',
        ('p', 'T', 'rho_g_sc'),
        ('rho_g',),
        ((1.01325, 288.15, 0.8), (100.0, 350.0, 0.8), (250.0, 380.0, 0.68), (30.0, 290.0, 1.0)),
        lambda p, T, rho_g_sc: FluidModel(pvt=BlackOil(rho_g=rho_g_sc, gas_law='papay')).gas_density(p, T),
    ),
    Table(
        'pvt/gas.md',
        'PVT-GAS-4, PVT-GAS-5',
        ('p', 'T', 'sg_gas'),
        ('p_pc', 'T_pc', 'Z'),
        ((1.01325, 288.15, 0.554), (100.0, 350.0, 0.65), (250.0, 380.0, 0.75), (300.0, 330.0, 0.9)),
        pseudo_critical_and_z,
    ),
    Table(
        'pvt/gas.md',
        'PVT-GAS-9',
        ('r', 't'),
        ('Z',),
        ((0.05, 1.5), (0.3, 1.2), (0.8, 1.6), (1.5, 2.0), (2.0, 1.3)),
        dak_z_factor,
    ),
    Table(
        'pvt/gas.md',
        'PVT-GAS-10',
        ('r', 't'),
        ('J',),
        ((0.05, 1.5), (0.3, 1.2), (0.8, 1.6), (1.5, 2.0), (2.0, 1.3)),
        dak_jt_factor,
    ),
    Table(
        'pvt/gas.md',
        'PVT-GAS-11',
        ('p', 'T', 'rho_g_sc'),
        ('rho_g', 'Z'),
        ((1.01325, 288.15, 0.8), (100.0, 350.0, 0.8), (250.0, 380.0, 0.68), (450.0, 420.0, 0.75), (30.0, 290.0, 1.0)),
        lambda p, T, rho_g_sc: (
            FluidModel(pvt=BlackOil(rho_g=rho_g_sc)).gas_density(p, T),
            FluidModel(pvt=BlackOil(rho_g=rho_g_sc)).z_factor(p, T),
        ),
    ),
    Table(
        'pvt/gas.md', 'PVT-GAS-6', ('rho_g_sc',), ('sg_gas', 'M_g', 'R_s'), ((0.6783,), (0.8,), (1.1,)), gas_parameters
    ),
    Table(
        'pvt/gas.md',
        'PVT-GAS-7',
        ('T', 'rho_g', 'M_g'),
        ('mu_g',),
        ((288.15, 0.68, 16.04), (350.0, 80.0, 18.8), (380.0, 200.0, 22.0)),
        gas_viscosity,
    ),
    # pvt/oil.md
    Table(
        'pvt/oil.md',
        'PVT-OIL-5',
        ('api', 'sg_gas', 'p_sep', 'T_sep'),
        ('sg_gas_corr',),
        ((35.0, 0.65, P_REF / CF_BAR, T_REF), (25.0, 0.8, 7.0, 310.0), (40.0, 0.6, 20.0, 300.0)),
        separator_gravity,
    ),
    # At both ends of the black oil's API range, 16 to 58 (specs/model/validity.md)
    Table(
        'pvt/oil.md',
        'PVT-OIL-6, PVT-OIL-8',
        ('api', 'sg_gas', 'p', 'T'),
        ('R_so', 'B_o'),
        (
            (35.0, 0.65, 100.0, 350.0),
            (35.0, 0.65, 250.0, 380.0),
            (25.0, 0.8, 150.0, 340.0),
            (16.0, 0.7, 50.0, 320.0),
            (58.0, 0.7, 150.0, 360.0),
        ),
        black_oil,
    ),
    Table(
        'pvt/oil.md',
        'PVT-OIL-7',
        ('api', 'sg_gas', 'p_bubble', 'p', 'T'),
        ('R_so',),
        ((35.0, 0.65, 150.0, 100.0, 350.0), (35.0, 0.65, 150.0, 150.0, 350.0), (35.0, 0.65, 150.0, 250.0, 350.0)),
        lambda api, sg_gas, p_bubble, p, T: fluid(api, sg_gas, p_bubble=p_bubble).pvt.rs(p, T),
    ),
    Table(
        'pvt/oil.md',
        'PVT-OIL-9',
        ('api', 'sg_gas', 'p', 'T'),
        ('rho_lo',),
        ((35.0, 0.65, 100.0, 350.0), (25.0, 0.8, 250.0, 380.0)),
        lambda api, sg_gas, p, T: fluid(api, sg_gas).liquid_density(p, T),
    ),
    Table(
        'pvt/oil.md',
        'PVT-OIL-10',
        ('api', 'T'),
        ('mu_od',),
        ((35.0, 320.0), (25.0, 350.0), (15.0, 380.0)),
        dead_oil_viscosity,
    ),
    Table(
        'pvt/oil.md',
        'PVT-OIL-11',
        ('mu_od', 'R_so_scf'),
        ('mu_o',),
        ((5e-3, 0.0), (5e-3, 500.0), (2e-2, 1000.0)),
        lambda mu_od, R_so_scf: live_oil_viscosity(mu_od, R_so_scf),
    ),
    Table(
        'pvt/oil.md',
        'PVT-OIL-12',
        ('sigma_od', 'R_so_scf'),
        ('sigma_lo',),
        tuple((0.03, r / CF_RS) for r in (0.0, 20.0, 45.0, 50.0, 55.0, 150.0)),
        lambda sigma_od, R_so_scf: live_oil_surface_tension(sigma_od, R_so_scf),
    ),
    Table(
        'pvt/oil.md',
        'PVT-OIL-13',
        ('api', 'sg_gas', 'gor', 'wlr', 'p', 'T', 'w_res', 'w_lg'),
        ('w_g', 'w_l'),
        (
            (35.0, 0.65, 150.0, 0.0, 100.0, 350.0, 20.0, 0.0),
            (35.0, 0.65, 150.0, 0.3, 250.0, 380.0, 20.0, 2.0),
            (35.0, 0.65, 20.0, 0.0, 250.0, 380.0, 20.0, 1.0),
            (25.0, 0.8, 300.0, 0.5, 30.0, 320.0, 5.0, 0.0),
        ),
        lambda p, T, w_res, w_lg, **kw: fluid(**kw).phase_rates(p, T, w_res, w_lg),
    ),
    Table(
        'pvt/oil.md',
        'PVT-OIL-15',
        ('api', 'sg_gas', 'gor', 'p', 'T'),
        ('R_so', 'B_o'),
        (
            (35.0, 0.65, 150.0, 100.0, 350.0),
            (35.0, 0.65, 100.0, 250.0, 380.0),
            (35.0, 0.65, 50.0, 250.0, 380.0),
            (25.0, 0.8, 20.0, 150.0, 340.0),
        ),
        gor_cap,
    ),
    # pvt/table.md
    Table(
        'pvt/table.md',
        'PVT-TAB-2',
        ('p', 'T'),
        TAB.columns,
        TAB_NODES + TAB_POINTS,
        lambda p, T: table_columns(TAB, p, T),
    ),
    Table(
        'pvt/table.md',
        'PVT-TAB-2 (one temperature)',
        ('p', 'T'),
        TAB_350.columns,
        (
            (50.0, 350.0),
            (150.0, 350.0),
            (300.0, 350.0),
            (100.0, 350.0),
            (100.0, 300.0),
            (225.0, 420.0),
            (20.0, 350.0),
            (450.0, 280.0),
        ),
        lambda p, T: table_columns(TAB_350, p, T),
    ),
    Table(
        'pvt/table.md',
        'PVT-TAB-3',
        ('gor', 'wlr', 'p', 'T', 'w_res', 'w_lg'),
        ('w_g', 'w_l', 'rho_l'),
        (
            (120.0, 0.0, 100.0, 325.0, 20.0, 0.0),
            (120.0, 0.3, 225.0, 380.0, 20.0, 2.0),
            (100.0, 0.0, 300.0, 300.0, 20.0, 0.0),
            (120.0, 0.0, 50.0, 400.0, 20.0, 0.0),
            (150.0, 0.2, 20.0, 450.0, 10.0, 1.0),
        ),
        table_fluid,
    ),
    Table(
        'pvt/table.md',
        'PVT-TAB-4',
        ('p', 'T', 'rho_g'),
        ('Z', 'row'),
        ((100.0, 325.0, 80.0), (225.0, 380.0, 150.0), (50.0, 400.0, 12.0), (450.0, 250.0, 300.0), (300.0, 300.0, 0.0)),
        lambda p, T, rho_g: (FluidModel(pvt=TAB).z_factor(p, T), FluidModel(pvt=TAB).gas_law_row(p, T, rho_g)),
    ),
    Table(
        'pvt/table.md',
        'PVT-TAB-5',
        ('p', 'T', 'rho_g'),
        ('mu_o', 'mu_g', 'sigma'),
        ((100.0, 325.0, 80.0), (225.0, 380.0, 150.0), (450.0, 250.0, 300.0)),
        lambda p, T, rho_g: table_properties(TAB, p, T, rho_g),
    ),
    Table(
        'pvt/table.md',
        'PVT-TAB-5 (correlations)',
        ('p', 'T', 'rho_g'),
        ('mu_o', 'mu_g', 'sigma'),
        ((100.0, 325.0, 80.0), (225.0, 380.0, 150.0), (300.0, 350.0, 200.0), (20.0, 300.0, 10.0)),
        lambda p, T, rho_g: table_properties(TAB_350, p, T, rho_g),
    ),
    # pvt/water.md
    Table(
        'pvt/water.md',
        'PVT-WAT-2',
        ('p_Pa', 'T'),
        ('B_w',),
        ((P_REF, 288.15), (200e5, 350.0)),
        lambda p_Pa, T: water_fvf(p_Pa, T),
    ),
    Table('pvt/water.md', 'PVT-WAT-3', ('T',), ('mu_w',), ((293.15,), (350.0,), (400.0,)), water_viscosity),
    # pvt/mixture.md
    Table(
        'pvt/mixture.md',
        'PVT-MIX-6',
        ('api', 'sg_gas', 'gor', 'wlr', 'p', 'T'),
        ('rho_l',),
        (
            (35.0, 0.65, 150.0, 0.0, 100.0, 350.0),
            (35.0, 0.65, 150.0, 0.4, 250.0, 380.0),
            (35.0, 0.65, 50.0, 0.0, 250.0, 380.0),
            (35.0, 0.65, 50.0, 0.3, 250.0, 380.0),
        ),
        lambda p, T, **kw: fluid(**kw).liquid_density(p, T),
    ),
    Table(
        'pvt/mixture.md',
        'PVT-MIX-7',
        ('api', 'sg_gas', 'p', 'T', 'rho_l'),
        ('sigma',),
        ((35.0, 0.65, 100.0, 350.0, 700.0), (35.0, 0.65, 250.0, 380.0, 700.0), (25.0, 0.8, 30.0, 300.0, 900.0)),
        lambda api, sg_gas, p, T, rho_l: fluid(api, sg_gas, surface_tension_model='oil').surface_tension(p, T, rho_l),
    ),
    # PVT-MIX-11: the issue's point (35 API, 100 bar, 350 K) without water, at half and at 0.9, a heavier oil cold at
    # low pressure, and a light oil hot at high pressure with water nearly all of the liquid
    Table(
        'pvt/mixture.md',
        'PVT-MIX-11',
        ('api', 'sg_gas', 'gor', 'wlr', 'p', 'T'),
        ('sigma',),
        (
            (35.0, 0.65, 150.0, 0.0, 100.0, 350.0),
            (35.0, 0.65, 150.0, 0.5, 100.0, 350.0),
            (35.0, 0.65, 150.0, 0.9, 100.0, 350.0),
            (25.0, 0.8, 50.0, 0.3, 30.0, 300.0),
            (45.0, 0.7, 300.0, 0.95, 250.0, 400.0),
        ),
        mixed_surface_tension,
    ),
    Table(
        'pvt/mixture.md',
        'PVT-MIX-8',
        ('api', 'sg_gas', 'wlr', 'p', 'T'),
        ('mu_l',),
        ((35.0, 0.65, 0.0, 100.0, 350.0), (35.0, 0.65, 0.5, 250.0, 380.0)),
        lambda api, sg_gas, wlr, p, T: fluid(api, sg_gas, wlr=wlr).liquid_viscosity(p, T),
    ),
    # The gas mass fraction of the flow: no gas, slip, much slip, and no slip, where it is the in-situ mass fraction
    Table(
        'pvt/mixture.md',
        'PVT-MIX-9',
        ('mu_l', 'mu_g', 'alpha', 'rho_l', 'rho_g', 'v_g', 'v_l'),
        ('mu_m',),
        (
            (1e-3, 1.5e-5, 0.0, 800.0, 50.0, 0.0, 2.0),
            (1e-3, 1.5e-5, 0.5, 800.0, 50.0, 6.0, 2.0),
            (2e-3, 2e-5, 0.9, 850.0, 100.0, 20.0, 3.0),
            (1e-3, 1.5e-5, 0.5, 800.0, 50.0, 2.0, 2.0),
        ),
        mixture_viscosity,
    ),
    Table(
        'pvt/mixture.md',
        'PVT-MIX-10',
        ('rho_o', 'rho_g_sc', 'rho_w', 'gor', 'wlr', 'cp_o', 'cp_w'),
        ('f_g', 'rho_l_sc', 'cp_l', 'x_o'),
        ((850.0, 0.8, 999.1, 150.0, 0.0, 2000.0, 4184.0), (870.0, 0.75, 1020.0, 300.0, 0.4, 2100.0, 4000.0)),
        fluid_parameters,
    ),
]


def markdown(table):
    cols = list(table.inputs) + [f'→ {o}' for o in table.outputs]
    lines = [f'### {table.heading}', '', '| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for kwargs, out in table.rows():
        lines.append(
            '| '
            + ' | '.join(repr(float(kwargs[k])) for k in table.inputs)
            + ' | '
            + ' | '.join(v if isinstance(v, str) else repr(v) for v in out)
            + ' |'
        )
    return '\n'.join(lines)


def main():
    header = (
        'Generated by `specs/tools/make_develop_vectors.py` from develop '
        f"(casadi {ca.__version__}): they pin develop's options. Do not edit by hand."
    )
    files = {}
    for t in TABLES:
        files.setdefault(t.file, []).append(markdown(t))
    for rel, blocks in files.items():
        path = SPEC / rel
        text = path.read_text()
        body = BEGIN + '\n' + '\n\n'.join([header] + blocks) + '\n' + END
        if BEGIN in text:
            start, end = text.index(BEGIN), text.index(END) + len(END)
            text = text[:start] + body + text[end:]
        else:
            k = text.index('\n## Coverage')
            text = text[:k].rstrip('\n') + '\n\n' + body + '\n' + text[k:]
        path.write_text(text)
        print(f'wrote {len(blocks)} tables to {path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()

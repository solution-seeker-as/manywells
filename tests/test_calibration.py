"""
Copyright (C) 2024 Solution Seeker AS
Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
Commercial use requires a license from Solution Seeker AS.

Created 02 October 2026
Bjarne Grimstad, bjarne.grimstad@solutionseeker.no

Tests of manywells.calibration that solve no well (specs/calibration.md): the data and its validation, the noise,
the parameters and their priors, the residuals, and the synthetic data's instrumentation. The recovery of known
parameters from simulated wells is in test_calibration_recovery.py.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from manywells.calibration import (
    CalibrationData,
    Noise,
    Parameter,
    apply,
    calibrate,
    darcy_productivity_index,
    default_prior,
    evaluate,
    vogel_maximum_rate,
)
from manywells.calibration import synthetic
from manywells.calibration.fit import priors_for, residual_table
from manywells.calibration.objective import BARRIER, Objective, predicted, pressure_at, row_conditions, row_fluids
from manywells.calibration.parameters import MILLIDARCY, CENTIPOISE
from manywells.calibration.synthetic import INSTRUMENTATIONS, add_noise, instrument, operating_points, synthetic_data
from manywells.datasets.rows import root_features
from manywells.friction import FixedFrictionFactor
from manywells.geometry import WellGeometry
from manywells.inflow import ProductivityIndex, Vogel
from manywells.simulator import BoundaryConditions, WellProperties
from manywells.slip import SlipModel
from manywells.solution import Root
from manywells.solvers.rust import _friction, _inflow


def rows(**extra):
    base = {
        'CHK': [0.5, 0.8],
        'PDC': [20.0, 21.0],
        'PBH': [150.0, 140.0],
        'PWH': [40.0, 35.0],
        'TWH': [330.0, 332.0],
        'QOIL': [30.0, 36.0],
        'QGAS': [6000.0, 7200.0],
        'QWAT': [3.0, 4.0],
    }
    return pd.DataFrame(base | extra)


WP = WellProperties(inflow=Vogel(w_l_max=50.0))


# --- Data (CAL-1 to CAL-4) ---------------------------------------------------------------------------------------


def test_data_keeps_a_copy():
    df = rows()
    data = CalibrationData(df)
    df.loc[0, 'PBH'] = 1.0
    assert data.rows.loc[0, 'PBH'] == 150.0


def test_data_keeps_an_index_as_a_column():
    """A time stamp held in the index reaches the residual table; the default index adds no column."""
    times = pd.date_range('2026-01-01', periods=2, freq='D', name='time')
    data = CalibrationData(rows().set_index(times))
    assert data.rows['time'].tolist() == list(times) and data.rows.index.tolist() == [0, 1]
    obj = Objective(WP, data, BoundaryConditions(), priors_for(WP, ['K_c']))
    assert residual_table(obj, obj.y)['time'].tolist() == list(times)
    assert list(CalibrationData(rows()).rows.columns) == list(rows().columns)
    assert CalibrationData(rows().iloc[[1]]).rows['index'].tolist() == [1]


@pytest.mark.parametrize(
    'change, match',
    [
        (lambda df: df.drop(columns='CHK'), 'input column CHK'),
        (lambda df: df.assign(CHK=[0.0, 0.5]), r'CHK must be in \(0, 1\]'),
        (lambda df: df.assign(PDC=[20.0, np.nan]), 'missing or non-numeric'),
        (lambda df: df.assign(p_r=[-1.0, 100.0]), 'p_r must be positive'),
        (lambda df: df.assign(WGL=[-0.1, 0.0]), 'WGL must be non-negative'),
        (lambda df: df.assign(wlr=[1.0, 0.1]), r'wlr must be in \[0, 1\)'),
        (lambda df: df.drop(columns='QWAT'), 'together'),
        (lambda df: df.assign(QWAT=[np.nan, 4.0]), 'some phase rates'),
        (lambda df: df.assign(QOIL=[-1.0, 36.0]), 'non-negative'),
        (lambda df: df.assign(PBH=[0.0, 140.0]), 'PBH must be positive'),
        (
            lambda df: df.assign(PBH=np.nan, PWH=np.nan, TWH=np.nan, QOIL=np.nan, QGAS=np.nan, QWAT=np.nan),
            'at least one observation',
        ),
        (lambda df: df.assign(RATE_SOURCE=['test', 'meter']), 'RATE_SOURCE'),
        (lambda df: df.assign(PWH_SD=[0.0, 1.0]), 'PWH_SD must be positive'),
        (lambda df: df.assign(PWH=['40', 'x']), 'non-numeric'),
        (lambda df: df.assign(CHK=['0.5', 'x']), 'non-numeric'),
        (lambda df: df.assign(PBH_MD=[-1.0, 1500.0]), 'PBH_MD must be a measured depth'),
        (lambda df: df.assign(PBH_MD=[np.inf, 1500.0]), 'PBH_MD must be a measured depth'),
        (lambda df: df.assign(PBH_MD=['1500', 'x']), 'PBH_MD has non-numeric'),
    ],
)
def test_data_rejects_malformed_rows(change, match):
    """CAL-1 to CAL-4: each malformed input is rejected with a ValueError that names it."""
    with pytest.raises(ValueError, match=match):
        CalibrationData(change(rows()))


def test_data_converts_numeric_strings():
    """Numeric strings, as from a CSV read as text, are numbers in the inputs as in the observations."""
    data = CalibrationData(rows(CHK=['0.5', '0.8'], PDC=['20', '21'], PWH=['40', '35']))
    assert data.rows['CHK'].tolist() == [0.5, 0.8] and data.rows['PDC'].tolist() == [20.0, 21.0]
    assert data.rows['PWH'].tolist() == [40.0, 35.0]


def test_data_rejects_empty_table_and_bad_noise():
    with pytest.raises(ValueError, match='no rows'):
        CalibrationData(rows().iloc[:0])
    with pytest.raises(ValueError, match='noise'):
        CalibrationData(rows(), noise=0.3)
    with pytest.raises(ValueError, match='positive'):
        Noise(PBH=0.0)


def test_observed_marks_missing_values():
    """CAL-2: a NaN is a missing observation, and a row's rate exists when its three phase rates do."""
    df = rows(PBH=[np.nan, 140.0]).assign(QOIL=[np.nan, 36.0], QGAS=[np.nan, 7200.0], QWAT=[np.nan, 4.0])
    obs = CalibrationData(df).observed()
    assert obs.to_numpy().tolist() == [[False, True, True, False], [True, True, True, True]]
    only_wellhead = CalibrationData(pd.DataFrame({'CHK': [0.5], 'PDC': [20.0], 'PWH': [40.0]})).observed()
    assert only_wellhead.to_numpy().tolist() == [[False, True, False, False]]


def test_rate_observation_is_the_reservoir_mass_rate():
    """CAL-3: the phase rates, weighted by the densities at standard conditions, in kg/s."""
    data = CalibrationData(rows())
    f = WP.fluid
    y = data.observations([f, f])
    assert y[0, :3].tolist() == [150.0, 40.0, 330.0]
    assert y[0, 3] == pytest.approx((30.0 * f.rho_o + 6000.0 * f.rho_g + 3.0 * f.rho_w) / 3600)


def test_noise_defaults_and_overrides():
    """CAL-4: absolute for pressures and temperature, relative for the rate by its source; *_SD columns override."""
    noise = Noise()
    sd = CalibrationData(rows(RATE_SOURCE=['test', 'mpfm'], PWH_SD=[np.nan, 0.5], RATE_SD=[0.05, np.nan])).noise_sd()
    assert sd[0].tolist() == [noise.PBH, noise.PWH, noise.TWH, 0.05]
    assert sd[1].tolist() == [noise.PBH, 0.5, noise.TWH, noise.rate_mpfm]
    assert CalibrationData(rows()).noise_sd()[:, 3].tolist() == [noise.rate_test] * 2


@pytest.mark.parametrize('md', [-1.0, np.nan, np.inf, True, '1500', [1500.0]])
def test_data_rejects_a_gauge_md_that_is_not_a_depth(md):
    """CAL-14: gauge_md is a finite, non-negative number of metres, or None."""
    with pytest.raises(ValueError, match='gauge_md must be a measured depth'):
        CalibrationData(rows(), gauge_md=md)


def test_gauge_depths():
    """CAL-14: a row's PBH_MD overrides gauge_md; NaN where PBH is at the bottom of the tubing."""
    assert np.isnan(CalibrationData(rows()).gauge_depths()).all()
    data = CalibrationData(rows(), gauge_md=np.int64(1500))
    assert data.gauge_md == 1500.0 and type(data.gauge_md) is float
    assert data.gauge_depths().tolist() == [1500.0, 1500.0]
    own = rows(PBH_MD=[np.nan, '1200'])
    assert CalibrationData(own, gauge_md=1500.0).gauge_depths().tolist() == [1500.0, 1200.0]
    md = CalibrationData(own).gauge_depths()
    assert np.isnan(md[0]) and md[1] == 1200.0


def test_row_inputs():
    """CAL-1: each row's boundary conditions and fluid are the well's, with the row's inputs."""
    bc = BoundaryConditions(p_r=200.0, T_r=360.0, w_lg=1.0)
    data = CalibrationData(rows(WGL=[0.0, 2.0], p_r=[190.0, 185.0], gor=[150.0, 150.0]))
    conditions = row_conditions(data, bc)
    assert [(c.u, c.p_s, c.w_lg, c.p_r, c.T_r) for c in conditions] == [
        (0.5, 20.0, 0.0, 190.0, 360.0),
        (0.8, 21.0, 2.0, 185.0, 360.0),
    ]
    fluids = row_fluids(data, WP.fluid)
    assert fluids[0] is fluids[1] and fluids[0].gor == 150.0 and fluids[0].wlr == WP.fluid.wlr
    assert row_fluids(CalibrationData(rows()), WP.fluid) == [WP.fluid, WP.fluid]


# --- Parameters and priors (CAL-5 to CAL-7) ----------------------------------------------------------------------


def test_parameter_transform():
    """CAL-5: z is the standardized log, so z = 0 is the median and z = 1 one prior standard deviation above it."""
    p = Parameter('h', 15.0, 0.5)
    assert p.value(0.0) == 15.0 and p.value(1.0) == pytest.approx(15.0 * np.exp(0.5))
    assert p.z(p.value(-1.3)) == pytest.approx(-1.3)
    for bad in (
        dict(name='U', median=1.0, log_sd=1.0),
        dict(name='h', median=0.0, log_sd=1.0),
        dict(name='h', median=1.0, log_sd=0.0),
    ):
        with pytest.raises(ValueError):
            Parameter(**bad)


def test_apply_changes_only_the_named_fields():
    """CAL-5: applying values gives a new well with those fields changed; the caller's well is not."""
    wp2 = apply(WP, {'K_c': 0.003, 'w_l_max': 33.0, 'h': 25.0, 'roughness': 1e-4})
    assert (wp2.choke.K_c, wp2.inflow.w_l_max, wp2.thermal.h, wp2.friction.roughness) == (0.003, 33.0, 25.0, 1e-4)
    assert wp2.choke.chk_profile == WP.choke.chk_profile and wp2.thermal.joule_thomson == WP.thermal.joule_thomson
    assert wp2.fluid is WP.fluid and wp2.geometry is WP.geometry
    assert WP.inflow.w_l_max == 50.0 and WP.thermal.h == 20.0
    # The Rust core receives the values (solvers/rust.py, core_well)
    assert _inflow(wp2.inflow)['inflow_coefficient'] == 33.0 and _friction(wp2.friction)['roughness'] == 1e-4


def test_apply_profile_scale_to_either_classifier():
    """CAL-5: profile_scale is the field of any SlipModel (SLIP-18); the classifier and its constants are kept."""
    for slip in (WP.slip, SlipModel(regime_model='fitted', C_0_slug=1.1)):
        assert apply(replace(WP, slip=slip), {'profile_scale': 0.4}).slip == replace(slip, profile_scale=0.4)


def test_apply_checks_the_component_class():
    with pytest.raises(ValueError, match='ProductivityIndex'):
        apply(WP, {'k_l': 0.5})
    with pytest.raises(ValueError, match='FixedFrictionFactor'):
        apply(WP, {'f_D': 0.02})
    with pytest.raises(ValueError, match='unknown parameter'):
        apply(WP, {'U': 1.0})
    wp_pi = replace(WP, inflow=ProductivityIndex(k_l=0.5), friction=FixedFrictionFactor(f_D=0.03))
    assert apply(wp_pi, {'k_l': 0.7, 'f_D': 0.02}).friction.f_D == 0.02


def test_default_priors():
    """CAL-6: the table of specs/calibration.md."""
    A = WP.geometry.A
    k = default_prior('K_c', WP)
    assert (k.median, k.log_sd) == (pytest.approx(0.12 * A), 0.35)
    k = default_prior('K_c', WP, A_c=0.002)
    assert (k.median, k.log_sd) == (pytest.approx(0.0012), 0.2)
    assert (default_prior('w_l_max', WP).median, default_prior('w_l_max', WP).log_sd) == (50.0, 1.15)
    assert (default_prior('roughness', WP).median, default_prior('roughness', WP).log_sd) == (4.6e-5, 1.15)
    assert (default_prior('h', WP).median, default_prior('h', WP).log_sd) == (15.0, 0.5)
    assert (default_prior('profile_scale', WP).median, default_prior('profile_scale', WP).log_sd) == (0.5, 0.7)
    wp_f = replace(WP, friction=FixedFrictionFactor(f_D=0.05), inflow=ProductivityIndex(k_l=0.8))
    assert (default_prior('f_D', wp_f).median, default_prior('f_D', wp_f).log_sd) == (0.02, 0.5)
    assert (default_prior('k_l', wp_f).median, default_prior('k_l', wp_f).log_sd) == (0.8, 1.15)
    with pytest.raises(ValueError, match='RoughnessFriction'):
        default_prior('roughness', wp_f)
    with pytest.raises(ValueError, match='A_c'):
        default_prior('K_c', WP, A_c=-1.0)


def test_a_well_the_backend_cannot_solve_is_refused_before_any_solve():
    """A component the Rust core lacks is a ValueError, not rows taken for ones that cannot flow."""

    class MyInflow(Vogel):
        pass

    wp = replace(WP, inflow=MyInflow(w_l_max=50.0))
    with pytest.raises(ValueError, match='Rust core cannot solve'):
        calibrate(wp, CalibrationData(rows()), BoundaryConditions(), ['K_c'])
    with pytest.raises(ValueError, match='Rust core cannot solve'):
        evaluate(wp, CalibrationData(rows()), BoundaryConditions())
    with pytest.raises(ValueError, match='Rust core cannot solve'):
        synthetic_data(wp, BoundaryConditions(), {}, 4, seed=0)
    with pytest.raises(ValueError, match='backend must be'):
        calibrate(WP, CalibrationData(rows()), BoundaryConditions(), ['K_c'], backend='fortran')


def test_priors_for():
    ps = priors_for(WP, ['K_c', 'h'], priors={'h': Parameter('h', 30.0, 0.2)})
    assert [p.name for p in ps] == ['K_c', 'h'] and ps[1].median == 30.0
    for free, priors, match in (
        (['K_c', 'K_c'], None, 'once'),
        ([], None, 'at least one'),
        (['K_c'], {'h': Parameter('h', 1.0, 1.0)}, 'not free'),
        (['h'], {'h': Parameter('K_c', 1.0, 1.0)}, 'named'),
    ):
        with pytest.raises(ValueError, match=match):
            priors_for(WP, free, priors)


def test_darcy_productivity_index():
    """CAL-7: 100 mD, 20 m, 1 cP, B = 1.2, r_e = 500 m, r_w = 0.1 m, no skin, 850 kg/Sm³."""
    k_l = darcy_productivity_index(100 * MILLIDARCY, 20.0, 1 * CENTIPOISE, 1.2, 500.0, 0.1, 0.0, 850.0)
    expected = 850.0 * 2 * np.pi * 100 * 9.869233e-16 * 20.0 / (1e-3 * 1.2 * (np.log(5000.0) - 0.75)) * 1e5
    assert k_l == pytest.approx(expected) and 0.1 < k_l < 0.12  # About 11.5 Sm³/d per bar
    with pytest.raises(ValueError):
        darcy_productivity_index(100 * MILLIDARCY, 20.0, 1e-3, 1.2, 0.05, 0.1, 0.0, 850.0)


def test_vogel_maximum_rate_matches_the_productivity_index_at_p_r():
    """CAL-7: Vogel's slope at p_0 = p_r is the productivity index."""
    k_l, p_r = 0.8, 200.0
    v = Vogel(w_l_max=vogel_maximum_rate(k_l, p_r))
    h = 1e-4
    slope = (v.liquid_mass_flow_rate(p_r - h, p_r) - v.liquid_mass_flow_rate(p_r, p_r)) / h
    assert slope == pytest.approx(k_l, rel=1e-4)


# --- Predicted observations and residuals (CAL-8 to CAL-10) -----------------------------------------------------


def fake_root(n=4, w_res=10.0, w_g_res=1.5):
    X = np.tile([100.0, 2.0, 1.0, 0.3, 80.0, 800.0, 340.0], (n, 1))
    X[0, 0], X[-1, 0], X[0, 6], X[-1, 6] = 160.0, 40.0, 360.0, 330.0
    return Root(
        x=X.ravel(), label='stable', slope=-1.0, choked=False, flow_regime=('slug',) * n, w_res=w_res, w_g_res=w_g_res
    )


def test_predicted_observations_are_the_dataset_features():
    """CAL-8: PBH, PWH, TWH and WLIQ + WGAS, as root_features defines them."""
    root, bc, f = fake_root(), BoundaryConditions(w_lg=2.0), WP.fluid
    p = predicted(root, bc, f)
    features = root_features(root, bc, f.rho_o, f.rho_w, f.rho_g, 1 - f.f_o_in_liquid)
    assert p.tolist() == [160.0, 40.0, 330.0, features['WLIQ'] + features['WGAS']]
    assert p[3] == pytest.approx(11.5)


def gauge_case():
    """A fake root on a vertical well of three cells, 3000 m: points at 3000, 2000, 1000 and 0 m measured depth,
    bottomhole first, with pressures 160, 120, 90 and 40 bar."""
    root = fake_root()
    X = root.state.copy()
    X[:, 0] = [160.0, 120.0, 90.0, 40.0]
    return replace(root, x=X.ravel()), WellGeometry.vertical(3000.0, 3)


def test_pressure_at_interpolates_the_profile_in_measured_depth():
    """CAL-14: a grid point's pressure at its depth, linear in measured depth between grid points."""
    root, geo = gauge_case()
    assert [pressure_at(root, geo, md) for md in (3000.0, 2000.0, 1000.0, 0.0)] == [160.0, 120.0, 90.0, 40.0]
    assert pressure_at(root, geo, 2500.0) == 140.0 and pressure_at(root, geo, 1900.0) == pytest.approx(117.0)
    with pytest.raises(ValueError, match='outside the tubing'):
        pressure_at(root, geo, 3000.5)
    with pytest.raises(ValueError, match='points'):
        pressure_at(root, WellGeometry.vertical(3000.0, 4), 2500.0)


def test_predicted_pbh_at_the_gauge():
    """CAL-8, CAL-14: PBH at the gauge's measured depth, the other observations unchanged; p_0 without a gauge."""
    root, geo = gauge_case()
    bc, f = BoundaryConditions(), WP.fluid
    p = predicted(root, bc, f, geo, 2500.0)
    assert p[0] == 140.0 and p[1:].tolist() == predicted(root, bc, f)[1:].tolist()
    assert predicted(root, bc, f, geo, np.nan)[0] == predicted(root, bc, f)[0] == 160.0


def test_a_gauge_below_the_tubing_is_refused():
    """CAL-14: the model has no pressure below the bottom of its tubing, so calibrate and evaluate refuse a gauge
    there, from gauge_md or a row's PBH_MD, before any solve."""
    L, parameters = WP.geometry.L, priors_for(WP, ['K_c'])
    for data in (CalibrationData(rows(), gauge_md=L + 1.0), CalibrationData(rows(PBH_MD=[np.nan, L + 1.0]))):
        with pytest.raises(ValueError, match='below the bottom'):
            Objective(WP, data, BoundaryConditions(), parameters)
        with pytest.raises(ValueError, match='below the bottom'):
            evaluate(WP, data, BoundaryConditions())
    at_the_bottom = Objective(WP, CalibrationData(rows(), gauge_md=L), BoundaryConditions(), parameters)
    assert at_the_bottom.gauge_md.tolist() == [L, L]


def test_scaled_residuals_masks_and_barrier():
    """CAL-9, CAL-10: noise-scaled residuals, log residuals for the rate, missing ones left out, and the barrier
    for every observation of a row with no operating point."""
    data = CalibrationData(rows(PBH=[np.nan, 140.0]))
    obj = Objective(WP, data, BoundaryConditions(), priors_for(WP, ['K_c']))
    y, sd = obj.y, obj.sd
    pred = y.copy()
    pred[0, 1] -= 0.6
    pred[0, 3] *= np.exp(-0.05)
    r = obj.scaled(pred)
    assert len(r) == 7
    assert r[0] == pytest.approx(0.6 / sd[0, 1]) and r[2] == pytest.approx(0.05 / sd[0, 3])
    assert np.allclose(r[3:], 0.0)
    pred[1] = np.nan
    assert obj.scaled(pred)[3:].tolist() == [BARRIER] * 4
    assert obj.values([1.0]) == {'K_c': pytest.approx(obj.parameters[0].median * np.exp(0.35))}


def test_a_step_into_a_refused_roughness_gives_rows_without_an_operating_point():
    """
    specs/model/validity.md, the second constraint: a relative roughness above 0.05 is refused when the well is
    built, so a step there gives rows without an operating point, which the barrier rejects (CAL-9), with no
    exception and no solve; before the refusal, 017's fit stopped in the friction factor's valley at 143 m.
    """
    data = CalibrationData(rows())
    obj = Objective(WP, data, BoundaryConditions(), priors_for(WP, ['roughness']))
    for roughness in (0.051 * WP.geometry.D, 143.0):
        z = [obj.parameters[0].z(roughness)]
        assert obj.wells(z) == [None, None]
        ((pred, roots),) = obj.predict([z])
        assert np.isnan(pred).all() and roots == [None, None]
        assert obj.residuals(z).tolist() == [BARRIER] * int(obj.mask.sum()) + z
    with pytest.raises(ValueError, match='needs friction to be a FixedFrictionFactor'):
        Objective(WP, data, BoundaryConditions(), [Parameter('f_D', 0.02, 0.5)])


# --- Synthetic data (CAL-13) ------------------------------------------------------------------------------------


def table(n=10):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            'CHK': np.linspace(0.2, 1.0, n),
            'PDC': 20.0,
            'WGL': 0.0,
            'PBH': 150.0 + rng.random(n),
            'PWH': 40.0,
            'TWH': 330.0,
            'QOIL': 30.0,
            'QGAS': 6000.0,
            'QWAT': 3.0,
        }
    )


def test_operating_points_spread():
    bcs = operating_points(BoundaryConditions(p_s=20.0), 9, np.random.default_rng(1), u=(0.2, 1.0), w_lg=(0, 2))
    assert sorted(b.u for b in bcs) == pytest.approx(np.linspace(0.2, 1.0, 9).tolist())
    assert all(18.0 <= b.p_s <= 22.0 and 0 <= b.w_lg <= 2 for b in bcs)


def test_instrumentations():
    """CAL-13: each instrumentation keeps the observations it names."""
    df = table()
    rng = np.random.default_rng(3)
    assert instrument(df, 'full', rng).notna().all(axis=None)
    assert instrument(df, 'no_downhole', rng)['PBH'].isna().all()
    periodic = instrument(df, 'periodic_tests', rng)
    assert periodic['QOIL'].notna().sum() == 2 and periodic['PBH'].notna().all()
    assert instrument(df, 'pressures_only', rng)['QGAS'].notna().sum() == 2
    missing = instrument(df, 'random_missing', rng)
    assert (missing[['QOIL', 'QGAS', 'QWAT']].isna().nunique(axis=1) == 1).all()
    for name in INSTRUMENTATIONS:
        CalibrationData(instrument(df, name, np.random.default_rng(5)))  # every row keeps an observation
    with pytest.raises(ValueError, match='unknown instrumentation'):
        instrument(df, 'none', rng)


def test_noise_is_seeded_and_keeps_the_fractions():
    df = table()
    a, b = (add_noise(df, Noise(), np.random.default_rng(11)) for _ in range(2))
    pd.testing.assert_frame_equal(a, b)
    assert np.allclose(a['QGAS'] / a['QOIL'], 200.0) and np.allclose(a['QWAT'] / a['QOIL'], 0.1)
    assert not np.allclose(a['PBH'], df['PBH']) and (a['RATE_SOURCE'] == 'test').all()


def test_synthetic_data_carry_the_gauge(monkeypatch):
    """CAL-13, CAL-14: the rows are simulated with the gauge's depth, and the data carry it."""
    seen = {}

    def fake(wp, conditions, **kw):
        seen.update(kw)
        return table(len(conditions))

    monkeypatch.setattr(synthetic, 'simulate_rows', fake)
    data = synthetic_data(WP, BoundaryConditions(), {}, 4, seed=0, gauge_md=1500.0)
    assert seen['gauge_md'] == 1500.0 and data.gauge_md == 1500.0
    assert synthetic_data(WP, BoundaryConditions(), {}, 4, seed=0).gauge_md is None


def test_simulate_rows_refuses_a_gauge_outside_the_tubing():
    for md, match in [(WP.geometry.L + 1.0, 'below the bottom'), (-1.0, 'gauge_md must be')]:
        with pytest.raises(ValueError, match=match):
            synthetic.simulate_rows(WP, [BoundaryConditions()], gauge_md=md)


def test_rows_without_noise_keep_their_rate_source(monkeypatch):
    """noisy=False still weights the rows' rates with the noise of their source."""
    monkeypatch.setattr(synthetic, 'simulate_rows', lambda wp, conditions, **kw: table(len(conditions)))
    data = synthetic_data(WP, BoundaryConditions(), {}, 4, seed=0, noisy=False, rate_source='mpfm')
    assert (data.rows['RATE_SOURCE'] == 'mpfm').all()
    assert data.noise_sd()[:, 3].tolist() == [Noise().rate_mpfm] * 4

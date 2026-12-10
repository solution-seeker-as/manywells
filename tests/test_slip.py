"""Tests for manywells.slip."""

import dataclasses
from dataclasses import replace

import pytest
import casadi as ca
import numpy as np

from manywells.slip import (
    FITTED_REGIMES,
    HASAN_REGIMES,
    classify_flow_regime,
    hasan_blends,
    hasan_probabilities,
    hasan_rule_quantities,
    hasan_weight,
    large_pipe_factor,
    SlipModel,
)
from manywells.units import STD_GRAVITY
from manywells.pvt.dead_oil import dead_oil_surface_tension

FITTED = SlipModel(regime_model='fitted', large_pipe=False)  # without the large-pipe factor, as in v1.0.0


def _sigma(rho_l, T):
    """Convenience: compute dead-oil surface tension for test inputs."""
    return float(dead_oil_surface_tension(rho_l, T))


def test_classify_flow_regime_sum_to_one():
    """Flow regime probabilities sum to 1."""
    v_g, v_l, alpha = 20.0, 5.0, 0.5
    rho_g, rho_l = 1.0, 900.0
    sigma = _sigma(rho_l, 273.15 + 20)
    probs = classify_flow_regime(v_g, v_l, alpha, rho_g, rho_l, sigma, cos_incl=1.0)
    total = ca.sum1(probs).full().item()
    assert total == pytest.approx(1.0)


def test_classify_flow_regime_non_negative():
    """Flow regime probabilities are non-negative."""
    v_g, v_l, alpha = 20.0, 5.0, 0.5
    rho_g, rho_l = 1.0, 900.0
    sigma = _sigma(rho_l, 273.15 + 20)
    probs = classify_flow_regime(v_g, v_l, alpha, rho_g, rho_l, sigma, cos_incl=1.0)
    p = probs.full().flatten()
    assert (p >= -1e-10).all()


def test_harmathy_rise_velocity_positive():
    """Harmathy bubble rise velocity is positive."""
    rho_g, rho_l = 10.0, 800.0
    sigma = _sigma(rho_l, 293.15)
    v = SlipModel.harmathy_rise_velocity(rho_g, rho_l, sigma)
    v_val = v.full().item() if hasattr(v, 'full') else float(v)
    assert v_val > 0


def test_taylor_rise_velocity_positive():
    """Taylor bubble rise velocity is positive."""
    rho_g, rho_l, D = 10.0, 800.0, 0.1
    v = SlipModel.taylor_rise_velocity(rho_g, rho_l, D)
    v_val = v.full().item() if hasattr(v, 'full') else float(v)
    assert v_val > 0


def test_identify_parameters_returns_two():
    """identify_parameters returns C_0 and v_inf."""
    model = SlipModel()
    v_g, v_l, alpha = 5.0, 2.0, 0.3
    rho_g, rho_l, D = 50.0, 700.0, 0.15
    sigma = _sigma(rho_l, 293.15)
    cos_incl = 1.0
    C_0, v_inf = model.identify_parameters(v_g, v_l, alpha, rho_g, rho_l, sigma, D, cos_incl)
    assert hasattr(C_0, 'full') or isinstance(C_0, (int, float))
    assert hasattr(v_inf, 'full') or isinstance(v_inf, (int, float))
    c0_val = C_0.full().item() if hasattr(C_0, 'full') else float(C_0)
    v_val = v_inf.full().item() if hasattr(v_inf, 'full') else float(v_inf)
    assert 1.0 <= c0_val <= 1.25
    assert v_val >= 0


def test_slip_equation_residual():
    """slip_equation v_g - (C_0*v_m + v_inf) can be evaluated."""
    model = SlipModel()
    v_g, v_l, alpha = 5.0, 2.0, 0.3
    rho_g, rho_l, D = 50.0, 700.0, 0.15
    sigma = _sigma(rho_l, 293.15)
    cos_incl = 1.0
    eq = model.slip_equation(v_g, v_l, alpha, rho_g, rho_l, sigma, D, cos_incl)
    val = eq.full().item()
    assert abs(val) < 100.0


@pytest.mark.parametrize('model', [FITTED, SlipModel()], ids=['fitted', 'hasan'])
def test_flow_regime_string(model):
    """flow_regime returns one of the model's regimes: annular, slug-churn, bubbly, or the five."""
    v_g, v_l, alpha = 20.0, 2.0, 0.8
    rho_g, rho_l = 1.0, 900.0
    sigma = _sigma(rho_l, 293.15)
    regime = model.flow_regime(v_g, v_l, alpha, rho_g, rho_l, sigma, D=0.1, cos_incl=1.0)
    assert regime in model.regimes
    assert model.regimes == (FITTED_REGIMES if model.regime_model == 'fitted' else HASAN_REGIMES)


# ---------------------------------------------------------------------------
# Inclination (SLIP-10, SLIP-11) and the slip parameters as fields
# ---------------------------------------------------------------------------


def _params(cos_incl, **state):
    s = dict(v_g=6.0, v_l=2.0, alpha=0.4, rho_g=80.0, rho_l=800.0) | state
    sigma = _sigma(s['rho_l'], 330.0)
    C_0, v_inf = FITTED.identify_parameters(**s, sigma=sigma, D=0.15, cos_incl=cos_incl)
    return float(C_0), float(v_inf)


def test_deviation_factor_is_one_in_a_vertical_cell():
    """SLIP-10 is exactly 1 at cos_incl = 1, so the vertical slip law is v1.0.0's (no 1e-9 guard)."""
    rho_g, rho_l, D = 80.0, 800.0, 0.15
    s = dict(v_g=6.0, v_l=2.0, alpha=0.4, rho_g=rho_g, rho_l=rho_l)
    sigma = _sigma(rho_l, 330.0)
    probs = [float(p) for p in ca.DM(classify_flow_regime(**s, sigma=sigma, cos_incl=1.0)).full().ravel()]
    v_inf_T = float(SlipModel.taylor_rise_velocity(rho_g, rho_l, D))
    v_inf_b = float(SlipModel.harmathy_rise_velocity(rho_g, rho_l, sigma))
    assert _params(1.0)[1] == probs[1] * v_inf_T + probs[2] * v_inf_b


def test_taylor_rise_velocity_vanishes_in_a_horizontal_cell():
    """In a horizontal cell (cos_incl = 0) the Taylor bubble does not rise: only bubbly drift remains."""
    s = dict(v_g=6.0, v_l=2.0, alpha=0.4, rho_g=80.0, rho_l=800.0)
    sigma = _sigma(800.0, 330.0)
    probs = [float(p) for p in ca.DM(classify_flow_regime(**s, sigma=sigma, cos_incl=0.0)).full().ravel()]
    v_inf_b = float(SlipModel.harmathy_rise_velocity(80.0, 800.0, sigma))
    assert _params(0.0)[1] == pytest.approx(probs[2] * v_inf_b, rel=1e-12)


def test_inclined_cell_moves_bubbly_flow_to_slug_flow():
    """SLIP-11: the bubbly-slug threshold falls with inclination, 0.25 cos(theta)."""
    s = dict(v_g=3.0, v_l=1.5, alpha=0.2, rho_g=100.0, rho_l=750.0, sigma=0.025)
    vertical = [float(p) for p in ca.DM(classify_flow_regime(**s, cos_incl=1.0)).full().ravel()]
    inclined = [float(p) for p in ca.DM(classify_flow_regime(**s, cos_incl=0.5)).full().ravel()]
    assert inclined[1] > vertical[1] and inclined[2] < vertical[2]


def test_slip_parameters_are_fields():
    """plans/backlog.md 2.7: the regime constants are fields, with v1.0.0's values as defaults; the five
    regimes' constants too (SLIP-12, SLIP-13), and the scale of the profile parameter (SLIP-18)."""
    model = SlipModel(C_0_slug=1.2)
    assert model.C_0_slug == 1.2 and SlipModel().C_0_slug == 1.175
    assert [f.name for f in dataclasses.fields(SlipModel)] == [
        'regime_model',
        'C_0_annular',
        'C_0_slug',
        'C_0_bubbly',
        'v_inf_annular',
        'f_ms',
        'transition_width',
        'lambda_floor',
        'profile_scale',
        'blends',
        'large_pipe',
    ]
    assert (
        SlipModel().regime_model,
        SlipModel().f_ms,
        SlipModel().transition_width,
        SlipModel().lambda_floor,
        SlipModel().profile_scale,
        SlipModel().blends,
        SlipModel().large_pipe,
    ) == ('hasan', 0.02, 0.02, 0.1, 1.0, True, True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        model.C_0_bubbly = 1.0


@pytest.mark.parametrize(
    'kw',
    [
        dict(regime_model='four'),
        dict(f_ms=0.0),
        dict(transition_width=0.0),
        dict(lambda_floor=-0.1),
        dict(profile_scale=-0.1),
        dict(profile_scale=float('nan')),
        dict(profile_scale=float('inf')),
        dict(C_0_annular=0.9),
        dict(C_0_slug=float('nan')),
        dict(C_0_bubbly=float('inf')),
        dict(v_inf_annular=float('nan')),
        dict(blends=1),
        dict(large_pipe=None),
    ],
)
def test_slip_model_validates_its_fields(kw):
    with pytest.raises(ValueError):
        SlipModel(**kw)


# ---------------------------------------------------------------------------
# The five regimes (SLIP-12 to SLIP-17)
# ---------------------------------------------------------------------------


def _states(n=4000, seed=20261028):
    """Random points across the sampler's range: superficial velocities, densities, surface tension, D, inclination."""
    rng = np.random.default_rng(seed)
    v_gs, v_ls = 10 ** rng.uniform(-2.5, 1.5, n), 10 ** rng.uniform(-2, 0.8, n)
    rho_l = rng.uniform(600, 1050, n)
    rho_g = rho_l * 10 ** rng.uniform(-3.5, -0.4, n)
    sigma, D = rng.uniform(0.003, 0.075, n), rng.uniform(0.0762, 0.1651, n)
    cos_incl = np.concatenate([[0.0, 1.0], rng.uniform(0, 1, n - 2)])
    return v_gs, v_ls, rho_g, rho_l, sigma, D, cos_incl


def _hasan(states, model=SlipModel()):
    """(P, C_0, v_inf, Q) of the five regimes at the states: P with one row per regime, Q the rule quantities of
    SLIP-12 (lambda_g, alpha_b, alpha_t, v_gc, v_ms), one row each."""
    x = ca.SX.sym('x', 7)
    v_gs, v_ls, rho_g, rho_l, sigma, D, cos_incl = (x[k] for k in range(7))
    P = hasan_probabilities(
        v_gs,
        v_ls,
        rho_g,
        rho_l,
        sigma,
        D,
        cos_incl,
        model.f_ms,
        model.transition_width,
        model.lambda_floor,
        model.blends,
    )
    Q = ca.vertcat(*hasan_rule_quantities(v_gs, v_ls, rho_g, rho_l, sigma, D, cos_incl, model.f_ms, model.lambda_floor))
    alpha = 0.5  # any void fraction: C_0 and v_inf depend on the state through v_gs and v_ls only
    C_0, v_inf = model.identify_parameters(v_gs / alpha, v_ls / (1 - alpha), alpha, rho_g, rho_l, sigma, D, cos_incl)
    P, C_0, v_inf, Q = (
        np.asarray(o) for o in ca.Function('f', [x], [P, C_0, v_inf, Q]).map(len(states[0]))(np.vstack(states))
    )
    return P, C_0.ravel(), v_inf.ravel(), Q


def _crisp(states, Q, model=SlipModel()):
    """SLIP-17's regime at each state, and the smallest margin of its rules in units of w; with the blends, rule A2
    on annular flow's own void fraction, with the paper's weight of (A-22) (SLIP-21)."""
    v_gs, v_ls = states[0], states[1]
    lam, a_b, a_t, v_gc, v_ms = Q
    C_0a = 1.0
    if model.blends:
        past = v_gs > v_gc
        E_a = np.where(past, np.exp(-0.1 * v_gc / np.where(past, v_gs - v_gc, 1.0)), 0.0)
        C_0a = 1.15 * (1 - E_a) + 1.0 * E_a
    z = np.vstack([v_gs / v_gc - 1, lam / C_0a - 0.7, (v_gs + v_ls) / v_ms - 1, lam - 1.08 / 2.08, a_b - a_t])
    A1, A2, M, G, S = z > 0
    regime = np.where(
        A1 & A2, 'annular', np.where(M & G, 'churn', np.where(M, 'dispersed-bubbly', np.where(S, 'slug', 'bubbly')))
    )
    return regime, np.min(np.abs(z), axis=0) / model.transition_width


def test_five_regime_probabilities_lie_in_the_unit_interval_and_sum_to_one():  # SLIP-14
    P, _, _, _ = _hasan(_states())
    assert np.all(P >= 0) and np.all(P <= 1)
    assert np.allclose(P.sum(axis=0), 1.0, rtol=0, atol=1e-12)


FIVE_REGIMES_019 = SlipModel(blends=False, large_pipe=False)  # the five regimes of feature 019


@pytest.mark.parametrize('model', [SlipModel(), FIVE_REGIMES_019], ids=['blends', '019'])
def test_five_regime_labels_follow_the_hierarchy_away_from_its_boundaries(model):  # SLIP-13, SLIP-14, SLIP-16, SLIP-17
    states = _states()
    P, _, _, Q = _hasan(states, model)
    labels = np.array([model.label(P[:, k]) for k in range(P.shape[1])])
    crisp, margin = _crisp(states, Q, model)
    far = margin > 5
    assert far.sum() > 0.4 * len(far)
    assert np.all(labels[far] == crisp[far])
    assert set(crisp[far]) == set(HASAN_REGIMES)


def test_five_regime_parameters_are_table_1_blends():  # SLIP-15
    _, C_0, v_inf, _ = _hasan(_states())
    assert np.all(C_0 >= 1.0 - 1e-12) and np.all(C_0 <= 1.2 + 1e-12)
    assert np.all(v_inf >= 0)


@pytest.mark.parametrize('blends', [True, False])
@pytest.mark.parametrize('large_pipe', [True, False])
def test_five_regime_parameters_do_not_depend_on_the_void_fraction(blends, large_pipe):  # SLIP-15, SLIP-20, SLIP-22
    """At fixed superficial velocities C_0 and v_inf do not depend on alpha, so the slip law has one root in alpha,
    with either switch."""
    model = SlipModel(blends=blends, large_pipe=large_pipe)
    for v_gs, v_ls, rho_g, rho_l, sigma, D, cos_incl in [
        (0.6, 0.5, 80.0, 780.0, 0.018, 0.127, 1.0),
        (2.45, 1.0, 80.0, 780.0, 0.018, 0.127, 0.5),
        (4.0, 3.0, 15.0, 820.0, 0.025, 0.1, 0.0),
    ]:
        values = [
            tuple(
                float(v)
                for v in model.identify_parameters(v_gs / a, v_ls / (1 - a), a, rho_g, rho_l, sigma, D, cos_incl)
            )
            for a in (0.05, 0.3, 0.6, 0.95)
        ]
        assert np.allclose(values, values[0], rtol=1e-12, atol=0)


def test_no_bubbly_flow_in_a_horizontal_cell():  # SLIP-14
    """At cos(theta) = 0 the bubbly-slug threshold alpha_t is 0 (A-14): wherever alpha_b exceeds 5 w, the flow is not
    bubbly, and the Taylor bubble does not drift (SLIP-10)."""
    v_gs, v_ls, rho_g, rho_l, sigma, D, _ = _states()
    P, _, _, Q = _hasan((v_gs, v_ls, rho_g, rho_l, sigma, D, np.zeros_like(v_gs)))
    past = Q[1] > 5 * SlipModel().transition_width  # alpha_b
    assert past.sum() > len(past) / 2
    assert np.all(P[4][past] <= 1 / (1 + np.exp(5)))  # the soft truth of S is at least sigma(5) there
    assert not np.any(np.argmax(P[:, past], axis=0) == HASAN_REGIMES.index('bubbly'))


def test_dispersed_bubbly_flow_holds_less_gas_than_its_limit():  # SLIP-14: Hasan and Kabir (2018), at most 0.52
    states = _states()
    P, C_0, v_inf, _ = _hasan(states)
    v_gs, v_ls = states[0], states[1]
    alpha = v_gs / (C_0 * (v_gs + v_ls) + v_inf)
    dispersed = np.argmax(P, axis=0) == HASAN_REGIMES.index('dispersed-bubbly')
    assert dispersed.any() and np.all(alpha[dispersed] < 0.52)


# ---------------------------------------------------------------------------
# The scaled profile parameter (SLIP-18)
# ---------------------------------------------------------------------------


def _parameters(model, states, alpha):
    """C_0 and v_inf of a slip model at the states of _states, at void fraction alpha, as arrays."""
    x = ca.SX.sym('x', 7)
    v_gs, v_ls, rho_g, rho_l, sigma, D, cos_incl = (x[k] for k in range(7))
    C_0, v_inf = model.identify_parameters(v_gs / alpha, v_ls / (1 - alpha), alpha, rho_g, rho_l, sigma, D, cos_incl)
    out = ca.Function('f', [x], [C_0, v_inf]).map(len(states[0]))(np.vstack(states))
    return tuple(np.asarray(o).ravel() for o in out)


@pytest.mark.parametrize('regime_model', ['hasan', 'fitted'])
def test_profile_scale_moves_c_0_towards_no_slip(regime_model):  # SLIP-18
    """C_0* = 1 + k (C_0 - 1): the classifier's own C_0 at k = 1 (to the bit), no slip at k = 0, monotone in k and
    between 1 and C_0 for k in [0, 1]; v_inf does not depend on k."""
    states = _states(n=1000)
    for alpha in (0.1, 0.5, 0.9):
        C_0, v_inf = _parameters(SlipModel(regime_model=regime_model), states, alpha)
        assert np.array_equal(
            _parameters(SlipModel(regime_model=regime_model, profile_scale=1.0), states, alpha)[0], C_0
        )
        last = np.ones_like(C_0)
        for k in (0.0, 0.25, 0.5, 1.0, 1.5):
            C_0_k, v_inf_k = _parameters(SlipModel(regime_model=regime_model, profile_scale=k), states, alpha)
            assert np.allclose(C_0_k, 1 + k * (C_0 - 1), rtol=0, atol=1e-14)
            assert np.all(C_0_k >= last - 1e-14) and np.all(C_0_k >= 1 - 1e-12)
            if k <= 1:
                assert np.all(C_0_k <= C_0 + 1e-14)
            assert np.array_equal(v_inf_k, v_inf)
            last = C_0_k
        assert np.all(_parameters(SlipModel(regime_model=regime_model, profile_scale=0.0), states, alpha)[0] == 1.0)


def test_profile_scale_leaves_annular_flow_alone():  # SLIP-18: C_0 = 1 in annular flow, in both classifiers
    for model in (SlipModel(profile_scale=0.3), SlipModel(regime_model='fitted', profile_scale=0.3)):
        C_0, _ = model.identify_parameters(33.3, 0.43, 0.97, 40.0, 820.0, 0.02, 0.15, 1.0)
        assert abs(float(C_0) - 1.0) < 1e-3


# ---------------------------------------------------------------------------
# Hasan et al.'s blends and the large-pipe factor (SLIP-19 to SLIP-22)
# ---------------------------------------------------------------------------


def test_the_weight_is_close_to_zero_before_its_transition_and_one_far_past_it():  # SLIP-19
    for v_x in (0.06, 0.5, 2.0, 8.0):
        bound = np.exp(-0.1 * v_x / (1e-3 * v_x + 0.5e-3))  # the floor 1e-3 v_x and SMO-1's offset, sqrt(1e-6) / 2
        assert all(0 <= float(hasan_weight(v, v_x)) <= bound for v in np.linspace(0, v_x, 50))
        assert float(hasan_weight(100 * v_x, v_x)) > 0.99
    for v_x in (0.5, 2.0, 8.0):  # the paper's weight past the transition: exp(-0.1 / z) at v = (1 + z) v_x
        for z in (0.1, 0.5, 2.0):
            assert float(hasan_weight((1 + z) * v_x, v_x)) == pytest.approx(np.exp(-0.1 / z), rel=1e-3)
    assert float(hasan_weight(1.0, 0.0)) == 1.0 and float(hasan_weight(0.0, 0.0)) == 1.0


def test_without_blends_the_terms_are_table_1s():  # SLIP-20
    state = (2.0 / 0.4, 1.0 / 0.6, 0.4, 60.0, 780.0, 0.02, 0.127, 0.8)
    for large_pipe in (True, False):
        model = SlipModel(blends=False, large_pipe=large_pipe)
        C_0a, C_0c, v_inf_T = model.blended_terms(*state)
        assert (C_0a, C_0c) == (1.0, 1.15)
        assert v_inf_T == model.taylor_drift_velocity(60.0, 780.0, 0.02, 0.127, 0.8)


def test_the_blends_lie_between_table_1s_values():  # SLIP-20
    for v_gs, v_ls, rho_g, rho_l, sigma, D, cos_incl in zip(*_states(n=1000)):
        v_gc, v_ms = (
            float(q) for q in hasan_rule_quantities(v_gs, v_ls, rho_g, rho_l, sigma, D, cos_incl, 0.02, 0.1)[3:]
        )
        v_inf_b = float(SlipModel.harmathy_rise_velocity(rho_g, rho_l, sigma))
        v_inf_T = float(SlipModel.taylor_rise_velocity(rho_g, rho_l, D))
        C_0a, C_0c, v_bar = (float(b) for b in hasan_blends(v_gs, v_ls, v_gc, v_ms, v_inf_b, v_inf_T, cos_incl))
        assert 1.0 <= C_0a <= 1.15 and 1.15 <= C_0c <= 1.2
        assert min(v_inf_b, v_inf_T) - 1e-15 <= v_bar <= max(v_inf_b, v_inf_T) + 1e-15


def test_the_large_pipe_factor_is_one_then_bhagwat_and_ghajars_then_the_floor():  # SLIP-22
    rho_g, rho_l, sigma = 50.0, 750.0, 0.02
    laplace = np.sqrt(sigma / (STD_GRAVITY * (rho_l - rho_g)))
    v_inf_b = float(SlipModel.harmathy_rise_velocity(rho_g, rho_l, sigma))
    for d_star in (5.0, 20.0, 39.0, 41.0, 60.0, 90.0, 101.0, 120.0, 400.0, 2000.0):
        factor = float(large_pipe_factor(rho_g, rho_l, sigma, d_star * laplace))
        expected = min(1.0, max((40 / d_star) ** 0.9, 1.53 / (0.35 * np.sqrt(d_star))))
        assert factor == pytest.approx(expected, abs=1e-3)  # SMO-1's and SMO-2's offsets, sqrt(1e-6) / 2 each
        # In a vertical pipe wider than SLIP-5's crossing with SLIP-4, the Taylor bubble rises at least as fast as a
        # small bubble
        if d_star > (1.53 / 0.35) ** 2:
            assert float(SlipModel.taylor_rise_velocity(rho_g, rho_l, d_star * laplace)) * factor >= v_inf_b * 0.999


def test_the_new_functions_take_casadi_symbols():  # SLIP-19 to SLIP-22
    x = ca.SX.sym('x', 8)
    args = (2.0 / 0.4, 1.0 / 0.6, 0.4, 60.0, 780.0, 0.02, 0.127, 0.8)
    for f in (
        lambda v: hasan_weight(v[0], v[1]),
        lambda v: large_pipe_factor(v[3], v[4], v[5], v[6]),
        lambda v: ca.vertcat(*SlipModel().blended_terms(*(v[k] for k in range(8)))),
        lambda v: ca.vertcat(*SlipModel().identify_parameters(*(v[k] for k in range(8)))),
    ):
        symbolic = np.asarray(ca.Function('f', [x], [f(x)])(args)).ravel()
        numeric = np.asarray(ca.DM(f(args))).ravel()
        assert np.allclose(symbolic, numeric, rtol=1e-14, atol=0)


def _hasan_point(jg, jl, rho_g, rho_l, sigma, D, cos, f=0.02):
    """
    Hasan, Kabir & Sayarpour's (2010) model at a point, with every blend and crisp rules: the regime from the
    transition criteria at (j_g, j_l), its C_0 and drift velocity, and the void fraction by (A-7). Written from the
    paper (Appendix and Table 1), independently of manywells.slip.
    """
    sin = np.sqrt(max(1 - cos**2, 0.0))
    drho, jm = rho_l - rho_g, jg + jl
    vb = 1.53 * (STD_GRAVITY * drho * sigma / rho_l**2) ** 0.25  # (A-8)
    vT = 0.35 * np.sqrt(STD_GRAVITY * D * drho / rho_l) * np.sqrt(cos) * (1 + sin) ** 1.2  # (A-9), (A-10)
    vgb = (1.2 * jl + vb) / (4 - 1.2) * cos  # (A-14)
    lhs = 2 * (f / (2 * D)) ** 0.4 * (rho_l / sigma) ** 0.6 * np.sqrt(0.4 * sigma / (STD_GRAVITY * drho))
    vms = ((0.725 + 4.15 * np.sqrt(jg / jm)) / lhs) ** (1 / 1.2)  # (A-17)
    vgc = 3.1 * (STD_GRAVITY * sigma * drho / rho_g**2) ** 0.25  # (A-19)

    def E(a, x):  # exp(-0.1 a / (x - a)) past the transition at a, 0 before it
        return np.exp(-0.1 * a / (x - a)) if x > a else 0.0

    v_bar = vb * (1 - E(vgb, jg)) + vT * E(vgb, jg)  # (A-13)
    if jg > vgc:
        C0 = 1.15 * (1 - E(vgc, jg)) + 1.0 * E(vgc, jg)  # (A-22)
        if jg / (C0 * jm) > 0.7:
            return jg / (C0 * jm)
    if jm > vms and jg > 1.08 * jl:  # churn, (A-21)
        return jg / ((1.2 * (1 - E(vms, jm)) + 1.15 * E(vms, jm)) * jm + v_bar)
    if jm > vms:  # dispersed bubbly
        return jg / (1.2 * jm + vb)
    if jg > vgb:  # slug, (A-20) the identity in upward flow
        return jg / (1.2 * jm + v_bar)
    return jg / (1.2 * jm + vb)


def test_with_blends_the_crisp_limit_is_hasan_et_als_model():  # SLIP-19 to SLIP-21, SLIP-17
    """
    As the rules' width and the floor of lambda_g go to 0, the five regimes with the blends give Hasan et al.'s void
    fraction at a point (plans/evidence/slip_blends.py, grid: feature 019's closure grid), where feature 019's
    closure differs from it by up to 0.28 at the annular boundary.
    """
    jg, jl = (a.ravel() for a in np.meshgrid(np.geomspace(0.02, 30, 60), np.geomspace(0.01, 5, 60)))
    x = ca.SX.sym('x', 2)
    blended = SlipModel(transition_width=1e-5, lambda_floor=0.0, large_pipe=False)
    unblended = replace(blended, blends=False)
    for rho_g, rho_l, sigma, D in ((80.0, 780.0, 0.018, 0.127), (15.0, 820.0, 0.025, 0.127)):
        for cos in (1.0, 0.5, 0.0):
            reference = np.array([_hasan_point(a, b, rho_g, rho_l, sigma, D, cos) for a, b in zip(jg, jl)])
            error = {}
            for model in (blended, unblended):
                C_0, v_inf = model.identify_parameters(2 * x[0], 2 * x[1], 0.5, rho_g, rho_l, sigma, D, cos)
                f = ca.Function('alpha', [x], [x[0] / (C_0 * (x[0] + x[1]) + v_inf)]).map(len(jg))
                error[model.blends] = np.abs(np.asarray(f(np.vstack([jg, jl]))).ravel() - reference).max()
            assert error[True] <= 0.005 and error[False] > 0.1

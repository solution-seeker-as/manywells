# 025 · PBH at the downhole gauge's measured depth

*Feature spec, draft of 2026-12-10, from issue #58. Status: implemented on the branch `calibration/pbh-gauge-depth` for Bjarne's sign-off. It is a change to the calibration (`specs/calibration.md`), not to the model, so it was implemented before approval; every choice below is a working assumption until he rules (Sign-off needed). It changes CAL-2, CAL-8 and CAL-13, adds CAL-14 and check 5, and changes no equation of `specs/model/`. The measurements use `plans/evidence/gauge_depth.py` and `scripts/calibration/twins.py --gauge-above 300` (Measurements).*

## Motivation

- **CAL-8 compares the observed `PBH` with $p_0$**, the pressure at the bottom of the modelled tubing, where the inflow enters. A real downhole gauge often sits higher up, some hundred metres above that point (issue #58).
- **The head between the two is tens of bar**, against a noise of 0.3 bar (CAL-4).
  - It is about 24 bar across 300 m of vertical tubing full of a liquid of 800 kg/m³.
  - In the twin study's wells it is 1.6 to 26 bar for a gauge 300 m above the bottom (median 12 bar): least in L-shaped wells, whose last few hundred metres are nearly horizontal (Measurements, 1).
- **Today such a well's `PBH` must be left out**, or corrected by hand by a head that depends on the holdup the model itself computes. The guide suggested raising `PBH_SD` instead, which hides a bias of tens of bar as noise.
- **Read as $p_0$, the gauge biases the fit** (Measurements, 2).
  - In 9 of 25 twin wells the fit ends no closer to the truth than the medians, and 12 of 27 fits flag a parameter.
  - The residuals do not always reveal it.

## Delta to `specs/calibration.md`

- **CAL-14 (new) · Gauge position.**
  - The gauge's measured depth $s_g$ (m from the wellhead) is given for the well, `CalibrationData.gauge_md`, or per row in the column `PBH_MD`, which overrides it where not NaN.
  - A row with one predicts `PBH` as its root's pressure at $s_g$, linear in measured depth between the two grid points around it.
  - A row without one predicts $p_0$, as before.
  - A depth that is not a finite, non-negative number of metres is refused by the data. A gauge below the bottom of the well's tubing, $s_g > L$, is refused by `calibrate`, `evaluate` and `synthetic_data` before any solve.
- **CAL-2.** `PBH` is a downhole gauge's, at the bottom of the tubing unless CAL-14 places it higher.
- **CAL-8.** `PBH` $= p_0$, or the pressure at the gauge where CAL-14 places one.
- **CAL-13.** Given a gauge's depth, synthetic `PBH` is the pressure there, and the data carry the depth.
- **Check 5.** With the gauge 300 m above the bottom: check 1, and check 2 in full instrumentation, on the same wells, with their signed-off tolerances; a gauge's synthetic `PBH` is the profile's pressure at its depth, to $10^{-12}$ relative.
- **Coverage.** CAL-14's row.

The model, its configurations, the dataset feature `PBH` (SMP-30) and both backends do not change.

## Design choices

1. **The depth belongs to the data, not to the well.**
   - It is given as `CalibrationData.gauge_md` and the column `PBH_MD`. The gauge is part of the instrumentation, like the noise (CAL-4), and the model has no use for it.
   - Rejected: a field of `WellProperties`, which is not physics and would touch both backends' inputs and the configurations' checks.
   - Rejected: an argument of `calibrate` and `evaluate`, which must then be passed to both alike, and which synthetic data could not carry.
   - Per row as well as per well, as the issue proposes: for a gauge replaced at another depth, or rows from two gauges.
2. **Measured depth from the wellhead.** It is the geometry's coordinate (GEO-3), as for `WellProperties.injection_md` (feature 021).
   - A survey gives it directly.
   - It places the gauge uniquely, where a true vertical depth does not along a horizontal section.
3. **Linear interpolation in measured depth** between the two grid points around the gauge.
   - On 20 cells it adds nothing to the grid's own error (Measurements, 1).
   - Rejected: the nearest grid point, the rule for the lift-gas valve. On 20 cells it lies a median of 0.9 to 1.7 bar from a fine grid, up to 7.4 bar, against 0.19 bar interpolated. It also jumps as the gauge or the grid moves.
   - Rejected as the rule: a grid point placed at the gauge. The geometry is the user's, and a user may still place one there, since a survey's points are the grid.
   - A higher-order interpolation would follow a curvature that the model does not resolve between grid points.
4. **A gauge below the bottom of the tubing is refused**, rather than extrapolated or clamped.
   - The model has no pressure there: for example, beyond an L-shaped well's modelled drain.
   - The data alone cannot check this, since they do not know the well, so `calibrate`, `evaluate` and `synthetic_data` check it before any solve.
5. **The defaults.**
   - `gauge_md=None` keeps $p_0$, so every result is as before.
   - A NaN in `PBH_MD` takes `gauge_md`, as a NaN in a `*_SD` column takes the default noise.
6. **`PBH` keeps CAL-4's noise** wherever the gauge sits. The interpolation's error lies within the grid's own, which the noise does not model either.
7. **The twin study's option.**
   - `--gauge-above M` puts every data set's gauge M m above the bottom of the tubing (the wellhead at most), rather than at a fixed measured depth, since the sampled wells differ in length.
   - Its part `gauge` calibrates the same full-instrumentation rows told nothing of the gauge, to measure what reading it as $p_0$ does.
   - Check 5's 300 m is "some hundred metres", as in the issue's acceptance. In the three test wells, which are vertical, the gauge there reads 20 to 24 bar below $p_0$.

## Acceptance checks

- **The issue's unit test.** The predicted `PBH` at `gauge_md` equals the profile's pressure at that depth:
  - on a fake root, at grid points and between them (`test_pressure_at_interpolates_the_profile_in_measured_depth`, `test_predicted_pbh_at_the_gauge`);
  - on solved roots, at a grid point and midway between two, with `evaluate` predicting the synthetic rows exactly (`test_gauge_pressure_is_the_profiles`).
- **The issue's recovery test.** With the gauge 300 m above the bottom of wells 1, 3 and 4 of seed 1: identification within $10^{-3}$, and getting close in full instrumentation (`test_recovery_with_the_gauge_above_the_bottom`). Each fit takes 6 to 13 s.
- **The twin study.** Check 4's criteria hold in every instrumentation, with the gauge 300 m above the bottom of each well (Measurements, 2).
- **Validation.**
  - The data refuse a malformed `gauge_md` or `PBH_MD`.
  - `Objective`, `evaluate` and `simulate_rows` refuse a gauge below the tubing.
  - A row's `PBH_MD` overrides `gauge_md`.
  - `synthetic_data` passes the depth on and the data carry it.
- **Unchanged results.** Every existing test passes unchanged, since the default keeps $p_0$.

## Measurements

### 1. The interpolation (`plans/evidence/gauge_depth.py`)

The twin study's 30 wells (seed 2026, `develop`'s model) at their nominal conditions, on the Rust core. The table compares 20 cells, the checks' grid, against 320 cells, at a gauge 100, 300 and 500 m of measured depth above the bottom. Two wells have no operating point there. Errors are in bar, as the median and the largest absolute value:

| Gauge above the bottom (m) | Wells | Head $p_0 - p(s_g)$: median (range) | Interpolated (CAL-14) | Nearest grid point | $p_0$ |
|---|---|---|---|---|---|
| 100 | 28 | 4.1 (0.5 to 8.9) | 0.179, 1.961 | 1.668, 7.396 | 0.186, 2.006 |
| 300 | 28 | 12.2 (1.6 to 26.4) | 0.188, 1.902 | 0.949, 5.480 | 0.186, 2.006 |
| 500 | 28 | 20.3 (2.6 to 43.8) | 0.199, 1.844 | 0.901, 4.637 | 0.186, 2.006 |

- **The interpolated pressure errs as $p_0$ does, well by well.** The coarse grid's profile is offset from the fine one's nearly uniformly, so the interpolation adds nothing to the grid's own error.
- **That error reaches 2 bar on 20 cells**, more than `PBH`'s noise, at the bottomhole as at the gauge. It is the grid's, and is not new: a calibration on real data takes it into its parameters, with or without a gauge above the bottom.

### 2. The twin study (`scripts/calibration/twins.py --gauge-above 300`)

The setup:
- `--wells 30 --parts recovery,gauge --gauge-above 300`: seed 2026, 20 cells, 20 rows, $z^\ast$ drawn from the priors, each well's gauge 300 m above the bottom of its tubing.
- Run on 12 cores, in about 70 minutes; 14 s per fit at the median.
- 27 wells remain:
  - wells 1 and 11 have no operating point at their nominal conditions;
  - well 3's drawn truth has its productivity 2.44 prior standard deviations below the median, and flows at none of its rows, with the gauge or without it.

**The gauge's depth given (CAL-14).** Errors are in prior standard deviations:

| Instrumentation | Fits | Converged | Median error (`K_c`, `w_l_max`, `roughness`, `h`) | Largest error | Held-out RMS (median) |
|---|---|---|---|---|---|
| `full` | 27 | 100% | 0.01, 0.01, 0.05, 0.02 | 0.04, 0.04, 0.28, 0.20 | 1.03 |
| `no_downhole` | 27 | 100% | 0.01, 0.02, 0.10, 0.02 | 0.04, 0.32, 0.56, 0.15 | 1.55 |
| `periodic_tests` | 27 | 100% | 0.02, 0.01, 0.07, 0.02 | 0.06, 0.06, 0.34, 0.14 | 1.02 |
| `pressures_only` | 27 | 100% | 0.03, 0.01, 0.13, 0.03 | 0.12, 0.05, 0.52, 0.23 | 1.04 |
| `random_missing` | 27 | 100% | 0.02, 0.00, 0.04, 0.03 | 0.03, 0.06, 0.18, 0.14 | 1.05 |

- **Check 4's criteria hold in every fit of every instrumentation.**
  - Every fit converges.
  - Every fit whose $z^\ast$ is more than 0.5 from the medians, 25 wells, ends closer to it than they are. (Well 6's `pressures_only` fit does not, but its $z^\ast$ lies only 0.24 from them.)
  - `K_c`, `w_l_max` and `h` are each within 0.5.
  - Every RMS of scaled residuals is below 2, PBH's at most 1.36.
- **`no_downhole` is today's only choice for such a well**, without PBH, and is worse.
  - Its largest errors in `w_l_max` and `roughness` are 0.32 and 0.56, against 0.04 and 0.28 with the gauge.
  - Its held-out RMS is 1.55 against 1.03.
- **Every fit started off the medians**, at the cheapest of CAL-9's starts. Wells 0 and 2 without the gauge do too, so this comes from the start rule, not from the gauge.

**The gauge read as $p_0$** (the part `gauge`): the same full-instrumentation rows, the calibration told nothing of the gauge, as today.

| Fits | Converged | Closer than the medians | `K_c`, `w_l_max`, `h` within 0.5 | Every RMS below 2 | A parameter flagged | Median signed bias (`K_c`, `w_l_max`, `h`) | Largest bias | Held-out RMS (median, largest) |
|---|---|---|---|---|---|---|---|---|
| 27 | 100% | 16 of 25 | 16 | 6 | 12 | −0.01, −0.41, −0.13 | +1.15, −2.27, −1.74 | 16.0, 36.7 |

- **The fit absorbs the gauge's head into the parameters**, the productivity most. A lower `PBH` at the same rate reads as a larger drawdown, so `w_l_max` falls.
- **In 21 of the 27 fits some RMS is above 2**, PBH's up to 25. Their largest error in `K_c`, `w_l_max` and `h` is up to 2.27.
- **In the other 6 every RMS stays below 2.** These are five L-shaped wells and one deviated well, whose last 300 m hold little head (Measurements, 1).
  - Their errors stay within 0.41.
  - Their pressures still err at new rows: held-out RMS 2.0 to 8.0.
- **So the residuals do not always reveal a misplaced gauge**, and where they do, the parameters are already biased.

## Out of scope

- **A gauge below the bottom of the modelled tubing**, in a drain beyond the length the model has: refused.
- **An uncertain gauge depth, or fitting it.** The depth is an input.
  - In vertical liquid, an error of 1 m moves `PBH` by about 0.08 bar.
  - So a depth known to a few metres is enough for a noise of 0.3 bar.
- **A temperature at the gauge.** `TBH` is not an observation (CAL-2).
- **The positions of other sensors.** `PWH` and `TWH` stay the last grid point's.
- **The datasets' `PBH`** (SMP-30) stays $p_0$.

## Sign-off needed

- **CAL-14 and the changes to CAL-2, CAL-8 and CAL-13** (`specs/calibration.md` changes only with Bjarne's sign-off). This covers design choices 1 to 6: the depth in the data, measured depth, linear interpolation, the refusal below the tubing, the defaults and the noise.
- **Check 5**, a new check with the existing tolerances, and its gauge height of 300 m.
- **New API**: `CalibrationData.gauge_md`, the column `PBH_MD`, `synthetic_data(gauge_md=)` and `simulate_rows(gauge_md=)`. Also new: `calibration.objective.pressure_at` and `check_gauge_depths`, and `calibration.data.gauge_depth`.

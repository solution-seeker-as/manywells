# 023 · The gas–water surface tension

*Feature spec, draft of 2026-12-09, from issue #61. Status: approved by Bjarne on 2026-12-09, as drafted: the in-situ volume blend (PVT-MIX-11) with a constant gas–water tension of 0.055 N/m (PVT-WAT-4), `develop`'s default and `v2.0.0`'s surface tension after a pilot of the generator, and design choices 1 to 6 as proposed (Rulings). Implemented on the branch `feature/023-water-surface-tension`, with the one difference from the plan given under Code, and signed off by Bjarne on 2026-12-09 (Sign-off). The pilot of the generator runs from `develop` after the new slip model is implemented. The measurements re-solve 992 samples of the beta2 `sol-2` dataset with `plans/evidence/water_surface_tension.py` (Measurements).*

## Rulings

Bjarne ruled on 2026-12-09, choosing the proposal on each item; the sections below give the alternatives and the evidence.

1. **The rule.** The gas–liquid tension is the gas–oil tension of PVT-MIX-7 and the gas–water tension weighted by the in-situ water fraction of the liquid, $\lambda_w$, the weight PVT-MIX-8 gives the viscosities (PVT-MIX-11). It was ruled a design choice, consistent with PVT-MIX-6 and PVT-MIX-8, until a source confirms it; Brill and Mukherjee (1999, §3.3.3, Eq. 3.17) give it, checked after the ruling the same day (Open questions). Not chosen: the continuous phase's tension, the rule of the one open source in hand, whose inversion fraction has no source (design choice 1).
2. **The gas–water tension.** A constant, 0.055 N/m (PVT-WAT-4): the median of the measured methane–water tension at the sampled wells' states where water is most of the liquid. The issue's second option, the Hough–Beggs fits, is rejected: at high pressure they fall to a third of the measured tension. A $(p, T)$ correlation such as Sutton's (2009) is a later option (design choice 2).
3. **The option's name:** `surface_tension_model='mixed'`, with the tension a field of the fluid, `sigma_w`, which no sampler draws (design choices 3 and 4). The validity rows of PVT-WAT-4 are as proposed (Delta).
4. **The default and `v2.0.0`.** The new rule becomes `develop`'s default and `v2.0.0`'s surface tension before the final datasets are generated, after a pilot of the generator (Acceptance 8). With it, about 3% of the beta2 `sol-2` samples that flow today have no operating point (2.9%, weighted by the dataset's fluid classes), and 15% of the dry-gas samples: water-producing gas wells load up at higher rates, as they do in the field. Not chosen: an option only, with the datasets unchanged (design choice 5).
5. **The finding on light oils' gas–oil tension** goes to `plans/backlog.md`, §1.15, outside this feature (Findings).

## Motivation

The fluid model mixes oil and water by their in-situ volumes for the liquid's density and viscosity (PVT-MIX-6, PVT-MIX-8; issue #8). Its gas–liquid surface tension is the one liquid property that does not mix them:

- **`develop`'s default, PVT-MIX-7,** is the gas–oil tension at any water cut: the dead-oil correlation of Abdul-Majeed and Abu Al-Soof (2000) at the oil's density, with their live-oil correction (PVT-OIL-3, PVT-OIL-12).
- **The other option, `'liquid'` (PVT-MIX-5), v1.0.0's rule,** evaluates the dead-oil correlation at the mixed liquid's density. It rises with the water only because the oil correlation is read at a heavier liquid: at a water–liquid ratio of 0.9, an API gravity of about 14, below the 15 to 50 it was fitted to (PVT-OIL-3; `specs/discrepancies.md`, D-8).
- **Neither uses the gas–water tension.** Measured methane–water tensions lie between 30.5 and 71.6 mN/m over 298 to 473 K and up to 898 bar (Kashefi et al. 2016, Table 3; Yasuda et al. 2016). PVT-MIX-7 gives 0.16 to 18.7 mN/m on the sampled wells (5th to 95th percentiles; Measurements).

The issue's table, reproduced by `points` (35 °API black oil, gas gravity 0.65, GOR 150 Sm³/Sm³, 100 bar, 350 K; N/m):

| $\alpha_{w,l}$ | $\lambda_w$ | $\rho_l$ (kg/m³) | PVT-MIX-7, `'oil'` | PVT-MIX-5, `'liquid'` | PVT-MIX-11, proposed | continuous phase (alternative) |
|---|---|---|---|---|---|---|
| 0 | 0 | 747.2 | 0.0124 | 0.0204 | 0.0124 | 0.0124 |
| 0.5 | 0.459 | 862.8 | 0.0124 | 0.0262 | 0.0320 | 0.0173 |
| 0.9 | 0.884 | 969.9 | 0.0124 | 0.0303 | 0.0501 | 0.0550 |

**How common it is.** The v2 sampler draws oils with water–liquid ratios up to 0.98, and gas wells with water–gas ratios up to 10,000 Sm³ per 10⁶ Sm³ (`specs/sampling.md`, SMP-69, SMP-83), so that in a gas well's liquid the water often outweighs the condensate. On the 992 re-solved samples, $\lambda_w$ exceeds 0.5 at 31% to 47% of the grid points of each oil, condensate and wet-gas class, and at 96% of the dry-gas class's (Measurements). It is not an edge case: weighted by the classes' shares of the dataset's wells, water is most of the liquid at 39% of the grid points.

**Where the tension enters.** Only the slip model, at small powers ($g$ gravity, $\Delta\rho = \rho_l - \rho_g$):

- the bubble rise velocity, $v_{\infty b} \propto (\sigma\Delta\rho/\rho_l^2)^{1/4}$ (SLIP-4);
- the annular boundary, $v_{gc} = 3.1\thinspace(g\sigma\Delta\rho/\rho_g^2)^{1/4}$, which ends churn and slug flow (SLIP-6 in the fitted classifier, SLIP-12 in the five regimes);
- the dispersed-bubbly boundary $v_{ms} \propto \sigma^{1/12}$ (SLIP-12).

The change is damped by the fourth root, but the tension changes by a factor 4 at the median grid point and by up to 100 and more where the oil is light (Measurements): $v_{gc}$ rises by 43% at the median and by a factor 3.3 at the 95th percentile. A higher $v_{gc}$ keeps the gas in churn or slug flow, with more liquid held up, to higher gas rates. This is the reason a gas well that produces water loads up at a higher rate than one that produces condensate: Turner, Hubbard and Dukler (1969) took 60 dyn/cm for water and 20 for condensate in their minimum unloading rate, which goes as $\sigma^{1/4}$ (the values as PengTools' wiki page "Liquid loading" quotes them; the paper is not in hand).

## The physics

### The gas–water tension

Methane–water interfacial tension, measured by the pendant drop (Kashefi et al. 2016, Table 3, expanded uncertainty 2 to 3.9 mN/m; Yasuda et al. 2016 at 298 K):

| T (K) | low pressure | about 100 bar | about 300 bar | above 600 bar |
|---|---|---|---|---|
| 298 | 71.6 (4 bar) | 58.9 | – | – |
| 311 | 66.0 (34 bar) | 59.9 (75 bar) | 52.3 (282 bar) | 49.3 to 50.4 |
| 373 | 54.8 (37 bar) | 50.6 | 45.0 (305 bar) | 41.6 to 41.9 |
| 423 | 49.2 (27 bar) | 46.4 (73 bar) | 40.7 (278 bar) | 38.6 to 39.2 |
| 473 | 40.4 (24 bar) | 34.9 (141 bar) | 32.4 (348 bar) | 30.7 to 31.5 |

The tension falls with temperature, as pure water's does (IAPWS 2014), and with pressure as methane adsorbs at the interface, by 8 to 15 mN/m from the lowest pressures measured to about 400 bar; above that it hardly changes. Brine raises it: by 1.4 and 4.1 mN/m on average at 5 and 10 wt% NaCl (Kashefi et al. 2016, §4.2).

### Which liquid the gas touches

Oil and water flow as one liquid without slip between them (paper §4). The gas meets an interface whose tension depends on which liquid is continuous and on whether oil spreads over water:

- **The continuous phase.** "The surface tension of the continuous phase can be used as the surface tension of the mixture if the gas phase is only in contact with the continuous phase" (Sarica and Zhang 2006, p. 27, for the Tulsa University Fluid Flow Projects' oil–water–gas model). The same report mixes the density by volume.
- **Spreading.** Where the spreading coefficient $S = \sigma_{gw} - (\sigma_{go} + \sigma_{ow})$ is positive, oil spreads over the gas–water interface as a thin film (Golkari et al. 2018, Eq. 1, after Rowlinson and Widom 1982), and the gas sees the oil's surface (their system is CO₂, not methane). With $\sigma_{go}$ of a few mN/m and the oil–water tension $\sigma_{ow}$ of crudes at 20 to 40 mN/m at atmospheric conditions (PetroWiki, "Interfacial tension"), $S$ is often positive, so a water-continuous liquid may still show the gas an oil surface.
- **Volume weighting.** Brill and Mukherjee (1999, §3.3.3, p. 21) combine the oil's and the water's properties "under the assumption that there is no slippage between the oil and water": the density (Eq. 3.16), the surface tension, $\sigma_L = \sigma_o f_o + \sigma_w f_w$ (Eq. 3.17), as issue #61 attributed to them, and the viscosity (Eq. 3.18). Their $f_o = q_o/(q_o + q_w)$ is the oil fraction of the in-situ flow rates (Eq. 3.9), and $f_w = 1 - f_o$ is "based on in-situ rather than stock-tank flow rates": the $\lambda_w$ of PVT-MIX-6. They warn that Eq. 3.18 often fails for the viscosity, since oil–water emulsions are not Newtonian (p. 22), and give no such caveat for the tension.

Volume weighting is a published convention, stated without derivation, a smooth interpolation between the two pure liquids and not a derived law. Near the inversion of the liquid, which phase is continuous depends on the viscosity ratio and the flow; the weight $\lambda_w$ ramps across that uncertainty instead of choosing a side of it.

## Design choices

1. **The rule.** *Proposed:* $\lambda_w$, the in-situ water fraction of PVT-MIX-6, which PVT-MIX-8 uses for the viscosities, so that the density, the viscosity and the tension agree on how much water there is. It is smooth, needs no new parameter, and equals PVT-MIX-7 at $\alpha_{w,l} = 0$. It is Brill and Mukherjee's Eq. 3.17 (1999), found after the ruling. *Alternatives:*
   - **the continuous phase**, a smooth step from $\sigma_{go}$ to $\sigma_{gw}$ at an inversion fraction $\lambda_\text{inv}$: the open source's rule (Sarica and Zhang 2006), but $\lambda_\text{inv}$ has no source in hand (an inversion correlation would bring a dependence on the viscosity ratio), and a step needs a width. Measured with a stand-in $\lambda_\text{inv} = 0.5$ and a logistic width of 0.02 (`phase`): it keeps the gas–oil tension wherever the oil is continuous, so it loses none of the samples with a water–liquid ratio below 0.5, where the proposal loses 14, and finds 12 more operating points of 992 (it loses 1.6% of the samples, against 2.9%, weighted by class; Measurements). Those 14 are wells near loading in today's model, three of them black oils whose tension rises by only 30% to 43% at the well's median grid point. The rules differ most where $0.3 < \lambda_w < 0.7$, 8% to 27% of the grid points by class. The proposal is preferred for its consistency with PVT-MIX-6 and PVT-MIX-8 and for having no parameter without a source; the continuous phase is the better-founded physics, and Bjarne chose the proposal (Rulings, item 1);
   - **the water–liquid ratio at standard conditions**, $\alpha_{w,l}$: rejected, as for PVT-MIX-6 and PVT-MIX-8 (issue #8), since it weights the water too much where the oil swells;
   - **a spreading film**, $\min(\sigma_{gw}, \sigma_{go} + \sigma_{ow})$ where the water is continuous: needs an oil–water tension correlation, and the film's thickness decides whether the gas sees it. Out of scope.
2. **The gas–water tension.** *Proposed:* a constant, $\sigma_{gw} = 0.055$ N/m. At the 48,627 grid points of the measurement where $\lambda_w > 0.5$ (506 wells; 14 to 434 bar and 295 to 420 K, 5th to 95th percentiles), the measured tension interpolated there is 40.8 / 54.2 / 66 mN/m (5th / 50th / 95th percentiles), and the constant is 0.83 to 1.35 times it (5th to 95th): $v_{gc}$ and $v_{\infty b}$ within −4.5% and +7.8% of their values at the measured tension. *Alternatives:*
   - **the Hough–Beggs fits** of the issue's option 2, $\sigma_w(74\ \text{°F}) = 75 - 1.108\thinspace p^{0.349}$ and $\sigma_w(280\ \text{°F}) = 53 - 0.1048\thinspace p^{0.637}$ (dyn/cm, $p$ in psia), linear in $T$ between and held outside, as IHS's Harmony documentation gives them (credited there to Baker and Swerdloff, Hough and Beggs). They agree with the measurements at low pressure, but the 280 °F fit falls far below them at high pressure: 9.2 mN/m against 38.7 measured at 423 K and 898 bar, 22.7 against 41.9 at 373 K and 828 bar. At the sampled states they are 0.75 to 1.03 times the measured tension (5th to 95th) and 0.32 at the least. Hough, Rzasa and Wood's data reach 15,000 psia (Liu et al. 2016, Table 1), so the fault is not an extrapolation. It lies in the data as well as the fit's form. As Katz et al. plotted the data, the 280 °F methane curve falls to about 20.5 dyn/cm near 5000 psia (345 bar) and rises to about 24 at 10,000 psia (Brill and Mukherjee 1999, Fig. B-21, read from the figure), where Kashefi et al.'s measurements, interpolated at 411 K, give 40.5 and 39.6 mN/m; the fit, monotone in $p$, gives 29.2 and 16.0. Brill and Mukherjee interpolate linearly between the 74 °F and 280 °F curves, the fits' rule in $T$, and call the data's treatment of salinity and gas composition "highly questionable" (§B.4.5). Rejected. The issue's 0.055 N/m was called the mid-range of these fits over 10 to 400 bar and 300 to 420 K; that mid-range is 0.0475 N/m (`points`). The value stands on the measurements instead;
   - **pure water's tension**, IAPWS R1-76(2014), a function of $T$ alone: 1.06 to 1.35 times the measured (5th to 95th), since it has no pressure effect;
   - **a $(p, T)$ correlation** of hydrocarbon–water tension in the density difference and the reduced temperature: Firoozabadi and Ramey (1988), fitted to pure hydrocarbons from methane to n-dodecane (as PetroWiki gives it), or Sutton (2009), fitted to a larger database. Sutton's paper is not in hand; if Bjarne wants a $(p, T)$ correlation, it is the one to obtain. The constant's spread, −5% to +8% in $v_{gc}$, is small beside the step from oil to water, a factor 1.4 at the median.
3. **A field, not a constant in code.** *Proposed:* `FluidModel.sigma_w`, default 0.055 N/m, validated positive and finite in `__post_init__`, as `rho_w` and `cp_w` are fields. A user with a measured tension or a brine sets it; no sampler draws it, so no dataset schema changes. *Alternative:* a module constant, which a calibration or a user could not change.
4. **The name.** *Proposed:* `surface_tension_model='mixed'`, beside `'oil'` and `'liquid'`; in the Rust core `SurfaceTensionModel::Mixed`. `'liquid'` keeps its meaning, v1.0.0's rule.
5. **The default and `v2.0.0`.** The `v2.0.0` configuration is pinned by `vectors/v2_rows.json` but not released (`specs/model/README.md`); changing it is Bjarne's decision.
   - *Proposed:* `'mixed'` becomes `develop`'s default and `v2.0.0`'s surface tension, before the final datasets are generated. The v2 datasets aim at realistic wells, and nearly a third of their wells are condensate or gas wells (31% of the beta2 `sol-2` wells), whose liquid is mostly water late in life; the measured loss of operating points is the loading that water's tension brings (Measurements). The change moves the generator's outcomes: about 3% of the beta2 samples that flow today, weighted by class, would have no operating point and be drawn again (SMP-105), 15% of the dry-gas ones, and a well watering out may pass the limits on redraws and be dropped (SMP-106). A pilot of the generator measures the drops against D-162's thresholds before the final run. `vectors/v2_rows.json` changes for its wells with water.
   - *Alternative:* an option only. `develop`'s default and `v2.0.0` stay PVT-MIX-7, and the datasets and the row vectors do not change.
6. **PVT tables.** A table's `sigma` column is the gas–oil tension (PVT-TAB-5) and enters PVT-MIX-11 as $\sigma_{go}$. A table cannot give $\sigma_{gw}$, the fluid's field does.

## Delta

### `specs/model/pvt/water.md`

The next free number is PVT-WAT-4 (PVT-WAT-1 to PVT-WAT-3 are defined; none is retired; no branch or worktree defines more, checked on 2026-12-09).

- **PVT-WAT-4 · Gas–water surface tension.** $\sigma_{gw} = 0.055$ J/m², the fluid's field `sigma_w`: the median of the measured methane–water tension at the sampled wells' states where water is most of the liquid (Kashefi et al. 2016, Table 3, interpolated; design choice 2), independent of $p$ and $T$. Used by PVT-MIX-11.
- **Interface, Options, Sources, Coverage:** the row and the sources; coverage "spec-only: a constant, which enters through PVT-MIX-11, which has vectors", as for PVT-WAT-1.

### `specs/model/pvt/mixture.md`

The next free number is PVT-MIX-11 (checked as above).

- **PVT-MIX-11 · Surface tension from oil and water.**

  $$\sigma = \lambda_w\sigma_{gw} + (1 - \lambda_w)\thinspace\sigma_{go}, \qquad \lambda_w = \frac{\alpha_{w,l}B_w}{B_l},$$

  with $\sigma_{go}$ the gas–oil tension of PVT-MIX-7 at $(p, T)$, $\sigma_{gw}$ of PVT-WAT-4, and $\lambda_w$ the in-situ water fraction of the liquid of PVT-MIX-6, with $B_w = 1$. At $\alpha_{w,l} = 0$ it is PVT-MIX-7 exactly; with dead oil $\lambda_w = \alpha_{w,l}$. It is Brill and Mukherjee's Eq. 3.17 (1999), a convention, not a derived law (design choice 1). Used by `develop` with `surface_tension_model='mixed'` (and its default, if ruled).
- **Interface:** `surface_tension_model` chooses PVT-MIX-5 (`'liquid'`), PVT-MIX-7 (`'oil'`) or PVT-MIX-11 (`'mixed'`).
- **Options:** a row "Surface tension from the oil and the water, by in-situ volume | PVT-MIX-11 | `develop` with `surface_tension_model='mixed'`".
- **Test vectors:** a develop table for PVT-MIX-11 (`api`, `sg_gas`, `gor`, `wlr`, `p`, `T` → `sigma`), with $\alpha_{w,l}$ = 0, 0.5 and 0.9 at the issue's point and at two more points; the table of PVT-MIX-7 pins `surface_tension_model='oil'` if the default changes. **Independent checks:** none, a mixing rule.
- **Coverage:** "PVT-MIX-11 | — | — | vectors; property: tests/test_fluid.py".

### `specs/model/validity.md`

The rows, approved with the spec, with the v2 sampler's ranges from the measurement (the table's Sampler column is `develop`'s old sampler's; these rows say so):

| Correlation | IDs | Input | Published range | Sampler | Outside | Rule |
|---|---|---|---|---|---|---|
| Constant gas–water surface tension | PVT-WAT-4 | $p$, $T$ | a constant; measured methane–water tension 30.5 to 71.6 mN/m over 298 to 473 K and up to 898 bar (Kashefi et al. 2016, Table 3; Yasuda et al. 2016) | the v2 sampler (beta2 `sol-2`, 992 samples), where $\lambda_w > 0.5$: 14 to 434 bar, 295 to 420 K (5th to 95th); up to 839 bar and 265 to 450 K | the constant is 0.83 to 1.35 times the measured tension at those states (5th to 95th) | Extrapolate |
| | | salinity | fresh water | not drawn | brine adds 1.4 to 4.1 mN/m at 5 to 10 wt% NaCl | Extrapolate |

No row for PVT-MIX-11: a mixing rule, with no range of its own.

### Other files

- `specs/model/README.md`: the configuration table's Surface tension row gains PVT-MIX-11 under "Other options in `develop`", or under `v2.0.0` if ruled; the independent-checks table's "PVT-MIX-6, PVT-MIX-7, PVT-MIX-8, PVT-MIX-10" row gains PVT-MIX-11; "PVT-WAT-1" becomes "PVT-WAT-1, PVT-WAT-4".
- `specs/model/nomenclature.md`: $\sigma$ (`surface_tension`, J/m²), the gas–liquid surface tension, which it lacks today; $\sigma_{go}$ and $\sigma_{gw}$ (`sigma_w`), the gas–oil and gas–water tensions; `surface_tension_model`.
- `specs/model/slip.md`: the Interface's sentence "$\sigma$ comes from PVT-MIX-5 (or PVT-MIX-7 in `develop`'s default)" names PVT-MIX-11 too.
- `specs/architecture.md`: the `surface_tension(p, T, rho_l)` row's options gain "oil and water by in-situ volume"; the feature map gains "Gas–water surface tension (023) | `pvt/` (`fluid.py`, `water.py`)".
- `specs/sampling.md`, if the default changes: SMP-40's `develop` default and the mapping table's `fluid` row ("the surface tension from the oil") name PVT-MIX-11.
- `CHANGELOG.md`: a model option (MINOR), and the changed default if ruled.

### Code

| Part | Python | Rust |
|---|---|---|
| the tension | `pvt/fluid.py`: `SURFACE_TENSION_MODELS` gains `'mixed'`; `FluidModel.sigma_w = 0.055`, checked in `__post_init__`; `surface_tension(p, T, rho_l)` returns PVT-MIX-11, $\lambda_w$ from `liquid_fvf(p, T)` as `liquid_viscosity` takes it; `# spec: PVT-MIX-11`, `# spec: PVT-WAT-4` | `pvt/fluid.rs`: `SurfaceTensionModel::Mixed { sigma_w }`; `surface_tension` reuses the `Oil` branch for $\sigma_{go}$ |
| the input | `solvers/rust.py` passes `sigma_w` and the model's name | `lib.rs`: `"mixed"` in `Well::new`'s `surface_tension_model`, and `sigma_w`; `_component`'s `surface_tension` takes the well's fluid as now |
| configurations | `configurations.py`: `v1_well` keeps `'liquid'`; `check` flags `'mixed'` in `v1.0.0` as it flags `'oil'` today; `v2.0.0` and `develop` as ruled (design choice 5) | – |
| tests | `tests/test_fluid.py`, `tests/test_configurations.py`, `tests/backend_cases.py`, `tests/test_spec_vectors.py` (Acceptance) | a test well with water and `Mixed` in `input.rs`'s `all()` |

**As implemented.** The Rust core holds $\sigma_{gw}$ in the variant, `SurfaceTensionModel::Mixed { sigma_w }`, not in a field `FluidInputs.sigma_w` as planned: only the `'mixed'` rule uses it, so the other rules carry no value they ignore. `Well::new` takes `sigma_w` for every rule and checks it only with `'mixed'`, as `FluidModel` checks it always. The gas–oil tension of both `'oil'` and `'mixed'` is one private function, `Fluid::oil_surface_tension`. The test wells are `w1_mixed`, W1 of `develop` with `'mixed'`, and `gas_well_mixed`, the Joule–Thomson gas well with a water–liquid ratio of 0.8.

**The second beta's datasets.** `datasets.v2.sample_case` builds a sample's fluid with `develop`'s default, now `'mixed'`. The beta2 datasets were made with `'oil'`, so their samples re-solve to the stored values only with the fluid's `surface_tension_model` set back to `'oil'`; `plans/evidence/water_surface_tension.py` sets it for its base and its twins.

PVT-MIX-11 is symbolic-friendly: $\lambda_w$ is a quotient of the state's $B_l(p, T)$, which is at least $\alpha_{w,l}$, and there is no branch. No smoothing is needed.

## Off in the `v1.0.0` configuration

`v1_fluid` sets `surface_tension_model='liquid'` (PVT-MIX-5), and `configurations.check(wp, 'v1.0.0')` flags any other model. Nothing changes there: the row vectors of `vectors/v1_rows.json`, both verifier reports and every develop vector of the existing IDs stay as they are, since no existing option's expression changes.

## Measurements

`plans/evidence/water_surface_tension.py`, on `develop` at `8bf5203` (the Rust core current with it), 2026-12-09; four processes, 276 s. `run` takes 200 wells of each fluid class of the beta2 `sol-2` dataset and the 192 dry-gas wells, one random sample each (seed 0): 992 samples, re-solved from the dataset's rows (`manywells.datasets.v2.sample_case`). The sample over-weights the gas wells, since the dataset's wells are 54.5% black oil, 15.0% volatile oil, 14.5% condensate, 14.1% wet gas and 1.9% dry gas; `report OUT DATASET` weights the shares that span the classes by them. The beta2 datasets are generated by ManyWells and kept outside the repo.

**The method.** No model code is changed. The core solves the tensions through a PVT table's `sigma` column, which PVT-MIX-7 returns as it stands (PVT-TAB-5): each well's fluid as a table on a fine grid (a black oil tabulated, 84 pressures by 24 temperatures; a table fluid's own table), with the column set at the nodes to PVT-MIX-7's (`twin`), the proposal's (`blend`), the continuous phase's (`phase`) and the proposal with the Hough–Beggs fits (`pt`). The base re-solve equals the stored samples to the bit, and `twin` moves PBH from the base by $5\cdot10^{-5}$ bar at the median and 0.041 bar at the most, so the twin's table changes nothing that matters.

**Along the wells** (base's operating points, 100,192 grid points; 5th / 50th / 95th percentiles):

| Class | $\lambda_w$ | points with $\lambda_w > 0.5$ | with $0.3 < \lambda_w < 0.7$ | $\sigma_{go}$ (mN/m) | $\sigma$ ratio, proposed / today | $v_{gc}$ ratio |
|---|---|---|---|---|---|---|
| black oil | 0 / 0.28 / 0.90 | 39% | 22% | 1.3 / 6.1 / 21.9 | 1 / 2.3 / 22 | 1 / 1.23 / 2.17 |
| volatile oil | 0 / 0.20 / 0.87 | 32% | 27% | 0.019 / 2.9 / 12.3 | 1 / 4.0 / 572 | 1 / 1.42 / 4.89 |
| gas condensate | 0.003 / 0.08 / 0.99 | 31% | 10% | 0.045 / 3.4 / 15.4 | 1.04 / 2.2 / 656 | 1.01 / 1.21 / 5.06 |
| wet gas | 0.03 / 0.43 / 0.99 | 47% | 25% | 0.48 / 3.4 / 18.6 | 1.31 / 4.9 / 72 | 1.07 / 1.49 / 2.91 |
| dry gas | 0.57 / 0.95 / 1 | 96% | 8% | 0.59 / 4.5 / 20.3 | 2.5 / 11 / 82 | 1.26 / 1.83 / 3.01 |
| all, unweighted | 0 / 0.45 / 1.00 | 49% | 18% | 0.16 / 4.1 / 18.7 | 1 / 4.2 / 123 | 1 / 1.43 / 3.33 |

Weighted by the dataset's classes, $\lambda_w > 0.5$ at 38.8% of the grid points.

**Solved again** (Rust core):

| Variant | Operating points | Lost (from `twin`) | Lost, weighted by class | Lost by class | Gained |
|---|---|---|---|---|---|
| `twin` (today) | 992 | – | – | – | – |
| `blend` (proposed) | 941 | 51 (5.1%) | 2.9% | dry gas 29, wet gas 11, black oil 5, condensate 4, volatile oil 2 | 0 |
| `phase` | 953 | 39 (3.9%) | 1.6% | dry gas 29, wet gas 4, black oil 3, condensate 2, volatile oil 1 | 0 |
| `pt` | 940 | 52 (5.2%) | 2.7% | dry gas 29, wet gas 13, black oil 4, condensate 4, volatile oil 2 | 0 |

The lost samples are watery: their water–liquid ratio is 0.09 / 0.88 / 1.00 (5th / 50th / 95th) with `blend`. In the 941 samples that `blend` solves, PBH changes by $5\cdot10^{-5}$ bar at the median and by 2.3 bar at the 95th percentile of $\lvert\Delta\text{PBH}\rvert$; by more than 1 bar in 79 samples and more than 10 bar in 19, the largest 148 bar in a dry-gas well whose operating point moves from 166 to 314 bar. The reservoir inflow (a mass rate) falls by 3.8% at the 5th percentile, and by 88% at the most, in a volatile oil. The wellhead's regime changes in 39 samples, 19 of them from annular to slug and 7 from churn to slug. The median solve takes the same time, 0.14 s. The gas–water tension's form matters little: 50 of the samples that `blend` and `pt` lose are the same. The rule matters more: `phase` loses no sample whose water–liquid ratio is below 0.5, `blend` 14 (4 below 0.2), and 2 of `phase`'s 39 are not among `blend`'s.

**The lost samples have no root.** `probe` solves the root sets of `twin` and `blend` for the first 10 samples that `blend` loses (7 dry gas, 2 wet gas, 1 condensate), on both backends. In each, today's tension gives the Rust core a stable root and an unstable one 3 to 21 bar above it, a well near the fold at which it loads up; with the water's tension, neither backend finds any root. The fold has moved past the well's operating conditions: the well loads up, as a water-producing gas well does at a higher rate than a condensate well, and the core misses nothing. (In 3 of the 10, the CasADi backend finds only the unstable root of `twin`; that is the CasADi root search near a fold, with today's tension, and outside this feature.)

**The implementation, measured.** The script was run again on the branch at `a2ec457`, with `'mixed'` implemented, on the same 992 samples (387 s on four processes, beside other runs). Base sets the fluid's `surface_tension_model` to `'oil'`, as the beta was made, and re-solves to the stored PBH exactly. A sixth variant, `impl`, solves the well with `'mixed'` itself, without a table:

- `impl` finds 941 operating points and loses the same 51 as `blend`: 2.9% weighted by class; by class, black oil 2.5%, volatile oil 1.0%, condensate 2.0%, wet gas 5.5% and dry gas 15.1%. It gains none.
- `impl` and `blend` find an operating point in the same 992 samples. Their PBH differ by $6\cdot10^{-5}$ bar at the median and 0.085 bar at most, the size of the table's own interpolation (`twin` against base: $5\cdot10^{-5}$ bar and 0.041 bar).
- A solve takes 0.176 s at the median with `impl` and 0.170 s with base.

On the comparison set's groups that feature 023 touches, `develop` (whose default it changes), `develop+oil surface tension` and `develop+gas well`, 60 wells each, the two backends find the same 217 roots with the same labels, and their rows differ by $8.5\cdot10^{-13}$ at most (`scripts/verification/compare_backends.py`). The CasADi search misses no root there.

Two slow tests of `tests/test_model_properties.py` failed on the CasADi backend with `'mixed'`, and pin `'oil'`:

- **The loaded gas well with lift gas** (`test_lift_gas_unloads_a_gas_well`). At $p_r = 40$ bar with 0.2 kg/s of lift gas, the model has a stable root at 20.81 bar, the same as with `'oil'`, and an unstable one at 27.42 bar (32.88 with `'oil'`). The core finds both. Every start of the CasADi search reaches the unstable root, so it misses the operating point; with `'oil'`, one start of seven reaches the stable root. This is the CasADi search's known incompleteness (`plans/backlog.md`, 2.9), not a defect of the rule.
- **The well with a valve at half the depth** (`test_spot_checks`). Ipopt stops at a root whose gas rates match the fluid's phase rates to $7.8\cdot10^{-6}$ relative, outside the test's $10^{-6}$; with `'oil'` they match to $2\cdot10^{-13}$, and the core's root to $3\cdot10^{-16}$ either way. Ipopt ends within its own tolerance on the scaled rows, which the new tension rescales a little.

**Findings.**

- The issue's "mid-range of option 2's fits" is 0.0475 N/m, not 0.055; the value 0.055 stands on the measured tension instead (design choice 2).
- The Hough–Beggs fits, as IHS gives them, fall to a third of the measured gas–water tension above 600 bar at 373 to 423 K, inside the pressure range of the data they were fitted to.
- PVT-MIX-7's gas–oil tension reaches 0.02 mN/m at the 5th percentile of the volatile oils and 0.045 mN/m of the condensates: their $R_{so}$ lies far above the 208 Sm³/Sm³ to which Abdul-Majeed and Abu Al-Soof fitted their live-oil correction (`validity.md`, PVT-OIL-12, whose Sampler column predates the v2 sampler). That is where the proposal changes the tension most, by a factor of several hundred. It is a finding about PVT-MIX-7, logged as `plans/backlog.md`, §1.15, outside this feature: a light oil's or a condensate's tension needs a correlation for it, such as a parachor, or a table's `sigma` column.

## Acceptance

1. **The `v1.0.0` configuration** is unchanged: the row vectors, and both verifier candidates pass (`AGENTS.md`, The verifier).
2. **Vectors.** A develop table for PVT-MIX-11 from `specs/tools/make_develop_vectors.py`, checked in both backends by `tests/test_spec_vectors.py` (`RUST_ADAPTERS`). If the default changes, PVT-MIX-7's table pins `'oil'`, and its values do not change; `vectors/v2_rows.json` is regenerated, its wells with water changing and its dry wells not.
3. **`tests/test_fluid.py`.** At $\alpha_{w,l} = 0$ `'mixed'` equals `'oil'` exactly; it rises with $\alpha_{w,l}$ wherever $\sigma_{go} < \sigma_{gw}$; with dead oil it is $\alpha_{w,l}\sigma_{gw} + (1 - \alpha_{w,l})\sigma_{go}$; it equals $\sigma_{gw}$ in the limit $\alpha_{w,l} \to 1$; it evaluates on CasADi symbols to the float value; `sigma_w` refuses a value that is not positive and finite.
4. **`tests/test_configurations.py`.** `'mixed'` fails `v1.0.0`; `v2.0.0` and `develop` as ruled.
5. **The backend comparison** (`tests/backend_cases.py`): feature `023` in `FEATURES` and `features()`; overlays `mixed surface tension` (with water) and, if the default changes, `oil surface tension` for `develop`; matrix entries; comparison-set groups. The rows agree at the same states in every configuration.
6. **The Rust core.** `cargo test --no-default-features`, with a test well with water and `Mixed` in `input.rs`'s `all()`, so that the march's assumption checks run on it; `tests/test_rust_backend.py`.
7. **The measurement again, through the option.** `water_surface_tension.py` gains a variant with `surface_tension_model='mixed'` itself, on both backends: it finds the operating points of `blend` within the table's interpolation, and the backends agree. `scripts/verification/compare_backends.py` on the new groups.
8. **If the default changes:** a pilot of the generator (`sol-2` and `nsol-2`) against D-162's thresholds, before the final run.
9. **The suites and lint:** the full test suite, `uv run ruff check`, `uv run ruff format --check`.

No solver routine or path is added, so principle 7 asks for no timing beyond the median solve time above.

## Sign-off (Bjarne, 2026-12-09)

On the implemented feature:

- **The default and `v2.0.0`.** `'mixed'` becomes `develop`'s default and `v2.0.0`'s surface tension when the branch is merged, with `vectors/v2_rows.json` regenerated; the second beta's datasets re-solve to their stored values with `'oil'` (Code, As implemented). The pilot of the generator (Acceptance, item 8) runs from `develop` after the new slip model is implemented, not from this branch before the merge. Signed off.
- **The spec text.** PVT-WAT-4's rows and note 13 in `specs/model/validity.md`; PVT-MIX-11's citation of Brill and Mukherjee (1999, Eq. 3.17), and the corrected reason for rejecting the Hough–Beggs fits (design choice 2); the Rust core's gas–water tension in `SurfaceTensionModel::Mixed { sigma_w }` rather than in `FluidInputs` (Code, As implemented). Signed off.
- **The two CasADi property tests** that pin `'oil'` (Measurements, The implementation, measured): the missed stable root of the loaded gas well with lift gas, logged in `plans/backlog.md` §2.9, and Ipopt's root in the valve well. The pins stay. Signed off.
- **Acceptance, item 7**, as measured: the 992 samples re-solved with `'mixed'` on the Rust core, and the backends compared on 180 wells of the comparison set rather than on the 992 samples. Signed off.

## Out of scope

- **The oil–water interfacial tension** and a spreading film (design choice 1).
- **A $(p, T)$ gas–water tension** (Sutton 2009, or a fit to Kashefi et al.'s data): a later option if calibration or a user needs it.
- **Salinity:** within the constant's spread (Validity).
- **The gas–oil tension of light oils and condensates** (Findings).
- **A calibration parameter on the tension**, and PVT-MIX-5, `'liquid'`, which stays v1.0.0's rule.

## Open questions

- **A source for volume weighting.** Resolved on 2026-12-09: Brill and Mukherjee (1999, §3.3.3, Eq. 3.17) give the rule with the in-situ fractions, and `pvt/mixture.md` cites it (The physics).
- **A note for the beta datasets' users,** that the final datasets' gas wells with water load up earlier than the betas' (Rulings, item 4); to be settled with the pilot.

## Sources

- Kashefi, K., Pereira, L. M. C., Chapoy, A., Burgass, R. and Tohidi, B. (2016), "Measurement and modelling of interfacial tension in methane/water and methane/brine systems at reservoir conditions", *Fluid Phase Equilibria* 409, 301–311: Table 3 and §4.2, from the accepted manuscript in Heriot-Watt University's repository and NIST TRC's ThermoML archive.
- Yasuda, K., Mori, Y. H. and Ohmura, R. (2016), "Interfacial tension measurements in water–methane system at temperatures from 278.15 K to 298.15 K and pressures up to 10 MPa", *Fluid Phase Equilibria* 413, 170–175: the values as NIST TRC's ThermoML archive gives them; the paper is not in hand.
- IAPWS (2014), *Revised Release on the Surface Tension of Ordinary Water Substance*, IAPWS R1-76(2014).
- Sarica, C. and Zhang, H.-Q. (2006), *Development of Next Generation Multiphase Pipe Flow Prediction Tools*, semi-annual technical report, December 2005 to May 2006, U.S. DOE award DE-FC26-03NT15403, OSTI 890704: p. 27, "Physical Properties of Liquid Mixture".
- Golkari, A., Riazi, M. and Avazpour, L. (2018), *Iranian Journal of Oil and Gas Science and Technology* 7(2), 64–78: Eq. 1, the spreading coefficient, after Rowlinson, J. S. and Widom, B. (1982), *Molecular theory of capillarity*, Oxford University Press (not in hand).
- IHS (2020), *Harmony 2016v3*, documentation, "Pressure loss calculations" (revised 24 February 2020): the gas–water fits and their interpolation in temperature.
- Hough, E. W., Rzasa, M. J. and Wood, B. B. (1951), "Interfacial tensions at reservoir pressures and temperatures; apparatus and the water–methane system", *Trans. AIME* 192, 57–60: not in hand; its range from Liu, Y., Li, H. A. and Okuno, R. (2016), *Industrial & Engineering Chemistry Research* 55, 12358–12375, Table 1.
- Firoozabadi, A. and Ramey, H. J. (1988), "Surface tension of water–hydrocarbon systems at reservoir conditions", *Journal of Canadian Petroleum Technology* 27(3), 41–48, as PetroWiki's "Interfacial tension" gives it; Sutton, R. P. (2009), "An improved model for water–hydrocarbon surface tension at reservoir conditions", SPE 124968: not in hand.
- Turner, R. G., Hubbard, M. G. and Dukler, A. E. (1969), "Analysis and prediction of minimum flow rate for the continuous removal of liquids from gas wells", *Journal of Petroleum Technology* 21, 1475–1482: not in hand.
- Brill, J. P. and Mukherjee, H. (1999), *Multiphase flow in wells*, SPE Monograph 17: §3.3.3, pp. 21–22, Eqs. 3.9 and 3.16 to 3.18, oil and water mixed by in-situ volume without slip; §B.4.5 and Fig. B-21, pp. 113–114, the gas–water tension after Hocott, Hough et al. and Katz et al.
- Abdul-Majeed, G. H. and Abu Al-Soof, N. B. (2000), "Estimation of gas–oil surface tension", *Journal of Petroleum Science and Engineering* 27, 197–200 (PVT-OIL-3, PVT-OIL-12).

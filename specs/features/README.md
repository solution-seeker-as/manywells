# Feature specs

One file per model feature, `NNN-<name>.md` (constitution, principle 4). A new feature's spec is approved by Bjarne before the implementation starts; it states the motivation, the delta to `specs/model/` with the new equation IDs, how the option is switched off in the `v1.0.0` configuration, the acceptance checks, and what is out of scope. `specs/model/` always shows the current model; the feature specs are the change record.

Specs 001 to 013 were written after the fact in Step 7 of `plans/manywells-v2-plan.md`, for the changes `develop` made after v1.0.0 (`plans/develop_model_changes.md`, numbered as there). Bjarne signed them off on 2026-10-29. Spec 014 is Step 8's pilot, the Rust core, a backend rather than a model feature; spec 015 is Step 9's port of the rest of `develop`'s model to it. Spec 016 is Step 10's new equation, the first feature specified and approved before its implementation. Spec 017 is the calibration of `plans/calibration-plan.md`, which adds a spec of its own (`specs/calibration.md`) rather than a model option. Spec 018 was approved before its implementation, which came in phases: the interface first, then the tables in each backend. Spec 019, the five-regime slip model, was approved before its implementation and implemented on the branch `five-flow-regimes`, and signed off. Spec 020, a scale on the slip law's profile parameter that a calibration can free, was approved before its implementation and implemented on the branch `profile-scale`, and signed off. Spec 022, Forchheimer's gas inflow, was approved before its implementation (Bjarne, 2026-11-05) and is implemented on the branch `feature/022-gas-rate-inflow`. Spec 023, the gas–water surface tension (issue #61), was approved before its implementation (Bjarne, 2026-12-09), implemented on the branch `feature/023-water-surface-tension` and signed off the same day. Spec 024, Hasan et al.'s blends and a large-pipe factor on the Taylor-bubble rise velocity, was implemented at Bjarne's request on 2026-12-09 on the branch `feature/024-slip-blends`, with a pilot of the generator, for his sign-off. Spec 025, the downhole gauge's measured depth in calibration (issue #58), changes `specs/calibration.md` rather than the model; it was implemented on the branch `calibration/pbh-gauge-depth` on 2026-12-10, for his sign-off.

| Spec | Feature | Spec files |
|---|---|---|
| [001](001-deviated-wells.md) | Deviated and L-shaped wells | geometry, balances, discretization, thermal |
| [002](002-slip-inclination.md) | Inclination in the slip model | slip |
| [003](003-surface-tension.md) | Surface tension from the fluid model | pvt/mixture, pvt/oil |
| [004](004-friction.md) | Friction from roughness and viscosity | friction, pvt/* |
| [005](005-fluid-model.md) | Unified fluid model | pvt/*, nomenclature |
| [006](006-real-gas.md) | Real gas | pvt/gas |
| [007](007-black-oil.md) | Black oil | pvt/oil, pvt/mixture |
| [008](008-dissolved-gas.md) | Gas dissolving into oil | balances, discretization, pvt/oil |
| [009](009-energy-balance.md) | Frictional heating and a gravity term | balances, thermal, discretization |
| [010](010-lift-gas-temperature.md) | Lift-gas temperature | thermal |
| [011](011-fixed-liquid-rate.md) | Inflow returns the liquid rate; fixed liquid rate | inflow |
| [012](012-root-search.md) | Root set, stability label and operating point in the simulator | solution (informative) |
| [013](013-components-and-api.md) | Components, frozen inputs, configurations and the API | README, architecture |
| [014](014-rust-solver.md) | The Rust core in the v1.0.0 configuration (Step 8) | none (architecture) |
| [015](015-rust-develop-model.md) | `develop`'s model in the Rust core (Step 9) | none (architecture) |
| [016](016-joule-thomson.md) | The Dranchuk–Abou-Kassem gas law and Joule–Thomson cooling (Step 10) | pvt/gas, thermal, balances, discretization, nomenclature, README, architecture |
| [017](017-calibration.md) | Calibration to a well's production data (`plans/calibration-plan.md`) | none (`specs/calibration.md`, architecture) |
| [018](018-pvt-tables.md) | PVT tables, and one interface for every PVT model | pvt/table (new), pvt/*, discretization, nomenclature, README, architecture, constitution |
| [019](019-five-flow-regimes.md) | Five flow regimes after Hasan et al. (2010), from their hierarchy's rules | slip, solution, README, nomenclature, architecture, goals |
| [020](020-profile-scale.md) | A scale on the profile parameter, free in calibration | slip, nomenclature, README, architecture (and `specs/calibration.md`, CAL-5 and CAL-6) |
| [021](021-lift-gas-injection-depth.md) | The lift gas's injection depth | inflow, thermal, discretization, balances, nomenclature, README, architecture |
| [022](022-gas-rate-inflow.md) | A gas-rate inflow for gas wells | inflow, solution, validity, README, nomenclature, architecture |
| [023](023-water-surface-tension.md) | The gas–water surface tension (issue #61) | pvt/mixture, pvt/water, pvt/oil, validity, slip, README, nomenclature, architecture, `specs/sampling.md` |
| [024](024-slip-blends.md) | Hasan et al.'s blends, and a large-pipe Taylor-bubble velocity | slip, validity, README, nomenclature, architecture, `specs/sampling.md` |
| [025](025-pbh-gauge-depth.md) | PBH at the downhole gauge's measured depth, in calibration (issue #58) | none (`specs/calibration.md`, CAL-2, CAL-8, CAL-13, CAL-14) |

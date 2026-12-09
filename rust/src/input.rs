// Copyright (C) 2024 Solution Seeker AS
// Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
// Commercial use requires a license from Solution Seeker AS.
//
// Created 01 October 2026

//! The core's inputs: a well, built once from the Python dataclasses (src/manywells/solvers/rust.py), and an
//! operating point. Validation stays in the dataclasses; the core checks what it needs to run, and the refusals of
//! specs/model/validity.md again, so that a well built from the core's parameters directly is refused as the
//! dataclasses refuse it.

use crate::choke::Choke;
use crate::friction::{Friction, MAX_RELATIVE_ROUGHNESS};
use crate::geometry::Geometry;
use crate::inflow::Inflow;
use crate::pvt::fluid::{Fluid, Pvt};
use crate::pvt::oil::API_RANGE;
use crate::slip::Slip;
use crate::thermal::Thermal;

/// A well: one part per model part, as WellProperties, and the grid point at which the lift gas enters
#[derive(Clone, Debug)]
pub struct WellSpec {
    pub geometry: Geometry,
    pub fluid: Fluid,
    pub friction: Friction,
    pub thermal: Thermal,
    pub slip: Slip,
    pub inflow: Inflow,
    pub choke: Choke,
    /// The injection point k of INF-9, 0 (the bottomhole) to N: WellProperties.injection_point
    pub injection_point: usize,
}

impl WellSpec {
    pub fn check(&self) -> Result<(), String> {
        if self.injection_point > self.n_cells() {
            return Err(format!("the injection point must be a grid point, 0 to {}, got {}", self.n_cells(),
                               self.injection_point));
        }
        if !(self.fluid.f_g > 0.0 && self.fluid.f_g < 1.0) {
            return Err("the gas mass fraction must be in (0, 1)".into());
        }
        // Forchheimer's coefficients, as Forchheimer.__post_init__; the gas inflow's f_g > 0 is checked above (INF-11)
        self.inflow.check()?;
        // SLIP-18: a negative scale would take C_0 below 1, and the void fraction's bracket on [0, 1] with it
        if !(self.slip.profile_scale.is_finite() && self.slip.profile_scale >= 0.0) {
            return Err(format!("the profile scale must be finite and non-negative, got {}", self.slip.profile_scale));
        }
        // specs/model/validity.md, notes 2 and 3, as BlackOil and WellProperties
        let (low, high) = API_RANGE;
        if matches!(self.fluid.pvt, Pvt::BlackOil { .. }) && !(self.fluid.api >= low && self.fluid.api <= high) {
            return Err(format!("the black oil takes API gravities from {low} to {high}, got {}", self.fluid.api));
        }
        if let Friction::Roughness { roughness, .. } = self.friction {
            if !(roughness <= MAX_RELATIVE_ROUGHNESS * self.geometry.d) {
                return Err(format!("the relative roughness {} (roughness {roughness} m, D = {} m) exceeds {}",
                                   roughness / self.geometry.d, self.geometry.d, MAX_RELATIVE_ROUGHNESS));
            }
        }
        Ok(())
    }

    /// Cross-section (m²)
    pub fn a(&self) -> f64 {
        self.geometry.a()
    }

    pub fn n_cells(&self) -> usize {
        self.geometry.n_cells()
    }

    /// Number of state values, 7 (N + 1)
    pub fn n_x(&self) -> usize {
        crate::discretization::DIM_X * (self.n_cells() + 1)
    }
}

/// The operating point: the boundary conditions and the controls, the parameters of the Python system
/// (discretization.PARAMS) in their order
#[derive(Clone, Copy, Debug)]
pub struct OperatingPoint {
    pub p_r: f64,  // Reservoir pressure (bar)
    pub p_s: f64,  // Separator pressure (bar)
    pub t_r: f64,  // Reservoir temperature (K)
    pub t_s: f64,  // Ambient temperature at the wellhead (K)
    pub t_lg: f64, // Lift gas temperature (K) at the injection point
    pub u: f64,    // Choke position in [0, 1]
    pub w_lg: f64, // Lift gas rate (kg/s), injected at the well's injection point (INF-9)
}

impl OperatingPoint {
    pub fn check(&self) -> Result<(), String> {
        if ![self.p_r, self.p_s, self.t_r, self.t_s, self.t_lg, self.u, self.w_lg].iter().all(|v| v.is_finite()) {
            return Err(format!("the operating point must be finite: {self:?}"));
        }
        if !(self.p_s > 0.0 && self.p_r > self.p_s) {
            return Err(format!("the reservoir pressure ({}) must exceed the separator pressure ({}) > 0", self.p_r,
                               self.p_s));
        }
        Ok(())
    }
}

/// Wells for the tests: W1 of specs/model/vectors/v1_rows.json (Vogel inflow, Simpson choke, sigmoid profile, lift
/// gas) and W2 (productivity index, Bernoulli choke, linear profile, choked at its root), on n cells
#[cfg(test)]
pub mod test_wells {
    use super::*;
    use crate::choke::{ChokeModel, Profile};
    use crate::geometry::tests::{survey, vertical};
    use crate::pvt::fluid::{FluidInputs, SurfaceTensionModel, ZFactorModel};
    use crate::pvt::table::Table;
    use crate::pvt::water::SIGMA_W;
    use crate::units::{P_REF, T_REF};
    use std::sync::Arc;

    /// A fluid in the v1.0.0 configuration from v1.0.0's parameters, as configurations.v1_fluid: dead oil of the
    /// liquid's density and heat capacity, and the gas-oil ratio that gives the gas mass fraction f_g
    pub fn v1_fluid(rho_l: f64, r_s: f64, cp_g: f64, cp_l: f64, f_g: f64) -> Fluid {
        let rho_g = P_REF / (r_s * T_REF);
        let gor = f_g * rho_l / ((1.0 - f_g) * rho_g);
        Fluid::new(FluidInputs { rho_o: rho_l, rho_g, rho_w: 999.1, gor, wlr: 0.0, cp_g, cp_o: cp_l, cp_w: 4184.0,
                                 ideal_gas: true, z_factor: ZFactorModel::Papay, black_oil: false, p_sep: P_REF / 1e5, t_sep: T_REF, p_bubble: None,
                                 surface_tension: SurfaceTensionModel::Liquid, table: None })
    }

    pub fn w1(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let spec = WellSpec {
            geometry: vertical(2500.0, n_cells, 0.127),
            fluid: v1_fluid(900.0, 420.0, 2225.0, 3000.0, 0.15),
            friction: Friction::FixedFactor { f_d: 0.03 },
            thermal: Thermal { h: 25.0, frictional_heating: false, gravity_term: false, lift_gas_mixing: false, joule_thomson: false },
            slip: Slip::fitted(),
            inflow: Inflow::Vogel { w_l_max: 80.0 },
            choke: Choke::new(ChokeModel::Simpson, 0.0015201224372924933, Profile::Sigmoid),
            injection_point: 0,
        };
        (spec, OperatingPoint { p_r: 249.2, p_s: 30.0, t_r: 363.15, t_s: 277.15, t_lg: 363.15, u: 0.6, w_lg: 0.8 })
    }

    pub fn w2(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let spec = WellSpec {
            geometry: vertical(1800.0, n_cells, 0.1524),
            fluid: v1_fluid(820.0, 500.0, 2225.0, 2200.0, 0.4),
            friction: Friction::FixedFactor { f_d: 0.05 },
            thermal: Thermal { h: 15.0, frictional_heating: false, gravity_term: false, lift_gas_mixing: false, joule_thomson: false },
            slip: Slip::fitted(),
            inflow: Inflow::ProductivityIndex { k_l: 0.6 },
            choke: Choke::new(ChokeModel::Bernoulli, 0.001824146924750992, Profile::Linear),
            injection_point: 0,
        };
        (spec, OperatingPoint { p_r: 150.0, p_s: 20.0, t_r: 345.0, t_s: 277.15, t_lg: 345.0, u: 0.8, w_lg: 0.0 })
    }

    /// W1 with frictional heating and the gravity term (009), so that the energy row depends on the pressure
    pub fn w1_thermal(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1(n_cells);
        spec.thermal = Thermal { h: 25.0, frictional_heating: true, gravity_term: true, lift_gas_mixing: false, joule_thomson: false };
        (spec, op)
    }

    /// W1 with the energy terms, deviated: vertical to 750 m, then 45° to the same depth (001, 002, 009)
    pub fn w1_deviated(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1_thermal(n_cells);
        let md = 750.0 + 1750.0 * std::f64::consts::SQRT_2;
        spec.geometry = survey(&[0.0, 750.0, md], &[0.0, 750.0, 2500.0], n_cells, 0.127);
        (spec, op)
    }

    /// W2, L-shaped: vertical to 1800 m, then 600 m horizontal (001, 002)
    pub fn w2_l_shaped(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w2(n_cells);
        spec.geometry = survey(&[0.0, 1800.0, 2400.0], &[0.0, 1800.0, 1800.0], n_cells, 0.1524);
        (spec, op)
    }

    /// W1 deviated with the energy terms, and a real gas (006)
    pub fn w1_real_gas(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1_deviated(n_cells);
        spec.fluid = Fluid::new(FluidInputs { ideal_gas: false, ..spec.fluid.inputs.clone() });
        (spec, op)
    }

    /// W1 deviated with the energy terms, a real gas, and black oil of API 25.7 with water and dissolved gas
    /// (007, 008)
    pub fn w1_black_oil(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1_real_gas(n_cells);
        spec.fluid = Fluid::new(FluidInputs { black_oil: true, wlr: 0.3, surface_tension: SurfaceTensionModel::Oil,
                                              ..spec.fluid.inputs.clone() });
        (spec, op)
    }

    /// W1 with develop's model and the surface tension of oil and water mixed by in-situ volume (023)
    pub fn w1_mixed(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1_develop(n_cells);
        spec.fluid = Fluid::new(FluidInputs { surface_tension: SurfaceTensionModel::Mixed { sigma_w: SIGMA_W },
                                              ..spec.fluid.inputs.clone() });
        (spec, op)
    }

    /// W2 L-shaped with black oil of API 35 capped at a bubble point of 80 bar
    pub fn w2_bubble_point(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w2_l_shaped(n_cells);
        let rho_o = 141.5 * 999.1 / (35.0 + 131.5);
        spec.fluid = Fluid::new(FluidInputs { black_oil: true, rho_o, p_bubble: Some(80.0),
                                              ..spec.fluid.inputs.clone() });
        (spec, op)
    }

    /// W1 deviated with develop's model: black oil, real gas, oil surface tension, the energy terms, and friction
    /// from roughness by Chen's correlation (004)
    pub fn w1_develop(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1_black_oil(n_cells);
        spec.friction = Friction::Roughness { roughness: 4.5e-5, correlation: crate::friction::Correlation::Chen };
        (spec, op)
    }

    /// W2 L-shaped at its bubble point, with friction from roughness by Haaland's correlation
    pub fn w2_haaland(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w2_bubble_point(n_cells);
        spec.friction = Friction::Roughness { roughness: 1.5e-5, correlation: crate::friction::Correlation::Haaland };
        (spec, op)
    }

    /// W1 with develop's model and its lift gas (0.8 kg/s) injected at 300 K, mixing with the inflow (010)
    pub fn w1_cold_lift_gas(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, mut op) = w1_develop(n_cells);
        spec.thermal.lift_gas_mixing = true;
        op.t_lg = 300.0;
        (spec, op)
    }

    /// W2 L-shaped at its bubble point with Haaland friction, at a fixed liquid rate of 25 kg/s (011)
    pub fn w2_fixed_rate(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w2_haaland(n_cells);
        spec.inflow = Inflow::FixedRate { w_l: 25.0 };
        (spec, op)
    }

    /// W1 with develop's model, the DAK gas law and Joule-Thomson cooling (016)
    pub fn w1_joule_thomson(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1_develop(n_cells);
        spec.fluid = Fluid::new(FluidInputs { z_factor: ZFactorModel::Dak, ..spec.fluid.inputs.clone() });
        spec.thermal.joule_thomson = true;
        (spec, op)
    }

    /// W2 L-shaped at its bubble point with Haaland friction, its gas real by DAK, with the energy terms and
    /// Joule-Thomson cooling: a gas mass fraction of 0.4 (016)
    pub fn w2_joule_thomson(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w2_haaland(n_cells);
        spec.fluid = Fluid::new(FluidInputs { ideal_gas: false, z_factor: ZFactorModel::Dak,
                                              ..spec.fluid.inputs.clone() });
        spec.thermal = Thermal { h: 15.0, frictional_heating: true, gravity_term: true, lift_gas_mixing: false,
                                 joule_thomson: true };
        (spec, op)
    }

    /// W1 with develop's model and Joule-Thomson cooling, and the five flow regimes (019)
    pub fn w1_five_regimes(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1_joule_thomson(n_cells);
        spec.slip = Slip::five_regimes();
        (spec, op)
    }

    /// W2 L-shaped at its bubble point with Haaland friction, a real gas by DAK, the energy terms and Joule-Thomson
    /// cooling, and the five flow regimes (019)
    pub fn w2_five_regimes(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w2_joule_thomson(n_cells);
        spec.slip = Slip::five_regimes();
        (spec, op)
    }

    /// W1 with the five flow regimes, Hasan et al.'s blends and the large-pipe factor, and the surface tension of oil
    /// and water mixed by in-situ volume (024)
    pub fn w1_slip_blends(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1_mixed(n_cells);
        spec.slip = Slip::default();
        (spec, op)
    }

    /// W2 L-shaped with the five flow regimes, Hasan et al.'s blends and the large-pipe factor (024)
    pub fn w2_slip_blends(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w2_joule_thomson(n_cells);
        spec.slip = Slip::default();
        (spec, op)
    }

    /// A table of a fluid's own R_so, B_o and Z at the nodes of a grid, pressures (bar) and temperatures (K), and
    /// optionally its oil and gas viscosities
    pub fn tabulate(fluid: &Fluid, p: &[f64], t: &[f64], viscosities: bool) -> Table {
        let column = |f: &dyn Fn(f64, f64) -> f64| -> Vec<f64> {
            t.iter().flat_map(|&t| p.iter().map(move |&p| f(p, t))).collect()
        };
        let (mu_o, mu_g) = if viscosities {
            (Some(column(&|p, t| fluid.oil_viscosity(p, t))),
             Some(column(&|p, t| fluid.gas_viscosity(p, t, fluid.gas_density(p, t)))))
        } else {
            (None, None)
        };
        Table::new(p.to_vec(), t.to_vec(), column(&|p, t| fluid.rs(p, t)), column(&|p, t| fluid.bo(p, t)),
                   column(&|p, t| fluid.z_factor(p, t)), mu_o, mu_g, None).unwrap()
    }

    /// The fluid with a table in place of its oil model and gas law
    fn with_table(fluid: &Fluid, table: Table) -> Fluid {
        Fluid::new(FluidInputs { table: Some(Arc::new(table)), ..fluid.inputs.clone() })
    }

    /// W1 with develop's model and Joule-Thomson cooling, its black oil and DAK gas as a table on 1 to 300 bar by
    /// 10 and 270 to 410 K by 10 (018)
    pub fn w1_table(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1_joule_thomson(n_cells);
        let p: Vec<f64> = std::iter::once(1.0).chain((1..=30).map(|k| 10.0 * k as f64)).collect();
        let t: Vec<f64> = (0..=14).map(|k| 270.0 + 10.0 * k as f64).collect();
        spec.fluid = with_table(&spec.fluid, tabulate(&spec.fluid, &p, &t, false));
        (spec, op)
    }

    /// W2 L-shaped at its bubble point with Haaland friction, its black oil and ideal gas as a table at its
    /// reservoir temperature alone, with the oil's and the gas's viscosities, on 1 to 160 bar by 5 (018)
    pub fn w2_table_one_temperature(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w2_haaland(n_cells);
        let p: Vec<f64> = std::iter::once(1.0).chain((1..=32).map(|k| 5.0 * k as f64)).collect();
        spec.fluid = with_table(&spec.fluid, tabulate(&spec.fluid, &p, &[op.t_r], true));
        (spec, op)
    }

    /// W1 with the five flow regimes and the profile parameter halfway to no slip (020)
    pub fn w1_profile_scale(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1_five_regimes(n_cells);
        spec.slip.profile_scale = 0.5;
        (spec, op)
    }

    /// W2 L-shaped with the fitted classifier and no slip in the profile, C_0 = 1 (020)
    pub fn w2_profile_scale(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w2_joule_thomson(n_cells);
        spec.slip = Slip { profile_scale: 0.0, ..Slip::fitted() };
        (spec, op)
    }

    /// The grid point at a share of the measured depth from the surface, on a uniform grid of n cells: a quarter of
    /// the cells above the bottomhole at three quarters of the depth
    fn point_at(depth_share: f64, n_cells: usize) -> usize {
        ((1.0 - depth_share) * n_cells as f64).round() as usize
    }

    /// W1 with develop's model and its lift gas (0.8 kg/s) injected at 300 K, mixing in at a valve halfway down (021)
    pub fn w1_valve(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1_cold_lift_gas(n_cells);
        spec.injection_point = point_at(0.5, n_cells);
        (spec, op)
    }

    /// W1 in the v1.0.0 configuration but for its lift gas (0.8 kg/s), injected at 420 K, hotter than the reservoir,
    /// at a valve at three quarters of the depth, with the mixing on: the energy row is linear in T but at the
    /// injection point (021)
    pub fn w1_hot_valve(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, mut op) = w1(n_cells);
        spec.thermal.lift_gas_mixing = true;
        spec.injection_point = point_at(0.75, n_cells);
        op.t_lg = 420.0;
        (spec, op)
    }

    /// W2 L-shaped at its bubble point with Haaland friction, a real gas by DAK, the energy terms and Joule-Thomson
    /// cooling, with 1.5 kg/s of lift gas at 290 K at a valve at three quarters of the depth, and the mixing on (021)
    pub fn w2_valve(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, mut op) = w2_joule_thomson(n_cells);
        spec.thermal.lift_gas_mixing = true;
        spec.injection_point = point_at(0.75, n_cells);
        (op.w_lg, op.t_lg) = (1.5, 290.0);
        (spec, op)
    }

    /// W1 in the v1.0.0 configuration, with its lift gas at a valve halfway down and the mixing off: cell k's energy
    /// row is DISC-10 (021)
    pub fn w1_valve_no_mixing(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w1(n_cells);
        spec.injection_point = point_at(0.5, n_cells);
        (spec, op)
    }

    /// Forchheimer's gas inflow with the gas rate of the well's own inflow at half the drawdown from p_r to p_s, and
    /// half of its drop non-Darcy there: a = Δ_h / (2 w_h), b = Δ_h / (2 w_h²), as tests/backend_cases.py's overlay
    /// `forchheimer` (022)
    pub fn forchheimer_like(spec: &WellSpec, op: &OperatingPoint) -> Inflow {
        let p_h = op.p_r - 0.5 * (op.p_r - op.p_s);
        let w_h = spec.fluid.reservoir_gas_rate(spec.inflow.liquid_rate(p_h, op.p_r, &spec.fluid));
        let delta = (op.p_r - p_h) * (op.p_r + p_h);
        Inflow::Forchheimer { a: delta / (2.0 * w_h), b: delta / (2.0 * w_h * w_h) }
    }

    /// The well with Forchheimer's inflow fitted to its own (forchheimer_like), and then its fluid a gas well's: gas-oil
    /// ratio 3000 Sm³/Sm³ and water-liquid ratio 0.3, so that the gas rate is the well's and the liquid the gas
    /// well's, as tests/backend_cases.py's overlay `gas well` (022)
    fn gas_well((mut spec, op): (WellSpec, OperatingPoint)) -> (WellSpec, OperatingPoint) {
        spec.inflow = forchheimer_like(&spec, &op);
        spec.fluid = Fluid::new(FluidInputs { gor: 3000.0, wlr: 0.3, ..spec.fluid.inputs.clone() });
        (spec, op)
    }

    /// W2 in the v1.0.0 configuration but for Forchheimer's gas inflow, fitted to its productivity index (022)
    pub fn w2_forchheimer(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = w2(n_cells);
        spec.inflow = forchheimer_like(&spec, &op);
        (spec, op)
    }

    /// W1 with develop's model, deviated, with the DAK gas law and Joule-Thomson cooling, as a gas well with
    /// Forchheimer's inflow and its lift gas at the bottomhole (016, 022)
    pub fn gas_well_joule_thomson(n_cells: usize) -> (WellSpec, OperatingPoint) {
        gas_well(w1_joule_thomson(n_cells))
    }

    /// W2 L-shaped with a real gas, the energy terms and Joule-Thomson cooling, as a gas well with Forchheimer's
    /// inflow and 1.5 kg/s of lift gas at 290 K at a valve at three quarters of the depth (021, 022)
    pub fn gas_well_valve(n_cells: usize) -> (WellSpec, OperatingPoint) {
        gas_well(w2_valve(n_cells))
    }

    /// The gas well with Joule-Thomson cooling and the surface tension of oil and water mixed by in-situ volume,
    /// where the water is most of the liquid (022, 023)
    pub fn gas_well_mixed(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = gas_well_joule_thomson(n_cells);
        let surface_tension = SurfaceTensionModel::Mixed { sigma_w: SIGMA_W };
        spec.fluid = Fluid::new(FluidInputs { wlr: 0.8, surface_tension,
                                              ..spec.fluid.inputs.clone() });
        (spec, op)
    }

    /// The gas well with Joule-Thomson cooling, water most of the liquid and its tension mixed in, with the five flow
    /// regimes, Hasan et al.'s blends and the large-pipe factor (024)
    pub fn gas_well_slip_blends(n_cells: usize) -> (WellSpec, OperatingPoint) {
        let (mut spec, op) = gas_well_mixed(n_cells);
        spec.slip = Slip::default();
        (spec, op)
    }

    /// Every test well
    pub fn all(n_cells: usize) -> Vec<(&'static str, WellSpec, OperatingPoint)> {
        let named = |name, (spec, op)| (name, spec, op);
        vec![named("w1", w1(n_cells)), named("w2", w2(n_cells)), named("w1_thermal", w1_thermal(n_cells)),
             named("w1_deviated", w1_deviated(n_cells)), named("w2_l_shaped", w2_l_shaped(n_cells)),
             named("w1_real_gas", w1_real_gas(n_cells)), named("w1_black_oil", w1_black_oil(n_cells)),
             named("w2_bubble_point", w2_bubble_point(n_cells)), named("w1_develop", w1_develop(n_cells)),
             named("w2_haaland", w2_haaland(n_cells)), named("w1_cold_lift_gas", w1_cold_lift_gas(n_cells)),
             named("w2_fixed_rate", w2_fixed_rate(n_cells)), named("w1_joule_thomson", w1_joule_thomson(n_cells)),
             named("w2_joule_thomson", w2_joule_thomson(n_cells)), named("w1_five_regimes", w1_five_regimes(n_cells)),
             named("w2_five_regimes", w2_five_regimes(n_cells)), named("w1_table", w1_table(n_cells)),
             named("w2_table_one_temperature", w2_table_one_temperature(n_cells)),
             named("w1_profile_scale", w1_profile_scale(n_cells)), named("w2_profile_scale", w2_profile_scale(n_cells)),
             named("w1_valve", w1_valve(n_cells)), named("w1_hot_valve", w1_hot_valve(n_cells)),
             named("w2_valve", w2_valve(n_cells)), named("w1_valve_no_mixing", w1_valve_no_mixing(n_cells)),
             named("w2_forchheimer", w2_forchheimer(n_cells)),
             named("gas_well_joule_thomson", gas_well_joule_thomson(n_cells)),
             named("gas_well_valve", gas_well_valve(n_cells)), named("w1_mixed", w1_mixed(n_cells)),
             named("gas_well_mixed", gas_well_mixed(n_cells)), named("w1_slip_blends", w1_slip_blends(n_cells)),
             named("w2_slip_blends", w2_slip_blends(n_cells)),
             named("gas_well_slip_blends", gas_well_slip_blends(n_cells))]
    }
}

#[cfg(test)]
mod tests {
    use super::test_wells::{v1_fluid, w1, w1_black_oil, w1_develop};
    use super::{OperatingPoint, WellSpec};
    use crate::friction::{Correlation, Friction, MAX_RELATIVE_ROUGHNESS};
    use crate::pvt::fluid::{Fluid, FluidInputs};
    use crate::pvt::oil::WATER_RHO;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn a_well_can_be_shared_between_threads() {
        assert_send_sync::<WellSpec>();  // The bindings lend it to the search with the GIL released
    }

    #[test]
    fn an_operating_point_must_be_finite() {
        let (_, op) = w1(10);
        assert!(op.check().is_ok());
        assert!(OperatingPoint { p_r: f64::INFINITY, ..op }.check().is_err());  // the scan's step would be infinite
        assert!(OperatingPoint { w_lg: f64::NAN, ..op }.check().is_err());
    }

    #[test]
    fn a_black_oil_outside_its_api_range_is_refused() {
        let (spec, _) = w1_black_oil(10);
        let with_api = |api: f64| {
            let rho_o = 141.5 * WATER_RHO / (api + 131.5);
            WellSpec { fluid: Fluid::new(FluidInputs { rho_o, ..spec.fluid.inputs.clone() }), ..spec.clone() }
        };
        for api in [16.0, 25.0, 58.0] {
            assert!(with_api(api).check().is_ok(), "API {api}");
        }
        for api in [15.9, 58.1, 10.0, 70.0] {
            assert!(with_api(api).check().unwrap_err().contains("API gravities from 16 to 58"), "API {api}");
        }
        // A dead oil, as in the v1.0.0 configuration, checks no API gravity
        let (mut dead, _) = w1(10);
        dead.fluid = v1_fluid(1050.0, 420.0, 2225.0, 3000.0, 0.15);
        assert!(dead.fluid.api < 10.0 && dead.check().is_ok());
    }

    #[test]
    fn a_relative_roughness_above_its_range_is_refused() {
        let (spec, _) = w1_develop(10);
        let d = spec.geometry.d;
        let with = |roughness: f64, correlation| WellSpec { friction: Friction::Roughness { roughness, correlation },
                                                            ..spec.clone() };
        for correlation in [Correlation::Chen, Correlation::Haaland] {
            assert!(with(MAX_RELATIVE_ROUGHNESS * d, correlation).check().is_ok());
            for roughness in [0.051 * d, 3.7 * d, 143.0, f64::INFINITY] {
                assert!(with(roughness, correlation).check().unwrap_err().contains("exceeds 0.05"), "{roughness}");
            }
        }
        // A fixed friction factor, as in the v1.0.0 configuration, has no roughness
        assert!(WellSpec { friction: Friction::FixedFactor { f_d: 0.03 }, ..spec.clone() }.check().is_ok());
    }

    #[test]
    fn a_gas_inflow_with_coefficients_out_of_range_is_refused() {
        let (spec, _) = super::test_wells::w2_forchheimer(10);
        assert!(spec.check().is_ok());
        for (a, b) in [(0.0, 1.0), (1.0, -1.0), (f64::NAN, 1.0)] {
            let bad = WellSpec { inflow: crate::inflow::Inflow::Forchheimer { a, b }, ..spec.clone() };
            assert!(bad.check().unwrap_err().contains("Forchheimer"), "a = {a}, b = {b}");
        }
    }

    #[test]
    fn a_v1_fluid_gives_back_v1s_parameters() {
        let f = v1_fluid(900.0, 420.0, 2225.0, 3000.0, 0.15);
        assert_eq!(f.rho_l, 900.0);
        assert_eq!(f.cp_l, 3000.0);
        assert!((f.r_s - 420.0).abs() < 1e-12 * 420.0);
        assert!((f.f_g - 0.15).abs() < 1e-15);
        assert_eq!(f.x_o, 1.0);
    }
}

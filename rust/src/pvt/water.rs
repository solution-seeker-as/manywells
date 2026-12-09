// Copyright (C) 2024 Solution Seeker AS
// Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
// Commercial use requires a license from Solution Seeker AS.
//
// Created 02 October 2026

//! The water phase (specs/model/pvt/water.md), as src/manywells/pvt/water.py. Water is incompressible in every
//! configuration, so its formation volume factor (PVT-WAT-2) enters no row and the core does not have it.

/// Gas-water surface tension (J/m²), a constant: FluidModel.sigma_w's default, which the bindings pass with the
/// surface tension model 'mixed' (PVT-MIX-11)
pub const SIGMA_W: f64 = 0.055; // spec: PVT-WAT-4

/// Water viscosity (Pa s) at T (K), a Vogel-Fulcher-Tammann type correlation
pub fn water_viscosity(t: f64) -> f64 {  // spec: PVT-WAT-3
    2.414e-5 * 10f64.powf(247.8 / (t - 140.0))
}

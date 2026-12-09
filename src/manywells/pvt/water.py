"""
Copyright (C) 2024 Solution Seeker AS
Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
Commercial use requires a license from Solution Seeker AS.

Water thermophysical properties (CasADi-compatible).

Formation volume factor, viscosity and the gas-water surface tension.
"""

import casadi as ca

from manywells.units import P_REF

# Gas-water surface tension (J/m2), a constant: the median of the measured methane-water tension at the v2 sampler's
# states where water is most of the liquid (Kashefi et al. 2016; specs/features/023-water-surface-tension.md). The
# default of FluidModel.sigma_w, which PVT-MIX-11 uses.
SIGMA_W = 0.055  # spec: PVT-WAT-4


def water_fvf(p, T, p_ref=P_REF, c_w=4.5e-10):
    """
    Water formation volume factor with constant compressibility, to first order.

    Bw = 1 - c_w * (p - p_ref)

    Water shrinks under pressure, so Bw falls below 1.0 above p_ref.  It is
    nearly incompressible, so Bw stays very close to 1.0 under typical
    wellbore conditions.  Not used by the simulator.

    :param p: Pressure (Pa), may be CasADi symbolic
    :param T: Temperature (K), unused (included for API consistency)
    :param p_ref: Reference pressure (Pa), default ISO 13443
    :param c_w: Isothermal water compressibility (1/Pa), default 4.5e-10
    :return: Bw (dimensionless)
    """
    return 1.0 - c_w * (p - p_ref)  # spec: PVT-WAT-2


def water_viscosity(T):  # spec: PVT-WAT-3
    """
    Water viscosity using a Vogel-Fulcher-Tammann type correlation.
    CasADi-compatible.

    :param T: Temperature (K), may be a CasADi symbolic
    :return: Water viscosity (Pa·s)
    """
    return 2.414e-5 * ca.power(10, 247.8 / (T - 140))

"""
Copyright (C) 2024 Solution Seeker AS
Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
Commercial use requires a license from Solution Seeker AS.

Created 14 December 2026
Bjarne Grimstad, bjarne.grimstad@solutionseeker.no

A smoke test of an installed manywells wheel (.github/workflows/wheels.yml): its version, its license files, and one
well solved by both backends, the Rust core and CasADi, to the same operating point.

    python .github/scripts/wheel_smoke_test.py
"""

import sys
from importlib.metadata import files, version

import manywells._core  # noqa: F401  The compiled Rust core
from manywells.simulator import BoundaryConditions, SSDFSimulator, WellProperties

print('manywells', version('manywells'), 'on Python', sys.version.split()[0])
licenses = {f.name for f in files('manywells') if 'licenses' in str(f)}
assert {'LICENSE', 'NOTICE'} <= licenses, licenses

wp, bc = WellProperties(), BoundaryConditions(p_r=170, p_s=20, u=0.5)
p0 = {backend: SSDFSimulator(wp, backend=backend).simulate(bc).p_0 for backend in ('rust', 'casadi')}
print('bottomhole pressure (bar):', p0)
assert abs(p0['rust'] - p0['casadi']) < 1e-3 * p0['casadi'], p0
print('ok')

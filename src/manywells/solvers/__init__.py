"""
Copyright (C) 2024 Solution Seeker AS
Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
Commercial use requires a license from Solution Seeker AS.

Created 01 October 2026
Bjarne Grimstad, bjarne.grimstad@solutionseeker.no

Solvers for the discretized system of a well (manywells.discretization): an Ipopt adapter (ipopt), the
initial-guess march (march), and the multi-start root search with the stability label (roots). They know nothing
about the physics.
"""

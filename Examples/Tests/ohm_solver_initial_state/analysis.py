#!/usr/bin/env python3
"""
Check that a uniform E x B flow, an exact hybrid-PIC equilibrium, is preserved
from the first step on, and that the step-0 output holds the initial state.

The ions drift with velocity V along z across a uniform B along y, so Ohm's
law gives E = -V x B = V B x-hat. If the initial back half-push of the momenta
does not see this E-field (or misses part of B), the flow is rotated by
about Omega*dt/2 (~5e-2 rad here) and stays rotated.

With --x-max, only cells and particles with |x| < x_max are checked (for
runs with walls in x, which disturb the flow next to them). The step-0
fields are always checked to 1e-6; --field-tol applies to later steps.
"""

import argparse

import numpy as np
from openpmd_viewer import OpenPMDTimeSeries
from scipy.constants import c

parser = argparse.ArgumentParser()
parser.add_argument("--x-max", type=float, default=np.inf)
parser.add_argument("--flow-tol", type=float, default=1e-6)
parser.add_argument("--field-tol", type=float, default=1e-6)
args = parser.parse_args()

ts = OpenPMDTimeSeries("./diags/diag1/")

B0 = 2.0
u0 = 1e-3  # u = gamma*v/c
V = u0 * c / np.sqrt(1.0 + u0**2)
E_expected = V * B0

ux0, uz0 = ts.get_particle(["ux", "uz"], species="ions", iteration=0)
for it in ts.iterations:
    # Fields: the initial state (step 0) and the state after each step
    Ex, info = ts.get_field("E", "x", iteration=it)
    By, _ = ts.get_field("B", "y", iteration=it)
    Pe, _ = ts.get_field("Pe", iteration=it)
    cells = np.abs(info.x) < args.x_max
    rel_E = np.max(np.abs(Ex[:, cells] / E_expected - 1.0))
    rel_B = np.max(np.abs(By[:, cells] / B0 - 1.0))
    print(f"step {it}: max |Ex/(V B) - 1| = {rel_E:.2e}, max |By/B0 - 1| = {rel_B:.2e}")
    tol = 1e-6 if it == 0 else args.field_tol
    assert rel_E < tol, "E differs from the equilibrium -V x B"
    assert rel_B < tol, "B differs from the equilibrium field"
    assert np.min(Pe[:, cells]) > 0.0, "electron pressure is not initialized"

    # Particles: the flow keeps its direction and speed
    x, ux, uz = ts.get_particle(["x", "ux", "uz"], species="ions", iteration=it)
    inner = np.abs(x) < args.x_max
    angle = np.max(np.abs(np.arctan2(ux[inner], uz[inner])))
    speed = np.max(np.abs(np.hypot(ux, uz)[inner] / np.hypot(ux0, uz0)[inner] - 1.0))
    print(f"         max flow angle = {angle:.2e} rad, max |speed change| = {speed:.2e}")
    # A wrong initial push gives an angle of Omega*dt/2 = e*B0/m*dt/2 ~ 4.8e-2
    assert angle < args.flow_tol, "the ion flow was rotated"
    assert speed < args.flow_tol, "the ion speed changed"

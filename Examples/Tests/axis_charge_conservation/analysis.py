#!/usr/bin/env python3
#
# --- Analysis script for the test of charge conservation on the axis in RZ
# --- geometry: while a macroparticle passes close to the axis and after it
# --- has left, Gauss's law must hold there.

import numpy as np
from openpmd_viewer import OpenPMDTimeSeries
from scipy.constants import e, epsilon_0

ts = OpenPMDTimeSeries("diags/diag1")

charge_seen_near_axis = False
for iteration in ts.iterations:
    divE, info = ts.get_field(field="divE", iteration=iteration)
    rho, _ = ts.get_field(field="rho", iteration=iteration)

    # The fields have the axes (z, r), with r from -r_max to r_max: keep the
    # four radial cells next to the axis. The macroparticle starts at 6 cells
    # from the axis, where the fields are not initialized with its charge.
    near_axis = (info.r > 0) & (info.r < 4 * info.dr)
    divE = divE[:, near_axis]
    rho = rho[:, near_axis]

    # Unit: div E of the charge of the macroparticle, in a cell on the axis
    # (the disk of radius dr/2)
    unit = e / (epsilon_0 * np.pi * info.dr**2 / 4 * info.dz)
    error = np.abs(divE - rho / epsilon_0).max() / unit
    charge = np.abs(rho).max() / epsilon_0 / unit
    charge_seen_near_axis = charge_seen_near_axis or (charge > 0.01)

    print(
        f"iteration {iteration:3d}: max |rho| / epsilon_0 = {charge:.2e}, "
        f"max |div E - rho / epsilon_0| = {error:.2e}"
    )

    # If the Maxwell solver does not use the full current that flows through
    # the axis cell, the error is 3e-2 once the macroparticle has passed.
    assert error < 1.0e-10

# the macroparticle did pass next to the axis ...
assert charge_seen_near_axis
# ... and it has left at the end of the run
assert charge == 0.0

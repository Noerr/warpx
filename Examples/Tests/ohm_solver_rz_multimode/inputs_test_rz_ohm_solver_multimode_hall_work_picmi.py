#!/usr/bin/env python3
#
# --- Test that the Hall term of the multimode hybrid-PIC Ohm's law in RZ
# --- geometry does no work on the current when the density depends on theta.
#
# --- With ions at rest, T_e = 0 and no resistivity, Ohm's law is
# --- E = J x B / rho, so that E . J = 0 at every point. On the grid the same
# --- holds for the sum of E . J over the Yee points, weighted with the radius,
# --- when the Hall term is divided by rho at the nodes on the azimuthal
# --- samples, before it is transformed back to the modes and averaged to the
# --- positions of E. If the product J x B is first reduced to the retained
# --- modes and divided by rho afterwards, its harmonics m >= N are missing in
# --- the division and the sum does not vanish.
#
# --- The ions are loaded with the density n0 (1 + eps x / a) and are not
# --- pushed. B is a uniform axial field plus a perturbation of comparable size
# --- in m = 0 and m = 1, which vanishes near the axis and near the wall: there
# --- the solver applies the conditions on the axis and of the conductor, which
# --- are not part of this identity. The run takes one step that is too short
# --- to change B, and saves E, J = curl(B) / mu0 and rho for the analysis.

import numpy as np

from pywarpx import libwarpx, picmi

constants = picmi.constants

# cylinder radius and length [m], axial field [T], density [m^-3]
a, Lz = 0.1, 0.1
B0, n0 = 0.1, 1.0e20
Nr, Nz = 32, 16
dr, dz = a / Nr, Lz / Nz
nmodes = 2

# relative amplitudes of the density modulation and of the field perturbation
eps = 0.5
delta = 0.5
# radial extent of the field perturbation
r1, r2 = 0.3 * a, 0.7 * a

# One step, much shorter than the period of the fastest whistler of the grid
v_H = B0 / (constants.mu0 * constants.q_e * n0)
dt = 1.0e-6 / (v_H * ((2 / dr) ** 2 + (2 / dz) ** 2))

grid = picmi.CylindricalGrid(
    number_of_cells=[Nr, Nz],
    n_azimuthal_modes=nmodes,
    lower_bound=[0.0, 0.0],
    upper_bound=[a, Lz],
    lower_boundary_conditions=["none", "periodic"],
    upper_boundary_conditions=["dirichlet", "periodic"],
    lower_boundary_conditions_particles=["none", "periodic"],
    upper_boundary_conditions_particles=["reflecting", "periodic"],
    warpx_max_grid_size=Nr,
)

simulation = picmi.Simulation(
    time_step_size=dt,
    max_steps=1,
    verbose=0,
    particle_shape=1,
    warpx_current_deposition_algo="direct",
)

simulation.solver = picmi.HybridPICSolver(
    grid=grid,
    Te=0.0,
    n0=n0,
    n_floor=0.01 * n0,
    plasma_resistivity=0.0,
    substeps=1,
)

simulation.add_applied_field(picmi.AnalyticInitialField(Bz_expression=B0))

# Ions at rest that are not pushed: J_i = 0 exactly. They are placed at
# regular angles, so that the deposited density has no noise.
ions = picmi.Species(
    name="ions",
    charge="q_e",
    mass=constants.m_p,
    initial_distribution=picmi.AnalyticDistribution(
        density_expression=f"{n0} * (1 + {eps} * x / {a})",
    ),
    warpx_do_not_push=True,
    warpx_random_theta=False,
)
# r, theta, z
simulation.add_species(
    ions, layout=picmi.GriddedLayout(grid=grid, n_macroparticle_per_cell=[2, 8, 2])
)

simulation.initialize_inputs()
simulation.initialize_warpx()

# Perturbation of B. Stored modes: 0 for m = 0, then (cos, sin) for m = 1.
# B = curl(A_z z_hat) is divergence-free on the Yee grid for any A_z on the
# E_z grid (nodal in r, cell-centered in z): B_r = (1/r) dA_z/dtheta,
# B_theta = -dA_z/dr. B_z may depend on r and theta.
r_n = np.arange(Nr + 1) * dr  # nodes
r_c = (np.arange(Nr) + 0.5) * dr  # cell centers
z_c = (np.arange(Nz) + 0.5) * dz


def profile(r):
    """Smooth radial profile that vanishes outside r1 < r < r2"""
    s = np.clip((r - r1) / (r2 - r1), 0.0, 1.0)
    return np.sin(np.pi * s) ** 2


kz = 2 * np.pi / Lz
A = np.zeros((Nr + 1, Nz, 2 * nmodes - 1))
A_amp = delta * B0 * (r2 - r1) / np.pi
A[:, :, 0] = A_amp * np.outer(profile(r_n), np.cos(kz * z_c))
A[:, :, 1] = A_amp * np.outer(profile(r_n), np.sin(kz * z_c + 0.3))
A[:, :, 2] = A_amp * np.outer(profile(r_n), np.cos(2 * kz * z_c + 1.1))

Br = simulation.fields.get("Bfield_fp", dir="r", level=0)
Bt = simulation.fields.get("Bfield_fp", dir="theta", level=0)
Bz = simulation.fields.get("Bfield_fp", dir="z", level=0)

b = Br[...]
# d/dtheta maps the (cos, sin) coefficients (c, s) to (s, -c)
b[1:, :, 1] += A[1:, :, 2] / r_n[1:, None]
b[1:, :, 2] -= A[1:, :, 1] / r_n[1:, None]
Br[...] = b

b = Bt[...]
b -= (A[1:] - A[:-1]) / dr
Bt[...] = b

b = Bz[...]
b[:, :, 1] += delta * B0 * profile(r_c)[:, None]
b[:, :, 2] -= 0.5 * delta * B0 * profile(r_c)[:, None]
Bz[...] = b

simulation.step(1)

# Save E, J = curl(B) / mu0 and rho after the step: (r, z, mode component)
data = {}
for name, mf in (("E", "Efield_fp"), ("J", "hybrid_current_fp_plasma")):
    for comp in ("r", "theta", "z"):
        data[name + comp] = simulation.fields.get(mf, dir=comp, level=0)[...]
data["rho"] = simulation.fields.get("rho_fp", level=0)[...]
if libwarpx.amr.ParallelDescriptor.MyProc() == 0:
    np.savez("hall_work.npz", dr=dr, **data)

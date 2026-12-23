#!/usr/bin/env python3
#
# --- Analysis script for the hybrid-PIC test of the work of the Hall term with
# --- a density that depends on theta, in RZ geometry with several azimuthal
# --- modes: the sum of E . J over the grid must vanish.

import numpy as np

# Must match inputs_test_rz_ohm_solver_multimode_hall_work_picmi.py.
n0 = 1.0e20
eps = 0.5
q_e = 1.602176634e-19

data = np.load("hall_work.npz")
dr = float(data["dr"])

# The density has the m = 1 part that was loaded: eps r / a, i.e. eps / 2 at
# half the radius
rho = data["rho"]
Nr = rho.shape[0] - 1
rho_m1 = np.abs(rho[Nr // 2, :, 1]).mean() / (q_e * n0)
print(f"m = 1 part of rho / (e n0) at r = a / 2: {rho_m1:.4f}")
assert abs(rho_m1 - 0.5 * eps) < 0.01

# Integral over theta of the product of two fields, from their stored modes:
# 2 pi (a_0 b_0 + sum over m >= 1 of (a_cos b_cos + a_sin b_sin) / 2).
mode_weight = np.full(rho.shape[-1], 0.5)
mode_weight[0] = 1.0

work = 0.0
scale = 0.0
for comp in ("r", "theta", "z"):
    E = data["E" + comp]
    J = data["J" + comp]
    # Radius of the points: E_r is cell-centered in r, the others are nodal.
    # On the axis the weight is zero (and J vanishes there in this test).
    r = (np.arange(E.shape[0]) + (0.5 if comp == "r" else 0.0)) * dr
    # The domain is periodic in z: the last point of a field that is nodal in
    # z repeats the first.
    nz = E.shape[1] - (0 if comp == "z" else 1)
    product = E[:, :nz] * J[:, :nz] * r[:, None, None] * mode_weight
    work += product.sum()
    scale += np.abs(product).sum()
    print(f"sum of r E_{comp} J_{comp} = {product.sum():.6e}")

print(f"sum of r E . J = {work:.3e}, sum of the absolute values = {scale:.3e}")
print(f"ratio = {abs(work) / scale:.3e}")

# The Hall term is exercised ...
assert scale > 0.0
# ... and does no work. If J x B is reduced to the retained modes before the
# division by rho, the ratio is 5e-4.
assert abs(work) < 1.0e-10 * scale

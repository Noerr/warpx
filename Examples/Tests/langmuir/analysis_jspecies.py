#!/usr/bin/env python3

"""
Check that the per-species current densities j<c>_<species> sum to the
total current density j<c>, for each component c.

The total j is deposited during the particle push, while j<c>_<species> is
deposited again at diagnostic time. Both use the same particle state and
neither is filtered (warpx.use_filter = 0), so they must agree to round-off.
"""

import sys

import numpy as np
import yt

yt.funcs.mylog.setLevel(50)

tolerance = 1.0e-12

fn = sys.argv[1]
ds = yt.load(fn)
grid = ds.covering_grid(
    level=0, left_edge=ds.domain_left_edge, dims=ds.domain_dimensions
)
fields = [f for (ftype, f) in ds.field_list if ftype == "boxlib"]

totals = [f for f in fields if f in ("jx", "jy", "jz", "jr", "jt")]
assert totals, f"no total current density in {fn}"

# Normalize by the largest total current component: some components are
# zero up to round-off (e.g. jt in an axisymmetric wave).
scale = max(np.max(np.abs(grid["boxlib", f].v)) for f in totals)
assert scale > 0.0, "the total current density is zero everywhere"

for total_name in totals:
    species_names = [f for f in fields if f.startswith(total_name + "_")]
    assert species_names, f"no per-species {total_name}_<species> in {fn}"

    total = grid["boxlib", total_name].v
    species_sum = sum(grid["boxlib", f].v for f in species_names)

    error = np.max(np.abs(species_sum - total)) / scale
    print(
        f"{total_name}: max|sum({', '.join(species_names)}) - {total_name}|"
        f" / max|j| = {error:.3e}"
    )
    assert error < tolerance

"""Audit raw RUA trajectories before making any training or evaluation claim."""
import numpy as np


def validate_raw(f):
    ticks = f["ticks"][:]
    n = len(ticks)
    if ticks.shape != (n,) or n < 30 or not np.isfinite(ticks).all() or np.any(ticks[1:] <= ticks[:-1]):
        raise ValueError("invalid trajectory ticks")
    for key, dim in [("actions", 8), ("delta_eef_xyz", 3), ("obs/tcp_xyz", 3)]:
        if f[key].shape != (n, dim) or not np.isfinite(f[key][:]).all():
            raise ValueError("invalid trajectory channel " + key)
    adjacent = np.diff(ticks) == 1
    if not adjacent.any():
        raise ValueError("no contiguous trajectory ticks")
    np.testing.assert_allclose(f["delta_eef_xyz"][:-1][adjacent],
                               np.diff(f["obs/tcp_xyz"][:], axis=0)[adjacent], atol=1e-7)
    return n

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


def quality_issue(f, trace, closed):
    """Return the reason a raw trajectory fails the single-cycle, retry or camera checks."""
    if closed[0] or closed[-1] or np.count_nonzero(np.diff(closed)) != 2:
        return "gripper_cycle"
    if any(x.get("execution") == "failed" for x in trace):
        return "retry"
    for name in ["agentview_rgb", "wrist_rgb"]:
        rgb = f["obs/" + name]
        if len(rgb) != len(closed) or rgb[0].std() < 1 or np.array_equal(rgb[0], rgb[-1]):
            return "camera"
    return None

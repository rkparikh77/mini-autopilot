"""Planner targets: where the car actually went over the next seconds, in its own frame.

comma2k19 stores, for every camera frame, the device position in ECEF (metres) and its orientation
as a quaternion [w, x, y, z] rotating device-frame vectors into ECEF. The device frame is
x forward, y right, z down. For frame i, the future path is R_i^T (p_j - p_i) for later frames j.
"""
from __future__ import annotations

import numpy as np

HORIZON_S = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)   # path points the planner predicts


def quat_to_rot(q):
    """[w, x, y, z] (N, 4) -> rotation matrices (N, 3, 3)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def future_paths(t, pos, ori, horizons=HORIZON_S):
    """For every frame: (forward, right) metres at each horizon, in that frame's device frame.
    Frames whose last horizon runs past the end of the log get NaN."""
    R = quat_to_rot(ori)
    out = np.full((len(t), len(horizons), 2), np.nan)
    for k, h in enumerate(horizons):
        target = t + h
        ok = target <= t[-1]
        p = np.stack([np.interp(target[ok], t, pos[:, d]) for d in range(3)], -1)
        local = np.einsum("nji,nj->ni", R[ok], p - pos[ok])               # R^T (p_future - p_now)
        out[ok, k] = local[:, :2]
    return out

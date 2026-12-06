import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from worldmodel import CTX, Dynamics, context, ego_motion, sample


def test_ego_motion_turning_right():
    """Car at 20 m/s turning right at 0.1 rad/s on a flat ECEF-aligned plane (z down = device z)."""
    t = np.arange(0, 3, 0.05)
    yaw = 0.1 * t
    r = 20 / 0.1
    pos = np.stack([r * np.sin(yaw), r * (1 - np.cos(yaw)), np.zeros_like(t)], 1)   # x fwd, y right
    q = np.stack([np.cos(yaw / 2), 0 * t, 0 * t, np.sin(yaw / 2)], 1)               # rotation about z (down)
    m = ego_motion(t, pos, q, [0, 10], 4)                                           # 0.2 s ahead
    assert np.allclose(m[:, 2], 0.02, atol=1e-6)                                   # yaw change, right is positive
    assert np.allclose(m[:, 0], 4.0, atol=1e-2) and (m[:, 1] > 0).all()             # 4 m forward, drifting right
    assert np.isnan(ego_motion(t, pos, q, [len(t) - 2], 4)).all()


def test_context_order_and_shapes():
    Z = torch.arange(20).float().view(20, 1, 1, 1).expand(20, 4, 15, 20)
    c = context(Z, torch.tensor([10]))
    assert c.shape == (1, CTX, 4, 15, 20) and c[0, :, 0, 0, 0].tolist() == [4, 6, 8, 10]


def test_dynamics_and_sampler_shapes():
    m = Dynamics(ch=32).eval()
    ctx = torch.randn(2, CTX, 4, 15, 20)
    v = m(torch.randn(2, 4, 15, 20), torch.rand(2), ctx, torch.randn(2, 3), torch.zeros(2))
    assert v.shape == (2, 4, 15, 20) and v.abs().max() == 0          # zero-initialised output layer
    assert sample(m, ctx, torch.zeros(2, 3), steps=2, seed=0).shape == (2, 4, 15, 20)


def test_shift_recovers_known_offset_and_sign():
    import torch
    from wm_eval import shift
    g = torch.Generator().manual_seed(0)
    a = torch.rand(3, 120, 160, generator=g)
    a = a + torch.linspace(0, 1, 160) ** 3                     # some column structure
    # b is a moved 12 px right; aligning b onto a needs a roll of -12; 30 px must not saturate the window
    assert shift(a, a.roll(12, -1)) == -12
    assert shift(a, a.roll(-30, -1)) == 30

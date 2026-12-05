import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prep import COLORS, to_classes
from scene3d import backproject, bev, fit_ground, intrinsics, lane_center, pure_pursuit_curvature, to_ground_frame


def test_mask_colours_round_trip():
    rgb = COLORS[np.random.default_rng(0).integers(0, 5, (6, 6))].astype(np.uint8)
    assert (COLORS[to_classes(rgb)] == rgb).all()
    noisy = np.clip(rgb.astype(int) + 3, 0, 255).astype(np.uint8)          # anti-aliased edge pixels
    assert (to_classes(noisy) == to_classes(rgb)).all()


def synthetic_road(h_cam=1.22, w=512, hgt=384):
    """Exact depth of a flat road seen by the EON camera at height h_cam (pinhole, no tilt)."""
    f, cx, cy = intrinsics(w, hgt)
    v = np.arange(hgt)[:, None].repeat(w, 1).astype(float)
    with np.errstate(divide="ignore"):
        z = np.where(v > cy + 1, f * h_cam / (v - cy), 0.0)                 # ground: y = h_cam  =>  z = f h / (v - cy)
    return z


def test_ground_plane_recovers_camera_height():
    z = synthetic_road(1.22)
    pts, _, _ = backproject(z, max_depth=80)
    n, d, inl = fit_ground(pts)
    assert abs(d - 1.22) < 0.01 and inl > 0.95
    assert abs(abs(n[1]) - 1) < 1e-3                                        # normal is vertical


def test_scale_error_shows_up_as_wrong_height():
    z = synthetic_road(1.22) * 2.8                                          # a depth model 2.8x too far
    pts, _, _ = backproject(z, max_depth=200)
    _, d, _ = fit_ground(pts)
    assert abs(d / 1.22 - 2.8) < 0.05


def test_lane_centre_and_curvature():
    rng = np.random.default_rng(0)
    z = rng.uniform(5, 40, 4000)
    x = np.concatenate([np.full(2000, -1.4), np.full(2000, 2.3)])          # markings at -1.4 and +2.3 m
    g = np.stack([x, z, np.zeros_like(z)], 1)
    y, src = lane_center(g, np.ones(4000, int), lookahead=20)
    assert src == "lanes" and abs(y - 0.45) < 0.05
    assert abs(pure_pursuit_curvature(1.0, 20.0) - 0.005) < 1e-12


def test_bev_marks_cells_and_ignores_own_car():
    g = np.array([[0.1, 10.1, 0.0], [5.0, 30.0, 0.0], [0.0, 1.0, 0.0]])
    grid = bev(g, np.array([0, 3, 4]))
    assert (grid == 0).sum() == 1 and (grid == 3).sum() == 1 and (grid == 4).sum() == 0
    assert grid.shape == (160, 120)


def test_to_ground_frame_keeps_forward_distance():
    n = np.array([0.0, -1.0, 0.0])                                         # road normal points up (camera y is down)
    p = np.array([[1.0, 1.22, 10.0]])
    g = to_ground_frame(p, n)
    assert np.allclose(g[0, 1], 10.0) and np.allclose(abs(g[0, 0]), 1.0) and np.allclose(abs(g[0, 2]), 1.22)

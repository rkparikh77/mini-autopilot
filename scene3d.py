"""From one dashcam frame to a 3D scene, a bird's-eye map and a steering command.

1. Metric depth: Depth Anything V2 (Metric Outdoor, Small) predicts distance in metres per pixel.
2. Back-projection: the comma EON camera has a known focal length (910 px at 1164x874), so each
   pixel (u, v) with depth Z becomes a 3D point X = (u - cx) Z / f, Y = (v - cy) Z / f.
3. Labels: each point takes the class the segmentation model gave its pixel.
4. Ground plane: a RANSAC plane through the road points. Its distance to the camera is the camera
   height, a free check of the depth scale (comma devices sit about 1.2 m above the road), and
   rescaling depth to a known height corrects the scale.
5. Bird's-eye view: points rotated so the road is flat, binned into 0.25 m cells.
6. Steering: the lane centre at a lookahead distance, turned into a curvature by pure pursuit
   (kappa = 2 y / L^2, Coulter 1992).
"""
from __future__ import annotations

import numpy as np
import torch

F_EON, W_EON, H_EON = 910.0, 1164, 874          # openpilot's EON road camera
CAMERA_HEIGHT = 1.22                              # metres; openpilot's nominal value
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
CLASS_RGB = np.array([[64, 32, 32], [255, 0, 0], [128, 128, 96], [0, 255, 102], [204, 0, 255]], np.uint8)


class Depth:
    def __init__(self, device="cpu"):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
        self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        inp = self.proc(images=rgb, return_tensors="pt").to(self.device)
        out = self.model(**inp)
        d = self.proc.post_process_depth_estimation(out, target_sizes=[rgb.shape[:2]])[0]["predicted_depth"]
        return d.float().cpu().numpy()


def intrinsics(w, h):
    s = w / W_EON
    return F_EON * s, w / 2, h / 2


def backproject(depth, max_depth=60.0, step=2):
    """Camera-frame points (x right, y down, z forward) for every `step`-th pixel."""
    h, w = depth.shape
    f, cx, cy = intrinsics(w, h)
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = depth[::step, ::step]
    keep = (z > 0.5) & (z < max_depth)
    pts = np.stack([(u - cx) * z / f, (v - cy) * z / f, z], -1)
    return pts[keep], keep, (v[keep], u[keep])


def horizon_row(seg, depth, top_share=0.25):
    """Image row of the horizon, from road pixels in the top quarter of the visible road.

    Flat ground at camera height H gives z = f H / (v - v_h), so each road pixel votes v_h = v - f H / z.
    Only far road rows vote: monocular depth is reasonable there but badly off near the hood at night.
    """
    h, w = seg.shape
    f, _, _ = intrinsics(w, h)
    v, u = np.nonzero((seg == 0) & (depth > 1.0))
    if len(v) < 50:
        return float("nan")
    top, bottom = np.percentile(v, 1), v.max()
    far = v <= top + top_share * (bottom - top)
    return float(np.median(v[far] - f * CAMERA_HEIGHT / depth[v[far], u[far]]))


def ipm_points(seg, v_h, step=2, max_dist=60.0, classes=(0, 1)):
    """Inverse perspective mapping: road and lane pixels lifted onto flat ground from camera height alone.
    Returns ground points (lateral x right, forward z, height 0) and their labels."""
    h, w = seg.shape
    f, cx, _ = intrinsics(w, h)
    v, u = np.mgrid[0:h:step, 0:w:step]
    lab = seg[v, u]
    ok = np.isin(lab, classes) & (v > v_h + 1)
    z = np.zeros(v.shape)
    z[ok] = f * CAMERA_HEIGHT / (v[ok] - v_h)
    ok &= z < max_dist
    x = (u - cx) * z / f
    return np.stack([x[ok], z[ok], np.zeros(ok.sum())], -1), lab[ok]


def fit_ground(pts, iters=300, tol=0.08, seed=0):
    """RANSAC plane n.p + d = 0 through road points; returns unit normal pointing up and d (= camera height)."""
    rng = np.random.default_rng(seed)
    best, best_in = None, -1
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        d = -n @ a
        inl = np.abs(pts @ n + d) < tol
        if inl.sum() > best_in:
            best, best_in = (n, d), inl.sum()
    n, d = best
    inl = np.abs(pts @ n + d) < tol
    c = pts[inl].mean(0)                                   # least-squares refit on the inliers
    n = np.linalg.svd(pts[inl] - c)[2][-1]
    d = -n @ c
    if d < 0:                                              # make the camera sit on the positive side (height > 0)
        n, d = -n, -d
    return n, float(d), float(inl.mean())


def to_ground_frame(pts, n):
    """Rotate camera-frame points so the road normal points up: returns (lateral x, forward z, height)."""
    up = -n if n[1] > 0 else n                             # camera y points down, so "up" has negative y
    fwd = np.array([0.0, 0.0, 1.0]) - up * up[2]
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    return np.stack([pts @ right, pts @ fwd, pts @ up], -1)


def bev(ground_pts, labels, x_range=(-15, 15), z_range=(0, 40), cell=0.25):
    """Majority class per cell, -1 where nothing was seen. Rows run from far (top) to near (bottom)."""
    nx, nz = int((x_range[1] - x_range[0]) / cell), int((z_range[1] - z_range[0]) / cell)
    ix = ((ground_pts[:, 0] - x_range[0]) / cell).astype(int)
    iz = ((z_range[1] - ground_pts[:, 1]) / cell).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz) & (labels != 4)
    votes = np.zeros((nz, nx, 5), np.int32)
    np.add.at(votes, (iz[ok], ix[ok], labels[ok]), 1)
    grid = votes.argmax(-1)
    grid[votes.sum(-1) == 0] = -1
    return grid


def lane_center(ground_pts, labels, lookahead, band=2.0):
    """Lateral offset of the lane centre at `lookahead` metres: the midpoint of the nearest lane
    markings left and right of the car; falls back to the middle of the road surface."""
    near = np.abs(ground_pts[:, 1] - lookahead) < band
    lane = ground_pts[near & (labels == 1), 0]
    left, right = lane[lane < 0], lane[lane > 0]
    if len(left) > 5 and len(right) > 5:
        lx, rx = np.percentile(left, 90), np.percentile(right, 10)
        if 2.5 < rx - lx < 5.5:                            # a plausible lane width
            return float((lx + rx) / 2), "lanes"
    road = ground_pts[near & (labels == 0), 0]
    if len(road) > 20:
        return float(np.median(road)), "road"
    return 0.0, "none"


def path_curvature(ground_pts, labels, z_lo=6.0, z_hi=40.0, slab=2.0):
    """Curvature of the road ahead from its shape: the median lateral position of road points in
    2 m slabs, fitted with x = a + b z + c z^2, gives kappa = 2c. Unlike a lookahead point, a constant
    sideways offset (road median in a neighbouring lane) does not change it."""
    zs, xs = [], []
    for z0 in np.arange(z_lo, z_hi, slab):
        m = (ground_pts[:, 1] >= z0) & (ground_pts[:, 1] < z0 + slab) & (labels == 0)
        if m.sum() >= 20:
            zs.append(z0 + slab / 2); xs.append(np.median(ground_pts[m, 0]))
    if len(zs) < 5:
        return 0.0
    return float(2 * np.polyfit(zs, xs, 2)[0])


def pure_pursuit_curvature(y, lookahead):
    return 2.0 * y / lookahead ** 2


def analyse(rgb, seg, depth, lookahead=20.0, v_h=None):
    """Everything for one frame. rgb (H, W, 3), seg (H, W) class ids, depth (H, W) metres.

    Road and lane points come from flat-ground geometry (camera height + horizon row), not from
    learned depth; learned depth is kept for everything off the road (cars, barriers). v_h is the
    horizon row, ideally one value per clip; estimated from this frame when not given.
    """
    pts, keep, (v, u) = backproject(depth)
    labels = seg[v, u]
    n, height, inlier_share = fit_ground(pts[labels == 0])          # diagnostic only: how wrong raw depth is
    if v_h is None:
        v_h = horizon_row(seg, depth)
    g_road, l_road = ipm_points(seg, v_h)
    off = ~np.isin(labels, (0, 1))
    g_off = to_ground_frame(pts[off], n)
    g = np.concatenate([g_road, g_off])
    lab = np.concatenate([l_road, labels[off]])
    y, source = lane_center(g_road, l_road, lookahead)
    f, cx, _ = intrinsics(seg.shape[1], seg.shape[0])
    road_cam = np.stack([g_road[:, 0], np.full(len(g_road), CAMERA_HEIGHT), g_road[:, 1]], -1)   # camera frame, y down
    vr = (f * CAMERA_HEIGHT / g_road[:, 1] + v_h).round().astype(int).clip(0, seg.shape[0] - 1)
    ur = (g_road[:, 0] * f / g_road[:, 1] + cx).round().astype(int).clip(0, seg.shape[1] - 1)
    return {"points": np.concatenate([road_cam, pts[off]]), "ground": g, "labels": lab,
            "colors": np.concatenate([rgb[vr, ur], rgb[v[off], u[off]]]), "raw_camera_height": height,
            "plane_inliers": inlier_share, "horizon_row": v_h, "bev": bev(g, lab),
            "lane_offset": y, "lane_source": source, "pursuit_curvature": pure_pursuit_curvature(y, lookahead),
            "curvature": path_curvature(g_road, l_road)}

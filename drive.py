"""Run the whole pipeline on real driving video and compare it with what the driver did.

    python drive.py --seg ckpt/seg_mobilenet.pt --data ../ml-data/comma2k19

comma2k19 segments are one minute of highway driving (I-280, California) recorded by the same
EON camera as comma10k, with the car's CAN bus: steering-wheel angle and speed. Video frames
are decoded at 5 fps. For each frame the pipeline predicts a path curvature from the image alone;
it is then compared with the measured steering angle. The camera never sees the steering wheel,
so agreement means the model really read the road.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess

import numpy as np
import torch

from scene3d import Depth, analyse, horizon_row
from train_seg import build, dev, to_input

W, H, FPS = 512, 384, 5


def frames(path):
    keep_every = 20 // FPS                                         # the file's timestamps are unreliable, so pick frames by index
    cmd = ["ffmpeg", "-loglevel", "error", "-i", path, "-vf", f"select=not(mod(n\\,{keep_every})),scale={W}:{H}",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def load_log(d):
    r = lambda n: np.load(os.path.join(d, n))
    return {"steer_t": r("processed_log__CAN__steering_angle__t"), "steer": -r("processed_log__CAN__steering_angle__value"),  # CAN is left-positive; the pipeline is right-positive (x right)
            "speed_t": r("processed_log__CAN__speed__t"), "speed": r("processed_log__CAN__speed__value").reshape(-1),
            "frame_t": r("global_pose__frame_times")}


def ema(x, a=0.4):
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


@torch.no_grad()
def run_segment(d, seg_model, depth):
    rgb = frames(os.path.join(d, "video.hevc"))
    log = load_log(d)
    t = log["frame_t"][:: 20 // FPS][: len(rgb)]                    # 20 fps camera -> every 4th frame time
    rgb = rgb[: len(t)]
    segs = np.concatenate([seg_model(to_input(torch.from_numpy(rgb[i:i + 16].copy()).to(dev))).argmax(1).cpu().numpy()
                           for i in range(0, len(rgb), 16)]).astype(np.uint8)
    depths = [depth(x) for x in rgb]
    v_h = float(np.nanmedian([horizon_row(s_, d_) for s_, d_ in zip(segs, depths)]))   # the camera is fixed: one horizon per clip
    rows = []
    for i in range(len(rgb)):
        r = analyse(rgb[i], segs[i], depths[i], v_h=v_h)
        rows.append((r["curvature"], r["raw_camera_height"], r["lane_source"] == "lanes", r))
    curv = np.array([c for c, _, _, _ in rows])
    steer = np.interp(t, log["steer_t"], log["steer"])
    speed = np.interp(t, log["speed_t"], log["speed"])
    return rgb, segs, t - t[0], curv, steer, speed, rows


def best_lag(pred, target, max_lag=10):
    """Correlation of the prediction with the steering angle `lag` frames later (the camera sees the bend first)."""
    out = []
    for lag in range(0, max_lag + 1):
        a, b = pred[: len(pred) - lag], target[lag:]
        out.append((float(np.corrcoef(a, b)[0, 1]), lag))
    return max(out), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="ckpt/seg_mobilenet.pt")
    ap.add_argument("--encoder", default="mobilenet_v2")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml-data", "comma2k19"))
    a = ap.parse_args()
    seg = build(a.encoder, weights=None).to(dev).eval()
    seg.load_state_dict(torch.load(a.seg, map_location=dev))
    depth = Depth(dev)
    os.makedirs("results", exist_ok=True)
    summary = []
    for d in sorted(glob.glob(os.path.join(a.data, "hwy*"))):
        rgb, segs, t, curv, steer, speed, rows = run_segment(d, seg, depth)
        smooth = ema(curv)
        (r0, _), _ = best_lag(smooth, steer, 0)
        (rb, lag), curve = best_lag(smooth, steer)
        gain = float(np.polyfit(smooth, steer, 1)[0])                 # degrees of steering wheel per (1/m) of curvature
        heights = np.array([h for _, h, _, _ in rows])
        s = {"segment": os.path.basename(d), "frames": len(t), "mean_speed_mps": float(speed.mean()),
             "steer_range_deg": [float(steer.min()), float(steer.max())], "corr_same_time": r0,
             "corr_best": rb, "best_lag_s": lag / FPS, "gain_deg_per_inv_m": gain,
             "raw_camera_height_median": float(np.median(heights)), "lane_markings_found": float(np.mean([l for _, _, l, _ in rows]))}
        summary.append(s)
        print(s, flush=True)
        np.savez_compressed(f"results/drive_{s['segment']}.npz", t=t, curv=curv, smooth=smooth, steer=steer, speed=speed,
                            segs=segs[::5], rgb=rgb[::5])
    json.dump(summary, open("results/drive.json", "w"), indent=2)


if __name__ == "__main__":
    main()

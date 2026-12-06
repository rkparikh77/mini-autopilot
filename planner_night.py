"""The planner on the three night highway clips the geometric pipeline was scored on (before/after).

    python planner_night.py        # needs ckpt/planner.pt; writes results/planner_night.json and web/planner_hwy1.mp4

Same metric as drive.py: correlation between the curvature the model predicts (from its most confident
path, 2 s ahead) and the steering-wheel angle on the CAN bus, at 10 fps instead of 5.
"""
from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw

from drive import load_log
from paths import HORIZON_S
from planner import MEAN, PREV, STD, Planner, dev

CLIPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml-data", "comma2k19")
F_160 = 910 * 160 / 1164                                     # EON focal length at 160 px wide


def frames_160(path):
    cmd = ["ffmpeg", "-loglevel", "error", "-i", path, "-vf", "select=not(mod(n\\,2)),scale=160:120:flags=area",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.uint8).reshape(-1, 120, 160, 3)


def project(path_xy, h_cam=1.22, cy=60.0, scale=4):
    """Ground path points (forward, right) -> pixel coordinates in a 640x480 frame (flat road)."""
    x, y = path_xy[:, 0], path_xy[:, 1]
    ok = x > 2
    u = (F_160 * y[ok] / x[ok] + 80) * scale
    v = (F_160 * h_cam / x[ok] + cy) * scale
    return list(zip(u, v))


@torch.no_grad()
def run_clip(model, d):
    fr = frames_160(os.path.join(d, "video.hevc"))
    log = load_log(d)
    t = log["frame_t"][::2][:len(fr)]
    fr = fr[:len(t)]
    speed = torch.tensor(np.interp(t, log["speed_t"], log["speed"]), dtype=torch.float32, device=dev)
    steer = np.interp(t, log["steer_t"], log["steer"])          # already right-positive (drive.load_log)
    X = torch.from_numpy(fr).permute(0, 3, 1, 2).to(dev)
    idx = torch.arange(PREV, len(fr), device=dev)
    x6 = torch.cat([X[idx - PREV], X[idx]], 1).float() / 255
    paths, logits = model((x6 - MEAN.to(dev)) / STD.to(dev), speed[idx])
    top = paths[torch.arange(len(idx)), logits.argmax(1)].cpu().numpy()
    k2 = HORIZON_S.index(2.0)
    curv = 2 * top[:, k2, 1] / np.maximum(top[:, k2, 0] ** 2 + top[:, k2, 1] ** 2, 1)
    return fr[PREV:], top, curv, steer[PREV:], logits.softmax(1).cpu().numpy()


def video(fr, top, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x480", "-r", "10",
                          "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], stdin=subprocess.PIPE)
    for f, path in zip(fr, top):
        im = Image.fromarray(f).resize((640, 480), Image.BICUBIC)
        dr = ImageDraw.Draw(im)
        pts = project(np.concatenate([[[2.5, 0.0]], path[:HORIZON_S.index(5.0) + 1]]))   # first 5 s: the far end bunches at the horizon
        if len(pts) > 1:
            dr.line(pts, fill=(212, 255, 58), width=5)
        p.stdin.write(np.asarray(im).tobytes())
    p.stdin.close(); p.wait()


def main():
    model = Planner(pretrained=False).to(dev).eval()
    model.load_state_dict(torch.load("ckpt/planner.pt", map_location=dev))
    old = {d["segment"]: d["corr_same_time"] for d in json.load(open("results/drive_v1.json"))} if os.path.exists("results/drive_v1.json") else {}
    res = {}
    for name in ("hwy0", "hwy1", "hwy2"):
        fr, top, curv, steer, conf = run_clip(model, os.path.join(CLIPS, name))
        r = float(np.corrcoef(curv, steer)[0, 1])
        res[name] = {"planner_corr": r, "geometric_v1_corr": old.get(name), "frames": len(fr)}
        print(name, res[name], flush=True)
        if name == "hwy1":
            video(fr, top, "web/planner_hwy1.mp4")
        np.savez_compressed(f"results/planner_{name}.npz", curv=curv, steer=steer)
    json.dump(res, open("results/planner_night.json", "w"), indent=2)


if __name__ == "__main__":
    main()

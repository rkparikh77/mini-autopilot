"""Videos, figures and the 3D viewer's data.

    python render.py

  results/drive_<seg>.mp4   camera + segmentation, bird's-eye map, predicted vs real steering
  results/steering.png      curvature from the camera vs the steering wheel, all three drives
  results/segmentation.png  validation images: input, ground truth, prediction
  web/scenes/*.bin          labelled 3D point clouds for the browser viewer, plus web/scenes.json
"""
from __future__ import annotations

import json
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from prep import NAMES
from scene3d import CLASS_RGB, Depth, analyse
from train_seg import build, dev, to_input

BEV_RGB = np.array([[78, 70, 70], [255, 64, 64], [150, 150, 120], [0, 220, 110], [0, 0, 0]], np.uint8)


def bev_image(grid, scale=2):
    img = np.full(grid.shape + (3,), 18, np.uint8)
    ok = grid >= 0
    img[ok] = BEV_RGB[grid[ok]]
    img = np.kron(img, np.ones((scale, scale, 1), np.uint8))
    h, w = img.shape[:2]
    img[h - 6:h, w // 2 - 3:w // 2 + 3] = [255, 255, 255]                   # the car, bottom centre
    for m in range(10, 40, 10):                                             # range rings every 10 m
        img[h - int(m / 0.25 * scale), ::6] = [90, 90, 90]
    return img


def overlay(rgb, seg, alpha=0.45):
    over = rgb.astype(np.float32)
    col = CLASS_RGB[seg].astype(np.float32)
    mask = seg != 4
    over[mask] = (1 - alpha) * over[mask] + alpha * col[mask]
    return over.astype(np.uint8)


def drive_video(name, seg_model, depth):
    z = np.load(f"results/drive_{name}.npz")
    from drive import frames
    rgb = frames(os.path.join("..", "ml-data", "comma2k19", name, "video.hevc"))[: len(z["t"])]
    info = {d["segment"]: d for d in json.load(open("results/drive.json"))}[name]
    gain = info["gain_deg_per_inv_m"]
    path = f"results/drive_{name}.mp4"
    W, H = 512 + 300, 384 + 120
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "5",
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", path],
                          stdin=subprocess.PIPE)
    with torch.no_grad():
        for i in range(len(rgb)):
            seg = seg_model(to_input(torch.from_numpy(rgb[i:i + 1].copy()).to(dev))).argmax(1)[0].cpu().numpy().astype(np.uint8)
            r = analyse(rgb[i], seg, depth(rgb[i]))
            canvas = np.zeros((H, W, 3), np.uint8)
            canvas[:384, :512] = overlay(rgb[i], seg)
            b = bev_image(r["bev"])[:, ::1]
            bh, bw = b.shape[:2]
            b = np.array(Image.fromarray(b).resize((300, int(300 * bh / bw)), Image.NEAREST))
            canvas[:min(384, b.shape[0]), 512:] = b[:384]
            im = Image.fromarray(canvas)
            d = ImageDraw.Draw(im)
            # steering trace: predicted (scaled by the fitted gain) vs real, last 60 frames
            lo = max(0, i - 59)
            xs = np.arange(lo, i + 1)
            yscale = 120 / 80                                               # +-40 degrees fills the strip
            def pts(v):
                return [(int((k - lo) * W / 60), int(H - 60 - val * yscale)) for k, val in zip(xs, v)]
            if len(xs) > 1:
                d.line(pts(z["steer"][lo:i + 1]), fill=(255, 255, 255), width=2)
                d.line(pts(gain * z["smooth"][lo:i + 1]), fill=(212, 255, 58), width=2)
            d.text((8, 392), "steering wheel (CAN)", fill=(255, 255, 255))
            d.text((8, 406), "predicted from the camera", fill=(212, 255, 58))
            d.text((520, 8), "bird's-eye view, 40 m ahead", fill=(220, 220, 220))
            d.text((8, 8), f"{info['mean_speed_mps'] * 3.6:.0f} km/h   t = {z['t'][i]:.1f} s", fill=(255, 255, 255))
            ff.stdin.write(np.asarray(im).tobytes())
    ff.stdin.close()
    ff.wait()
    return path


def steering_figure():
    drives = json.load(open("results/drive.json"))
    fig, axes = plt.subplots(len(drives), 1, figsize=(10, 2.3 * len(drives)), sharex=True)
    for ax, info in zip(np.atleast_1d(axes), drives):
        z = np.load(f"results/drive_{info['segment']}.npz")
        ax.plot(z["t"], z["steer"], color="#1b1814", lw=1.8, label="steering wheel angle (CAN bus)")
        ax.plot(z["t"], info["gain_deg_per_inv_m"] * z["smooth"], color="#4269d0", lw=1.8, label="curvature predicted from the camera (scaled)")
        ax.set_ylabel("degrees")
        ax.set_title(f"{info['segment']}: {info['mean_speed_mps'] * 3.6:.0f} km/h, correlation r = {info['corr_best']:.2f}"
                     f" ({info['best_lag_s']:.1f} s lead)", fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc="upper right")
    np.atleast_1d(axes)[-1].set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig("results/steering.png", dpi=150)


def segmentation_figure(seg_model, X, Y, idx):
    fig, axes = plt.subplots(3, len(idx), figsize=(len(idx) * 2.6, 6))
    with torch.no_grad():
        for j, i in enumerate(idx):
            rgb, gt = np.array(X[i]), np.array(Y[i])
            pred = seg_model(to_input(torch.from_numpy(rgb[None]).to(dev))).argmax(1)[0].cpu().numpy()
            for r, img in enumerate((rgb, CLASS_RGB[gt], CLASS_RGB[pred])):
                axes[r, j].imshow(img); axes[r, j].axis("off")
    for r, t in enumerate(("camera", "human label", "model")):
        axes[r, 0].set_title(t, fontsize=9, loc="left")
    handles = [matplotlib.patches.Patch(color=CLASS_RGB[k] / 255, label=n) for k, n in enumerate(NAMES)]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("results/segmentation.png", dpi=140)


def export_scenes(seg_model, depth, frames_rgb, names):
    """Each scene: float32 xyz (metres, x right, y up, z forward), uint8 rgb, uint8 class."""
    os.makedirs("web/scenes", exist_ok=True)
    meta = []
    with torch.no_grad():
        for rgb, name in zip(frames_rgb, names):
            seg = seg_model(to_input(torch.from_numpy(rgb[None].copy()).to(dev))).argmax(1)[0].cpu().numpy().astype(np.uint8)
            r = analyse(rgb, seg, depth(rgb))
            keep = (r["labels"] != 4) & (r["points"][:, 2] < 45)
            p = r["points"][keep] * np.array([1, -1, 1])                    # camera y points down; viewers want y up
            col, lab = r["colors"][keep], r["labels"][keep]
            with open(f"web/scenes/{name}.bin", "wb") as f:
                f.write(p.astype(np.float32).tobytes()); f.write(col.astype(np.uint8).tobytes()); f.write(lab.astype(np.uint8).tobytes())
            Image.fromarray(overlay(rgb, seg)).save(f"web/scenes/{name}.jpg", quality=85)
            meta.append({"name": name, "points": int(len(p)), "camera_height_raw": round(r["raw_camera_height"], 2),
                         "horizon_row": round(r["horizon_row"], 1), "lane_offset": round(r["lane_offset"], 2), "lane_source": r["lane_source"]})
    json.dump(meta, open("web/scenes.json", "w"), indent=1)
    return meta


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default="ckpt/seg_mobilenet.pt")
    ap.add_argument("--encoder", default="mobilenet_v2")
    a = ap.parse_args()
    m = build(a.encoder, weights=None).to(dev).eval()
    m.load_state_dict(torch.load(a.seg, map_location=dev))
    depth = Depth(dev)
    X, Y = np.load("data/images.npy", mmap_mode="r"), np.load("data/masks.npy", mmap_mode="r")
    val = np.nonzero(np.load("data/val.npy"))[0]
    segmentation_figure(m, X, Y, val[[3, 40, 120, 300, 520]])
    steering_figure()
    for info in json.load(open("results/drive.json")):
        print("video", drive_video(info["segment"], m, depth), flush=True)
    from drive import frames
    picks, names = [], []
    for seg_name in ("hwy0", "hwy1", "hwy2"):
        f = frames(os.path.join("..", "ml-data", "comma2k19", seg_name, "video.hevc"))
        picks.append(f[120]); names.append(f"{seg_name}_t24")
    for i in val[[40, 120, 300]]:
        picks.append(np.array(X[i])); names.append(f"comma10k_{i}")
    print(export_scenes(m, depth, picks, names))


if __name__ == "__main__":
    main()

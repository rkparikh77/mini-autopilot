"""End-to-end planner: two camera frames + speed in, the next 10 s of driving out.

    python planner.py --epochs 20                 # trains on ../ml-data/comma2k19/train, writes ckpt/planner.pt

Inputs: frames at t-0.2 s and t (160x120, stacked into 6 channels), and current speed.
Outputs: K = 5 candidate paths, each 10 points (0.5 s ... 10 s ahead) of (forward, right) metres in
the car's frame, plus a confidence for each. Trained winner-takes-all: only the candidate closest to
what the driver actually did is pulled toward it, and the confidence head learns to pick it; this lets
the model keep distinct options (keep lane, drift left, curve right) instead of averaging them.

Targets come from where the car really went (comma2k19 ECEF pose, see paths.py). Validation is on whole
drives the model never saw: segments of one drive are consecutive minutes, so splitting by segment
would leak.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from paths import HORIZON_S, future_paths

dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml-data", "comma2k19", "train")
K, NH = 5, len(HORIZON_S)
PREV = 2                                         # previous frame is 2 steps (0.2 s) back at 10 fps
MEAN = torch.tensor([0.485, 0.456, 0.406] * 2).view(1, 6, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225] * 2).view(1, 6, 1, 1)


def drive_id(seg_dir):
    return os.path.basename(seg_dir).rsplit("_", 1)[0]          # chunk + dongle + start time, minus segment number


def split(seg_dirs, every=8):
    drives = sorted({drive_id(d) for d in seg_dirs})
    val = set(drives[::every])
    return [d for d in seg_dirs if drive_id(d) not in val], [d for d in seg_dirs if drive_id(d) in val]


def load_segments(seg_dirs):
    """Frames (N, 3, 120, 160) uint8 for all segments, plus per-frame path, speed, steer and valid mask."""
    X, P, S, ST, ok, seg_of = [], [], [], [], [], []
    for j, d in enumerate(seg_dirs):
        fr = np.load(os.path.join(d, "frames.npy"))
        z = np.load(os.path.join(d, "log.npz"))
        stride = int(z["stride"])
        path = future_paths(z["frame_t"], z["pos"], z["ori"])[::stride][:len(fr)]
        t = z["frame_t"][::stride][:len(fr)]
        fr = fr[:len(t)]
        valid = ~np.isnan(path).any((1, 2))
        valid[:PREV] = False
        X.append(fr); P.append(np.nan_to_num(path)); ok.append(valid); seg_of.append(np.full(len(fr), j))
        S.append(np.interp(t, z["speed_t"], z["speed"]))
        ST.append(-np.interp(t, z["steer_t"], z["steer"]))          # CAN is left-positive; paths are right-positive
    cat = np.concatenate
    return (torch.from_numpy(cat(X)).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(cat(P)).float(),
            torch.from_numpy(cat(S)).float(), cat(ST), cat(ok), cat(seg_of))


class Planner(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        net = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        w = net.conv1.weight.data
        net.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        net.conv1.weight.data = torch.cat([torch.zeros_like(w), w], 1)    # starts as "current frame only"; learns motion
        net.fc = nn.Identity()
        self.trunk = net
        self.head = nn.Sequential(nn.Linear(512 + 1, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, K * NH * 2 + K))

    def forward(self, x6, speed):
        h = self.head(torch.cat([self.trunk(x6), speed[:, None] / 30.0], 1))
        paths = h[:, :K * NH * 2].view(-1, K, NH, 2)
        # forward distance as speed x time + a learned correction keeps the forward axis well scaled
        base = torch.stack([speed[:, None] * torch.tensor(HORIZON_S, device=h.device), torch.zeros_like(speed[:, None]).expand(-1, NH)], -1)
        return paths * torch.tensor([5.0, 1.0], device=h.device) + base[:, None], h[:, K * NH * 2:]


def path_error(pred, target):
    """Per-candidate error (B, K): forward error counted at 1/10 weight, lateral at full weight."""
    d = (pred - target[:, None]).abs()
    return (d[..., 0] / 10 + d[..., 1]).mean(-1)


def wta_loss(paths, logits, target):
    err = path_error(paths, target)
    best = err.argmin(1)
    return err.gather(1, best[:, None]).mean() + 0.2 * F.cross_entropy(logits, best)


def batch(X, idx, flip=None):
    x = torch.cat([X[idx - PREV], X[idx]], 1).float() / 255
    if flip is not None:
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def predict(model, X, S, idx, bs=512):
    out_p, out_l = [], []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        p, l = model(batch(X, j), S[j])
        out_p.append(p); out_l.append(l)
    return torch.cat(out_p), torch.cat(out_l)


def evaluate(model, X, P, S, ST, idx, seg_of):
    """Errors of the most confident candidate (not the best of 5) and a straight-ahead baseline."""
    model.eval()
    paths, logits = predict(model, X, S, idx)
    top = paths[torch.arange(len(idx)), logits.argmax(1)].cpu()
    tgt, sp = P[idx.cpu()], S[idx].cpu()
    straight = torch.stack([sp[:, None] * torch.tensor(HORIZON_S), torch.zeros(len(idx), NH)], -1)
    h = {hs: k for k, hs in enumerate(HORIZON_S)}
    res = {}
    for name, p in (("planner", top), ("straight", straight)):
        lat = (p[..., 1] - tgt[..., 1]).abs()
        res[name] = {"lateral_err_2s_m": lat[:, h[2.0]].mean().item(), "lateral_err_4s_m": lat[:, h[4.0]].mean().item(),
                     "lateral_err_10s_m": lat[:, h[10.0]].mean().item(), "ade_m": (p - tgt).norm(dim=-1).mean().item()}
    # steering: curvature implied by the predicted 2 s point vs the steering wheel, per held-out segment
    k2 = h[2.0]
    curv = (2 * top[:, k2, 1] / (top[:, k2, 0] ** 2 + top[:, k2, 1] ** 2).clamp(min=1)).numpy()
    st = ST[idx.cpu().numpy()]
    segs = seg_of[idx.cpu().numpy()]
    rs = [np.corrcoef(curv[segs == s], st[segs == s])[0, 1] for s in np.unique(segs) if (segs == s).sum() > 50 and st[segs == s].std() > 0.5]
    res["planner"]["steer_corr_median"] = float(np.median(rs))
    res["planner"]["steer_corr_segments"] = len(rs)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max_segments", type=int, default=0)
    ap.add_argument("--out", default="ckpt/planner.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    segs = sorted(glob.glob(os.path.join(DATA, "*")))
    segs = [d for d in segs if os.path.exists(os.path.join(d, "log.npz"))]
    if a.max_segments:
        segs = segs[:a.max_segments]
    tr, va = split(segs)
    X, P, S, ST, ok, seg_of = load_segments(tr + va)
    n_tr = sum(len(np.load(os.path.join(d, "frames.npy"), mmap_mode="r")) for d in tr)
    idx_all = np.nonzero(ok)[0]
    tr_idx = torch.from_numpy(idx_all[idx_all < n_tr])
    va_idx = torch.from_numpy(idx_all[idx_all >= n_tr])
    print(f"{len(tr)} train / {len(va)} val segments ({len({drive_id(d) for d in va})} held-out drives); "
          f"{len(tr_idx)} / {len(va_idx)} frames; device={dev}", flush=True)
    X, P, S = X.to(dev), P.to(dev), S.to(dev)
    model = Planner().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr_idx) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    log, best, t0 = [], 1e9, time.time()
    for ep in range(a.epochs):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx))]
        tot = 0.0
        for b in range(len(tr_idx) // a.bs):
            j = perm[b * a.bs:(b + 1) * a.bs].to(dev)
            flip = torch.rand(len(j), device=dev) < 0.5
            x = batch(X, j, flip)
            x = x * (0.75 + 0.5 * torch.rand(len(j), 1, 1, 1, device=dev)) + 0.3 * torch.randn(len(j), 1, 1, 1, device=dev)
            tgt = P[j].clone()
            tgt[flip, :, 1] *= -1                                          # mirrored image: path bends the other way
            paths, logits = model(x, S[j])
            loss = wta_loss(paths, logits, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        r = evaluate(model, X, P.cpu(), S, ST, va_idx.to(dev), seg_of)
        log.append({"epoch": ep + 1, "train_loss": tot / (len(tr_idx) // a.bs), **{f"val_{k}": v for k, v in r["planner"].items()},
                    "minutes": (time.time() - t0) / 60})
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in log[-1].items()}, flush=True)
        if r["planner"]["lateral_err_4s_m"] < best:
            best = r["planner"]["lateral_err_4s_m"]
            os.makedirs(os.path.dirname(a.out), exist_ok=True)
            torch.save(model.state_dict(), a.out)
    model.load_state_dict(torch.load(a.out, map_location=dev))
    final = evaluate(model, X, P.cpu(), S, ST, va_idx.to(dev), seg_of)
    print("best checkpoint:", json.dumps(final), flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump({"val": final, "log": log, "train_segments": len(tr), "val_segments": len(va)}, open("results/planner.json", "w"), indent=2)


if __name__ == "__main__":
    main()

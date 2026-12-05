"""Train the road-scene segmentation model on comma10k.

    python train_seg.py --encoder resnet34 --out ckpt/seg_resnet34.pt
    python train_seg.py --encoder mobilenet_v2 --out ckpt/seg_mobilenet.pt     # the fast one

U-Net decoder on an ImageNet-pretrained encoder (segmentation_models.pytorch), trained with
cross-entropy + Dice. Lane markings are 0.6% of pixels, so Dice keeps them from being ignored.
Scored with IoU per class over the whole validation set (intersection / union of pixels).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from prep import NAMES

dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build(encoder, weights="imagenet"):
    return smp.Unet(encoder, encoder_weights=weights, classes=len(NAMES))


def to_input(x_uint8):
    """(B, H, W, 3) uint8 on any device -> normalized float (B, 3, H, W)."""
    x = x_uint8.permute(0, 3, 1, 2).float() / 255
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x, y):
    """Horizontal flip and per-image brightness/contrast jitter (x already normalized)."""
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    y = torch.where(flip[:, None, None], y.flip(-1), y)
    g = 1 + 0.3 * (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5)
    b = 0.3 * (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5)
    return x * g + b, y


@torch.no_grad()
def evaluate(model, X, Y, idx, bs=16):
    model.eval()
    tp = fp = fn = 0
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        pred = model(to_input(torch.from_numpy(X[j]).to(dev))).argmax(1)
        s = smp.metrics.get_stats(pred, torch.from_numpy(Y[j]).long().to(dev), mode="multiclass", num_classes=len(NAMES))
        tp, fp, fn = tp + s[0].sum(0), fp + s[1].sum(0), fn + s[2].sum(0)
    model.train()
    iou = (tp / (tp + fp + fn)).cpu().numpy()
    return {n: float(v) for n, v in zip(NAMES, iou)}, float(iou.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="start from these weights, to train an existing model for more epochs")
    a = ap.parse_args()
    torch.manual_seed(0)
    X, Y = np.load("data/images.npy", mmap_mode="r"), np.load("data/masks.npy", mmap_mode="r")
    val = np.load("data/val.npy")
    tr_idx, va_idx = np.nonzero(~val)[0], np.nonzero(val)[0]
    model = build(a.encoder).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
    dice = smp.losses.DiceLoss("multiclass")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    per_epoch = len(tr_idx) // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * per_epoch, pct_start=0.05)
    print(f"{a.encoder}: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params, {len(tr_idx)} train / {len(va_idx)} val, "
          f"device={dev}", flush=True)
    rng, best, log, t0 = np.random.default_rng(0), -1.0, [], time.time()
    for ep in range(a.epochs):
        order = rng.permutation(tr_idx)
        for b in range(per_epoch):
            j = np.sort(order[b * a.bs:(b + 1) * a.bs])                  # sorted reads are faster on a memmap
            x = to_input(torch.from_numpy(X[j]).to(dev))
            y = torch.from_numpy(Y[j]).long().to(dev)
            x, y = augment(x, y)
            out = model(x)
            loss = F.cross_entropy(out, y) + dice(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        per_class, miou = evaluate(model, X, Y, va_idx)
        log.append({"epoch": ep + 1, "miou": miou, "iou": per_class, "minutes": (time.time() - t0) / 60})
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in log[-1].items() if k != "iou"},
              {k: round(v, 3) for k, v in per_class.items()}, flush=True)
        if miou > best:
            best = miou
            os.makedirs(os.path.dirname(a.out), exist_ok=True)
            torch.save(model.state_dict(), a.out)
    json.dump({"encoder": a.encoder, "best_miou": best, "log": log}, open(a.out.replace(".pt", ".json"), "w"), indent=2)


if __name__ == "__main__":
    main()

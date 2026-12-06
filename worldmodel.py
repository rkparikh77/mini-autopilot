"""Action-conditioned world model: a learned driving simulator.

    python worldmodel.py encode                  # TAESD latents for every comma2k19 frame (once)
    python worldmodel.py train --epochs 40       # writes ckpt/worldmodel.pt
    python worldmodel.py eval                    # next-frame and 5 s rollout quality, action control

Given the last 4 frames (0.8 s) and an action (how the car moves in the next 0.2 s: forward, sideways,
yaw), it generates the next frame. Applied to its own output it "dreams" a drive, and a policy can
be tested inside it, closed-loop: the idea behind Tesla's neural world simulator, at laptop scale.

- Frames are compressed 58x by TAESD (a small distilled Stable Diffusion autoencoder) into 4x15x20
  latents; the dynamics model never sees pixels.
- Dynamics: a U-Net denoises the next latent, with the 4 context latents stacked as input channels
  and the action and flow time as FiLM conditioning (the design of DIAMOND, Alonso et al., 2024).
- Training objective: conditional flow matching (rectified flow), x_s = s * x1 + (1 - s) * noise,
  regress the velocity x1 - noise; sampling integrates it in a few Euler steps.
- Context latents get random Gaussian noise during training (level given to the model), so it learns to
  correct its own small errors instead of compounding them over long dreams.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from paths import quat_to_rot
from planner import DATA, dev, drive_id, split

CTX, STEP = 4, 2                     # 4 context frames, 0.2 s apart (2 frames at 10 fps)


# ---------- data ----------

def ego_motion(t, pos, ori, frame_idx, dt_frames):
    """Motion of the car from each frame to dt_frames later, in the car's frame at the start:
    (forward m, right m, yaw rad; positive yaw = turning right). NaN past the end of the log."""
    R = quat_to_rot(ori)
    i = np.asarray(frame_idx)
    j = i + dt_frames
    out = np.full((len(i), 3), np.nan)
    ok = j < len(t)
    d = np.einsum("nji,nj->ni", R[i[ok]], pos[j[ok]] - pos[i[ok]])
    rel = np.einsum("nji,njk->nik", R[i[ok]], R[j[ok]])                  # R_i^T R_j
    out[ok] = np.stack([d[:, 0], d[:, 1], np.arctan2(rel[:, 1, 0], rel[:, 0, 0])], -1)
    return out


def encode_all(bs=256):
    from diffusers import AutoencoderTiny
    ae = AutoencoderTiny.from_pretrained("madebyollin/taesd").eval()
    for d in sorted(glob.glob(os.path.join(DATA, "*"))):
        out = os.path.join(d, "latents.npy")
        if os.path.exists(out) or not os.path.exists(os.path.join(d, "log.npz")):
            continue
        fr = np.load(os.path.join(d, "frames.npy"))
        zs = []
        with torch.no_grad():
            for i in range(0, len(fr), bs):
                x = torch.from_numpy(fr[i:i + bs]).permute(0, 3, 1, 2).float() / 127.5 - 1
                zs.append(ae.encode(x).latents.half().numpy())
        z = np.load(os.path.join(d, "log.npz"))
        stride = int(z["stride"])
        act = ego_motion(z["frame_t"], z["pos"], z["ori"], np.arange(len(fr)) * stride, STEP * stride)
        np.save(out, np.concatenate(zs))
        np.save(os.path.join(d, "actions.npy"), act.astype(np.float32))
        print("encoded", os.path.basename(d), len(fr), flush=True)


def load(seg_dirs):
    Z, A, idx, seg_of, off = [], [], [], [], 0
    for j, d in enumerate(seg_dirs):
        z = np.load(os.path.join(d, "latents.npy"))
        a = np.load(os.path.join(d, "actions.npy"))
        n = len(z)
        i = np.arange(CTX * STEP - STEP, n - STEP)                         # needs 3 earlier context frames and a target
        i = i[~np.isnan(a[i]).any(1)]
        Z.append(z); A.append(np.nan_to_num(a)); idx.append(i + off); seg_of.append(np.full(len(i), j)); off += n
    c = np.concatenate
    return torch.from_numpy(c(Z)), torch.from_numpy(c(A)), torch.from_numpy(c(idx)), c(seg_of)


# ---------- model ----------

def embed(t, dim):
    f = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = t.float()[:, None] * 1000 * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Res(nn.Module):
    def __init__(self, cin, cout, cdim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.film = nn.Linear(cdim, 2 * cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.film(c)[:, :, None, None].chunk(2, 1)
        h = self.c2(F.silu(self.n2(h) * (1 + s) + b))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.n, self.a = nn.GroupNorm(8, ch), nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        t = self.n(x).flatten(2).transpose(1, 2)
        return x + self.a(t, t, t, need_weights=False)[0].transpose(1, 2).view(b, c, h, w)


class Dynamics(nn.Module):
    """U-Net on 16x20 latents (15x20 padded): noisy next latent (4) + context latents (16) in, velocity out."""

    def __init__(self, ch=128, adim=3):
        super().__init__()
        cdim = 4 * ch
        self.t_mlp = nn.Sequential(nn.Linear(ch, cdim), nn.SiLU(), nn.Linear(cdim, cdim))
        self.a_mlp = nn.Sequential(nn.Linear(adim + 1, cdim), nn.SiLU(), nn.Linear(cdim, cdim))   # action + context-noise level
        self.ch = ch
        self.inp = nn.Conv2d(4 + 4 * CTX, ch, 3, padding=1)
        self.d1 = nn.ModuleList([Res(ch, ch, cdim), Res(ch, ch, cdim)])
        self.down1 = nn.Conv2d(ch, 2 * ch, 3, 2, 1)                                   # 16x20 -> 8x10
        self.d2 = nn.ModuleList([Res(2 * ch, 2 * ch, cdim), Res(2 * ch, 2 * ch, cdim)])
        self.down2 = nn.Conv2d(2 * ch, 2 * ch, 3, 2, 1)                               # 8x10 -> 4x5
        self.mid = nn.ModuleList([Res(2 * ch, 2 * ch, cdim), Res(2 * ch, 2 * ch, cdim)])
        self.mid_attn = Attn(2 * ch)
        self.up2 = nn.ConvTranspose2d(2 * ch, 2 * ch, 4, 2, 1)
        self.u2 = nn.ModuleList([Res(4 * ch, 2 * ch, cdim), Res(2 * ch, 2 * ch, cdim)])
        self.u2_attn = Attn(2 * ch)
        self.up1 = nn.ConvTranspose2d(2 * ch, ch, 4, 2, 1)
        self.u1 = nn.ModuleList([Res(2 * ch, ch, cdim), Res(ch, ch, cdim)])
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 4, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, s, ctx, action, ctx_noise):
        c = self.t_mlp(embed(s, self.ch)) + self.a_mlp(torch.cat([action, ctx_noise[:, None]], 1))
        h = self.inp(F.pad(torch.cat([x, ctx.flatten(1, 2)], 1), (0, 0, 0, 1)))
        for blk in self.d1:
            h = blk(h, c)
        s1 = h
        h = self.down1(h)
        for blk in self.d2:
            h = blk(h, c)
        s2 = h
        h = self.down2(h)
        for blk in self.mid:
            h = blk(h, c)
        h = self.mid_attn(h)
        h = self.up2(h)
        h = self.u2[0](torch.cat([h, s2], 1), c); h = self.u2[1](h, c); h = self.u2_attn(h)
        h = self.up1(h)
        h = self.u1[0](torch.cat([h, s1], 1), c); h = self.u1[1](h, c)
        return self.out(h)[:, :, :15]


def context(Z, idx):
    """(B, CTX, 4, 15, 20) latents at idx - 6, -4, -2, 0 (10 fps frames)."""
    offs = torch.arange(-(CTX - 1) * STEP, 1, STEP, device=idx.device)
    return Z[idx[:, None] + offs].float()


@torch.no_grad()
def sample(model, ctx, action, steps=8, ctx_noise=0.05, seed=None):
    g = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    x = torch.randn((len(ctx), 4, 15, 20), generator=g).to(ctx.device)
    lvl = torch.full((len(ctx),), ctx_noise, device=ctx.device)
    ctx = ctx + ctx_noise * torch.randn_like(ctx)
    for k in range(steps):
        s = torch.full((len(ctx),), k / steps, device=ctx.device)
        x = x + model(x, s, ctx, action, lvl) / steps
    return x


@torch.no_grad()
def dream(model, ctx, actions, steps=8, seed=0):
    """Autoregressive rollout: ctx (B, CTX, 4, 15, 20), actions (B, T, 3) normalized -> (B, T, 4, 15, 20)."""
    out = []
    for k in range(actions.shape[1]):
        nxt = sample(model, ctx, actions[:, k], steps, seed=seed + k)
        out.append(nxt)
        ctx = torch.cat([ctx[:, 1:], nxt[:, None]], 1)
    return torch.stack(out, 1)


# ---------- training / evaluation ----------

def main_train(a):
    torch.manual_seed(0)
    segs = [d for d in sorted(glob.glob(os.path.join(DATA, "*"))) if os.path.exists(os.path.join(d, "latents.npy"))]
    tr, va = split(segs)
    Z, A, tr_idx, _ = load(tr)
    A_mean, A_std = A[tr_idx].mean(0), A[tr_idx].std(0)
    Z, A, tr_idx = Z.to(dev), ((A - A_mean) / A_std).to(dev), tr_idx.to(dev)
    model = Dynamics().to(dev)
    print(f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M params, {len(tr_idx)} training transitions, "
          f"{len(tr)} train / {len(va)} val segments", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    per = len(tr_idx) // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * per, pct_start=0.03)
    ema = [p.detach().clone() for p in model.parameters()]
    log, t0 = [], time.time()
    for ep in range(a.epochs):
        perm = tr_idx[torch.randperm(len(tr_idx), device=dev)]
        tot = 0.0
        for b in range(per):
            j = perm[b * a.bs:(b + 1) * a.bs]
            ctx, x1, act = context(Z, j), Z[j + STEP].float(), A[j]
            lvl = torch.rand(len(j), device=dev) * 0.3 * (torch.rand(len(j), device=dev) < 0.7)
            ctx = ctx + lvl.view(-1, 1, 1, 1, 1) * torch.randn_like(ctx)
            drop = torch.rand(len(j), 1, device=dev) < 0.1                    # sometimes hide the action: unconditional too
            act = torch.where(drop, torch.zeros_like(act), act)
            s = torch.rand(len(j), device=dev)
            noise = torch.randn_like(x1)
            xs = s.view(-1, 1, 1, 1) * x1 + (1 - s.view(-1, 1, 1, 1)) * noise
            loss = F.mse_loss(model(xs, s, ctx, act, lvl), x1 - noise)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                for e, p in zip(ema, model.parameters()):
                    e.lerp_(p, 1 - 0.999)
            tot += loss.item()
        log.append({"epoch": ep + 1, "loss": tot / per, "minutes": (time.time() - t0) / 60})
        print(log[-1], flush=True)
        state = {k: v for k, v in model.state_dict().items()}
        for (name, _), e in zip(model.named_parameters(), ema):
            state[name] = e
        os.makedirs("ckpt", exist_ok=True)
        torch.save({"model": state, "A_mean": A_mean, "A_std": A_std}, a.out)
    json.dump({"log": log}, open("results/worldmodel_train.json", "w"), indent=2)


def load_model(path="ckpt/worldmodel.pt"):
    ck = torch.load(path, map_location=dev)
    m = Dynamics().to(dev)
    m.load_state_dict(ck["model"])
    return m.eval(), ck["A_mean"].to(dev), ck["A_std"].to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["encode", "train", "eval"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default="ckpt/worldmodel.pt")
    a = ap.parse_args()
    if a.cmd == "encode":
        encode_all()
    elif a.cmd == "train":
        main_train(a)
    else:
        from wm_eval import main as ev
        ev()


if __name__ == "__main__":
    main()

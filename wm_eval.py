"""World model evaluation, all on held-out drives.  python worldmodel.py eval

1. One step (0.2 s ahead): PSNR of the generated frame vs the real one, against copying the last frame.
2. Dreams: 5 s (25 steps) generated from 0.8 s of real context and the real actions; PSNR per step.
3. Action control: same start, three steering commands; does the generated road turn the commanded way?
   Measured as the horizontal image shift between the left-turn and right-turn dreams.
4. Closed loop: the planner drives inside the world model for 10 s (it sees only generated frames).
"""
from __future__ import annotations

import glob
import json
import os

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from planner import DATA, MEAN, STD, Planner, dev, split
from worldmodel import STEP, context, dream, load, load_model, sample

N_START, ROLL = 64, 25


def decoder():
    from diffusers import AutoencoderTiny
    return AutoencoderTiny.from_pretrained("madebyollin/taesd").to(dev).eval()


@torch.no_grad()
def to_rgb(ae, z):
    """latents (..., 4, 15, 20) -> uint8-range float images (..., 3, 120, 160) in [0, 1]."""
    shp = z.shape[:-3]
    x = ae.decode(z.reshape(-1, 4, 15, 20).float()).sample.clamp(-1, 1)
    return ((x + 1) / 2).reshape(*shp, 3, 120, 160)


def psnr(a, b):
    return (10 * torch.log10(1 / ((a - b) ** 2).mean((-1, -2, -3)).clamp(min=1e-8))).mean().item()


def shift(a, b, max_shift=40):
    """Horizontal shift (pixels) that best aligns image b onto a, from column-mean brightness profiles."""
    pa, pb = a.mean((0, 1)), b.mean((0, 1))
    pa, pb = pa - pa.mean(), pb - pb.mean()
    # least squared difference, not the largest dot product: a dot product rewards sliding toward the bright side of any gradient
    m = max_shift
    return min(range(-m, m + 1), key=lambda s: float(((pa[m:-m] - pb.roll(s)[m:-m]) ** 2).mean()))


def path_to_action(path_pts, speed, dt=0.2):
    """Planner's most confident path -> the next 0.2 s of motion (forward, right, yaw) by constant curvature."""
    x, y = path_pts[:, 1, 0], path_pts[:, 1, 1]                          # the 1.0 s point
    k = 2 * y / (x ** 2 + y ** 2).clamp(min=1)
    d = speed * dt
    return torch.stack([d, k * d ** 2 / 2, k * d], 1)


def main():
    torch.manual_seed(0)
    segs = [d for d in sorted(glob.glob(os.path.join(DATA, "*"))) if os.path.exists(os.path.join(d, "latents.npy"))]
    _, va = split(segs)
    Z, A, idx, seg_of = load(va)
    model, A_mean, A_std = load_model()
    ae = decoder()
    Z, A = Z.to(dev), A.to(dev)
    An = (A - A_mean) / A_std
    rng = np.random.default_rng(0)
    # starting points with a full 5 s of real future in the same segment
    starts = []
    for s in rng.permutation(np.unique(seg_of)):
        cand = idx[torch.from_numpy(seg_of == s)].numpy()
        cand = cand[cand + ROLL * STEP <= cand.max() + STEP]
        if len(cand):
            starts += list(rng.choice(cand, min(4, len(cand)), replace=False))
        if len(starts) >= N_START:
            break
    st = torch.tensor(starts[:N_START], device=dev)
    res = {}

    # 1 + 2: one step and 5 s dreams with the real actions
    ctx = context(Z, st)
    acts = torch.stack([An[st + k * STEP] for k in range(ROLL)], 1)
    dreams = dream(model, ctx, acts)
    real = torch.stack([Z[st + (k + 1) * STEP] for k in range(ROLL)], 1).float()
    d_rgb, r_rgb = to_rgb(ae, dreams), to_rgb(ae, real)
    last = to_rgb(ae, Z[st].float())[:, None].expand_as(r_rgb)
    res["psnr_by_step"] = {"world_model": [psnr(d_rgb[:, k], r_rgb[:, k]) for k in range(ROLL)],
                           "copy_last_frame": [psnr(last[:, k], r_rgb[:, k]) for k in range(ROLL)]}
    res["one_step_psnr"] = {"world_model": res["psnr_by_step"]["world_model"][0], "copy_last_frame": res["psnr_by_step"]["copy_last_frame"][0]}
    res["psnr_5s"] = {"world_model": res["psnr_by_step"]["world_model"][-1], "copy_last_frame": res["psnr_by_step"]["copy_last_frame"][-1]}
    print(json.dumps({k: res[k] for k in ("one_step_psnr", "psnr_5s")}), flush=True)

    # 3: action control. Same start, the real speed, yaw of -/0/+ 0.01 rad per 0.2 s (0.1 rad over 2 s: ~12 px of image shift each way,
    # inside the shift search window; a stronger turn saturates it)
    ctrl = {}
    base = A[st].clone()
    for name, yaw in (("left", -0.01), ("straight", 0.0), ("right", 0.01)):
        a = base.clone(); a[:, 1] = yaw * a[:, 0] / 2; a[:, 2] = yaw
        ctrl[name] = to_rgb(ae, dream(model, ctx, ((a - A_mean) / A_std)[:, None].expand(-1, 10, -1).contiguous()))
    shifts = np.array([shift(ctrl["right"][i, -1], ctrl["left"][i, -1]) for i in range(len(st))])
    # turning right moves the scene left in the image: the right-turn frame matches the left-turn frame shifted left
    res["action_control"] = {"right_vs_left_shift_px_median": float(np.median(shifts)),
                             "share_turning_the_commanded_way": float(np.mean(shifts < 0)), "starts": len(st)}
    print(json.dumps(res["action_control"]), flush=True)

    # 4: closed loop, the planner drives inside the world model for 10 s
    planner = Planner(pretrained=False).to(dev).eval()
    planner.load_state_dict(torch.load("ckpt/planner.pt", map_location=dev))
    m, sp = 8, A[st[:8], 0] / 0.2
    c = ctx[:m].clone()
    frames, yaws = [], []
    with torch.no_grad():
        for k in range(50):
            rgb = to_rgb(ae, c[:, -2:])                                        # frames t - 0.2 s and t
            x6 = (torch.cat([rgb[:, 0], rgb[:, 1]], 1) - MEAN.to(dev)) / STD.to(dev)
            paths, logits = planner(x6, sp)
            act = path_to_action(paths[torch.arange(m), logits.argmax(1)], sp)
            nxt = sample(model, c, (act - A_mean) / A_std, seed=1000 + k)
            c = torch.cat([c[:, 1:], nxt[:, None]], 1)
            frames.append(to_rgb(ae, nxt).cpu()); yaws.append(act[:, 2].cpu())
    yaws = torch.stack(yaws, 1)
    res["closed_loop"] = {"seconds": 10, "drives": m, "mean_abs_yaw_rate_deg_s": float(yaws.abs().mean() / 0.2 * 180 / np.pi)}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/worldmodel.json", "w"), indent=2)

    # figures
    to_np = lambda t: (t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    ks = [0, 4, 9, 14, 24]
    fig, ax = plt.subplots(6, len(ks), figsize=(len(ks) * 2.2, 6 * 1.75))
    for r in range(3):
        for j, k in enumerate(ks):
            ax[2 * r, j].imshow(to_np(r_rgb[r, k])); ax[2 * r + 1, j].imshow(to_np(d_rgb[r, k]))
            ax[2 * r, j].set_title(f"real  +{(k + 1) * 0.2:.1f} s" if r == 0 else "", fontsize=8)
            ax[2 * r + 1, j].set_title(f"dreamed  +{(k + 1) * 0.2:.1f} s" if r == 0 else "", fontsize=8)
    for a_ in ax.flat:
        a_.axis("off")
    fig.tight_layout(); fig.savefig("results/wm_rollout.png", dpi=130)

    fig, ax = plt.subplots(3, 3, figsize=(7, 4.4))
    for r in range(3):
        for j, name in enumerate(("left", "straight", "right")):
            ax[r, j].imshow(to_np(ctrl[name][r, -1])); ax[r, j].axis("off")
            if r == 0:
                ax[r, j].set_title(f"steer {name}, 2 s", fontsize=9)
    fig.tight_layout(); fig.savefig("results/wm_actions.png", dpi=140)

    gif = [np.concatenate([to_np(frames[k][i]) for i in range(4)], 1) for k in range(50)]
    imageio.mimsave("results/wm_closed_loop.gif", gif, duration=0.2, loop=0)
    fig, a_ = plt.subplots(figsize=(6, 3.2))
    for name, color in (("world_model", "#4269d0"), ("copy_last_frame", "#9498a0")):
        a_.plot(np.arange(1, ROLL + 1) * 0.2, res["psnr_by_step"][name], color=color, lw=2.2, label=name.replace("_", " "))
    a_.set_xlabel("seconds into the dream"); a_.set_ylabel("PSNR vs the real video (dB)"); a_.legend(frameon=False)
    a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("results/wm_psnr.png", dpi=150)
    print(json.dumps(res["closed_loop"]), flush=True)


if __name__ == "__main__":
    main()

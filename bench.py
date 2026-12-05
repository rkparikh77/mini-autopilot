"""How fast does it run, and what makes it faster? Frames per second at 512x384, batch 1.

    python bench.py

Compared for each trained encoder: PyTorch on the Apple GPU (fp32 and fp16), ONNX Runtime on the
CPU, and ONNX Runtime through Core ML (which can use the Neural Engine). Also the full 3D pipeline
per frame (segmentation + depth + ground plane + bird's-eye view + steering). Accuracy of each
variant is re-checked on 200 validation images, because a faster model that is wrong is no help.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch

from prep import NAMES
from scene3d import Depth, analyse
from train_seg import build, dev, to_input

N_WARM, N = 10, 60


def timeit(fn):
    for _ in range(N_WARM):
        fn()
    if dev.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        fn()
    if dev.type == "mps":
        torch.mps.synchronize()
    return N / (time.perf_counter() - t0)


def miou_of(predict, X, Y, idx):
    tp = fp = fn = 0
    for i in idx:
        pred = torch.from_numpy(predict(np.array(X[i:i + 1]))).long()
        s = smp.metrics.get_stats(pred, torch.from_numpy(np.array(Y[i:i + 1])).long(), mode="multiclass", num_classes=len(NAMES))
        tp, fp, fn = tp + s[0].sum(0), fp + s[1].sum(0), fn + s[2].sum(0)
    return float((tp / (tp + fp + fn)).mean())


def main():
    X, Y = np.load("data/images.npy", mmap_mode="r"), np.load("data/masks.npy", mmap_mode="r")
    val_idx = np.nonzero(np.load("data/val.npy"))[0][:200]
    frame = torch.from_numpy(np.array(X[val_idx[0]:val_idx[0] + 1]))
    rows = []
    trained = [(e, c) for e, c in (("resnet34", "ckpt/seg_resnet34.pt"), ("mobilenet_v2", "ckpt/seg_mobilenet.pt")) if os.path.exists(c)]
    for enc, ck in trained:
        if not os.path.exists(ck):
            continue
        m = build(enc, weights=None).to(dev).eval()
        m.load_state_dict(torch.load(ck, map_location=dev))
        x32 = to_input(frame.to(dev))
        with torch.no_grad():
            rows.append({"encoder": enc, "runtime": "PyTorch, Apple GPU, fp32", "fps": timeit(lambda: m(x32).argmax(1)),
                         "miou": miou_of(lambda a: m(to_input(torch.from_numpy(a).to(dev))).argmax(1).cpu().numpy(), X, Y, val_idx)})
            mh = build(enc, weights=None).to(dev).eval()
            mh.load_state_dict(torch.load(ck, map_location=dev))
            mh = mh.half()
            x16 = x32.half()
            rows.append({"encoder": enc, "runtime": "PyTorch, Apple GPU, fp16", "fps": timeit(lambda: mh(x16).argmax(1)),
                         "miou": miou_of(lambda a: mh(to_input(torch.from_numpy(a).to(dev)).half()).argmax(1).cpu().numpy(), X, Y, val_idx)})
        path = f"ckpt/{enc}.onnx"
        mc = build(enc, weights=None).eval()
        mc.load_state_dict(torch.load(ck, map_location="cpu"))
        torch.onnx.export(mc, (to_input(frame),), path, input_names=["x"], output_names=["logits"], opset_version=17, dynamo=False)
        xin = to_input(frame).numpy()
        for prov, label in (("CPUExecutionProvider", "ONNX Runtime, CPU"), ("CoreMLExecutionProvider", "ONNX Runtime, Core ML")):
            s = ort.InferenceSession(path, providers=[prov, "CPUExecutionProvider"])
            run = lambda a, s=s: s.run(None, {"x": to_input(torch.from_numpy(a)).numpy()})[0].argmax(1)
            rows.append({"encoder": enc, "runtime": label, "fps": timeit(lambda s=s: s.run(None, {"x": xin})),
                         "miou": miou_of(run, X, Y, val_idx)})
        for r in rows[-4:]:
            print(f"{r['encoder']:12s} {r['runtime']:28s} {r['fps']:7.1f} fps   mIoU {r['miou']:.4f}", flush=True)

    # the whole pipeline on one frame, fastest segmentation variant
    enc, ck = trained[-1]                                              # the fastest trained encoder
    m = build(enc, weights=None).to(dev).eval()
    m.load_state_dict(torch.load(ck, map_location=dev))
    depth = Depth(dev)
    rgb = np.array(X[val_idx[0]])

    def full():
        with torch.no_grad():
            seg = m(to_input(torch.from_numpy(rgb[None]).to(dev))).argmax(1)[0].cpu().numpy()
        analyse(rgb, seg, depth(rgb))
    pipe = {"pipeline": f"segmentation ({enc}) + metric depth + ground plane + BEV + steering, Apple GPU",
            "fps": timeit(full)}
    with torch.no_grad():
        pipe["depth_only_fps"] = timeit(lambda: depth(rgb))
    print(pipe)
    json.dump({"segmentation": rows, "pipeline": pipe, "device": str(dev)}, open("results/speed.json", "w"), indent=2)


if __name__ == "__main__":
    main()

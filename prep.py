"""Resize comma10k to 512x384 and turn mask colours into class numbers.

    python prep.py --raw /path/to/comma10k          # folder with imgs/ and masks/

Classes and colours, from the comma10k README:
  0 road            #402020
  1 lane markings   #ff0000
  2 undrivable      #808060
  3 movable         #00ff66   (vehicles, people, animals)
  4 my car          #cc00ff   (the hood and anything mounted inside)

Validation set: every image whose file name ends in "9.png" (10%), the split the comma10k
community uses. Output is a memory-mapped uint8 array so training never decodes PNGs.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

W, H = 512, 384
NAMES = ["road", "lane markings", "undrivable", "movable", "my car"]
COLORS = np.array([[0x40, 0x20, 0x20], [0xff, 0x00, 0x00], [0x80, 0x80, 0x60], [0x00, 0xff, 0x66], [0xcc, 0x00, 0xff]])


def to_classes(rgb: np.ndarray) -> np.ndarray:
    """Nearest listed colour, so a stray anti-aliased pixel still gets a class."""
    d = ((rgb[:, :, None, :].astype(np.int32) - COLORS[None, None]) ** 2).sum(-1)
    return d.argmin(-1).astype(np.uint8)


def load(args):
    raw, name = args
    img = Image.open(os.path.join(raw, "imgs", name)).convert("RGB").resize((W, H), Image.BILINEAR)
    mask = Image.open(os.path.join(raw, "masks", name)).convert("RGB").resize((W, H), Image.NEAREST)
    return np.asarray(img), to_classes(np.asarray(mask))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml-data", "comma10k"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    names = sorted(set(os.listdir(os.path.join(a.raw, "imgs"))) & set(os.listdir(os.path.join(a.raw, "masks"))))
    os.makedirs("data", exist_ok=True)
    X = np.lib.format.open_memmap("data/images.npy", "w+", np.uint8, (len(names), H, W, 3))
    Y = np.lib.format.open_memmap("data/masks.npy", "w+", np.uint8, (len(names), H, W))
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (img, m) in enumerate(ex.map(load, [(a.raw, n) for n in names], chunksize=32)):
            X[i], Y[i] = img, m
    X.flush(); Y.flush()
    val = np.array([n.endswith("9.png") for n in names])
    np.save("data/val.npy", val)
    np.save("data/names.npy", np.array(names))
    freq = np.bincount(Y[::10].ravel(), minlength=5) / Y[::10].size
    print(f"{len(names)} images ({val.sum()} validation); class share of pixels:",
          {n: round(float(f), 3) for n, f in zip(NAMES, freq)})

"""Download comma2k19 segments for the planner and world model, without downloading whole 9 GB chunks.

    python fetch_comma2k19.py --segments 200 --out ../ml-data/comma2k19/train

comma2k19 is stored as zip chunks on Hugging Face. A zip's table of contents sits at its end, so
HTTP range requests can read single files out of it. For each 1-minute segment this keeps:
  frames.npy   uint8 (N, 120, 160, 3), video decoded at 10 fps (every 2nd frame of 20 fps)
  log.npz      frame times, ECEF positions and orientations of every frame (the path the car drove),
               CAN steering angle and speed with their timestamps
Segments are spread over chunks for variety; segments slower than 10 m/s on average are skipped.
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import urllib.request
import zipfile

import numpy as np

URL = "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_{}.zip"
H, W, STRIDE = 120, 160, 2


class HTTPRange(io.RawIOBase):
    """A seekable read-only file over HTTP range requests."""

    def __init__(self, url):
        self.pos = 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.size, self.url = int(r.headers["Content-Length"]), r.url

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def decode(hevc: bytes) -> np.ndarray:
    cmd = ["ffmpeg", "-loglevel", "error", "-f", "hevc", "-i", "pipe:0", "-vf",
           f"select=not(mod(n\\,{STRIDE})),scale={W}:{H}:flags=area", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(cmd, input=hevc, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=int, default=200)
    ap.add_argument("--chunks", default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml-data", "comma2k19", "train"))
    a = ap.parse_args()
    chunks = [int(c) for c in a.chunks.split(",")]
    per_chunk = -(-a.segments // len(chunks))
    os.makedirs(a.out, exist_ok=True)
    done = len([d for d in os.listdir(a.out) if os.path.exists(os.path.join(a.out, d, "log.npz"))])
    for c in chunks:
        z = zipfile.ZipFile(io.BufferedReader(HTTPRange(URL.format(c)), buffer_size=4 << 20))
        segs = sorted({n.rsplit("/", 1)[0] for n in z.namelist() if n.endswith("/video.hevc")})
        rng = np.random.default_rng(c)
        taken = 0
        for s in rng.permutation(segs):
            if taken >= per_chunk or done >= a.segments:
                break
            name = s.replace("/", "_").replace("|", "_")
            d = os.path.join(a.out, name)
            if os.path.exists(os.path.join(d, "log.npz")):
                taken += 1
                continue
            r = lambda rel: np.load(io.BytesIO(z.read(f"{s}/{rel}")))
            speed = r("processed_log/CAN/speed/value").reshape(-1)
            if speed.mean() < 10.0:
                continue
            frames = decode(z.read(f"{s}/video.hevc"))
            ft = r("global_pose/frame_times")
            n = min(len(frames), (len(ft) + STRIDE - 1) // STRIDE)
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, "frames.npy"), frames[:n])
            np.savez(os.path.join(d, "log.npz"), frame_t=ft, pos=r("global_pose/frame_positions"),
                     ori=r("global_pose/frame_orientations"), steer_t=r("processed_log/CAN/steering_angle/t"),
                     steer=r("processed_log/CAN/steering_angle/value"), speed_t=r("processed_log/CAN/speed/t"),
                     speed=speed, stride=STRIDE, source=s)
            taken += 1
            done += 1
            print(f"{done}/{a.segments} chunk {c} {name}: {n} frames, {speed.mean():.1f} m/s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The policy on still front-camera images, no simulator. Training environment, from the repository root:

  python scripts/demo.py --ckpt weights/challenge/s1/ckpt-final.pt --images f0.jpg f1.jpg f2.jpg f3.jpg --speed 8 --png plan.png

Images oldest first, --dt s apart (default 0.5), the last one now; one image works too. Prints JSON: per command the model's plan and the served
plan at 0.5 .. 4 s (laosiji/serve/infer.py), x forward and y left of the rear axle (m), yaw left (rad), v (m/s; served: mean over the 0.5 s
before), and the time of each decision in ms. --png draws each command's model plan over the newest image. --camera: a JSON camera (K, D, R, t),
default nuPlan's front camera.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from laosiji.serve.infer import COMMANDS, Infer, to_pixels  # noqa: E402

COLOURS = dict(left=(255, 80, 80), straight=(80, 255, 80), right=(80, 160, 255))


def draw(image, cam, plans, out):
    from PIL import Image, ImageDraw
    im = Image.open(image).convert("RGB")
    d = ImageDraw.Draw(im)
    w = max(2, im.width // 300)
    for k, p in enumerate(plans):
        uv = to_pixels(cam, np.c_[p["model"]["x"], p["model"]["y"]], im.size)
        pts = [tuple(q) for q in uv if np.isfinite(q).all()]
        c = COLOURS[p["command"]]
        if len(pts) > 1:
            d.line(pts, fill=c, width=w)
        for x, y in pts:
            d.ellipse([x - 2 * w, y - 2 * w, x + 2 * w, y + 2 * w], fill=c)
        d.rectangle([10, 10 + 40 * k, 470, 50 + 40 * k], fill=(0, 0, 0))
        d.rectangle([20, 20 + 40 * k, 40, 40 + 40 * k], fill=c)
        d.text((50, 18 + 40 * k), f"{p['command']}: model plan, 0.5 .. 4 s", fill=c, font_size=24)
    im.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--command", nargs="+", choices=COMMANDS, default=list(COMMANDS))
    ap.add_argument("--speed", type=float, default=0.0, help="ego speed, m/s")
    ap.add_argument("--accel", type=float, default=0.0, help="ego acceleration, m/s^2")
    ap.add_argument("--dt", type=float, default=0.5, help="seconds between the images")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--onnx", help="the shipped model's .ort.onnx (default: from $LAOSIJI_DATA/models)")
    ap.add_argument("--camera", help="JSON camera: K, D, R, t (default: nuPlan's front camera)")
    ap.add_argument("--png", help="draw the plans over the newest image")
    a = ap.parse_args()
    cam = json.loads(Path(a.camera).read_text()) if a.camera else None
    t0 = time.perf_counter()
    net = Infer(a.ckpt, a.device, a.onnx, cam)
    load_s = time.perf_counter() - t0
    plans = []
    for c in a.command:
        plans.append(net.plan(a.images, c, a.speed, a.accel, a.dt))
    gpu = dict(peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2),
                                                        held_gb=round(torch.cuda.memory_reserved() / 1e9, 2)) if a.device.startswith("cuda") else {}
    print(json.dumps(dict(device=a.device, load_s=round(load_s, 1), **gpu, plans=plans)))
    if a.png:
        draw(a.images[-1], net.cam, plans, a.png)


if __name__ == "__main__":
    main()

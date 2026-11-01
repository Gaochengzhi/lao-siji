"""Hidden tokens of the frozen encoder for one navtrain or yaw-rate part. GPU, training environment, from the repository root:

  python scripts/data/tokens.py navtrain.00 [--workers N]

Reads stores/<part>/render.npz (rows.py), the front camera blobs and the shipped model; writes stores/<part>/tokens.npy, (8 n, 32, 512) float16: row i holds
frames 8i .. 8i + 7, the 8 policy slots at -1.4, -1.2 .. 0 s, oldest first.

The logs hold front images at 2 Hz, the model reads pairs 0.2 s apart. As on the simulator's 2 Hz track, a slot is the nearest key warped to the slot's pose
along the ego track; a slot on a key is that key. On a yaw-rate row the slot's pose is moved by the row's lateral and heading error, so every slot is a warp.
"""
import argparse
import os
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laosiji import paths  # noqa: E402
from laosiji.serve import frames as F  # noqa: E402
from laosiji.serve.driver import Vision  # noqa: E402

SLOT_KEY = np.array([0, 1, 1, 1, 2, 2, 3, 3])             # the key nearest each slot
CHUNK, ENC_BATCH, IMAGE = 32, 128, (1920, 1080)
_cams = {}


def slots(paths4, R, K, D, pose, vel, cam, ys, ps):
    """One row -> its 8 slots (8, 2, 6, 128, 256)."""
    key = R.tobytes() + K.tobytes() + D.tobytes()
    if key not in _cams:
        lens = SimpleNamespace(focal_length_x=K[0, 0], focal_length_y=K[1, 1], principal_point_x=K[0, 2], principal_point_y=K[1, 2], radial_coeffs=D[[0, 1, 4]], tangential_coeffs=D[2:4])
        _cams[key] = F.ModelFrames(F.pinhole(lens), R, IMAGE)
    keys = [_cams[key](F.decode(p.read_bytes())) for p in paths4]
    track, out = F.EgoTrack(pose, vel), np.empty((8,) + F.FRAME, np.uint8)
    for j, t in enumerate(F.SLOT_T):
        p, s = track(t), SLOT_KEY[j]
        out[j] = F.warp_frame(keys[s], cam, np.r_[p[:2] + F.rot(p[2]) @ np.array([0.0, ys[j]]), p[2] + ps[j]], track(F.T_KEY[s]))
    return out


def chunk(rows):
    z, root = _render, paths.data("raw/navtrain/sensor_blobs/trainval")
    return rows, np.stack([slots([root / p for p in z["paths"][i]], *(z[k][i].astype(np.float64) for k in ("R", "K", "D", "pose", "vel", "cam", "ys", "ps"))) for i in rows])


def main():
    global _render
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    d, dev = paths.data("stores", a.part), torch.device("cuda")
    _render = dict(np.load(d / "render.npz"))
    n = len(_render["token"])
    out = np.lib.format.open_memmap(d / "tokens.part.npy", "w+", np.float16, (8 * n, 32, 512))
    ex, q = ProcessPoolExecutor(a.workers), deque()           # the workers fork before the card is touched
    todo = iter(np.arange(n)[i:i + CHUNK] for i in range(0, n, CHUNK))
    q.extend(ex.submit(chunk, r) for _, r in zip(range(2 * a.workers), todo))
    net = Vision(paths.data("models/driving_model.ort.onnx")).to(dev).eval()
    while q:
        rows, cur = q.popleft().result()
        q.extend(ex.submit(chunk, r) for _, r in zip(range(1), todo))
        cur = torch.from_numpy(cur).to(dev).flatten(0, 1)
        prev = cur.roll(1, 0)
        prev[::8] = 0                                         # a row's oldest pair starts from a zero image, as the model's queue does
        pair = torch.cat([prev, cur], 2)
        with torch.no_grad():
            H = [net.run_batched({"_unsafe_view": b[:, 0:1], "_unsafe_view_1": b[:, 1:2]}, ["view_39"])["view_39"].reshape(-1, 32, 512).cpu().numpy() for b in pair.split(ENC_BATCH)]
        out[8 * rows[0]:8 * rows[-1] + 8] = np.concatenate(H).astype(np.float16)
    ex.shutdown()
    out.flush()
    os.replace(d / "tokens.part.npy", d / "tokens.npy")


if __name__ == "__main__":
    main()

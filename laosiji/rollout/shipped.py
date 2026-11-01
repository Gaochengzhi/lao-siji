"""python -m laosiji.rollout.shipped <part>: the shipped model on a part's tokens -> stores/<part>/shipped.npz (one short GPU job, train environment)."""
from __future__ import annotations

import argparse
import base64
import pickle

import numpy as np
import onnx
import torch

from .. import paths
from ..model.policy import Policy

BATCH = 256
MEANS_ONLY = ("plan", "lead", "lane_lines", "road_edges", "pose", "wide_from_device_euler", "road_transform", "action")   # MDN heads: the means are the first half
WHOLE = ("lane_lines_prob", "meta", "desire_pred", "lead_prob", "desire_state")


def output_columns(model_path):
    """Positions of the kept outputs, and of the plan means inside the output vector."""
    meta = {p.key: p.value for p in onnx.load(str(model_path), load_external_data=False).metadata_props}
    slices = pickle.loads(base64.b64decode(meta["output_slices"]))
    keep = [np.arange(s.start, s.start + (s.stop - s.start) // 2) for k, s in slices.items() if k in MEANS_ONLY]
    keep += [np.arange(s.start, s.stop) for k, s in slices.items() if k in WHOLE]
    return np.concatenate(keep), np.arange(slices["plan"].start, slices["plan"].start + 495)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part")
    a = ap.parse_args()
    d, model_path = paths.data("stores", a.part), paths.data("models", "cinque.ort.onnx")
    lht = np.load(d / "rows.npz")["lht"]
    tokens = np.load(d / "tokens.npy", mmap_mode="r")
    n = len(lht)
    slots = np.load(d / "slots.npy") if (d / "slots.npy").exists() else np.arange(8 * n).reshape(n, 8)
    di, pi = output_columns(model_path)
    dev = torch.device("cuda")
    model = Policy(model_path).to(dev).eval()
    tc = torch.as_tensor(np.where(lht[:, None], [[0.0, 1.0]], [[1.0, 0.0]]), dtype=torch.float32, device=dev)
    out, plan = np.zeros((n, len(di)), np.float32), np.zeros((n, 33, 15), np.float32)
    with torch.no_grad():
        for i in range(0, n, BATCH):
            r = slice(i, min(i + BATCH, n))
            front = torch.from_numpy(np.ascontiguousarray(tokens[slots[r]])).to(dev)
            o = model(front, None, tc[r], inputs_on=False).float()
            out[r], plan[r] = o[:, di].cpu().numpy(), o[:, pi].cpu().numpy().reshape(-1, 33, 15)
    np.savez(d / "shipped.npz", out=out, plan=plan, di=di, pi=pi)
    print(f"{a.part}: {n} rows", flush=True)


if __name__ == "__main__":
    main()

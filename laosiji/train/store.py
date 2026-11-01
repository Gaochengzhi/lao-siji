"""Row stores on disk and on the card.

A store is a directory of aligned arrays, one row per decision: tab.npz (names, log, fed ego row, future poses, ...), front.npy (the frozen encoder's
hidden tokens of the 8 newest policy slots, (N, 8, 32, 512) fp16) and teacher.npz (the shipped model's outputs on the same tokens). The labels and
teacher outputs live on the card; the tokens stay memory-mapped and every batch gathers its rows through page-locked memory, so N concurrent runs
cost the files once in RAM.

A pool that merges several stores may hold front.parts.json instead of front.npy: the row ranges of the source token files, paths relative to the
stores directory. Part sizes and times are checked at open, so a source that changed fails loudly instead of feeding other rows.
"""
from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .. import paths

SLOTS = 8
TAB_KEYS = ("names", "log", "ego", "fut", "cam", "lht")


class TokenParts:
    """Read-only row concatenation of memory-mapped (N_i, ...) .npy files (front.parts.json)."""

    def __init__(self, manifest):
        manifest = Path(manifest)
        J = json.loads(manifest.read_text())
        root = manifest.parent.parent
        self.mms, ab = [], []
        for p in J["parts"]:
            f = root / p["file"]
            st = f.stat() if f.exists() else None
            if st is None or (st.st_size, st.st_mtime_ns) != (p["bytes"], p["mtime_ns"]):
                raise FileNotFoundError(f"{manifest}: part {f} is missing or was rewritten")
            m = np.load(f, mmap_mode="r")
            assert m.dtype == np.dtype(J["dtype"]) and list(m.shape[1:]) == J["shape"][1:] and p["stop"] <= len(m), f"{f}: shape / dtype"
            self.mms.append(m), ab.append((p["start"], p["stop"]))
        self.ab = np.array(ab, np.int64).reshape(-1, 2)
        self.off = np.concatenate([[0], np.cumsum(self.ab[:, 1] - self.ab[:, 0])])
        self.shape = tuple(J["shape"])
        assert self.off[-1] == self.shape[0], f"{manifest}: rows"

    def __len__(self):
        return self.shape[0]

    def take(self, rows, out):
        """out[:] = self[rows] for ascending rows."""
        cut = np.searchsorted(rows, self.off)
        for s in range(len(self.mms)):
            i, j = cut[s], cut[s + 1]
            if i < j:
                np.take(self.mms[s], rows[i:j] - self.off[s] + self.ab[s, 0], axis=0, out=out[i:j], mode="clip")
        return out


def open_front(d: Path):
    return np.load(d / "front.npy", mmap_mode="r") if (d / "front.npy").exists() else TokenParts(d / "front.parts.json")


class Tokens:
    """Row access to the token files of several stores. Rows are read in file order straight into a page-locked buffer, uploaded without blocking
    and put back into batch order on the card."""

    def __init__(self, dirs, dev):
        self.dev = self.device = dev
        self.mms = [open_front(d) for d in dirs]
        assert all(m.shape[1] == SLOTS for m in self.mms), "every store holds 8 policy slots"
        self.off = np.cumsum([0] + [len(m) for m in self.mms])

    def __getitem__(self, rows):
        r = rows.cpu().numpy() if torch.is_tensor(rows) else np.asarray(rows)
        o = np.argsort(r, kind="stable")
        rs = r[o]
        buf = torch.empty((len(r), SLOTS) + tuple(self.mms[0].shape[2:]), dtype=torch.float16, pin_memory=True)
        b, cut = buf.numpy(), np.searchsorted(rs, self.off)
        for s, m in enumerate(self.mms):
            i, j = cut[s], cut[s + 1]
            if i == j:
                continue
            if isinstance(m, np.ndarray):
                np.take(m, rs[i:j] - self.off[s], axis=0, out=b[i:j], mode="clip")   # clip: no bounds-check copy (the rows are in range)
            else:
                m.take(rs[i:j] - self.off[s], b[i:j])
        inv = np.empty_like(o)
        inv[o] = np.arange(len(o))
        return buf.to(self.dev, non_blocking=True)[torch.from_numpy(inv).to(self.dev)]


class Store:
    """Several stores concatenated in order: labels and teacher outputs on the card, tokens gathered per batch."""

    def __init__(self, names, dev):
        dirs = [paths.data("stores", d) for d in names]
        tabs = [np.load(d / "tab.npz") for d in dirs]
        tabs = [{k: t[k] for k in TAB_KEYS + ("off",) if k in t.files} for t in tabs]
        self.counts = dict(zip(names, (len(t["names"]) for t in tabs)))
        tab = {k: np.concatenate([t[k] for t in tabs]) for k in TAB_KEYS}
        self.off = np.concatenate([t.get("off", np.zeros((len(t["names"]), 2), np.float32)) for t in tabs])   # (dy, dpsi) of a row's frame
        self.names, self.logs, self.n = tab["names"], tab["log"], len(tab["names"])
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)  # noqa: E731
        self.front = Tokens(dirs, dev)
        tz = [np.load(d / "teacher.npz") for d in dirs]
        self.t_out = t(np.concatenate([z["out"] for z in tz]))
        self.t_plan = t(np.concatenate([z["plan"] for z in tz]))
        self.di, self.pi = tz[0]["di"], tz[0]["pi"]               # output columns of the teacher table and of the plan inside it
        self.ego = t(tab["ego"])
        self.fut = t(np.nan_to_num(tab["fut"]).astype(np.float32))
        self.has_fut = t(~np.isnan(tab["fut"][:, 0, 0]))
        self.cam_x = t(tab["cam"][:, 0].astype(np.float32))
        self.tc = t(np.where(tab["lht"][:, None], [[0.0, 1.0]], [[1.0, 0.0]]).astype(np.float32))


class Prefetch:
    """Batches fetched ahead of the training loop. draw() runs on the caller's thread, once per batch and in step order (the rng streams advance
    exactly as in a loop that draws one batch per step); fetch(draw()) runs on worker threads, up to `depth` batches ahead."""

    def __init__(self, draw, fetch, n: int, depth: int = 4, workers: int = 2):
        self.draw, self.fetch, self.left, self.depth = draw, fetch, n, depth
        self.pool, self.q = ThreadPoolExecutor(workers), deque()
        self._fill()

    def _fill(self):
        while self.left > 0 and len(self.q) < self.depth:
            self.q.append(self.pool.submit(self.fetch, self.draw()))
            self.left -= 1

    def get(self):
        b = self.q.popleft().result()
        self._fill()
        return b

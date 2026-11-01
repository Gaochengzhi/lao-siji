"""The row stores of one training (docs/layout.md) and the batch of one step.

Parts are laid end to end, navtrain, yaw-rate, pools. Labels and the shipped outputs live on the card. Tokens and lateral
rasters stay memory-mapped and every batch gathers its rows ahead of the training loop, so concurrent trainings cost the
files once in RAM.
"""
from __future__ import annotations

from collections import defaultdict, deque, namedtuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .. import paths
from .geometry import FOOTPRINTS, footprint_sdf

SHARDS = 12
NAVTRAIN = [f"navtrain.{i:02d}" for i in range(SHARDS)]
YAW_RATE = [f"yawrate.{i:02d}" for i in range(SHARDS)]
KINDS = ("offline", "yawrate", "hinge", "relabeled")
OFFLINE, YAWRATE, HINGE, RELABELED = range(4)
SLOTS = 8
TOKEN_SHAPE = (32, 512)
LATERAL_SHAPE = (2, 7, 128, 96)
NOT_INSIDE = 20.0                                            # lateral raster of a row without one: far outside every region

PoolPart = namedtuple("PoolPart", "name kind start p")
Batch = namedtuple("Batch", "rows anchor keep_route front lateral")


class Mapped:
    """Memory-mapped float16 arrays end to end. read() takes rows in file order into pinned memory and restores the asked
    order on the card."""

    def __init__(self, shape, dev):
        self.shape, self.dev, self.arrays, self.ends = shape, dev, [], [0]

    def add(self, array) -> int:
        """-> the index of the array's first row."""
        self.arrays.append(array)
        self.ends.append(self.ends[-1] + len(array))
        return self.ends[-2]

    def read(self, index):
        order = np.argsort(index, kind="stable")
        ordered = index[order]
        buffer = torch.empty((len(index), *self.shape), dtype=torch.float16, pin_memory=True)
        host, cut = buffer.numpy(), np.searchsorted(ordered, self.ends)
        for k, array in enumerate(self.arrays):
            i, j = cut[k], cut[k + 1]
            if i < j:
                np.take(array, ordered[i:j] - self.ends[k], axis=0, out=host[i:j], mode="clip")
        restore = np.empty_like(order)
        restore[order] = np.arange(len(order))
        return buffer.to(self.dev, non_blocking=True)[torch.from_numpy(restore).to(self.dev)]


class Store:
    def __init__(self, pools, dev):
        self.dev = dev
        self.tokens, self.lateral = Mapped(TOKEN_SHAPE, dev), Mapped(LATERAL_SHAPE, dev)
        self.pool_parts = []
        columns, pool_columns, rasters, roads = defaultdict(list), defaultdict(list), [], {}
        n_rows = n_rasters = 0

        for name in NAVTRAIN + YAW_RATE + list(pools):
            folder = paths.data("stores", name)
            rows = np.load(folder / "rows.npz")
            n, kind = len(rows["cam_x"]), KINDS.index(str(rows["kind"]))
            for key in ("ego", "fut", "cam_x", "lht"):
                columns[key].append(rows[key])
            columns["kind"].append(np.full(n, kind, np.int64))
            columns["off"].append(rows["off"] if "off" in rows else np.zeros((n, 2), np.float32))
            shipped = np.load(folder / "shipped.npz")
            columns["shipped"].append(shipped["out"])
            self.di, self.pi = shipped["di"], shipped["pi"]

            frames = np.load(folder / "tokens.npy", mmap_mode="r").reshape(-1, *TOKEN_SHAPE)
            slots = np.load(folder / "slots.npy") if (folder / "slots.npy").exists() else np.arange(SLOTS * n).reshape(n, SLOTS)
            columns["slots"].append(slots.astype(np.int64) + self.tokens.add(frames))

            if "road_of" in rows:                            # a yaw-rate part reads the raster of its navtrain part
                ix = rows["ix"]
                first, geom = roads[str(rows["road_of"])]
            else:
                road = np.load(folder / "road.npz")
                ix, first, geom = road["ix"], n_rasters, road["geom"]
                roads[name] = first, geom
                rasters.append(torch.from_numpy(road["sdf"]).to(dev))
                n_rasters += len(rasters[-1])
            columns["road_ix"].append(np.where(ix >= 0, ix.astype(np.int64) + first, -1))
            columns["geom"].append(np.tile(geom.astype(np.float32), (n, 1)))

            if kind >= HINGE:
                agents = np.load(folder / "agents.npz")
                for key in ("box", "valid", "ok"):
                    pool_columns[key].append(agents[key])
                has_lateral = (folder / "lateral.npy").exists()
                first_lateral = self.lateral.add(np.load(folder / "lateral.npy", mmap_mode="r")) if has_lateral else 0
                pool_columns["lateral_ix"].append(first_lateral + np.arange(n) if has_lateral else np.full(n, -1))
                weight = rows["weight"].astype(np.float64)
                self.pool_parts.append(PoolPart(name, kind, n_rows, weight / weight.sum()))
            n_rows += n

        table = {key: np.concatenate(v) for key, v in columns.items()}
        tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
        self.n = n_rows
        self.slots, self.kind_host = table["slots"], table["kind"]
        self.kind, self.ego, self.cam_x, self.off, self.geom = (tensor(table[k]) for k in ("kind", "ego", "cam_x", "off", "geom"))
        self.has_target = tensor(~np.isnan(table["fut"][:, 0, 0]))
        self.fut = tensor(np.nan_to_num(table["fut"]))
        self.tc = tensor(np.where(table["lht"][:, None], [[0.0, 1.0]], [[1.0, 0.0]]).astype(np.float32))
        self.shipped = tensor(table["shipped"])
        self.shipped_std = self.shipped[self.kind == OFFLINE].std(0).clamp_min(1e-3)
        self.road = torch.cat(rasters)
        self.road_ix = tensor(table["road_ix"])
        self.footprints = FOOTPRINTS.to(dev)

        self.pool_start = n_rows if not pools else self.pool_parts[0].start
        if pools:
            self.box, self.valid, self.agent_ok = (tensor(np.concatenate(pool_columns[k])) for k in ("box", "valid", "ok"))
            self.lateral_ix = np.concatenate(pool_columns["lateral_ix"])

    def road_sdf(self, x, y, yaw, rows):
        """x, y, yaw (B, 8) in each row's own frame -> sdf at the row's footprint on the 41 steps. Relabeled rows carry 8 points."""
        points = self.footprints[(self.kind[rows] == RELABELED).long()]
        return footprint_sdf(x, y, yaw, self.off[rows], points, self.road[self.road_ix[rows]], self.geom[rows])

    def fetch(self, draw) -> Batch:
        """One step's draw -> tensors on the card. Runs on a worker thread."""
        rows, anchor, keep_route = draw
        front = self.tokens.read(self.slots[rows].ravel()).view(len(rows), SLOTS, *TOKEN_SHAPE)
        lateral = None
        pool_rows = rows[rows >= self.pool_start] - self.pool_start
        if len(pool_rows):
            lateral = torch.full((len(pool_rows), *LATERAL_SHAPE), NOT_INSIDE, dtype=torch.float16, device=self.dev)
            ix = self.lateral_ix[pool_rows]
            if (ix >= 0).any():
                lateral[torch.from_numpy(ix >= 0).to(self.dev)] = self.lateral.read(ix[ix >= 0])
        as_tensor = lambda a: torch.as_tensor(a, device=self.dev)  # noqa: E731
        return Batch(as_tensor(rows), as_tensor(anchor), as_tensor(keep_route), front, lateral)


def split_evenly(total: int, parts: int) -> list:
    return [total // parts + (i < total % parts) for i in range(parts)]


class Draws:
    """draw(step) -> (rows, anchor bits, route kept bits), batch order normal, yaw-rate, pool. Pool rows replace normal rows:
    hinge rows from step `hinge_from`, relabeled rows from step 0, each kind split evenly over its parts."""

    def __init__(self, store, recipe, seed):
        self.r, self.rng, self.kind = recipe, np.random.default_rng(seed), store.kind_host
        self.n_navtrain = int((store.kind_host == OFFLINE).sum())
        self.n_yaw_rate = int((store.kind_host == YAWRATE).sum())
        hinge = [p for p in store.pool_parts if p.kind == HINGE]
        relabeled = [p for p in store.pool_parts if p.kind == RELABELED]
        self.quotas = []                                     # (part, rows per batch, first step)
        if hinge:
            self.quotas += [(p, k, recipe.hinge_from) for p, k in zip(hinge, split_evenly(recipe.hinge_rows, len(hinge)))]
        if relabeled:
            total = max(recipe.relabeled_rows_min, recipe.relabeled_rows_per_part * len(relabeled))
            self.quotas += [(p, k, 0) for p, k in zip(relabeled, split_evenly(total, len(relabeled)))]

    def __call__(self, step):
        r, rng = self.r, self.rng
        pool = [p.start + rng.choice(len(p.p), k, p=p.p) for p, k, first in self.quotas if step >= first]
        pool = np.concatenate(pool) if pool else np.zeros(0, np.int64)
        n_normal = r.batch - r.yaw_rate_rows - len(pool)
        rows = np.concatenate([rng.choice(self.n_navtrain, n_normal, replace=False),
                               self.n_navtrain + rng.choice(self.n_yaw_rate, r.yaw_rate_rows, replace=False), pool])
        anchor = rng.random(r.batch) < r.anchor_share
        anchor[n_normal:] = False
        keep_route = (rng.random(r.batch) >= r.route_drop) | (self.kind[rows] == HINGE)
        return rows, anchor, keep_route


def prefetched(draw, fetch, steps, depth=4):
    """Yields (step, fetch(draw(step))). Draws happen here, in step order; two workers read up to `depth` batches ahead."""
    with ThreadPoolExecutor(2) as workers:
        ahead = deque()
        for step in steps:
            ahead.append((step, workers.submit(fetch, draw(step))))
            if len(ahead) == depth:
                done, future = ahead.popleft()
                yield done, future.result()
        for done, future in ahead:
            yield done, future.result()

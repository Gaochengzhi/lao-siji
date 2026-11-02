"""The row store, one part per directory stores/<part>/ (docs/layout.md): the names, kinds, shapes and raster geometries that
every writer (scripts/data/rows.py, rollout/rows.py, tokens) and every reader (train/store.py, rollout/shipped.py) takes from here.

numpy only: this module loads in the training and the simulator environments.
"""
from __future__ import annotations

import numpy as np

from . import paths

KINDS = ("offline", "yawrate", "hinge", "relabeled")          # rows.npz `kind`, in the order the training lays parts end to end
OFFLINE, YAWRATE, HINGE, RELABELED = range(4)
SHARDS = 12
NAVTRAIN = tuple(f"navtrain.{i:02d}" for i in range(SHARDS))
YAW_RATE = tuple(f"yawrate.{i:02d}" for i in range(SHARDS))

SLOTS = 8                                                     # policy slots of a row, oldest first
TOKEN_SHAPE = (32, 512)                                       # one frame's hidden tokens

# Rasters: signed distance (m) on NH x NW cells along x and y of a row's frame at t0, cell centres at x0 + cell (i + 0.5).
NH, NW = 128, 96
PLAIN = (-8.0, -24.0, 0.5, 0.5)                               # x0, y0, cell x, cell y: x -8 .. 56 m
STRETCHED = (-8.0, -24.0, 1.25, 0.5)                          # x -8 .. 152 m
FAR = 20.0                                                    # m: rasters are clipped here; a point off the canvas, or a row without a lateral raster, reads +FAR
LATERAL_BINS_DEG = np.arange(-90.0, 91.0, 30.0)               # heading bins of the lateral rasters, on the plain canvas
LATERAL_SHAPE = (2, len(LATERAL_BINS_DEG), NH, NW)            # [oncoming, soft] per bin


def folder(part):
    return paths.data("stores", part)


def slots(folder, n) -> np.ndarray:
    """(n, SLOTS) frame of each slot; without slots.npy row i holds frames SLOTS i .. SLOTS i + SLOTS - 1."""
    f = folder / "slots.npy"
    return np.load(f) if f.exists() else np.arange(SLOTS * n).reshape(n, SLOTS)


def traffic_side(lht) -> np.ndarray:
    """(n,) left-hand traffic -> (n, 2) the model's traffic convention input: [1, 0] right-hand, [0, 1] left-hand."""
    return np.where(np.asarray(lht)[:, None], [[0.0, 1.0]], [[1.0, 0.0]])


def raster_index(has) -> np.ndarray:
    """(n,) row has a raster -> (n,) int32 index into the part's stacked rasters, -1 none."""
    has = np.asarray(has, bool)
    return np.where(has, np.cumsum(has) - 1, -1).astype("i4")


def stack_rasters(sdf) -> np.ndarray:
    """A list of (NH, NW) float16 rasters -> (m, NH, NW), also when empty."""
    return np.stack(sdf) if len(sdf) else np.zeros((0, NH, NW), np.float16)

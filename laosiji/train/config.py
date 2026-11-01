"""One training = one TOML file in configs/. A file sets what differs between trainings; the dataclass defaults below are the shared recipe. Every path in
a config is relative to the data root (laosiji/paths.py). `python -m laosiji.train` can override any key with --set key=value (pool.start=300)."""
from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field


@dataclass
class RoadSource:
    """One more road raster for pool rows the pool's own road.npz leaves unlabelled."""
    file: str
    weight: float = 1.0                # weight of the road hinge on the rows this source labels
    footprint: str = "pacifica"        # pacifica: the 4 corners; pacifica_mid: + the 4 side midpoints


@dataclass
class Pool:
    """The rollout rows of a training."""
    store: str                         # pool store under stores/
    rows: int                          # pool rows per batch from step `start`, replacing normal rows
    start: int                         # the first step they enter; before it their slots are normal rows and the pool stream is untouched
    weights: str                       # draw weights (npz: names = the pool's rows, w, grp)
    lateral_raster: str                # directory of the lateral rasters (meta.npz, onc.npy, soft.npy)
    held_pct: int = 15                 # hold-out: `self` rows of logs with crc32(log) % 100 < this are never drawn, only scored
    held_rows: int = 2048              # rows of the held and of the fitted slice scored at every dev eval
    probe_rows: int = 1024             # rows of the standing / launch probe slices (monitoring)
    early_rows: int = 0                # pool rows per batch before `start`, on their own draw weights and rng stream
    early_weights: str = ""
    oncoming: float = 0.5              # lateral term weights (lateral.py)
    soft: float = 0.1
    side: float = 0.5
    side_buffer: float = 0.4           # m
    road_sources: list = field(default_factory=list)   # RoadSource tables, in priority order


@dataclass
class SecondSchedule:
    """From step `at` every group follows a second cosine over the remaining steps; optimizer state and loss scale carry on."""
    at: int
    scale: float = 0.1                 # network and ego adapter: their base lr x scale, warm-up `warmup`; the route branch keeps its lr and warm-up
    warmup: int = 500
    floor: float = 0.1                 # the cosine ends at this share of the base lr


@dataclass
class Corrections:
    """Corrections of stored rows, applied once at setup. Each file lists (store, local row, name, old, new); names and old values are asserted."""
    ego_velocity: str = ""             # fed ego velocity and acceleration columns
    targets: str = ""                  # imitation targets


@dataclass
class Config:
    seed: int = 0
    steps: int = 10000
    compile: bool = False              # torch.compile of the training forward: about 2x faster, reproduces itself but not an eager run (fp16 rounding)
    diagnostics: bool = False          # per-term gradient norms every 100 steps, activity rates; no effect on the update
    snapshot_steps: list = field(default_factory=list)
    # batch
    batch: int = 128
    yaw_share: float = 0.1             # share of the batch drawn from the yaw-rate rows (imitation rows in their own frame, never anchors)
    anchor_share: float = 0.25         # share of the normal rows fed with zeroed new inputs and distilled to the shipped model
    route_drop: float = 0.25           # share of the rows whose route memory is zeroed, so "no memory" stays in distribution
    # loss
    lam_i: float = 1.0
    lam_c: float = 3.0
    lam_d: float = 30.0
    hinge_lam: float = 10.0            # drivable hinge of the imitation rows
    hinge_margin: float = 0.3          # m
    agent_lam: float = 10.0
    agent_margin: float = 0.3          # m, ahead in the ego's corridor
    agent_side_margin: float = 0.0     # m, outside it (contact only)
    road_lam: float = 10.0
    road_margin: float = 0.3           # m
    ho_w: float = 3.0                  # weight of the pool rows' hinges
    # optimizer
    lr: float = 3e-5                   # the fine-tuned network
    lr_new: float = 3e-4               # the ego adapter
    lr_route: float = 3e-4             # the route branch
    wd: float = 0.01
    warmup: int = 300
    route_warmup: int = 100
    eval_every: int = 1000
    # data
    drivable_labels: str = "labels/drivable_navtrain.npz"
    pool: Pool | None = None
    second: SecondSchedule | None = None
    corrections: Corrections = field(default_factory=Corrections)


def _set(d: dict, key: str, value) -> None:
    *head, last = key.split(".")
    for k in head:
        d = d.setdefault(k, {})
    d[last] = value


def load(path, overrides=()) -> Config:
    with open(path, "rb") as f:
        d = tomllib.load(f)
    for ov in overrides:
        k, v = ov.split("=", 1)
        _set(d, k, tomllib.loads(f"v = {v}")["v"])
    pool = d.pop("pool", None)
    if pool:
        pool = Pool(**pool)
        pool.road_sources = [RoadSource(**s) for s in pool.road_sources]
    second, corrections = d.pop("second", None), d.pop("corrections", {})
    return Config(**d, pool=pool, second=SecondSchedule(**second) if second else None, corrections=Corrections(**corrections))


def as_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)

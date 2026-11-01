"""Everything a training needs before its first step: rows, labels, route features, draw weights, model and loss.

Store rows are ordered navtrain shards, yaw-rate shards, then the pool. navtrain rows are the human's own; a yaw-rate row is a navtrain token whose
history is re-rendered from a statically perturbed pose, with the logged future in the perturbed frame as target. The train / dev split is by log:
dev logs have sha256(log) % 50 == 0.
"""
from __future__ import annotations

import hashlib
import zlib
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import torch

from .. import paths
from ..model.policy import Policy
from .hinges import AgentHinge, DrivableHinge
from .lateral import LateralTerms
from .losses import ImitationLoss, PoolLoss
from .monitor import arc_labels
from .store import Store

SHARDS = 12
OFFLINE = [f"navtrain.s{i}of{SHARDS}" for i in range(SHARDS)]
YAW_RATE = [f"yawrate.s{i}of{SHARDS}" for i in range(SHARDS)]


def dev_logs(logs) -> np.ndarray:
    dev = {g: int(hashlib.sha256(g.encode()).hexdigest(), 16) % 50 == 0 for g in set(logs.tolist())}
    return np.array([dev[g] for g in logs.tolist()])


def route_features(stores, S, dev):
    """-> route features (S.n, 200) float32 on dev, junction distance and route turn per store row (nan where the file has none), share of rows
    with a route per store. Rows without a built route carry zeros."""
    F, JD, TU, ok, o = [], [], [], {}, 0
    for d in stores:
        z = np.load(paths.data("route", f"{d}.npz"))
        n = len(z["names"])
        assert np.array_equal(z["names"], S.names[o:o + n]), f"{d}: feature rows differ from the store's"
        f = z["f"].astype(np.float32)
        f[~z["ok"]] = 0
        F.append(f)
        JD.append(z["jdist"] if "jdist" in z.files else np.full(n, np.nan, np.float32))
        TU.append(z["turn40"] if "turn40" in z.files else np.full(n, np.nan, np.float32))
        ok[d] = float(z["ok"].mean())
        o += n
    assert o == S.n, (o, S.n)
    return torch.as_tensor(np.concatenate(F), device=dev), np.concatenate(JD), np.concatenate(TU), ok


def listed_rows(S, z, what):
    """A correction file's (store, local row) -> store rows, its names asserted against the store."""
    st = dict(zip(S.counts, np.cumsum([0] + list(S.counts.values()))[:-1]))
    dz = z["data"].astype(str)
    miss = sorted(set(dz) - set(S.counts))
    assert not miss, f"{what}: stores not in this training: {miss[:3]}"
    g = np.array([st[d] for d in dz], np.int64) + z["local"].astype(np.int64)
    assert np.array_equal(np.asarray(S.names)[g].astype(str), z["names"].astype(str)), f"{what}: row names differ from the store's"
    return g


def correct_ego_velocity(S, path) -> dict:
    """S.ego[rows, c0:c1] := the file's `new`, once, after asserting each row's old value."""
    z = np.load(path)
    c0, c1 = (int(c) for c in z["cols"])
    gt = torch.as_tensor(listed_rows(S, z, path), device=S.ego.device)
    d_old = float(np.abs(S.ego[gt, c0:c1].cpu().numpy() - z["old"]).max())
    assert d_old <= 1e-6, f"{path}: old values differ from the store's by {d_old}"
    S.ego[gt, c0:c1] = torch.as_tensor(z["new"], device=S.ego.device, dtype=S.ego.dtype)
    return dict(file=str(path), cols=[c0, c1], rows=len(gt), d_old_max=d_old)


def correct_targets(S, path) -> dict:
    """S.fut[rows] := the file's `new`, once, after asserting each row's old target."""
    z = np.load(path)
    gt = torch.as_tensor(listed_rows(S, z, path), device=S.fut.device)
    assert bool(S.has_fut[gt].all()), f"{path}: a listed row has no target"
    d_old = float(np.abs(S.fut[gt].cpu().numpy() - z["old"]).max())
    assert d_old == 0.0, f"{path}: stored targets differ from the file's old by {d_old}"
    S.fut[gt] = torch.as_tensor(z["new"], device=S.fut.device, dtype=S.fut.dtype)
    return dict(file=str(path), rows=len(gt))


@dataclass
class PoolDraw:
    """Draw distributions and fixed slices of the pool rows, indices from the pool's first row."""
    n: int
    self_rows: np.ndarray                                 # bool: `self` rows (hinge-only, route memory never dropped)
    p: np.ndarray                                         # draw probability from the pool's start step
    p_early: np.ndarray | None                            # before it
    held: np.ndarray
    fit: np.ndarray
    probes: dict = field(default_factory=dict)
    rec: dict = field(default_factory=dict)


def pool_draw(cfg) -> PoolDraw:
    """The hold-out and the draw weights. Held rows have weight 0 in the stored weights already or get it here; both weight tables follow the hold-out."""
    c, seed = cfg.pool, cfg.seed
    tb = np.load(paths.data("stores", c.store, "tab.npz"))
    logs, mode = tb["log"].astype(str), tb["mode"].astype(str)
    wz = np.load(paths.data(c.weights))
    assert np.array_equal(wz["names"].astype(str), tb["names"].astype(str)), f"{c.weights}: rows != the pool's"
    w = wz["w"].astype(np.float64)
    assert (w >= 0).all() and w.sum() > 0, f"{c.weights}: weights"
    p = w / w.sum()
    grp = wz["grp"].astype(str)
    rng = np.random.default_rng([seed, 0, 173])
    probes = {g: np.sort(rng.choice(np.flatnonzero(grp == g), min(c.probe_rows, int((grp == g).sum())), replace=False))
              for g in ("stand_r", "launch") if (grp == g).any()}
    is_self = mode == "self"
    held_logs = [g for g in sorted(set(logs[is_self])) if zlib.crc32(g.encode()) % 100 < c.held_pct]
    held = np.isin(logs, held_logs) & is_self
    assert held.any() and not held.all(), "hold-out: no log or every log"
    held_w = float(p[held].sum())
    p = np.where(held, 0.0, p)
    p = p / p.sum()
    rng = np.random.default_rng([seed, 0, 167])
    h = np.sort(rng.choice(np.flatnonzero(held), min(c.held_rows, int(held.sum())), replace=False))
    f = np.sort(rng.choice(np.flatnonzero(~held & is_self), min(c.held_rows, int((~held & is_self).sum())), replace=False))
    p_early = None
    if c.early_rows:
        we = np.load(paths.data(c.early_weights))
        assert np.array_equal(we["names"].astype(str), tb["names"].astype(str)), f"{c.early_weights}: rows != the pool's"
        w_ = np.where(held, 0.0, we["w"].astype(np.float64))
        p_early = w_ / w_.sum()
    return PoolDraw(len(logs), is_self, p, p_early, h, f, probes,
                    dict(held_logs=len(held_logs), held_rows=int(held.sum()), held_weight_before=held_w, self_rows=int(is_self.sum()), both_rows=int((~is_self).sum())))


def build(cfg, dev) -> SimpleNamespace:
    """-> namespace: S (store), model, loss, row index arrays, draw (PoolDraw or None), the pool's arc labels."""
    stores = OFFLINE + YAW_RATE + ([cfg.pool.store] if cfg.pool else [])
    torch.manual_seed(cfg.seed)
    S = Store(stores, dev)
    counts = list(S.counts.values())
    n_nav, n_yaw = sum(counts[:SHARDS]), sum(counts[SHARDS:2 * SHARDS])
    on0, n_on = n_nav + n_yaw, S.n - n_nav - n_yaw
    is_on = np.arange(S.n) >= on0
    is_yr = (np.arange(S.n) >= n_nav) & ~is_on
    is_dev = dev_logs(S.logs) & ~is_on
    tr_o, tr_t = np.flatnonzero(~is_on & ~is_dev & ~is_yr), np.flatnonzero(~is_on & ~is_dev & is_yr)
    dv_o, dv_t = np.flatnonzero(is_dev & ~is_yr), np.flatnonzero(is_dev & is_yr)
    model = Policy(paths.data("models", "cinque.ort.onnx")).to(dev)
    tstd = S.t_out[torch.as_tensor(tr_o, device=dev)].float().std(0).clamp_min(1e-3)
    hinge = DrivableHinge([paths.data(cfg.drivable_labels)], ["pacifica"], np.where(is_on, "", S.names), S.off, dev, cfg.hinge_margin)

    draw, loss, labels, rec = None, None, None, {}
    if cfg.pool:
        pd, pool_names = paths.data("stores", cfg.pool.store), S.names[on0:]
        draw = pool_draw(cfg)
        assert len(set(pool_names.tolist())) == n_on == draw.n, "pool rows: unique, aligned to the tab"
        tok = np.where(is_on, S.names, "")
        agent = AgentHinge(pd / "agent.npz", tok, dev, cfg.agent_margin, cfg.agent_side_margin)
        both_ok = agent.ok.clone()                        # every pool row with boxes; the loss's own hinge-only term reads only the `self` ones
        ho = np.zeros(S.n, bool)
        ho[on0:] = draw.self_rows
        ho = torch.as_tensor(ho, device=dev)
        agent.ok = both_ok & ho
        src = cfg.pool.road_sources
        road = DrivableHinge([pd / "road.npz"] + [paths.data(s.file) for s in src], ["pacifica"] + [s.footprint for s in src], tok, S.off, dev, cfg.road_margin)
        if src:
            road.w = torch.ones_like(road.ok, dtype=torch.float32)
            for i, s in enumerate(src, 1):
                road.w = torch.where(road.ok & (road.src == i), float(s.weight), road.w).float()
        with torch.no_grad():                             # rows off the road raster at t0 take the pool's drivable raster
            r = torch.arange(on0, S.n, device=dev)
            r = r[road.ok[r]]
            z = torch.zeros(len(r), 8, device=dev)
            fb = torch.cat([r[i:i + 4096][road.margins(z[i:i + 4096], z[i:i + 4096], z[i:i + 4096], r[i:i + 4096]).amin(1) < 0] for i in range(0, len(r), 4096)] or [r])
        rec = dict(agent_rows=int(both_ok.sum()), road_rows=int(road.ok[on0:].sum()), offroad_at_t0=len(fb))
        if len(fb):
            dr = DrivableHinge([pd / "drivable.npz"], ["pacifica"], pool_names, np.zeros((n_on, 2)), dev)
            road.sdf[fb], road.ok[fb] = dr.sdf[fb - on0], dr.ok[fb - on0]
            del dr
        lateral = LateralTerms(paths.data(cfg.pool.lateral_raster), pd, pool_names, dev, cfg.pool.oncoming, cfg.pool.soft, cfg.pool.side, cfg.pool.side_buffer)
        labels = arc_labels(pd, pool_names, dev)
        loss = PoolLoss(cfg, tstd, S.di, S.pi, dev, hinge, agent, both_ok, road, lateral, torch.as_tensor(is_on, device=dev), ho, on0)
    else:
        loss = ImitationLoss(cfg, tstd, S.di, S.pi, dev, hinge)

    F, jdist, turn, route_ok = route_features(stores, S, dev)
    S.ego = torch.cat([S.ego.float(), F], 1)
    if cfg.corrections.ego_velocity:
        rec["ego_velocity"] = correct_ego_velocity(S, paths.data(cfg.corrections.ego_velocity))
    if cfg.corrections.targets:
        rec["targets"] = correct_targets(S, paths.data(cfg.corrections.targets))
    return SimpleNamespace(S=S, model=model, loss=loss, on0=on0, n_on=n_on, tr_o=tr_o, tr_t=tr_t, dv_o=dv_o, dv_t=dv_t, draw=draw, labels=labels,
                           jdist=jdist, turn=turn, route_ok=route_ok, rec=rec)

"""One finished rollout: its simulator log, the scorer's reading of it, and the scene it ran in."""
from __future__ import annotations

import asyncio

import numpy as np

from .track import to_row_frame

NEVER = np.iinfo(np.int64).max
BOX_TIMES_US = (np.arange(9) * 500_000).astype(np.int64)
K_BOXES = 32
CORRIDOR_M = 4.0                             # the scorer's max_dist_to_gt_trajectory
VEHICLE_LABELS = ("automobile", "heavy_truck", "trailer", "bus", "train_or_tram_car", "other_vehicle")
CLASS_OF = {"person": 2, "rider": 3, "": 1} | {k: 0 for k in VEHICLE_LABELS}   # vehicle, generic object, pedestrian, bicycle


def scorer_window(metrics_parquet, corridor=CORRIDOR_M):
    """The scorer's reading of the per-step series -> (first scored event time, last read time). It reads from the first eval-relevant step up to the first
    offroad, any collision or exit of the corridor; an event is an at-fault collision, offroad or lateral corridor exit inside that window."""
    import polars as pl
    df = pl.read_parquet(metrics_parquet).select("name", pl.col("timestamps_us").cast(pl.Int64), "values").drop_nulls("timestamps_us")
    S = {}
    for (name,), g in df.group_by("name"):
        o = np.argsort(g["timestamps_us"].to_numpy(), kind="stable")
        S[name] = g["timestamps_us"].to_numpy()[o], g["values"].cast(pl.Float64).to_numpy()[o]
    empty = (np.zeros(0, np.int64), np.zeros(0))
    get = lambda n: S.get(n, empty)  # noqa: E731
    first = lambda t, m: int(t[m][0]) if m.any() else NEVER  # noqa: E731
    tr, vr = get("eval_relevant")
    t_rel = first(tr, vr > 0) if len(tr) else -1
    td, vd = get("dist_to_gt_trajectory")
    t_end = min(first(t, (v > 0) & (t >= t_rel)) for t, v in (get("collision_any"), get("offroad"), (td, (vd >= corridor).astype(np.float64))))
    t_event = min(first(t, (v > 0) & (t >= t_rel) & (t <= t_end)) for n in ("collision_front", "collision_lateral", "offroad", "left_corridor_laterally")
                  for t, v in [get(n)])
    return t_event, t_end


def _yaw(q):
    return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def read_rollout(asl):
    """rollout.asl -> dict(tracks {id: (n, 4) t, x, y, yaw of the box centre}, sizes {id: (length, width, label)}, ego (t_us, poses) of the recorded rig,
    veh (length, width, rear axle to box centre))."""
    from alpasim_utils.logs import async_read_pb_log

    async def go():
        o = dict(tracks={})
        async for e in async_read_pb_log(asl):
            kind = e.WhichOneof("log_entry")
            if kind == "rollout_metadata":
                m = e.rollout_metadata
                o["sizes"] = {x.actor_id: (x.aabb.size_x, x.aabb.size_y, x.actor_label) for x in m.actor_definitions.actor_aabb}
                gt = np.array([[p.timestamp_us, p.pose.vec.x, p.pose.vec.y, _yaw(p.pose.quat)] for p in m.ego_rig_recorded_ground_truth_trajectory.poses])
                gt = gt[np.r_[True, np.diff(gt[:, 0]) > 0]]
                o["ego"] = gt[:, 0].astype(np.int64), gt[:, 1:]
                o["veh"] = np.array([*o["sizes"]["EGO"][:2], m.transform_ego_coords_rig_to_aabb.vec.x], np.float64)
            elif kind == "actor_poses":
                m = e.actor_poses
                for x in m.actor_poses:
                    o["tracks"].setdefault(x.actor_id, []).append((int(m.timestamp_us), x.actor_pose.vec.x, x.actor_pose.vec.y, _yaw(x.actor_pose.quat)))
        o["tracks"] = {k: np.array(v, np.float64) for k, v in o["tracks"].items() if k != "EGO"}
        return o
    return asyncio.run(go())


def open_scene(config, scene):
    """The runtime's own scene loader on a simulation run's generated config -> the scene's data source (.map, .rig, .traffic_objects)."""
    from alpasim_runtime.config import UserSimulatorConfig
    from alpasim_runtime.scene_loader import build_scene_loader
    from omegaconf import OmegaConf
    return build_scene_loader(OmegaConf.merge(OmegaConf.structured(UserSimulatorConfig), OmegaConf.load(config))).get_data_source(scene)


def _grid(tracks, logged):
    """Actor tracks on one time grid -> ids, times (T,), X (A, T, 3) NaN where an actor has no pose. Actors the rollout still has at its end continue on the
    scene's logged trajectories."""
    ids = sorted(tracks)
    tg = np.array(sorted({int(t) for v in tracks.values() for t in v[:, 0]}), np.int64)
    end, tails = (tg[-1] if len(tg) else 0), {}
    for k in ids if logged is not None else ():
        if k in logged and tracks[k][-1, 0] >= end - 1000:
            tr = logged[k].trajectory
            t = np.asarray(tr.timestamps_us, np.int64)
            tails[k] = t[t > end], np.c_[np.asarray(tr.positions, np.float64)[:, :2], np.asarray(tr.yaws, np.float64)][t > end]
    if tails:
        tg = np.r_[tg, sorted({int(t) for u, _ in tails.values() for t in u})]
    X = np.full((len(ids), len(tg), 3), np.nan)
    for i, k in enumerate(ids):
        a = tracks[k]
        j = np.searchsorted(tg, a[:, 0].astype(np.int64))
        X[i, j] = a[:, 1:]
        if k in tails:
            X[i, np.searchsorted(tg, tails[k][0])] = tails[k][1]
        m = np.isfinite(X[i, :, 2])
        X[i, m, 2] = np.unwrap(X[i, m, 2])
    return ids, tg, X


def actor_boxes(tracks, sizes, t0, anchor, logged=None):
    """Rows t0 (N,), anchors (N, 3) -> box (N, 9, 32, 5) x, y, yaw, length, width in the row frame, valid (N, 9, 32), class (N, 32) int8: the 32 actors nearest
    the rear axle over the 9 times, linear between neighbouring simulator steps, nothing extrapolated."""
    N = len(t0)
    box, ok, cls = np.zeros((N, 9, K_BOXES, 5), np.float32), np.zeros((N, 9, K_BOXES), bool), np.full((N, K_BOXES), -1, np.int8)
    ids, tg, X = _grid(tracks, logged)
    if not ids or len(tg) < 2:
        return box, ok, cls
    dims = np.array([sizes.get(k, (0.0, 0.0, ""))[:2] for k in ids], np.float32)
    code = np.array([CLASS_OF.get(sizes.get(k, (0, 0, ""))[2], 1) for k in ids], np.int8)
    tq = np.asarray(t0, np.int64)[:, None] + BOX_TIMES_US
    f = np.interp(tq, tg, np.arange(len(tg), dtype=np.float64))
    i0 = np.clip(np.floor(f).astype(np.int64), 0, len(tg) - 2)
    w = (f - i0)[None, ..., None]
    with np.errstate(invalid="ignore"):
        P = np.where(w < 1e-6, X[:, i0], np.where(w > 1 - 1e-6, X[:, i0 + 1], (1 - w) * X[:, i0] + w * X[:, i0 + 1]))   # (A, N, 9, 3)
    P[:, (tq < tg[0]) | (tq > tg[-1])] = np.nan
    for n in range(N):
        p = P[:, n]
        d = np.hypot(p[..., 0] - anchor[n, 0], p[..., 1] - anchor[n, 1])
        d = np.where(np.isfinite(d), d, np.inf).min(1)
        sel = np.argsort(d, kind="stable")[:K_BOXES]
        sel = sel[np.isfinite(d[sel])]
        q = to_row_frame(p[sel], anchor[n:n + 1])                   # (k, 9, 3)
        valid = np.isfinite(q[..., 0])
        q[..., 2] -= 2 * np.pi * np.round(q[np.arange(len(sel)), valid.argmax(1), 2] / (2 * np.pi))[:, None]
        box[n, :, :len(sel), :3] = np.where(valid[..., None], q, 0.0).transpose(1, 0, 2)
        box[n, :, :len(sel), 3:] = np.where(valid[..., None], dims[sel][:, None], 0.0).transpose(1, 0, 2)
        ok[n, :, :len(sel)], cls[n, :len(sel)] = valid.T, code[sel]
    return box, ok, cls


def overlaps_at_t0(box, ok, veh):
    """The ego box against the actor boxes at t0, row frame."""
    import shapely
    L, W, off = veh
    b = box[0][ok[0]].astype(np.float64)
    if not len(b):
        return False
    lx, ly = np.array([1, 1, -1, -1.0]) * b[:, 3:4] / 2, np.array([1, -1, -1, 1.0]) * b[:, 4:5] / 2
    c, s = np.cos(b[:, 2:3]), np.sin(b[:, 2:3])
    others = shapely.polygons(np.stack([b[:, :1] + lx * c - ly * s, b[:, 1:2] + lx * s + ly * c], -1))
    return bool(shapely.intersects(shapely.box(off - L / 2, -W / 2, off + L / 2, W / 2), others).any())

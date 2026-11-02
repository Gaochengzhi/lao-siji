"""python -m laosiji.rollout.rows <sweep>: a sweep's rollouts -> its row store, one multi-core CPU job in the AlpaSim environment.

nuplan              hinge rows: the policy's own 2 Hz decisions in nuPlan scenes, road raster on the lanes and road areas, oncoming and soft rasters, uniform draw.
sweep1, 2, 4        relabeled rows: 10 Hz PAI decisions with a target (labels.py), evaluator road raster on the stretched canvas, uniform draw.
sweep3              hinge rows: the same PAI states at 2 Hz, evaluator road raster, draw weights by road class with a cap on standing rows.
Every part stores only usable rows.
"""
from __future__ import annotations

import argparse
import os
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

from .. import paths, store  # noqa: E402
from ..store import HINGE, KINDS, LATERAL_SHAPE, PLAIN, RELABELED, STRETCHED  # noqa: E402
from .labels import relabel  # noqa: E402
from .scene import CORRIDOR_M, actor_boxes, open_scene, overlaps_at_t0, read_rollout, scorer_window  # noqa: E402
from .surface import BOX, LateralRegions, evaluator_raster, footprint_margins, human_stays_clear, label_stays_on, road_map, union_raster  # noqa: E402
from .teacher import route_reference  # noqa: E402
from .track import Track, along_track  # noqa: E402

HALF_RATE = 5                                # 10 Hz decisions -> 2 Hz
CLASS_WEIGHT = dict(highway=1.42, arterial=1.13, urban=0.80)   # exam share / training share of the road classes, by distance
V_STANDING, STANDING_CAP = 0.5, 0.05


def road_class(track, anchor):
    """Per row, the road class by the human's speed there: the median over 51 m of the logged path, >= 22 m/s highway, >= 14 m/s arterial."""
    from scipy.ndimage import median_filter
    st = np.arange(0.0, track.len + 1e-6, 1.0)
    v = median_filter(np.interp(st, track.s, track.v), size=51, mode="nearest")
    i = ((anchor[:, None, :2] - track.at(st)[:, :2][None]) ** 2).sum(-1).argmin(1)
    return np.where(v[i] >= 22, "highway", np.where(v[i] >= 14, "arterial", "urban"))


def capped_weights(cls, v0):
    """Draw weights by road class, standing rows held to STANDING_CAP of the part."""
    w = np.array([CLASS_WEIGHT[c] for c in cls], np.float64)
    st = v0 < V_STANDING
    share = w[st].sum() / w.sum()
    if share > STANDING_CAP:
        w[st] *= STANDING_CAP * (1 - share) / (share * (1 - STANDING_CAP))
    return w


def pai_rasters(Z, ds, rows, usable):
    """Evaluator rasters of the rows, and usable(raster, row) where the scene has a surface."""
    m = road_map(ds, Z["anchor"][rows, :2]) if len(rows) else None
    if m is None or (m["U"] is None and not m["E"]):
        return [None] * len(rows), [False] * len(rows)
    sdf = [evaluator_raster(m, Z["anchor"][i]) for i in rows]
    return sdf, [usable(s, i) for s, i in zip(sdf, rows)]


def relabeled(Z, ds, track, scene):
    label, keep = relabel(Z, route_reference(ds.rig.trajectory, ds.map), track)
    rows = np.flatnonzero(keep)
    sdf, ok = pai_rasters(Z, ds, rows, lambda s, i: label_stays_on(s, STRETCHED, label[i]))
    return rows, label[rows], sdf, ok, np.ones(len(rows), np.float32), STRETCHED, None


def hinge_pai(Z, ds, track, scene):
    rows = np.flatnonzero(Z["pre"] & (np.arange(len(Z["pre"])) % HALF_RATE == zlib.crc32(scene.encode()) % HALF_RATE))
    sdf, ok = pai_rasters(Z, ds, rows, lambda s, i: human_stays_clear(s, STRETCHED, Z["log"][i], Z["log_ok"][i]))
    return rows, None, sdf, ok, road_class(track, Z["anchor"][rows]), STRETCHED, None


def hinge_nuplan(Z, ds, track, scene):
    keep = (np.abs(Z["e0"]) <= CORRIDOR_M) & ~np.array([overlaps_at_t0(b, k, Z["veh"]) for b, k in zip(Z["box"], Z["box_ok"])], bool)   # hinge rows need no logged future
    rows = np.flatnonzero(keep)
    m = road_map(ds, Z["anchor"][rows, :2]) if len(rows) else None
    sdf = [union_raster(m, Z["anchor"][i]) for i in rows]
    ok = [footprint_margins(s, PLAIN, np.zeros((9, 3)), BOX)[0].min() >= 0 for s in sdf]
    regions = LateralRegions(ds.map)
    rig = ds.rig.trajectory
    z = np.interp(Z["t0_us"][rows], np.asarray(rig.timestamps_us, np.float64), np.asarray(rig.positions, np.float64)[:, 2])
    lateral = [regions.raster(Z["anchor"][i], float(h)) for i, h in zip(rows, z)]
    return rows, None, sdf, ok, np.ones(len(rows), np.float32), PLAIN, lateral


# sweep -> (row kind, recipe). A recipe returns rows, targets or None, rasters, raster usable, weights (sweep3: road classes, capped at the merge),
# raster geometry, lateral rasters or None.
RECIPES = dict(nuplan=(HINGE, hinge_nuplan), sweep1=(RELABELED, relabeled), sweep2=(RELABELED, relabeled), sweep3=(HINGE, hinge_pai), sweep4=(RELABELED, relabeled))


def scene_part(job):
    """One rollout -> its part file: rows, targets, rasters and boxes; frames stay in the session file until the merge."""
    sweep, session_file, out = job
    d = np.load(session_file)
    scene, session = str(d["scene"]), str(d["session"])
    run = Path(session_file).parent.parent
    folder = run / "rollouts" / scene / session
    log = read_rollout(folder / "rollout.asl")
    ds = open_scene(run / "generated-user-config-0.yaml", scene)
    t0, anchor = d["t_us"].astype(np.int64), d["anchor"].astype(np.float64)
    track = Track(*log["ego"])
    box, ok, cls = actor_boxes(log["tracks"], log["sizes"], t0, anchor, ds.traffic_objects if sweep == "nuplan" else None)
    t_event, t_end = scorer_window(folder / "metrics.parquet")
    Z = dict(t0_us=t0, v0=d["speed"], anchor=anchor, served=d["served"], veh=log["veh"], box=box, box_ok=ok, box_cls=cls, pre=(t0 < t_event) & (t0 <= t_end), **along_track(track, t0, anchor))
    rows, fut, sdf, road_ok, weight, geom, lateral = RECIPES[sweep][1](Z, ds, track, scene)
    n = len(rows)
    frames, slots = np.unique(d["slots"][rows], return_inverse=True)
    keep = {} if lateral is None else dict(lateral=np.stack(lateral) if n else np.zeros((0, *LATERAL_SHAPE), np.float16))
    np.savez(out, session=session_file, rows=rows, frames=frames, slots=slots.reshape(n, 8).astype("i4"), ego=np.c_[d["ego"][rows], d["route"][rows]].astype(np.float32),
             fut=np.full((n, 8, 3), np.nan, np.float32) if fut is None else fut, weight=weight, v0=d["speed"][rows], cam_x=np.full(n, float(d["cam_x"]), np.float32),
             lht=np.full(n, bool(d["lht"])), log=np.full(n, "_".join(scene.split("_")[:2]) if sweep == "nuplan" else scene), box=box[rows], valid=ok[rows], geom=np.array(geom),
             sdf=store.stack_rasters([s for s, o in zip(sdf, road_ok) if o]), ix=store.raster_index(road_ok), **keep)
    return scene, n


def merge(sweep, parts):
    """Part files -> the store of docs/layout.md. Sessions and parts are read one at a time, tokens and lateral rasters go straight to disk."""
    o = store.folder(sweep)
    o.mkdir(parents=True, exist_ok=True)
    join = lambda key: np.concatenate([np.load(p)[key] for p in parts])  # noqa: E731
    rows = {k: join(k) for k in ("log", "ego", "fut", "cam_x", "lht", "weight")}
    n, F = len(rows["log"]), len(join("frames"))
    with np.load(parts[0]) as z:
        geom, has_lateral = z["geom"], "lateral" in z.files
    tokens = np.lib.format.open_memmap(o / "tokens.tmp.npy", "w+", np.float16, (F, *store.TOKEN_SHAPE))
    lateral = np.lib.format.open_memmap(o / "lateral.tmp.npy", "w+", np.float16, (n, *LATERAL_SHAPE)) if has_lateral else None
    slots, ix, f0, r0, m0 = np.zeros((n, store.SLOTS), "i4"), np.zeros(n, "i4"), 0, 0, 0
    for p in parts:
        with np.load(p) as z:
            k, frames, m = len(z["ix"]), z["frames"], len(z["sdf"])
            if len(frames):
                tokens[f0:f0 + len(frames)] = np.load(str(z["session"]))["tokens"][frames]
            if lateral is not None:
                lateral[r0:r0 + k] = z["lateral"]
            slots[r0:r0 + k], ix[r0:r0 + k] = z["slots"] + f0, np.where(z["ix"] >= 0, z["ix"] + m0, -1)
        f0, r0, m0 = f0 + len(frames), r0 + k, m0 + m
    weight = capped_weights(rows["weight"], join("v0")) if sweep == "sweep3" else rows["weight"]
    tokens.flush(), np.save(o / "slots.npy", slots)
    os.replace(o / "tokens.tmp.npy", o / "tokens.npy")
    if has_lateral:
        lateral.flush()
        os.replace(o / "lateral.tmp.npy", o / "lateral.npy")
    np.savez(o / "rows.npz", **rows | dict(weight=weight.astype(np.float32), kind=np.array(KINDS[RECIPES[sweep][0]])))
    np.savez(o / "road.npz", sdf=join("sdf"), ix=ix, geom=geom)
    np.savez(o / "agents.npz", box=join("box"), valid=join("valid"), ok=np.ones(n, bool))
    print(f"{sweep}: {len(parts)} scenes, {n} rows, {F} frames, {int((ix >= 0).sum())} rows with a road raster", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep", choices=sorted(RECIPES))
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)), help="processes, default every core this job may use; the job runner does not pin cores, so the chain passes its booking")
    ap.add_argument("--keep-parts", action="store_true", help="keep the per-scene part files under sweeps/<sweep>/parts")
    a = ap.parse_args()
    root = paths.data("sweeps", a.sweep)
    sessions = sorted(root.glob("runs/*/sessions/*.npz"))
    assert sessions, f"no sessions under {root}"
    (root / "parts").mkdir(exist_ok=True)
    jobs = [(a.sweep, str(f), str(root / "parts" / f.name)) for f in sessions]
    done, failed = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        running = {ex.submit(scene_part, j): j for j in jobs}
        for fu in as_completed(running):
            try:
                scene, n = fu.result()
                done.append(running[fu][2])
                print(f"{scene}: {n} rows, {len(done)} of {len(jobs)}", flush=True)
            except Exception:  # noqa: BLE001  a scene that fails is reported; the job fails above 1 %
                failed.append(running[fu][1])
                print(f"FAILED {running[fu][1]}\n{traceback.format_exc()}", flush=True)
    if len(failed) > 0.01 * len(jobs):
        raise SystemExit(f"{len(failed)} of {len(jobs)} scenes failed")
    merge(a.sweep, sorted(done))
    if not a.keep_parts:
        for f in done:
            os.remove(f)


if __name__ == "__main__":
    main()

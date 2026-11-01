#!/usr/bin/env python3
"""Rescore stored simulation runs under the pinned scorer -> <out>/scenes.csv (scene, score, zero, at_fault, failure) and <out>/table.md.

  python scripts/eval/score.py --out reads/<name>/score reads/<name>/c000 reads/<name>/c001 ...     (AlpaSim venv)

The fix in the pinned scorer changes only the ground-truth corridor, so only rollouts with a stored rollout.asl (the zeros) are evaluated
again, with AlpaSim's own eval code; every other rollout keeps its metrics.parquet. A mirror tree under <out> takes the new files and each
run is aggregated there, stored runs are never written. Rollouts ended by a driver RPC error are dropped.

Failure of a zero, from the stored flags: left the corridor first, past the end of the log: overshoot; at a turn of the log or the ego:
route-turn; else at-fault collision AF-front or side, offroad, zero-other. Partials: rear-hit, hit, slow. At fault = offroad, AF-front, side.
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import shutil
import subprocess
import sys
import traceback
from functools import lru_cache
from pathlib import Path

for k in ("POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"                     # one thread per worker
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laosiji.paths import data  # noqa: E402

sys.path.insert(0, str(data("third_party/scorer/src/eval/src")))    # wins over the eval package in the venv
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FULL = 0.98
AT_FAULT = ("offroad", "AF-front", "side")
EVENTS = ("collision_front", "collision_lateral", "offroad", "left_corridor_laterally")


def first_events(parquet):
    """{series: first time it is positive, us}, over the whole rollout (the aggregate flags stop at the truncation)."""
    import polars as pl
    d = pl.read_parquet(parquet).filter(pl.col("name").is_in(EVENTS) & (pl.col("values").fill_nan(0) > 0))
    return {n: int(t) for n, t in d.group_by("name").agg(pl.col("timestamps_us").cast(pl.Int64).min()).iter_rows()}


def station(line, p):
    """Arc length of the point of a polyline nearest to p."""
    a, ab = line[:-1], np.diff(line, axis=0)
    l2 = np.maximum((ab ** 2).sum(1), 1e-12)
    u = np.clip(((p - a) * ab).sum(1) / l2, 0, 1)
    i = int(np.hypot(*(a + u[:, None] * ab - p).T).argmin())
    return float(np.r_[0.0, np.cumsum(np.sqrt(l2))][i] + u[i] * np.sqrt(l2[i]))


def corridor_place(inp, t_ev):
    """Where the ego left the corridor at t_ev: overshoot, route-turn (30 deg of log or ego heading over the stretch from 3 s before to 15 m past), or ''."""
    ego, gt = inp.actor_trajectories["EGO"][0], inp.ego_recorded_ground_truth_trajectory
    t, xy, yaw = np.asarray(ego.timestamps_us, float), np.asarray(ego.positions, float)[:, :2], np.unwrap(np.asarray(ego.yaws, float))
    gt_t, gt_xy, gt_yaw = np.asarray(gt.timestamps_us, float), np.asarray(gt.positions, float)[:, :2], np.unwrap(np.asarray(gt.yaws, float))
    keep = np.r_[True, np.hypot(*np.diff(gt_xy, axis=0).T) > 1e-3]
    if keep.sum() < 2:                      # the logged ego never moved
        keep[-1] = True
    log, log_yaw = gt_xy[keep], gt_yaw[keep]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(log, axis=0).T))]
    pose = lambda q: np.array([np.interp(q, t, xy[:, 0]), np.interp(q, t, xy[:, 1])])  # noqa: E731
    t_b = max(t_ev - 3e6, t[0])
    s_ev, s_b = station(log, pose(t_ev)), station(log, pose(t_b))
    if s_ev >= s[-1] - 2.0:
        return "overshoot"
    turn_log = np.interp(min(s_ev + 15, s[-1]), s, log_yaw) - np.interp(s_b, s, log_yaw)
    turn_ego = np.interp(t_ev, t, yaw) - np.interp(t_b, t, yaw)
    return "route-turn" if max(abs(np.degrees(turn_log)), abs(np.degrees(turn_ego))) >= 30 else ""


@lru_cache
def eval_config(path):
    from eval.schema import EvalConfig
    from omegaconf import OmegaConf
    return OmegaConf.merge(EvalConfig, OmegaConf.load(path))


@lru_cache
def artifacts(usdz):
    from alpasim_utils.artifact import Artifact
    return Artifact.discover_from_glob(usdz)


def evaluate(task):
    """One rollout.asl -> metrics.parquet in the mirror + where it left the corridor in its stored run."""
    from eval.asl_loader import load_scenario_eval_input_from_asl
    from eval.metadata import get_metadata
    from eval.scenario_evaluator import ScenarioEvaluator
    asl, stored, out, cfg_path, usdz = task
    try:
        cfg = eval_config(cfg_path)
        inp = asyncio.run(load_scenario_eval_input_from_asl(asl, cfg, artifacts(usdz), get_metadata(Path(cfg_path).parent)))
        ScenarioEvaluator(cfg).evaluate(inp).metrics_df.write_parquet(out)
        t_ev = first_events(stored).get("left_corridor_laterally")
        return dict(out=out, ok=True, place=corridor_place(inp, t_ev) if t_ev else "")
    except Exception:  # noqa: BLE001
        return dict(out=out, ok=False, err=traceback.format_exc()[-1500:])


def shard(inp, out):
    with open(out, "a") as f:
        for task in json.loads(Path(inp).read_text()):
            f.write(json.dumps(evaluate(task)) + "\n")
            f.flush()


def run_shards(tasks, scratch, workers, attempts=3):
    """Evaluate in plain subprocesses writing JSON lines: a shard that dies loses only its unfinished items, which the next attempt reruns."""
    done, errors = {}, {}
    for att in range(attempts):
        todo = [t for t in tasks if t[2] not in done]
        n = min(workers, len(todo))
        procs = []
        for k in range(n):
            f = scratch / f"a{att}_{k:03d}"
            f.with_suffix(".json").write_text(json.dumps(todo[k * len(todo) // n:(k + 1) * len(todo) // n]))
            procs.append((subprocess.Popen([sys.executable, __file__, "--shard", str(f.with_suffix(".json")), str(f.with_suffix(".jsonl"))], stdout=subprocess.DEVNULL,
                                           stderr=open(f.with_suffix(".err"), "w")), f.with_suffix(".jsonl")))
        for p, f in procs:
            p.wait()
            for r in map(json.loads, f.read_text().splitlines() if f.exists() else []):
                (done if r["ok"] else errors)[r["out"]] = r
        print(f"attempt {att + 1}: {len(done)} / {len(tasks)} evaluated", flush=True)
    if len(done) < len(tasks):
        sys.exit(f"{len(tasks) - len(done)} evaluations failed, first: {next(iter(errors.values()), {}).get('err')}")
    return done


def failure(score, m, first, place):
    hit = lambda k: (m.get(k) or 0) > 0  # noqa: E731
    if score >= FULL:
        return "ok"
    if score > 0:
        return ("rear-hit" if hit("collision_rear") else "hit") if hit("collision_any") else "slow"
    times = {}
    if hit("collision_at_fault"):
        times["collision"] = min(first.get(k, float("inf")) for k in EVENTS[:2])
    if hit("offroad"):
        times["offroad"] = first.get("offroad", float("inf"))
    if hit("left_corridor_laterally"):
        times["corridor"] = first.get("left_corridor_laterally", float("inf"))
    times = {k: v for k, v in times.items() if v < float("inf")}
    if times and min(times, key=times.get) == "corridor" and place:
        return place
    if hit("collision_at_fault"):
        return "AF-front" if hit("collision_front") else "side"
    return "offroad" if hit("offroad") else "zero-other"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="simulation run dirs")
    p.add_argument("--out")
    p.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument("--shard", nargs=2, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.shard:
        return shard(*a.shard)
    import eval.scorers.ground_truth as gt
    import yaml
    from eval.aggregation.main import _run_aggregation_core
    assert "1 m of displacement" in inspect.getsource(gt), f"{gt.__file__} is not the pinned scorer"
    out, mirror = Path(a.out), Path(a.out) / "mirror"
    shutil.rmtree(mirror, ignore_errors=True)
    tasks, rollouts, dirs = [], [], []
    for i, run in enumerate(map(Path, a.runs)):
        dst = mirror / f"{i:03d}"
        (dst / "rollouts").mkdir(parents=True)
        for f in ("eval-config.yaml", "run_metadata.yaml"):
            shutil.copy2(run / f, dst / f)
        dirs.append((run, dst))
        scenes = yaml.safe_load((run / "wizard-config.yaml").read_text())["scenes"]
        usdz = str(Path(scenes["scene_cache"]) / scenes["sceneset_path"] / "**" / "*.usdz")
        for rd in sorted(run.glob("rollouts/*/*")):
            if (rd / "_complete").exists() and (rd / "metrics.parquet").exists():
                o = dst / "rollouts" / rd.parent.name / rd.name
                o.mkdir(parents=True)
                (o / "_complete").touch()
                rollouts.append((run, dst, rd, o))
                if (rd / "rollout.asl").exists():
                    (o / "rollout.asl").symlink_to(rd / "rollout.asl")
                    tasks.append((str(rd / "rollout.asl"), str(rd / "metrics.parquet"), str(o / "metrics.parquet"), str(dst / "eval-config.yaml"), usdz))
                else:
                    (o / "metrics.parquet").symlink_to(rd / "metrics.parquet")
    print(f"{len(dirs)} runs, {len(rollouts)} rollouts, {len(tasks)} to evaluate, {a.workers} workers", flush=True)
    done = run_shards(tasks, mirror, a.workers) if tasks else {}
    rows = []
    for run, dst in dirs:
        _run_aggregation_core([dst], dst / "aggregate", eval_config(str(dst / "eval-config.yaml")))
        new = {r["rollout_id"]: r for r in json.loads((dst / "aggregate/results-summary.json").read_text())["rollouts"]}
        for r in json.loads((run / "aggregate/results-summary.json").read_text())["rollouts"]:
            n, rd = new.get(r["rollout_id"]), run / "rollouts" / r["clipgt_id"] / r["rollout_id"]
            if n is None or n.get("score") is None or "RpcError" in str(r.get("failure_reason") or ""):
                continue
            score = float(n["score"])
            place = done.get(str(dst / "rollouts" / r["clipgt_id"] / r["rollout_id"] / "metrics.parquet"), {}).get("place", "")
            fail = failure(score, r["metrics"] if score == 0 else n["metrics"], first_events(rd / "metrics.parquet") if score == 0 else {}, place)
            rows.append(dict(scene=r["clipgt_id"], score=score, zero=int(score == 0), at_fault=int(score == 0 and fail in AT_FAULT), failure=fail))
    t = pd.DataFrame(rows).sort_values("scene")
    t.to_csv(out / "scenes.csv", index=False)
    table = ("| scenes scored | flat mean | zeros | at-fault zeros |\n|--:|--:|--:|--:|\n"
             f"| {len(t)} | {t.score.mean():.4f} | {t.zero.sum()} | {t.at_fault.sum()} |\n")
    (out / "table.md").write_text(table)
    print(table + str(t.failure.value_counts().to_dict()))
    shutil.rmtree(mirror)


if __name__ == "__main__":
    main()

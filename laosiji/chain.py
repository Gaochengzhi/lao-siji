"""python -m laosiji.chain [--smoke] [--from STAGE] > jobs.json: every training, sweep and exam read as one job list (docs/layout.md, Job chain).

Each training starts from the shipped weights; earlier policies only supply rollouts. A sweep is one simulation job per scene list, one CPU job
for the rows, one short GPU job for the shipped model's outputs, then its simulator logs go. `--smoke` cuts each training to 100 steps across the
pool's entry and each sweep to one list of 10 scenes, and covers the whole loop; use it on its own LAOSIJI_DATA root.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .paths import data

ROOT = Path(__file__).resolve().parents[1]
ALPASIM_PYTHON = "third_party/alpasim/.venv/bin/python"
PIPELINE = [("t0", (), "nuplan"), ("t1", ("nuplan",), "sweep1"), ("t2", ("nuplan", "sweep1"), "sweep2"),
            ("t3", ("nuplan", "sweep1", "sweep2"), "sweep3"), ("t4", ("nuplan", "sweep1", "sweep2", "sweep3"), "sweep4")]
FINAL_POOLS, SEEDS = ("nuplan", "sweep1", "sweep2", "sweep3", "sweep4"), (0, 1, 2)
TRACK = dict(nuplan="nuplan", sweep1="pai", sweep2="pai", sweep3="pai", sweep4="pai")
ROLL = dict(pai=dict(gpu_gb=22, cpus=6, ram_gb=48), nuplan=dict(gpu_gb=32, cpus=8, ram_gb=60))
TRAIN = dict(gpu_gb=44, cpus=6, ram_gb=64, train=True)


def job(name, cmd, after=(), **res):
    return dict(name=name, cmd=[str(c) for c in cmd], after=list(after), **res)


def training(name, pools, seed, after, smoke):
    cut = ["--steps", "100", "--start", "9950"] if smoke and pools else ["--steps", "100"] if smoke else []
    return job(name, [sys.executable, "-m", "laosiji.train", "--name", name, "--pools", ",".join(pools), "--seed", seed, *cut], after, **TRAIN)


def sweep(part, policy, smoke):
    """The jobs of one sweep, after the training `policy`; the last one's name is the store's completion."""
    track, out = TRACK[part], data("sweeps", part)
    lists = sorted((ROOT / "manifests/scenes" / ("nuplan" if track == "nuplan" else "train")).glob("*.txt"))[:1 if smoke else None]
    jobs = []
    for chunk in lists:
        scenes = chunk
        if smoke:
            scenes = data("sweeps", f"{part}.{chunk.name}")
            scenes.parent.mkdir(parents=True, exist_ok=True)
            scenes.write_text("\n".join(chunk.read_text().split()[:10]) + "\n")
        cmd = [sys.executable, "-m", "laosiji.serve.sim", "--out", out / "runs" / chunk.stem, "--scenes", scenes, "--ckpt", data("runs", policy, "ckpt-final.pt"), "--track", track, "--dump"]
        jobs.append(job(f"roll-{part}-{chunk.stem}", cmd, [policy], **ROLL[track]))
    rolls = [j["name"] for j in jobs]
    jobs.append(job(f"rows-{part}", [data(ALPASIM_PYTHON), "-m", "laosiji.rollout.rows", part], rolls, gpu_gb=0, cpus=32, ram_gb=96))
    jobs.append(job(f"shipped-{part}", [sys.executable, "-m", "laosiji.rollout.shipped", part], [f"rows-{part}"], gpu_gb=8, cpus=4, ram_gb=48))
    clean = f"find {out}/runs -name rollout.asl -delete; find {out}/runs -type d -name sessions -prune -exec rm -rf {{}} +"
    jobs.append(job(f"clean-{part}", ["bash", "-c", clean], [f"shipped-{part}"], gpu_gb=0, cpus=1, ram_gb=2))
    return jobs


def exam(name, ckpt, after=(), smoke=False):
    """One simulation run per exam list, then the score. The lists stay as they are: the simulator repeats a scene only within an identical list."""
    out, jobs, runs = data("reads", name), [], []
    for chunk in sorted((ROOT / "manifests/scenes/exam").glob("*.txt"))[:1 if smoke else None]:
        runs.append(str(out / chunk.stem))
        cmd = [sys.executable, "-m", "laosiji.serve.sim", "--out", runs[-1], "--scenes", chunk, "--ckpt", ckpt, "--track", "pai"]
        jobs.append(job(f"read-{name}-{chunk.stem}", cmd, after, **ROLL["pai"]))
    score = [data(ALPASIM_PYTHON), ROOT / "scripts/eval/score.py", "--out", out / "score", "--workers", 16, *runs]
    return jobs + [job(f"score-{name}", score, [j["name"] for j in jobs], gpu_gb=0, cpus=16, ram_gb=32)]


def chain(smoke=False, start="t0"):
    jobs, after, stages = [], [], [s[0] for s in PIPELINE] + ["final"]
    for name, pools, part in PIPELINE:
        if stages.index(name) >= stages.index(start):
            jobs.append(training(name, pools, 0, after, smoke))
            jobs += sweep(part, name, smoke)
        after = [f"clean-{part}"] if jobs else []
    for seed in SEEDS[:1 if smoke else None]:
        name = f"final-s{seed}"
        jobs.append(training(name, FINAL_POOLS, seed, after, smoke))
        jobs += exam(name, data("runs", name, "ckpt-final.pt"), [name], smoke)
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--from", dest="start", default="t0", help="first stage: t0 .. t4 or final; earlier stores must exist")
    a = ap.parse_args()
    print(json.dumps(chain(a.smoke, a.start), indent=1))

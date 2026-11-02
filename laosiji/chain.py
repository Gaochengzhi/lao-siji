"""python -m laosiji.chain [--smoke] [--from STAGE] > jobs.json: every training, sweep and exam read as one job list (docs/layout.md, Job chain).
python -m laosiji.chain --offline [--reuse-tokens] > offline.json: stage 2, the offline rows, tokens and shipped outputs of every navtrain and yaw-rate part.

Each training starts from the shipped weights; earlier policies only supply rollouts. A sweep is one simulation job per scene list, one CPU job
for the rows, one short GPU job for the shipped model's outputs, then its simulator logs go. `--smoke` cuts each training to 100 steps across the
pool's entry and each sweep to one list of 10 scenes, and covers the whole loop; use it on its own LAOSIJI_DATA root. The cut lists are the one
file this command writes: sweeps/<part>.<list>, written before the job list is printed.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from .paths import data
from .store import NAVTRAIN, YAW_RATE

ROOT = Path(__file__).resolve().parents[1]
ALPASIM_PYTHON = "third_party/alpasim/.venv/bin/python"
GPU_TIMEOUT_H = 6       # per try, against a hung renderer; the longest job takes about 1.4 h, slower cards get room


@dataclass(frozen=True)
class Stage:
    """One training and what follows it: a sweep that fills the pool `sweep`, or, without one, an exam read of each seed."""
    name: str
    pools: tuple[str, ...] = ()
    sweep: str = ""
    seeds: tuple[int, ...] = (0,)


STAGES = (
    Stage("t0", (), sweep="nuplan"),
    Stage("t1", ("nuplan",), sweep="sweep1"),
    Stage("t2", ("nuplan", "sweep1"), sweep="sweep2"),
    Stage("t3", ("nuplan", "sweep1", "sweep2"), sweep="sweep3"),
    Stage("t4", ("nuplan", "sweep1", "sweep2", "sweep3"), sweep="sweep4"),
    Stage("final", ("nuplan", "sweep1", "sweep2", "sweep3", "sweep4"), seeds=(0, 1, 2)),
)
TRACK = dict(nuplan="nuplan", sweep1="pai", sweep2="pai", sweep3="pai", sweep4="pai")
BOOKINGS = dict(                                    # what each kind of job books on the pool
    train=dict(gpu_gb=50, cpus=6, ram_gb=64),       # peak 47.6 GiB allocated, 49.6 GB on the card with the context
    roll_pai=dict(gpu_gb=22, cpus=6, ram_gb=48),
    roll_nuplan=dict(gpu_gb=32, cpus=8, ram_gb=60),
    rows=dict(gpu_gb=0, cpus=32, ram_gb=96),
    rows_offline=dict(gpu_gb=0, cpus=48, ram_gb=160),
    tokens=dict(gpu_gb=30, cpus=8, ram_gb=48),      # peak 29.2 GB on the card
    shipped=dict(gpu_gb=30, cpus=4, ram_gb=48),     # peak 29.1 GB on the card
    clean=dict(gpu_gb=0, cpus=1, ram_gb=2),
    score=dict(gpu_gb=0, cpus=16, ram_gb=32),
)


def job(name, cmd, kind, after=()):
    booking = BOOKINGS[kind]
    limit = dict(timeout_h=GPU_TIMEOUT_H) if booking["gpu_gb"] else {}
    return dict(name=name, cmd=[str(c) for c in cmd], after=list(after), **booking, **limit)


def stages_from(start):
    names = [s.name for s in STAGES]
    return STAGES[names.index(start):]


def scene_lists(part, smoke):
    """The manifest lists a sweep runs: the nuPlan ones or the PAI training ones; the first only under --smoke."""
    folder = "nuplan" if TRACK[part] == "nuplan" else "train"
    return sorted((ROOT / "manifests/scenes" / folder).glob("*.txt"))[:1 if smoke else None]


def smoke_list(part, chunk):
    """Where --smoke puts the first 10 scenes of a list."""
    return data("sweeps", f"{part}.{chunk.name}")


def write_smoke_lists(start):
    for stage in stages_from(start):
        if stage.sweep:
            for chunk in scene_lists(stage.sweep, smoke=True):
                cut = smoke_list(stage.sweep, chunk)
                cut.parent.mkdir(parents=True, exist_ok=True)
                cut.write_text("\n".join(chunk.read_text().split()[:10]) + "\n")


def training(name, pools, seed, after, smoke):
    cut = ["--steps", "100", "--start", "9950"] if smoke and pools else ["--steps", "100"] if smoke else []
    return job(name, [sys.executable, "-m", "laosiji.train", "--name", name, "--pools", ",".join(pools), "--seed", seed, *cut], "train", after)


def sweep(part, policy, smoke):
    """The jobs of one sweep, after the training `policy`; the last one's name is the store's completion."""
    track, out = TRACK[part], data("sweeps", part)
    rolls = []
    for chunk in scene_lists(part, smoke):
        scenes = smoke_list(part, chunk) if smoke else chunk
        cmd = [sys.executable, "-m", "laosiji.serve.sim", "--out", out / "runs" / chunk.stem, "--scenes", scenes, "--ckpt", data("runs", policy, "ckpt-final.pt"), "--track", track, "--dump"]
        rolls.append(job(f"roll-{part}-{chunk.stem}", cmd, f"roll_{track}", [policy]))
    rows = [data(ALPASIM_PYTHON), "-m", "laosiji.rollout.rows", part, "--workers", BOOKINGS["rows"]["cpus"]]
    clean = f"find {out}/runs -name rollout.asl -delete; find {out}/runs -type d -name sessions -prune -exec rm -rf {{}} +"
    return [*rolls,
            job(f"rows-{part}", rows, "rows", [j["name"] for j in rolls]),
            job(f"shipped-{part}", [sys.executable, "-m", "laosiji.rollout.shipped", part], "shipped", [f"rows-{part}"]),
            job(f"clean-{part}", ["bash", "-c", clean], "clean", [f"shipped-{part}"])]


def exam(name, ckpt, after=(), smoke=False):
    """One simulation run per exam list, then the score. The lists stay as they are: the simulator repeats a scene only within an identical list."""
    out, reads, runs = data("reads", name), [], []
    for chunk in sorted((ROOT / "manifests/scenes/exam").glob("*.txt"))[:1 if smoke else None]:
        runs.append(out / chunk.stem)
        cmd = [sys.executable, "-m", "laosiji.serve.sim", "--out", runs[-1], "--scenes", chunk, "--ckpt", ckpt, "--track", "pai"]
        reads.append(job(f"read-{name}-{chunk.stem}", cmd, "roll_pai", after))
    score = [data(ALPASIM_PYTHON), ROOT / "scripts/eval/score.py", "--out", out / "score", "--workers", BOOKINGS["score"]["cpus"], *runs]
    return [*reads, job(f"score-{name}", score, "score", [j["name"] for j in reads])]


def offline(reuse_tokens=False):
    """Stage 2: one CPU job for the rows and rasters of every part, then per part its tokens and the shipped model's outputs on them.
    --reuse-tokens leaves each part's tokens.npy as it is (AGENTS.md, What was run: tokens of rows whose images are gone)."""
    cpus = BOOKINGS["rows_offline"]["cpus"]
    jobs = [job("rows-offline", ["env", "PYTHONHASHSEED=0", data(ALPASIM_PYTHON), "scripts/data/rows.py", "--workers", cpus], "rows_offline")]
    for part in NAVTRAIN + YAW_RATE:
        after = ["rows-offline"]
        if not reuse_tokens:
            jobs.append(job(f"tokens-{part}", [sys.executable, "scripts/data/tokens.py", part, "--workers", BOOKINGS["tokens"]["cpus"]], "tokens", after))
            after = [f"tokens-{part}"]
        jobs.append(job(f"shipped-{part}", [sys.executable, "-m", "laosiji.rollout.shipped", part], "shipped", after))
    return jobs


def chain(smoke=False, start="t0"):
    """The stages from `start` on; a stage's training waits for the previous stage's sweep. Earlier stages' stores must exist."""
    jobs, after = [], []
    for stage in stages_from(start):
        if stage.sweep:
            jobs += [training(stage.name, stage.pools, 0, after, smoke), *sweep(stage.sweep, stage.name, smoke)]
            after = [f"clean-{stage.sweep}"]
            continue
        for seed in stage.seeds[:1 if smoke else None]:
            name = f"{stage.name}-s{seed}"
            jobs += [training(name, stage.pools, seed, after, smoke), *exam(name, data("runs", name, "ckpt-final.pt"), [name], smoke)]
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--from", dest="start", default="t0", choices=[s.name for s in STAGES], help="first stage; earlier stores must exist")
    ap.add_argument("--offline", action="store_true", help="stage 2 instead: rows, tokens and shipped outputs of the offline parts")
    ap.add_argument("--reuse-tokens", action="store_true", help="with --offline: keep the parts' tokens.npy, no tokens jobs")
    a = ap.parse_args()
    if a.offline:
        print(json.dumps(offline(a.reuse_tokens), indent=1))
        sys.exit()
    if a.smoke:
        write_smoke_lists(a.start)
    print(json.dumps(chain(a.smoke, a.start), indent=1))

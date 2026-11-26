"""python -m laosiji.chain [--smoke] [--from STAGE] [--disk-gates] > jobs.json: every training, sweep and exam read as one job list (docs/layout.md, Job chain).
python -m laosiji.chain --offline [--reuse-tokens | --clean-images] > offline.json: stage 2, the offline rows, tokens and shipped outputs of every navtrain and yaw-rate part.
Both take --base NAME|PATH: another base model than the shipped default (docs/layout.md, Another base model).

Each training starts from the shipped weights; earlier policies only supply rollouts. A sweep is one simulation job per scene list, one CPU job
for the rows, one short GPU job for the shipped model's outputs, then its simulator logs go. `--smoke` cuts each training to 100 steps across the
pool's entry and each sweep to one list of 10 scenes, and covers the whole loop; use it on its own LAOSIJI_DATA root. The cut lists are the one
file this command writes: sweeps/<part>.<list>, written before the job list is printed; and, with a --base other than the default, base.json
at the root, the base its stores are made from (written by --offline, checked by every list).

Opt-in jobs, all CPU: --disk-gates puts a free-space check (scripts/data/gates.py disk) before t0 and before each sweep's simulation runs;
--clean-images deletes the navtrain front images once every tokens job is done (a dry listing first, in the same log). No GPU job waits for a
clean-up: a training waits for the previous sweep's shipped outputs, the last thing it reads, while that sweep's clean-up runs beside it.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

from . import paths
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
DISK_GB = dict(t0=400, nuplan=250, sweep=350)        # --disk-gates: free GB needed before t0, the nuPlan sweep and each PAI sweep: about 100
                                                    # headroom + the stage's working set (a sweep's run folder stays well under 300 GB)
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
    gate=dict(gpu_gb=0, cpus=1, ram_gb=2),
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


def disk_gate(name, gb, after):
    return job(name, [sys.executable, "scripts/data/gates.py", "disk", gb], "gate", after)


def sweep(part, policy, smoke, gate=None):
    """The jobs of one sweep, after the training `policy` (and the disk gate `gate`, if given); `shipped-<part>` completes the store, and
    `clean-<part>` then deletes the simulator logs the rows were read from."""
    track, out = TRACK[part], data("sweeps", part)
    rolls = []
    for chunk in scene_lists(part, smoke):
        scenes = smoke_list(part, chunk) if smoke else chunk
        cmd = [sys.executable, "-m", "laosiji.serve.sim", "--out", out / "runs" / chunk.stem, "--scenes", scenes, "--ckpt", data("runs", policy, "ckpt-final.pt"), "--track", track, "--dump"]
        rolls.append(job(f"roll-{part}-{chunk.stem}", cmd, f"roll_{track}", [gate] if gate else [policy]))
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


def with_base(jobs, base=""):
    """Every job run on the base `base` (a pinned name or a path; '' or the default: the lists stay as they are)."""
    if not base or base == paths.DEFAULT_BASE:
        return jobs
    pre = ["env", f"LAOSIJI_BASE_MODEL={paths.base_model(base)}"]
    return [dict(j, cmd=pre + j["cmd"]) for j in jobs]


def offline(reuse_tokens=False, base="", clean_images=False):
    """Stage 2: one CPU job for the rows and rasters of every part, then per part its tokens and the shipped model's outputs on them.
    --reuse-tokens leaves each part's tokens.npy as it is (AGENTS.md, What was run: tokens of rows whose images are gone); not with another
    base, whose tokens are all new. clean_images: delete the front images after every tokens job (scripts/data/gates.py clean-images)."""
    if reuse_tokens and (clean_images or (base and base != paths.DEFAULT_BASE)):
        raise ValueError("--reuse-tokens runs no tokens job: not with --clean-images, nor with another base (its tokens are all new)")
    cpus = BOOKINGS["rows_offline"]["cpus"]
    jobs = [job("rows-offline", ["env", "PYTHONHASHSEED=0", data(ALPASIM_PYTHON), "scripts/data/rows.py", "--workers", cpus], "rows_offline")]
    for part in NAVTRAIN + YAW_RATE:
        after = ["rows-offline"]
        if not reuse_tokens:
            jobs.append(job(f"tokens-{part}", [sys.executable, "scripts/data/tokens.py", part, "--workers", BOOKINGS["tokens"]["cpus"]], "tokens", after))
            after = [f"tokens-{part}"]
        jobs.append(job(f"shipped-{part}", [sys.executable, "-m", "laosiji.rollout.shipped", part], "shipped", after))
    if clean_images:
        gates = f"{shlex.quote(sys.executable)} scripts/data/gates.py clean-images"
        jobs.append(job("clean-images", ["bash", "-c", f"{gates} --dry && {gates}"], "clean", [j["name"] for j in jobs if j["name"].startswith("tokens-")]))
    return with_base(jobs, base)


def chain(smoke=False, start="t0", base="", disk=None):
    """The stages from `start` on; a stage's training waits for the previous stage's sweep (its shipped outputs). Earlier stages' stores must
    exist. disk: {"t0", "nuplan", "sweep"} -> free GB, a disk gate before t0 and before each sweep's simulation runs (None: no gates)."""
    jobs, after, cleaned = [], [], []
    for stage in stages_from(start):
        if stage.sweep:
            if disk and stage.name == "t0":
                jobs.append(disk_gate("disk-t0", disk["t0"], after))
                after = [*after, "disk-t0"]
            jobs.append(training(stage.name, stage.pools, 0, after, smoke))
            gate = None
            if disk:                                # after the previous clean-up, so the free space it reads is what the sweep gets
                gate = f"disk-{stage.sweep}"
                jobs.append(disk_gate(gate, disk["nuplan" if TRACK[stage.sweep] == "nuplan" else "sweep"], [stage.name, *cleaned]))
            jobs += sweep(stage.sweep, stage.name, smoke, gate)
            after, cleaned = [f"shipped-{stage.sweep}"], [f"clean-{stage.sweep}"]
            continue
        for seed in stage.seeds[:1 if smoke else None]:
            name = f"{stage.name}-s{seed}"
            jobs += [training(name, stage.pools, seed, after, smoke), *exam(name, data("runs", name, "ckpt-final.pt"), [name], smoke)]
    return with_base(jobs, base)


def check_base(base, offline_list=False):
    """A root's stores are made from one base. base.json at the root names it (absent: the default). --offline with another base on a root
    without base.json writes it; any list for a base other than the root's stops here."""
    want = base or paths.DEFAULT_BASE
    if want not in paths.BASES:
        want = str(paths.base_model(want))
    stamp = data("base.json")
    have = json.loads(stamp.read_text())["base"] if stamp.exists() else paths.DEFAULT_BASE
    if have == want:
        return
    if offline_list and not stamp.exists():
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(json.dumps(dict(base=want, model=str(paths.base_model(want))), indent=1) + "\n")
        return
    sys.exit(f"this root's stores are made from base {have!r} ({stamp}), not {want!r}: use a root of its own for another base")


def disk_arg(text):
    """--disk-gb t0=400,nuplan=250,sweep=350 (any subset) on top of DISK_GB."""
    out = dict(DISK_GB)
    for kv in filter(None, text.split(",")):
        k, v = kv.split("=")
        if k not in DISK_GB:
            raise argparse.ArgumentTypeError(f"--disk-gb keys: {', '.join(DISK_GB)}")
        out[k] = float(v)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--from", dest="start", default="t0", choices=[s.name for s in STAGES], help="first stage; earlier stores must exist")
    ap.add_argument("--offline", action="store_true", help="stage 2 instead: rows, tokens and shipped outputs of the offline parts")
    ap.add_argument("--reuse-tokens", action="store_true", help="with --offline: keep the parts' tokens.npy, no tokens jobs")
    ap.add_argument("--clean-images", action="store_true", help="with --offline: delete the navtrain front images after every tokens job")
    ap.add_argument("--base", default="", help=f"base model: a pinned name ({', '.join(paths.BASES)}; default {paths.DEFAULT_BASE}) or the path "
                    "of an .ort.onnx; another base than the default needs a root of its own and the full stage 2")
    ap.add_argument("--disk-gates", action="store_true", help="chain: a free-space gate before t0 and before each sweep's simulation runs")
    ap.add_argument("--disk-gb", type=disk_arg, default=None, help="--disk-gates thresholds, e.g. t0=400,nuplan=250,sweep=350 (the defaults)")
    a = ap.parse_args()
    if not paths.base_model(a.base).exists():
        print(f"note: no base model at {paths.base_model(a.base)} yet (scripts/data/fetch_model.py)", file=sys.stderr)
    try:
        if a.offline:
            jobs = offline(a.reuse_tokens, a.base, a.clean_images)
            check_base(a.base, offline_list=True)
            print(json.dumps(jobs, indent=1))
            sys.exit()
        check_base(a.base)
    except ValueError as e:
        sys.exit(str(e))
    if a.smoke:
        write_smoke_lists(a.start)
    print(json.dumps(chain(a.smoke, a.start, a.base, (a.disk_gb or DISK_GB) if a.disk_gates or a.disk_gb else None), indent=1))

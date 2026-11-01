"""Run a list of jobs on the cards of one server: python -m laosiji.cluster run jobs.json [--log-dir D] [--cpus N] [--ram-gb G].

A job is {"name", "cmd": [argv], "gpu_gb", "cpus", "ram_gb", "after": [names]}; gpu_gb 0 is a CPU job. One foreground process starts
every job as a subprocess in its own process group, on the card with the most room, once its `after` jobs are done and its booking fits.
Files in the log dir, per job: <name>.log, <name>.done (a rerun skips the job), <name>.failed (a rerun gives it one more try),
<name>.pid (only while it runs; a rerun kills what a killed runner left behind). See docs/cluster.md.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import graphlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

SETTLE_S = 120      # a job this young may not have allocated yet: nvidia-smi does not show its booking
TICK_S = 2


@dataclass
class Job:
    name: str
    cmd: list
    gpu_gb: float = 0.0
    cpus: int = 1
    ram_gb: float = 1.0
    after: list = field(default_factory=list)
    status: str = "wait"                    # wait, run, done, failed, blocked
    card: str = ""
    tries: int = 0
    max_tries: int = 2                      # 1 after a failure in an earlier run
    hours: float = 0.0
    t0: float = 0.0
    proc: subprocess.Popen | None = None


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def cards():
    """Cards this process may use, {id: (total_gb, free_gb)}. An id is what goes into CUDA_VISIBLE_DEVICES; a mask already set is honoured."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {}
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = None if mask is None else [x.strip() for x in mask.split(",") if x.strip()]
    found = {}
    for line in filter(str.strip, out.splitlines()):
        index, uuid, total, free = (x.strip() for x in line.split(","))
        key = index if allowed is None else next((a for a in allowed if a == index or uuid.startswith(a)), None)
        if key is not None:
            found[key] = (float(total) / 1024, float(free) / 1024)
    return found


def available_ram_gb():
    return next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) / 2**20


def room(card, total, free, running):
    """GB a new job may book on a card. Memory in use beyond our bookings belongs to someone else; a young job counts in full."""
    mine = [j for j in running if j.card == card]
    young = sum(j.gpu_gb for j in mine if time.time() - j.t0 < SETTLE_S)
    return min(total - sum(j.gpu_gb for j in mine), free - young)


def load(path, log_dir):
    """Jobs by name in list order, checked; done markers applied. A marker written for another command does not count."""
    raw = json.loads(Path(path).read_text())
    jobs = {}
    for r in raw:
        j = Job(**r)
        if j.name in jobs or not re.fullmatch(r"[\w.+-]+", j.name):
            sys.exit(f"bad or repeated job name: {j.name!r}")
        jobs[j.name] = j
    for j in jobs.values():
        if missing := set(j.after) - set(jobs):
            sys.exit(f"{j.name}: unknown after {sorted(missing)}")
    try:
        graphlib.TopologicalSorter({j.name: j.after for j in jobs.values()}).prepare()
    except graphlib.CycleError as e:
        sys.exit(f"dependency cycle: {e.args[1]}")
    for j in jobs.values():
        done = log_dir / f"{j.name}.done"
        if done.exists():
            d = json.loads(done.read_text())
            if d["cmd"] == j.cmd:
                j.status, j.card, j.hours, j.tries = "done", d["card"], d["hours"], 0
                continue
            log(f"{j.name}: command changed, done marker ignored")
        if (log_dir / f"{j.name}.failed").exists():
            j.max_tries = 1
    return jobs


def check_fits(jobs, found, cpus, ram_gb):
    """Stop now rather than wait forever on a job that can never start."""
    biggest = max((t for t, _ in found.values()), default=0.0)
    for j in jobs.values():
        if j.status != "done" and (j.gpu_gb > biggest or j.cpus > cpus or j.ram_gb > ram_gb):
            sys.exit(f"{j.name} books {j.gpu_gb} GB card, {j.cpus} cpus, {j.ram_gb} GB RAM; this server has {biggest:.1f} GB, {cpus}, {ram_gb:.0f} GB")


def reap(pid_file, name):
    """Kill the process group a killed runner left running, unless its pid now belongs to someone else."""
    pgid = int(pid_file.read_text())
    env = Path(f"/proc/{pgid}/environ")
    if not env.exists() or f"LAOSIJI_JOB={name}".encode() in env.read_bytes():   # a group can outlive its leader
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGKILL)
            log(f"{name}: killed the group a dead runner left behind")
    pid_file.unlink()


def start(j, card, log_dir):
    j.card, j.status, j.t0 = card, "run", time.time()
    j.tries += 1
    env = os.environ | {"CUDA_VISIBLE_DEVICES": card, "LAOSIJI_JOB": j.name, "OMP_NUM_THREADS": str(j.cpus), "MKL_NUM_THREADS": str(j.cpus)}
    with open(log_dir / f"{j.name}.log", "a") as out:
        out.write(f"# {time.strftime('%F %T')} try {j.tries}, card {card or 'none'}: {' '.join(map(str, j.cmd))}\n")
        out.flush()
        try:
            j.proc = subprocess.Popen(j.cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        except OSError as e:
            out.write(f"# cannot start: {e}\n")
            j.proc = None
            return
    (log_dir / f"{j.name}.pid").write_text(str(j.proc.pid))
    log(f"start {j.name} card={card or 'none'} try={j.tries}")


def finish(j, rc, log_dir):
    j.hours += (time.time() - j.t0) / 3600
    (log_dir / f"{j.name}.pid").unlink(missing_ok=True)
    verdict = "done" if rc == 0 else "retry" if j.tries < j.max_tries else "failed"
    j.status = "wait" if verdict == "retry" else verdict
    if rc == 0:
        (log_dir / f"{j.name}.done").write_text(json.dumps({"cmd": j.cmd, "card": j.card, "hours": j.hours}))
        (log_dir / f"{j.name}.failed").unlink(missing_ok=True)
    elif verdict == "failed":
        (log_dir / f"{j.name}.failed").touch()
    log(f"{verdict} {j.name} rc={rc} after {(time.time() - j.t0) / 60:.1f} min")


def block_dependants(jobs):
    changed = True
    while changed:
        changed = False
        for j in jobs.values():
            if j.status == "wait" and any(jobs[d].status in ("failed", "blocked") for d in j.after):
                j.status, changed = "blocked", True
                log(f"blocked {j.name}")


def place(ready, running, cpus, ram_gb, log_dir):
    """Start every ready job that fits, in list order; a job that does not fit never holds back a smaller one behind it."""
    found = cards() if any(j.gpu_gb for j in ready) else {}
    for j in ready:
        if sum(r.cpus for r in running) + j.cpus > cpus or sum(r.ram_gb for r in running) + j.ram_gb > ram_gb:
            continue
        card = ""
        if j.gpu_gb:
            rooms = {c: room(c, t, f, running) for c, (t, f) in found.items()}
            card = max(rooms, key=rooms.get, default=None)
            if card is None or rooms[card] < j.gpu_gb:
                continue
        start(j, card, log_dir)
        if j.proc is None:
            finish(j, 127, log_dir)
        else:
            running.append(j)


def summary(jobs):
    w = max(len(j.name) for j in jobs.values())
    print(f"\n{'job':<{w}}  {'status':<8} {'card':<5} {'tries':>5} {'hours':>7}")
    for j in jobs.values():
        print(f"{j.name:<{w}}  {j.status:<8} {j.card or '-':<5} {j.tries:>5} {j.hours:>7.3f}")
    print(f"{len(jobs)} jobs, {sum(j.status == 'done' for j in jobs.values())} done, {sum(j.hours for j in jobs.values()):.3f} job-hours", flush=True)


def run(a):
    log_dir = Path(a.log_dir or Path(a.jobs).with_suffix(".logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    lock = open(log_dir / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another runner holds {log_dir}")
    jobs = load(a.jobs, log_dir)
    cpus, ram_gb = a.cpus or len(os.sched_getaffinity(0)), a.ram_gb or available_ram_gb()
    check_fits(jobs, cards(), cpus, ram_gb)
    for f in log_dir.glob("*.pid"):
        reap(f, f.stem)
    running = []

    def stop(sig, _):
        for j in running:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(j.proc.pid, signal.SIGKILL)
            (log_dir / f"{j.name}.pid").unlink(missing_ok=True)
        log(f"signal {sig}: killed {len(running)} jobs")
        summary(jobs)
        sys.exit(128 + sig)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log(f"{len(jobs)} jobs, {sum(j.status == 'done' for j in jobs.values())} already done; budget {cpus} cpus, {ram_gb:.0f} GB RAM, cards {sorted(cards())}")
    while any(j.status in ("wait", "run") for j in jobs.values()):
        for j in list(running):
            if (rc := j.proc.poll()) is not None:
                running.remove(j)
                finish(j, rc, log_dir)
        block_dependants(jobs)
        ready = [j for j in jobs.values() if j.status == "wait" and all(jobs[d].status == "done" for d in j.after)]
        if ready:
            place(ready, running, cpus, ram_gb, log_dir)
        time.sleep(TICK_S)
    summary(jobs)
    return 0 if all(j.status == "done" for j in jobs.values()) else 1


def main():
    p = argparse.ArgumentParser(prog="python -m laosiji.cluster", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("run")
    r.add_argument("jobs", help="JSON list of jobs")
    r.add_argument("--log-dir", help="default: <jobs without suffix>.logs next to the list")
    r.add_argument("--cpus", type=int, help="CPU budget, default every core this process may use")
    r.add_argument("--ram-gb", type=float, help="RAM budget, default the memory available at start")
    sys.exit(run(p.parse_args()))


if __name__ == "__main__":
    main()

"""Run a list of jobs on the cards of one server: python -m laosiji.cluster run jobs.json [--log-dir D] [--cpus N] [--ram-gb G].

A job is {"name", "cmd": [argv], "gpu_gb", "cpus", "ram_gb", "after": [names], "timeout_h"}; gpu_gb 0 is a CPU job, timeout_h is optional.
One foreground process starts every job as a subprocess on the card with the most room, once its `after` jobs are done and its booking fits.
Files in the log dir, per job: <name>.log, <name>.done (a rerun skips the job), <name>.failed (a rerun gives it one more try, --retry-failed all).
A rerun first kills whatever a killed runner left behind. See docs/cluster.md.

Modules: jobs (the list), graph (after), cards (placement), markers (resume), procs (finding and killing a job's processes), runner (the loop).
"""
from __future__ import annotations

import argparse
import fcntl
import os
import sys
from pathlib import Path

from .cards import check_fits, visible_cards
from .graph import check_graph
from .jobs import load_jobs, log
from .markers import resume
from .procs import kill_pool
from .runner import Pool


def available_ram_gb() -> float:
    return next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) / 2**20


def run(a) -> int:
    log_dir = Path(a.log_dir or Path(a.jobs).with_suffix(".logs")).resolve()     # resolved: it is part of every job's tag
    log_dir.mkdir(parents=True, exist_ok=True)
    lock = open(log_dir / ".lock", "w")                                          # held until this process ends, however it ends
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another runner holds {log_dir}")
    jobs = load_jobs(a.jobs)
    check_graph(jobs)
    resume(jobs, log_dir, a.retry_failed)
    killed, left = kill_pool(log_dir)
    if left:
        sys.exit(f"processes {left} of an earlier runner survive SIGKILL")
    if killed:
        log(f"killed {len(killed)} processes an earlier runner left running")
    cores = len(os.sched_getaffinity(0))
    if (a.cpus or 0) > cores:
        sys.exit(f"--cpus {a.cpus}: this process may use {cores} cores, and every job is pinned to cores of its own")
    cpus, ram_gb = a.cpus or cores, a.ram_gb or available_ram_gb()
    cards = visible_cards()
    check_fits(jobs, cards, cpus, ram_gb)
    log(f"{len(jobs)} jobs, {sum(j.status == 'done' for j in jobs.values())} already done; budget {cpus} cpus, {ram_gb:.0f} GB RAM, cards {sorted(cards)}")
    return Pool(jobs, log_dir, cpus, ram_gb).run()


def main():
    p = argparse.ArgumentParser(prog="python -m laosiji.cluster", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("run")
    r.add_argument("jobs", help="JSON list of jobs")
    r.add_argument("--log-dir", help="default: <jobs without suffix>.logs next to the list")
    r.add_argument("--cpus", type=int, help="CPU budget, default every core this process may use")
    r.add_argument("--ram-gb", type=float, help="RAM budget, default the memory available at start")
    r.add_argument("--retry-failed", action="store_true", help="a job that failed in an earlier run gets every try again, not one")
    sys.exit(run(p.parse_args()))


if __name__ == "__main__":
    main()

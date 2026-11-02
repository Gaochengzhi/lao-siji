"""The dependency graph: `after` names, cycles, which jobs may start, which can never start."""
from __future__ import annotations

import graphlib
import sys

from .jobs import Job, log


def check_graph(jobs: dict[str, Job]) -> None:
    for j in jobs.values():
        if missing := sorted(set(j.after) - set(jobs)):
            sys.exit(f"job {j.name!r}: unknown after {missing}")
    try:
        graphlib.TopologicalSorter({j.name: j.after for j in jobs.values()}).prepare()
    except graphlib.CycleError as e:
        sys.exit(f"dependency cycle: {' -> '.join(e.args[1])}")


def ready(jobs: dict[str, Job]) -> list[Job]:
    """Waiting jobs whose `after` jobs are all done, in list order."""
    return [j for j in jobs.values() if j.status == "wait" and all(jobs[d].status == "done" for d in j.after)]


def block_dependants(jobs: dict[str, Job]) -> None:
    """A waiting job behind a failed or blocked one can never start."""
    changed = True
    while changed:
        changed = False
        for j in jobs.values():
            if j.status == "wait" and any(jobs[d].status in ("failed", "blocked") for d in j.after):
                j.status, changed = "blocked", True
                log(f"blocked {j.name}")

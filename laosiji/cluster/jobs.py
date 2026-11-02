"""A job as the list describes it, plus its state in this run; loading and checking the list."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

NAME = re.compile(r"[\w.+-]+")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


@dataclass
class Job:
    name: str
    cmd: list
    gpu_gb: float = 0.0                 # 0: a CPU job
    cpus: int = 1
    ram_gb: float = 1.0
    after: list = field(default_factory=list)
    timeout_h: float | None = None      # wall hours of one try; absent: no limit
    # State of this run, never read from the list.
    status: str = field(default="wait", init=False)      # wait, run, done, failed, blocked
    card: str = field(default="", init=False)
    cores: list = field(default_factory=list, init=False)  # the cores the running try is pinned to
    tries: int = field(default=0, init=False)
    max_tries: int = field(default=2, init=False)        # 1 after a failure in an earlier run
    hours: float = field(default=0.0, init=False)
    t0: float = field(default=0.0, init=False)
    proc: subprocess.Popen | None = field(default=None, init=False)


LIST_FIELDS = [f.name for f in fields(Job) if f.init]


def parse(row: dict, index: int) -> Job:
    """One list entry -> Job; any mistake stops the run with the job and the field named."""
    label = repr(row.get("name", f"entry {index}"))
    if unknown := sorted(row.keys() - set(LIST_FIELDS)):
        sys.exit(f"job {label}: unknown field {', '.join(unknown)}; a job has {', '.join(LIST_FIELDS)}")
    if missing := [k for k in ("name", "cmd") if k not in row]:
        sys.exit(f"job {label}: missing field {', '.join(missing)}")
    j = Job(**row)
    if not isinstance(j.name, str) or not NAME.fullmatch(j.name):
        sys.exit(f"job {label}: a name uses letters, digits, _ . + - only")
    if not j.cmd or not isinstance(j.cmd, list) or not all(isinstance(c, str) for c in j.cmd):
        sys.exit(f"job {label}: cmd must be a non-empty list of strings")
    if j.timeout_h is not None and not j.timeout_h > 0:
        sys.exit(f"job {label}: timeout_h must be positive, or absent for no limit")
    return j


def load_jobs(path) -> dict[str, Job]:
    """Jobs by name, in list order."""
    jobs = {}
    for i, row in enumerate(json.loads(Path(path).read_text())):
        j = parse(row, i)
        if j.name in jobs:
            sys.exit(f"job {j.name!r}: name repeated")
        jobs[j.name] = j
    return jobs

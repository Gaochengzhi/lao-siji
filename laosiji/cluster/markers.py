"""Resume: per-job marker files in the log dir.

<name>.done holds {"cmd", "card", "hours"}; a rerun skips the job unless its command changed.
<name>.failed: the job failed every try of an earlier run; a rerun gives it one more try, or all of them under --retry-failed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .jobs import Job, log


def resume(jobs: dict[str, Job], log_dir: Path, retry_failed: bool = False) -> None:
    for j in jobs.values():
        done = log_dir / f"{j.name}.done"
        if done.exists():
            d = json.loads(done.read_text())
            if d["cmd"] == j.cmd:
                j.status, j.card, j.hours = "done", d["card"], d["hours"]
                continue
            log(f"{j.name}: command changed, done marker ignored")
        if (log_dir / f"{j.name}.failed").exists() and not retry_failed:
            j.max_tries = 1


def mark_done(j: Job, log_dir: Path) -> None:
    tmp = log_dir / f".{j.name}.done.tmp"                # written whole or not at all, even under kill -9
    tmp.write_text(json.dumps({"cmd": j.cmd, "card": j.card, "hours": j.hours}))
    os.replace(tmp, log_dir / f"{j.name}.done")
    (log_dir / f"{j.name}.failed").unlink(missing_ok=True)


def mark_failed(j: Job, log_dir: Path) -> None:
    (log_dir / f"{j.name}.failed").touch()

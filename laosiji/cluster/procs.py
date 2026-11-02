"""Every process of a job, found by a tag in its environment, and killing them.

A job may start processes in sessions of their own (the simulator does, one per service), so its process group does not cover it.
Each job runs with LAOSIJI_JOB=<resolved log dir>/<job name>, which every descendant inherits. Killing a job means signalling every
process whose /proc/<pid>/environ carries that entry; killing the pool means every entry under the log dir, which also finds what a
runner killed with kill -9 left behind. Another user's processes cannot be read and are skipped. Linux only (/proc).
A process that wipes its own environment escapes the tag.
"""
from __future__ import annotations

import os
import signal
import time
from pathlib import Path

VAR = "LAOSIJI_JOB"
GRACE_S = 10        # after SIGTERM, before SIGKILL
KILL_WAIT_S = 5     # after SIGKILL, for the kernel to take the processes down


def job_tag(log_dir: Path, name: str) -> str:
    return f"{log_dir}/{name}"


def tagged(needle: bytes) -> list[int]:
    """Pids whose environment contains `needle`. An environment is NUL-terminated entries; the needle starts with a NUL, and ends
    with one to match a whole entry."""
    pids = []
    for entry in os.scandir("/proc"):
        if entry.name.isdigit():
            try:
                env = Path(entry.path, "environ").read_bytes()      # empty for a zombie
            except OSError:                                         # gone, or not ours
                continue
            if needle in b"\0" + env + b"\0":
                pids.append(int(entry.name))
    return pids


def kill_tagged(needle: bytes) -> tuple[list[int], list[int]]:
    """SIGTERM every tagged process, SIGKILL what is left after the grace. Processes forked meanwhile are caught by the rescans.
    Returns the pids signalled and the pids still alive at the end (stuck in the kernel), normally none."""
    found = set()
    for sig, wait in ((signal.SIGTERM, GRACE_S), (signal.SIGKILL, KILL_WAIT_S)):
        end, sent = time.monotonic() + wait, set()
        while pids := tagged(needle):
            for pid in set(pids) - sent:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
                sent.add(pid)
            if time.monotonic() > end:
                break
            time.sleep(0.2)
        found |= sent
        if not pids:
            return sorted(found), []
    return sorted(found), tagged(needle)


def kill_job(log_dir: Path, name: str) -> tuple[list[int], list[int]]:
    return kill_tagged(f"\0{VAR}={job_tag(log_dir, name)}\0".encode())


def kill_pool(log_dir: Path) -> tuple[list[int], list[int]]:
    """Every process of every job ever started from this log dir."""
    return kill_tagged(f"\0{VAR}={log_dir}/".encode())

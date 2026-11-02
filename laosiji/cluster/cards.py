"""Placement: which cards this runner may use, how much room each has, and whether a job can ever fit."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import NamedTuple

from .jobs import Job

SETTLE_S = 120      # a job this young may not have allocated yet: nvidia-smi does not show its booking


class Card(NamedTuple):
    total_gb: float
    free_gb: float


def visible_cards() -> dict[str, Card]:
    """Cards this process may use, by the id that goes into CUDA_VISIBLE_DEVICES. A mask already set (indices or UUIDs) is honoured."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {}
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = None if mask is None else [x.strip() for x in mask.split(",") if x.strip()]
    found = {}
    for line in filter(str.strip, out.splitlines()):
        index, uuid, total_mib, free_mib = (x.strip() for x in line.split(","))
        key = index if allowed is None else next((a for a in allowed if a == index or uuid.startswith(a)), None)
        if key is not None:
            found[key] = Card(float(total_mib) / 1024, float(free_mib) / 1024)
    return found


def room(card_id: str, card: Card, running: list[Job]) -> float:
    """GB a new job may book on a card. Memory in use beyond our bookings belongs to someone else; a young job counts in full."""
    mine = [j for j in running if j.card == card_id]
    young = sum(j.gpu_gb for j in mine if time.time() - j.t0 < SETTLE_S)
    return min(card.total_gb - sum(j.gpu_gb for j in mine), card.free_gb - young)


def pick_card(job: Job, cards: dict[str, Card], running: list[Job]) -> str | None:
    """The card with the most room, if the job's booking fits there."""
    rooms = {c: room(c, card, running) for c, card in cards.items()}
    best = max(rooms, key=rooms.get, default=None)
    return best if best is not None and rooms[best] >= job.gpu_gb else None


def check_fits(jobs: dict[str, Job], cards: dict[str, Card], cpus: int, ram_gb: float) -> None:
    """Stop now rather than wait forever on a job that can never start."""
    biggest = max((c.total_gb for c in cards.values()), default=0.0)
    for j in jobs.values():
        if j.status != "done" and (j.gpu_gb > biggest or j.cpus > cpus or j.ram_gb > ram_gb):
            sys.exit(f"job {j.name!r} books {j.gpu_gb} GB card, {j.cpus} cpus, {j.ram_gb} GB RAM; "
                     f"this runner has {biggest:.1f} GB, {cpus}, {ram_gb:.0f} GB")

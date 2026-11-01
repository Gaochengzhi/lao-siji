"""A run directory: log.txt, events.jsonl (one JSON line per scalar), meta.json (argv, config, code version), STATUS, and DONE (summary) or ERROR."""
from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def git_state() -> dict:
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return dict(sha=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain", "--untracked-files=no")))


class Run:
    def __init__(self, directory: Path, config: dict):
        self.dir, self.config, self.summary = Path(directory), config, {}

    def __enter__(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = logging.getLogger(self.dir.name)
        self.log.setLevel(logging.INFO)
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
        self._fh = logging.FileHandler(self.dir / "log.txt")
        self._fh.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
        logging.getLogger().addHandler(self._fh)
        self._events = open(self.dir / "events.jsonl", "a", buffering=1)
        self.t0 = time.time()
        self.meta = dict(argv=sys.argv, host=platform.node(), python=sys.version.split()[0], pid=os.getpid(), git=git_state(), config=self.config,
                         start=time.strftime("%F %T %Z"), end=None, wall_s=None, ok=None)
        write_json(self.dir / "meta.json", self.meta)
        return self

    def __exit__(self, et, ev, tb) -> bool:
        wall = round(time.time() - self.t0, 1)
        ok = et is None
        self.meta.update(end=time.strftime("%F %T %Z"), wall_s=wall, ok=ok)
        write_json(self.dir / "meta.json", self.meta)
        if ok:
            write_json(self.dir / "DONE", dict(wall_s=wall, **self.summary))
            self.status(f"done in {wall:.0f} s")
        else:
            (self.dir / "ERROR").write_text("".join(traceback.format_exception(et, ev, tb)))
            self.log.error("failed: %s: %s", et.__name__, ev)
            self.status(f"failed: {et.__name__}: {str(ev)[:200]}")
        logging.getLogger().removeHandler(self._fh)
        self._fh.close()
        self._events.close()
        return False

    def info(self, msg: str) -> None:
        self.log.info(msg)

    def scalars(self, values: dict, step: int) -> None:
        for tag, v in values.items():
            self._events.write(json.dumps(dict(kind="scalar", tag=tag, value=float(v), step=int(step))) + "\n")

    def status(self, text: str) -> None:
        tmp = self.dir / ".STATUS.tmp"
        tmp.write_text(f"{time.strftime('%F %T')} {text}\n")
        os.replace(tmp, self.dir / "STATUS")

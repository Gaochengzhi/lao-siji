"""The loop: start ready jobs where they fit, watch them, retry, time out, and kill every process of a job when it ends."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .cards import pick_card, visible_cards
from .graph import block_dependants, ready
from .jobs import Job, log
from .markers import mark_done, mark_failed
from .procs import VAR, job_tag, kill_job, kill_pool

TICK_S = 2
TIMEOUT_RC = 124    # exit status recorded for a try that ran out of time


class Pool:
    def __init__(self, jobs: dict[str, Job], log_dir: Path, cpus: int, ram_gb: float):
        self.jobs, self.log_dir, self.cpus, self.ram_gb = jobs, log_dir, cpus, ram_gb
        self.running: list[Job] = []
        self.free_cores = set(sorted(os.sched_getaffinity(0))[:cpus])   # the CPU budget never exceeds them, so a job that fits finds its cores

    def run(self) -> int:
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        while any(j.status in ("wait", "run") for j in self.jobs.values()):
            self.watch()
            block_dependants(self.jobs)
            if waiting := ready(self.jobs):
                self.place(waiting)
            time.sleep(TICK_S)
        self.summary()
        return 0 if all(j.status == "done" for j in self.jobs.values()) else 1

    def watch(self) -> None:
        for j in list(self.running):
            rc = j.proc.poll()
            if rc is None and j.timeout_h and time.time() - j.t0 > j.timeout_h * 3600:
                log(f"timeout {j.name} after {j.timeout_h} h")
                kill_job(self.log_dir, j.name)
                j.proc.wait()
                rc = TIMEOUT_RC
            if rc is not None:
                self.running.remove(j)
                self.finish(j, rc)

    def place(self, waiting: list[Job]) -> None:
        """Start every ready job that fits, in list order; a job that does not fit never holds back a smaller one behind it."""
        cards = visible_cards() if any(j.gpu_gb for j in waiting) else {}
        for j in waiting:
            if sum(r.cpus for r in self.running) + j.cpus > self.cpus or sum(r.ram_gb for r in self.running) + j.ram_gb > self.ram_gb:
                continue
            card = ""
            if j.gpu_gb and (card := pick_card(j, cards, self.running)) is None:
                continue
            self.start(j, card)

    def start(self, j: Job, card: str) -> None:
        j.card, j.status, j.t0 = card, "run", time.time()
        j.cores = sorted(self.free_cores)[:j.cpus]
        self.free_cores -= set(j.cores)
        j.tries += 1
        env = os.environ | {"CUDA_VISIBLE_DEVICES": card, VAR: job_tag(self.log_dir, j.name),
                            "OMP_NUM_THREADS": str(j.cpus), "MKL_NUM_THREADS": str(j.cpus)}
        with open(self.log_dir / f"{j.name}.log", "a") as out:
            out.write(f"# {time.strftime('%F %T')} try {j.tries}, card {card or 'none'}: {' '.join(j.cmd)}\n")
            out.flush()
            try:
                j.proc = subprocess.Popen(j.cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True,
                                          preexec_fn=lambda cores=j.cores: os.sched_setaffinity(0, cores))
            except OSError as e:
                out.write(f"# cannot start: {e}\n")
                self.finish(j, 127)
                return
        self.running.append(j)
        log(f"start {j.name} card={card or 'none'} try={j.tries}")

    def finish(self, j: Job, rc: int) -> None:
        """A try ended: kill whatever it left running, then record the verdict."""
        killed, left = kill_job(self.log_dir, j.name)
        self.free_cores |= set(j.cores)
        j.cores = []
        if killed:
            log(f"{j.name}: killed {len(killed)} processes it left running" + (f"; {left} survive SIGKILL" if left else ""))
        j.hours += (time.time() - j.t0) / 3600
        verdict = "done" if rc == 0 else "retry" if j.tries < j.max_tries else "failed"
        j.status = "wait" if verdict == "retry" else verdict
        if verdict == "done":
            mark_done(j, self.log_dir)
        elif verdict == "failed":
            mark_failed(j, self.log_dir)
        log(f"{verdict} {j.name} rc={rc} after {(time.time() - j.t0) / 60:.1f} min")

    def stop(self, sig, _frame) -> None:
        """SIGTERM or Ctrl-C: kill every job's processes, print the table, exit."""
        killed, left = kill_pool(self.log_dir)
        log(f"signal {sig}: killed {len(self.running)} jobs, {len(killed)} processes" + (f"; {left} survive SIGKILL" if left else ""))
        self.summary()
        sys.exit(128 + sig)

    def summary(self) -> None:
        jobs = self.jobs.values()
        w = max(len(j.name) for j in jobs)
        print(f"\n{'job':<{w}}  {'status':<8} {'card':<5} {'tries':>5} {'hours':>7}")
        for j in jobs:
            print(f"{j.name:<{w}}  {j.status:<8} {j.card or '-':<5} {j.tries:>5} {j.hours:>7.3f}")
        print(f"{len(jobs)} jobs, {sum(j.status == 'done' for j in jobs)} done, {sum(j.hours for j in jobs):.3f} job-hours", flush=True)

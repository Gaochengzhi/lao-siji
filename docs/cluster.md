# Job runner

`laosiji/cluster` runs a list of jobs on the cards of one Linux server. It is one foreground process with subprocesses: no daemon, no database. Stop it and nothing keeps running; start it again and it resumes.

```
python -m laosiji.cluster run jobs.json --log-dir logs/chain --cpus 8 --ram-gb 16 [--retry-failed]
```

`--log-dir` defaults to `jobs.logs` next to the list, `--cpus` to the cores this process may use, `--ram-gb` to the memory available at start. One runner per log dir; a second one stops at once. Keep the runner alive across a disconnect with tmux or similar. `scripts/build.sh` runs the three lists of stages 2 to 4 through it (`AGENTS.md`).

| module | part |
|:--|:--|
| `jobs.py` | a job's fields, loading and checking the list |
| `graph.py` | `after`: unknown names, cycles, which jobs may start, which are blocked |
| `cards.py` | placement: visible cards, room on a card, whether a job can ever fit |
| `markers.py` | resume: done and failed markers |
| `procs.py` | finding and killing every process of a job |
| `runner.py` | the loop: start, watch, time out, retry, stop |

## Input

A JSON list, in the format `python -m laosiji.chain` prints:

```json
[{"name": "a", "cmd": ["bash", "-c", "sleep 5"], "gpu_gb": 0.75, "cpus": 2, "ram_gb": 2, "after": [], "timeout_h": 1},
 {"name": "c", "cmd": ["bash", "-c", "sleep 5"], "gpu_gb": 0, "cpus": 1, "ram_gb": 1, "after": ["a"]}]
```

`name` and `cmd` are required; `gpu_gb` 0 (the default) is a CPU job; `timeout_h` is the wall-hour limit of one try, absent for none. Job names use letters, digits, `_ . + -`. An unknown field, a job that can never fit, an unknown `after` or a cycle stops the run before anything starts, with the job and the field named.

## Placement

A job starts when its `after` jobs are done and its booking fits. List order decides who goes first; a job that does not fit does not hold back a smaller one behind it.

- Card: the one with the most room. Room is `min(total - booked, free - booked by jobs under 2 minutes old)`, with `free` from `nvidia-smi`. Memory in use beyond the bookings counts as someone else's; a young job counts in full because it has not allocated yet. Several jobs share a card when their bookings allow it.
- `CUDA_VISIBLE_DEVICES` of the job is the chosen card, empty for a CPU job. A mask already set on the runner (indices or UUIDs) is honoured: cards outside it are never used, so the runner can work inside a reservation of some cards.
- CPU: a job is pinned to `cpus` cores of its own out of the budget's, and `OMP_NUM_THREADS` and `MKL_NUM_THREADS` are set to `cpus`. Libraries that size their thread pools from the cores a process may use then start that many threads, not one per core of the host: unpinned, 18 simulation stacks on a 132-core host ran into the host's process limit. `--cpus` cannot exceed the cores the runner may use. RAM is bookkeeping against its budget.

## Processes

Each job runs with `LAOSIJI_JOB=<log dir>/<name>` in its environment, which every process it starts inherits, also those in sessions of their own (the simulator starts each service that way). Whenever a try ends, by exit, timeout or stop, the runner sends SIGTERM to every process of the user whose environment carries the tag, and SIGKILL after 10 s to what is left. A try's card memory is therefore free before the next job is placed there. Two runners with different log dirs never touch each other's jobs. A process that clears its own environment escapes the tag.

## Failure and resume

Per job the log dir holds `<name>.log` (every try, appended), `<name>.done` and `<name>.failed`.

- A failed try is retried once. A try that runs past `timeout_h` is killed and counts as a failure. If the retry fails too, the job's dependants are blocked and everything else goes on; the exit status is 1.
- A rerun of the same list skips jobs with a done marker unless their command changed, gives a job with a failed marker one more try (`--retry-failed`: every try again, for a failure whose cause was fixed), and starts what was blocked if that try passes. A done job is not rerun when a job before it reruns.
- SIGTERM or Ctrl-C kills every job's processes and prints the table. After a `kill -9` of the runner its jobs keep running until the next rerun, which first kills every process tagged with this log dir and then starts the jobs again.
- Delete `<name>.done` to run a job again.

The run ends with a table, one row per job; `tries` counts this run, `hours` the wall hours of all tries that led to the marker:

```
job      status   card  tries   hours
a        done     0         0   0.008
bad      failed   -         1   0.001
dep_bad  blocked  -         0   0.000
long     done     0         1   0.003
```

## A shared server

The runner knows only its own jobs. If the server has another scheduler, first reserve cards and cores in it for as long as the runner lives, then start the runner inside that share: `CUDA_VISIBLE_DEVICES` set to the reserved cards, `taskset -c` to the reserved cores, `--cpus` at most their number. Release the reservation when the runner exits. Without a reservation the other scheduler's jobs count as memory in use on a card (Placement), but cores and the host's process limit are not shared out.

## What ran

The full chain has not been run through this runner (`AGENTS.md`, What was run). The runner ran this gate on 2 real 85 GB cards of a shared server, inside a mask of those two cards, in about 7 minutes:

- Three 44 GB trainings of 30 steps on the `nuplan` pool: two started at once, one per card; the third waited for room and took a card when one finished.
- A 2-scene PAI simulation after the first training, on the checkpoint it wrote, sharing a card with the third training. Its first try killed the simulator with SIGKILL on purpose, which leaves its services running; the runner killed the 40 processes left behind and the retry started.
- SIGTERM to the runner while the retry ran: 41 processes killed, the card memory back to 0. The rerun skipped the three done trainings and started the simulation again.
- `kill -9` of the runner while that simulation ran: the simulator and its services (41 processes, 2.5 GB on the card) kept running as orphans. The next rerun killed all 41 first, then ran the simulation and a CPU job after it to the end, exit 0.
- An independent scan before each stop found every descendant of the runner tagged (37 to 41 processes as the services came up, none untagged). After the run no tagged process, no compute process on the two cards and 0 MiB used on both remained.

## Through pinka

Optional. [pinka](https://pypi.org/project/pinka/) (`pip install 'pinka>=0.2.1'`, standard library only) is a single-machine GPU pool
with a dispatcher that keeps running and packs jobs by measured memory. Its `pinka submit --list` takes the lists of `laosiji.chain` as they
are (`gpu_gb`, `cpus`, `ram_gb`, `after`, `timeout_h`), so the chain's jobs share the cards with whatever else that dispatcher runs, where
`laosiji.cluster` needs the cards to itself or a reservation (A shared server). The default path stays `laosiji.cluster`: it is what built
the release.

```bash
pinka daemon &                                                  # once per machine (tmux or a systemd user unit); state dir PINKA_HOME
bash scripts/build.sh WORK --pinka [pinka submit options]       # stages 2 to 4, each list submitted, then blocked on until it ends
bash scripts/run_list.sh --pinka $LAOSIJI_DATA read.json logs/read   # any one list
```

`scripts/run_list.sh` gives every job two tries, as this runner does, writes `LIST.pinka.json` and submits it with the jobs named
`laosiji-<list>-<job>` and their logs in `LOGDIR/<job>/` (`log.txt`, `DONE` or `ERROR`); the name -> pool id map goes to
`LIST.pinka.ids.json`, and one `pinka wait` blocks until every job has ended (exit 0 if all are done; otherwise the jobs not done are
printed). The submitting shell's environment, `LAOSIJI_DATA` and `PYTHONPATH` included, and its directory are the jobs'. A rerun after a
stop or a fix resubmits only jobs that are not queued, running or done with the same command, so done jobs are skipped as here. Differences
from this runner: pinka books a job by its measured peak once it has a history (its name without run numbers), and it charges cores by
measurement after the first minutes; `pinka list`, `pinka status` and `pinka show ID` report the jobs. Do not start a pinka dispatcher on
cards another scheduler owns.

## Tests

`python -m tests.test_chain` (any OS, numpy; also pytest) generates every list `laosiji.chain` prints (stage 2, smoke, chain; the default and
another base; disk gates and image clean-up), loads each in this runner and, if pinka is installed, in pinka's list loader, and checks the
gate and clean-up dependencies and the base stamp. `python -m tests.test_pinka_mode` (Linux or macOS, pinka >= 0.2.1) runs
`scripts/run_list.sh --pinka` end to end on a local pinka dispatcher with a fake card: a small chain, a resubmit that keeps every done job, a
failure. `python -m tests.test_cluster` from the repository root, Linux, no GPU: a fake `nvidia-smi` on `PATH` reports two cards. It covers placement on two cards, the room rule, the mask, cycles and unknown `after`, an unknown field, retry, blocked dependants, resume, a changed command, timeout, and killing a child in its own session on timeout, on stop and on the rerun after a `kill -9`. About a minute.

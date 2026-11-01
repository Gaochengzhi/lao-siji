# Job runner

`laosiji/cluster` runs a list of jobs on the cards of one server. It is one foreground process with subprocesses: no daemon, no database. Stop it and nothing keeps running; start it again and it resumes.

```
python -m laosiji.cluster run jobs.json --log-dir logs/chain --cpus 8 --ram-gb 16
```

`--log-dir` defaults to `jobs.logs` next to the list, `--cpus` to the cores this process may use, `--ram-gb` to the memory available at start. Keep the runner alive across a disconnect with tmux or similar.

## Input

A JSON list, in the format `python -m laosiji.chain` prints:

```json
[{"name": "a", "cmd": ["bash", "-c", "sleep 5"], "gpu_gb": 0.75, "cpus": 2, "ram_gb": 2, "after": []},
 {"name": "c", "cmd": ["bash", "-c", "sleep 5"], "gpu_gb": 0, "cpus": 1, "ram_gb": 1, "after": ["a"]}]
```

`gpu_gb` 0 is a CPU job. Job names use letters, digits, `_ . + -`. A job that can never fit, an unknown `after` or a cycle stops the run before anything starts.

## Placement

A job starts when its `after` jobs are done and its booking fits. List order decides who goes first; a job that does not fit does not hold back a smaller one behind it.

- Card: the one with the most room. Room is `min(total - booked, free - booked by jobs under 2 minutes old)`, with `free` from `nvidia-smi`. Memory in use beyond the bookings counts as someone else's; a young job counts in full because it has not allocated yet. Several jobs share a card when their bookings allow it.
- `CUDA_VISIBLE_DEVICES` of the job is the chosen card, empty for a CPU job. A mask already set on the runner is honoured: cards outside it are never used, so the runner also works inside a one-card reservation of another scheduler.
- CPU and RAM are bookkeeping against the budgets: jobs are not pinned, but `OMP_NUM_THREADS` and `MKL_NUM_THREADS` are set to the job's `cpus`.

## Failure and resume

Per job the log dir holds `<name>.log` (every try, appended), `<name>.done`, `<name>.failed`, and `<name>.pid` while it runs.

- A failed job is retried once. If it fails again its dependants are blocked and everything else goes on; the exit status is 1.
- A rerun of the same list skips jobs with a done marker unless their command changed, gives a job with a failed marker one more try, and starts what was blocked if that try passes.
- SIGTERM or Ctrl-C kills the running jobs and prints the table. After a `kill -9` of the runner the jobs keep running until the next rerun, which kills them and starts them again.
- Delete `<name>.done` to run a job again.

The run ends with a table, one row per job; `tries` counts this run, `hours` the wall hours of all tries that led to the marker:

```
job      status   card  tries   hours
a        done     0         0   0.008
bad      failed   -         1   0.001
dep_bad  blocked  -         0   0.000
long     done     0         1   0.003
```

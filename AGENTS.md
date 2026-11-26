# Reproducing Lao Siji

Entry point for a coding agent new to this project. You get code only: no weights, no rollouts. Work through the stages in order and do not start a stage until the previous one's check passes. All data lives under one root, `LAOSIJI_DATA`; [docs/layout.md](docs/layout.md) is the layout and every interface between the parts.

```bash
export LAOSIJI_DATA=/path/to/data
T=$LAOSIJI_DATA/envs/train/bin/python
A=$LAOSIJI_DATA/third_party/alpasim/.venv/bin/python
export PYTHONPATH=$PWD       # every command below runs from the repository root
```

| stage | goal | detail | cost |
|:--|:--|:--|--:|
| 0 | environments, AlpaSim, scorer, renderer | [docs/setup.md](docs/setup.md) | about 40 min, 8 GB of wheels, 14 GB renderer |
| 1 | download | [docs/data.md](docs/data.md) | days on a slow link, about 3 TB |
| 2 | process into rows | [docs/data.md](docs/data.md) | 2 min CPU, about 2.6 GPU job-hours |
| 3 | the chain: trainings and sweeps | [docs/rollout.md](docs/rollout.md), [docs/cluster.md](docs/cluster.md) | 36 job-hours |
| 4 | exam read and score | [docs/eval.md](docs/eval.md) | 3.8 job-hours a read |
| 5 | driver image | [docs/docker.md](docs/docker.md) | optional |

You need a Linux server with several GPUs of more than 50 GB each: a training peaks at 49.6 GB on its card and books 50 GB. Access: NuRec scenes are gated on Hugging Face (accept the terms, log in); nuPlan data follows its own licence terms. See `docs/data.md`, section Terms.

## Rules for long runs

- Every GPU job goes through `python -m laosiji.cluster run jobs.json` (or, optional, a running pinka dispatcher: `bash scripts/run_list.sh --pinka`, `build.sh WORK --pinka`; `docs/cluster.md`, Through pinka). It places jobs by booked memory, follows `after`, retries a failed or timed-out job once, kills every process a job started when the job ends, resumes on a rerun and writes one log per job. Do not pick cards by hand.
- Chain stages through `after` and submit the whole chain at once. N independent runs are N jobs.
- Do not poll a running job in a loop. Block once on its completion flag.
- Smoke before a full run: `--smoke` first, then all. `scripts/build.sh` does both.
- After a fix, run the same command again: done jobs are skipped. `--retry-failed` gives a job that failed before every try again.
- On a server shared with another scheduler, reserve cards and cores in it first and run inside that share (`docs/cluster.md`, A shared server). Optional.

## Stage 0: setup

Inputs: a GPU Linux host, `uv`, gcc, the CUDA toolkit (host table in `docs/setup.md`).

```bash
bash scripts/setup/train_env.sh
bash scripts/setup/alpasim_env.sh
bash scripts/setup/scorer.sh
bash scripts/setup/renderer.sh
bash scripts/setup/check.sh
```

Outputs: `envs/train`, `third_party/{alpasim,scorer,nre-rootfs}`. Check: `check.sh` exits 0.

## Stage 1: download

Inputs: Hugging Face login with the NuRec terms accepted. Pins and sizes are in `manifests/`.

```bash
$T scripts/data/fetch_model.py
$A scripts/data/fetch_navtrain.py maps filter logs navtrain
$A scripts/data/fetch_scenes.py nuplan
$A scripts/data/fetch_nuplan_logs.py
$A scripts/data/build_after160.py
$A scripts/data/fetch_scenes.py nurec
```

Each script resumes and checks the Hub's size and sha256. Outputs: `models/`, `raw/`, `scenes/`. Check: `manifests/files.toml`.

## Stages 2 to 4: one command

```bash
WORK=$HOME/laosiji-build                               # job lists, runner logs, the smoke root
bash scripts/build.sh $WORK                            # add runner options after it, e.g. --cpus 60
```

It runs the steps below and stops at the first that does not pass. Run the same command again after a stop or a fix; it resumes. It holds the runner for about 10 hours, so start it under tmux or similar.

## Stage 2: process

```bash
$T -m laosiji.chain --offline > $WORK/stage2.json     # rows.py (one CPU job), then per part tokens.py and laosiji.rollout.shipped (GPU jobs)
$T -m laosiji.cluster run $WORK/stage2.json --log-dir $WORK/stage2-logs
$T scripts/data/check_stores.py
```

Outputs: `stores/navtrain.00 .. 11`, `stores/yawrate.00 .. 11`, 103 288 + 69 572 rows. Check: `check_stores.py` exits 0 (tokens and shipped outputs line up with the rows, row counts as above). `--reuse-tokens` (`build.sh $WORK --reuse-tokens`) keeps tokens a part already has and runs no tokens job; see What was run.

## Stage 3: the chain

Intermediate policies only supply rollouts: every training starts from the shipped weights.

```text
shipped model + offline rows -> t0 -> nuPlan rollouts -> t1 -> PAI sweep 1 -> t2 -> PAI sweep 2 -> t3 -> PAI sweep 3 -> t4 -> PAI sweep 4 -> final, seeds 0, 1, 2
```

Each stage's training is its pool list; see Recipe in `docs/layout.md`. First the whole loop at small scale, on its own root that links `models/`, `scenes/`, `third_party/`, `envs/`, `raw/` and the offline stores:

```bash
$T scripts/smoke_root.py $WORK/smoke_root
LAOSIJI_DATA=$WORK/smoke_root $T -m laosiji.chain --smoke > $WORK/smoke.json
LAOSIJI_DATA=$WORK/smoke_root $T -m laosiji.cluster run $WORK/smoke.json --log-dir $WORK/smoke-logs
```

Then all of it, ending with the exam read of each final seed (stage 4):

```bash
$T -m laosiji.chain > $WORK/chain.json
$T -m laosiji.cluster run $WORK/chain.json --log-dir $WORK/chain-logs
```

Outputs per sweep: `stores/<part>/`; per training: `runs/<name>/ckpt-final.pt`. Rollout logs and session files go once a store is written. A sweep's run directory stays well under 300 GB.

### Loss curves

A training writes loss terms, learning rates and pool rows per batch every 25 steps to `runs/<name>/tb/`, mirrored in `events.jsonl`:

```bash
$T -m tensorboard.main --logdir $LAOSIJI_DATA/runs --host 127.0.0.1 --port 6006
```

## Stage 4: exam

The chain ends with one read of each final seed. To read any checkpoint:

```bash
$T scripts/eval/read.py --ckpt $LAOSIJI_DATA/runs/final-s1/ckpt-final.pt --name final-s1 > read.json
$T -m laosiji.cluster run read.json --log-dir read-logs
$A scripts/eval/compare.py a/scenes.csv b/scenes.csv
```

Outputs: `reads/<name>/score/scenes.csv`, `table.md`.

Single reads resolve 0.034 and three seeds 0.020, so compare three-seed means.

## What was run

The full chain has been built twice from this code on one server with data already on disk. The first build (tag `full-build`) ran on the server's own scheduler through a bridge. The second build, **the rerun**, ran end to end through `laosiji.cluster`, the release job runner: offline rows and shipped outputs, the smoke chain, and all 197 jobs of the chain up to the exam reads and scores of the three final seeds, 197 of 197 done, none failed, with no bridge to another scheduler. It finished on 2026-11-03. Its code was commit `3873c43`; three release fixes landed during the run, each changing scheduling only: `f96e344` (the simulator's temp-dir path length), `3873c43` (every job pinned to cores of its own; shipped-output jobs book 30 GB). It started on 6 cards; from `t3` it ran on 3 cards and 60 cores at the user's request, so its wall clock is longer than a 6-card run would take. Commit `154a639` and later add `scripts/build.sh`, `--retry-failed`, `check_stores.py`, `smoke_root.py` and documentation; they were not on the server during the run. Afterwards `bash scripts/build.sh <WORK> --reuse-tokens --cpus 60` on the run's own directory regenerated identical job lists and skipped all 250 jobs of its three runners (25, 28 and 197) as done, and `check_stores.py` passed; that was a resume check, not a second build.

Both builds ran with data already on disk. The first used no earlier checkpoint, rollout, pool, raster or label; the rerun began from the same offline stores and the same token rule, below. For the first build, a check resolved every link under the data root and every path in the job list, and a system-call trace of training, rollout, row and shipped-output jobs on a small scale found no data path outside the allowed set. The allowed set is the shipped model, raw logs, maps, scene files and third-party sources. The trace did not cover the exam read or the score job.

**Built from raw by these scripts (first build):** `rows.py` for all 103 288 navtrain and 69 572 yaw-rate rows (ego rows, targets, routes, corrected velocity, drivable rasters), `build_after160.py` for all 1491 scenes, `laosiji.rollout.shipped` for all 24 offline parts, and every training, sweep and exam read after them.

**Reused, the one exception: offline tokens.** Tokens need the front camera images, and most navtrain camera archives were no longer on disk. Rows whose 4 front images were on disk were regenerated by `tokens.py`: 1 884 of 103 288 navtrain rows and 1 249 of 69 572 yaw-rate rows. The other 101 404 and 68 323 rows reuse tokens from an earlier build of the same data, made with the same encoder. Where both exist, 1 072 of 1 075 and 832 of 839 navtrain rows are bit-identical; yaw-rate rows differ by a mean relative 3e-4. A stranger who downloads all archives gets all tokens from `tokens.py`, but `tokens.py` has not run on a whole part.

**Tested on a small slice only, never on the whole source:**

- `fetch_navtrain.py navtrain`: 2 of 64 archives.
- `fetch_scenes.py nurec`: 1 of 1152 scenes. `fetch_scenes.py nuplan` asset shards: none of 15; the map cache and configs were fetched.
- `fetch_nuplan_logs.py`: 1 of 136 logs. `fetch_navtrain.py logs`: the `test` archive, not `trainval`.
- `renderer.sh`: the manifest and one layer, not the 38 GB pull.
- `docs/data.md` section "Never cold-tested" and `docs/setup.md` section "Gaps" have the detail.

**Result of the first full build**, one exam read per stage, Harmonizer off, pinned scorer, the same serving layer throughout:

| stage | flat | zeros | at-fault | step to previous stage [95 % CI] |
|:--|--:|--:|--:|--:|
| `t0` | 0.7721 | 89 | 46 | |
| `t1` | 0.8266 | 62 | 43 | +0.0545 [+0.0224, +0.0880] |
| `t2` | 0.8870 | 43 | 36 | +0.0603 [+0.0290, +0.0920] |
| `t3` | 0.9047 | 35 | 31 | +0.0178 [-0.0046, +0.0409] |
| `t4` | 0.9195 | 31 | 27 | +0.0148 [-0.0063, +0.0362] |
| `final`, seeds 0, 1, 2 | 0.9182, 0.9068, 0.9162; mean 0.9137 | 32.7 | 26.7 | -0.0058 [-0.0211, +0.0093] |

From `t3` on a single step is not separable. Against the three seeds of the submitted recipe read the same way (mean 0.9185, 30.3 zeros, 25.0 at-fault), the rebuild differs by -0.0042 per scene [-0.0175, +0.0090]. A gap inside 0.020 cannot be resolved, so this shows the score held, not that the two are equal.

**Cost of the first build**, pool-job wall-hours, one server of 6 cards shared with other users, 10 hours of wall clock:

| stage | job-hours | wall note |
|:--|--:|:--|
| trainings `t0` .. `t4` | 4.3 | about 1 hour each, `t0` 0.45 |
| nuPlan rollouts, 1031 scenes | 2.3 | 6 jobs |
| PAI sweeps, 719 scenes each | 8.1 to 8.6 each | 30 jobs |
| rows + shipped outputs per sweep | 0.1 | |
| `final`, three seeds | 4.1 | |
| exam reads, three seeds | 14.2 | 15 jobs each |

These hours were measured at tag `full-build`, before the serving forward was replayed from a CUDA graph with the same bits.

Rows of the pools: `nuplan` 17 756, `sweep1` 87 129, `sweep2` 93 302, `sweep3` 23 188, `sweep4` 92 992. Peak disk stayed under 450 GB.

**Result of the rerun**, the second full build, 433-scene exam, Harmonizer off, pinned scorer, the same serving layer, three final seeds:

| build | seed 0 | seed 1 | seed 2 | mean | zeros | at-fault |
|:--|--:|--:|--:|--:|--:|--:|
| rerun, through `laosiji.cluster` | 0.9076 | 0.9120 | 0.9019 | 0.9072 | 35.3 | 29.7 |
| first build | 0.9182 | 0.9068 | 0.9162 | 0.9137 | 32.7 | 26.7 |
| submitted recipe, original checkpoints (reference) | | | | 0.9185 | 30.3 | 25.0 |

Per seed the rerun had 36, 33 and 37 zero-score scenes and 30, 30 and 29 at-fault. Its acceptance line was 0.8985 on the mean; it passed. Paired per scene on three-seed means, with 95 % intervals:

| difference | scenes | score | at-fault per read | zeros per read |
|:--|--:|--:|--:|--:|
| rerun minus first build | 433 | -0.0066 [-0.0171, +0.0040] | +3.0 [-1.0, +7.0] | +2.7 [-2.0, +7.3] |
| rerun minus reference | 431 | -0.0095 [-0.0243, +0.0047] | +4.0 [-1.7, +10.0] | +4.3 [-2.0, +11.0] |

Both rebuilds sit slightly below the reference, inside the intervals, so the score held; an equal score is not shown. The reference recipe and the serving layer were selected on this same exam, which favours the reference.

**Cost of the rerun**, pool-job hours from the runner's done markers, 197 jobs, 47.245 job-hours for the chain (stage 2 added 0.16 and the smoke chain 0.78):

| stage | first build | rerun |
|:--|--:|--:|
| trainings `t0` .. `t4` | 4.3 | 4.53 (0.45, 0.95, 1.03, 1.05, 1.05) |
| nuPlan rollouts, 6 jobs | 2.3 | 2.32 |
| PAI sweeps, 30 jobs each | 8.1 to 8.6 each | 6.14, 6.19, 6.44, 6.48 |
| rows + shipped outputs per sweep | 0.1 | 0.05 to 0.09 |
| `final`, three seeds | 4.1 | 3.38 |
| exam reads, three seeds, 45 jobs | 14.2 | 11.28 |
| whole chain | 58.65 | 47.245 |

Sweeps and reads cost about a quarter less, consistent with the CUDA-graph replay of the serving forward; the `t0` .. `t4` trainings cost about the same. Wall clock was 10.6 hours from the first chain job (2026-11-02 17:20) to the last (2026-11-03 03:55, box time): 78 jobs and 17.3 job-hours in the first 4.2 hours on 6 cards, the other 119 jobs and 29.9 job-hours in 6.4 hours on 3 cards. The server was shared with other users. The runner was stopped and resumed from its done markers twice, at 19:23 (to take `3873c43`) and 21:33 (to move to 3 cards), each time for a few minutes.

**Still tested on a small slice only**, unchanged by the rerun: the download scripts listed above, `renderer.sh`, `tokens.py` on a whole part, and the system-call trace beyond training, rollout, row and shipped-output jobs. `laosiji.cluster` has now run the whole chain; its gate on 2 real cards (real trainings, a simulation on a checkpoint one of them wrote, a failure and retry, a stop and a `kill -9` of the runner, each followed by a resume) is in `docs/cluster.md`, section What ran.

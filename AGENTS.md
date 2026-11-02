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
| 3 | the chain: trainings and sweeps | [docs/rollout.md](docs/rollout.md), [docs/cluster.md](docs/cluster.md) | 44 job-hours |
| 4 | exam read and score | [docs/eval.md](docs/eval.md) | 4.8 job-hours a read |
| 5 | driver image | [docs/docker.md](docs/docker.md) | optional |

You need a Linux server with several GPUs of more than 50 GB each: a training peaks at 49.6 GB on its card and books 50 GB. Access: NuRec scenes are gated on Hugging Face (accept the terms, log in); nuPlan data follows its own licence terms. See `docs/data.md`, section Terms.

## Rules for long runs

- Every GPU job goes through `python -m laosiji.cluster run jobs.json`. It places jobs by booked memory, follows `after`, retries a failed or timed-out job once, kills every process a job started when the job ends, resumes on a rerun and writes one log per job. Do not pick cards by hand.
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

The full build ran on one server with data already on disk. It used no earlier checkpoint, rollout, pool, raster or label. A check resolved every link under the data root and every path in the job list, and a system-call trace of training, rollout, row and shipped-output jobs on a small scale found no data path outside the allowed set. The allowed set is the shipped model, raw logs, maps, scene files and third-party sources. The trace did not cover the exam read or the score job.

**Built from raw by these scripts:** `rows.py` for all 103 288 navtrain and 69 572 yaw-rate rows (ego rows, targets, routes, corrected velocity, drivable rasters), `build_after160.py` for all 1491 scenes, `laosiji.rollout.shipped` for all 24 offline parts, and every training, sweep and exam read after them.

**Reused, the one exception: offline tokens.** Tokens need the front camera images, and most navtrain camera archives were no longer on disk. Rows whose 4 front images were on disk were regenerated by `tokens.py`: 1 884 of 103 288 navtrain rows and 1 249 of 69 572 yaw-rate rows. The other 101 404 and 68 323 rows reuse tokens from an earlier build of the same data, made with the same encoder. Where both exist, 1 072 of 1 075 and 832 of 839 navtrain rows are bit-identical; yaw-rate rows differ by a mean relative 3e-4. A stranger who downloads all archives gets all tokens from `tokens.py`, but `tokens.py` has not run on a whole part.

**Tested on a small slice only, never on the whole source:**

- `fetch_navtrain.py navtrain`: 2 of 64 archives.
- `fetch_scenes.py nurec`: 1 of 1152 scenes. `fetch_scenes.py nuplan` asset shards: none of 15; the map cache and configs were fetched.
- `fetch_nuplan_logs.py`: 1 of 136 logs. `fetch_navtrain.py logs`: the `test` archive, not `trainval`.
- `renderer.sh`: the manifest and one layer, not the 38 GB pull.
- `docs/data.md` section "Never cold-tested" and `docs/setup.md` section "Gaps" have the detail.

**Result of the full build**, one exam read per stage, Harmonizer off, pinned scorer, the same serving layer throughout:

| stage | flat | zeros | at-fault | step to previous stage [95 % CI] |
|:--|--:|--:|--:|--:|
| `t0` | 0.7721 | 89 | 46 | |
| `t1` | 0.8266 | 62 | 43 | +0.0545 [+0.0224, +0.0880] |
| `t2` | 0.8870 | 43 | 36 | +0.0603 [+0.0290, +0.0920] |
| `t3` | 0.9047 | 35 | 31 | +0.0178 [-0.0046, +0.0409] |
| `t4` | 0.9195 | 31 | 27 | +0.0148 [-0.0063, +0.0362] |
| `final`, seeds 0, 1, 2 | 0.9182, 0.9068, 0.9162; mean 0.9137 | 32.7 | 26.7 | -0.0058 [-0.0211, +0.0093] |

From `t3` on a single step is not separable. Against the three seeds of the submitted recipe read the same way (mean 0.9185, 30.3 zeros, 25.0 at-fault), the rebuild differs by -0.0042 per scene [-0.0175, +0.0090]. A gap inside 0.020 cannot be resolved, so this shows the score held, not that the two are equal.

**Cost**, pool-job wall-hours, one server of 6 cards shared with other users, 10 hours of wall clock:

| stage | job-hours | wall note |
|:--|--:|:--|
| trainings `t0` .. `t4` | 4.3 | about 1 hour each, `t0` 0.45 |
| nuPlan rollouts, 1031 scenes | 2.3 | 6 jobs |
| PAI sweeps, 719 scenes each | 8.1 to 8.6 each | 30 jobs |
| rows + shipped outputs per sweep | 0.1 | |
| `final`, three seeds | 4.1 | |
| exam reads, three seeds | 14.2 | 15 jobs each |

These hours were measured at tag `full-build`. The serving forward has since been replayed from a CUDA graph with the same bits: a 10-scene PAI list took 0.111 h against 0.171 and 0.184 h before, so sweeps and exam reads should take less; a whole sweep has not been timed since.

Rows of the pools: `nuplan` 17 756, `sweep1` 87 129, `sweep2` 93 302, `sweep3` 23 188, `sweep4` 92 992. Peak disk stayed under 450 GB.

The full chain ran at tag `full-build` on the server's own scheduler, through a bridge that read the same job list; it has not been run through `laosiji.cluster`. `laosiji.cluster` itself ran a gate on 2 real cards: real trainings, a simulation on a checkpoint one of them wrote, a failure and retry, a stop and a `kill -9` of the runner, each followed by a resume; see `docs/cluster.md`, section What ran.

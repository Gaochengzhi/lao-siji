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
| 3 | the chain: trainings and sweeps | [docs/rollout.md](docs/rollout.md), [docs/cluster.md](docs/cluster.md) | see stage 3 |
| 4 | exam read and score | [docs/eval.md](docs/eval.md) | see stage 4 |
| 5 | driver image | [docs/docker.md](docs/docker.md) | optional |

You need a Linux server with several GPUs of more than 24 GB each: a training runs out of memory at 24 GB. Access: NuRec scenes are gated on Hugging Face (accept the terms, log in); nuPlan data follows its own licence terms. See `docs/data.md`, section Terms.

## Rules for long runs

- Every GPU job goes through `python -m laosiji.cluster run jobs.json`. It places jobs by booked memory, follows `after`, resumes on a rerun and writes one log per job. Do not pick cards by hand.
- Chain stages through `after` and submit the whole chain at once. N independent runs are N jobs.
- Do not poll a running job in a loop. Block once on its completion flag.
- Smoke before a full run: `--smoke` first, then all.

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

## Stage 2: process

```bash
PYTHONHASHSEED=0 $A scripts/data/rows.py --workers 48
$T scripts/data/tokens.py navtrain.00 --workers 8      # one GPU job per part: navtrain.00 .. 11, yawrate.00 .. 11
$T -m laosiji.rollout.shipped navtrain.00              # every part
```

Outputs: `stores/navtrain.00 .. 11`, `stores/yawrate.00 .. 11`, 103 288 + 69 572 rows. Check: row counts as above; `$T -m laosiji.chain --smoke` in stage 3 reads them.

## Stage 3: the chain

Intermediate policies only supply rollouts: every training starts from the shipped weights.

```text
shipped model + offline rows -> t0 -> nuPlan rollouts -> t1 -> PAI sweep 1 -> t2 -> PAI sweep 2 -> t3 -> PAI sweep 3 -> t4 -> PAI sweep 4 -> final, seeds 0, 1, 2
```

Each stage's training is its pool list; see Recipe in `docs/layout.md`. First the whole loop at small scale, on its own root that links `models/`, `scenes/`, `third_party/`, `envs/` and the offline stores:

```bash
$T -m laosiji.chain --smoke > smoke.json
$T -m laosiji.cluster run smoke.json --log-dir smoke-logs
```

Then all of it:

```bash
$T -m laosiji.chain > chain.json
$T -m laosiji.cluster run chain.json --log-dir chain-logs
```

Outputs per sweep: `stores/<part>/`; per training: `runs/<name>/ckpt-final.pt`. Rollout logs and session files go once a store is written. Peak disk during a sweep is about 300 GB.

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

Results of the full build are added here when the chain finishes.

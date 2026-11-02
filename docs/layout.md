# Data layout and interfaces

Everything the code reads or writes lives under one root, the environment variable `LAOSIJI_DATA`. Code never hardwires a host, a mirror, a proxy or an absolute path. `laosiji/paths.py` is the only place that reads the variable.

## Root

```
$LAOSIJI_DATA/
  models/driving_model.ort.onnx the shipped openpilot driving model
  third_party/alpasim/          pinned AlpaSim checkout + its venv
  third_party/scorer/           pinned AlpaSim commit of the scorer
  third_party/nre-rootfs/       unpacked NuRec renderer
  envs/train/ envs/python/      training and driver environment, its interpreter
  raw/nuplan/ raw/navtrain/     nuPlan maps, logs, navtrain sensor blobs
  scenes/nurec/ scenes/nuplan/ scenes/nuplan_after160/   simulator scenes, nuPlan scene cache with the longer log window
  stores/<part>/                one row store (below)
  sweeps/<sweep>/               one rollout sweep (below)
  runs/<name>/                  one training
  reads/<name>/                 one exam read
```

## Row store: `stores/<part>/`

A part is a set of aligned rows, written once. Only usable rows are stored: a row that can never be drawn is not in the file. `laosiji/store.py` holds the names, kinds, shapes and raster canvases below; every writer and reader takes them from there.

| file | content |
|:--|:--|
| `rows.npz` | `log` (n) str; `ego` (n, 220) float32, the fed row: 20 ego numbers then 200 route numbers, zeros where no route; `fut` (n, 8, 3) float32 target x, y, yaw at 0.5 .. 4 s in the row's rear-axle frame, NaN on rows without a target; `cam_x` (n) float32; `lht` (n) bool; `kind` scalar str: `offline`, `yawrate`, `hinge` or `relabeled`. Pools also hold `weight` (n) float32 draw weight. Yaw-rate rows also hold `off` (n, 2) float32 (dy, dpsi) of the row's frame in the raster's frame. |
| `tokens.npy` | (F, 32, 512) float16 hidden tokens of the frozen encoder, one per stored frame |
| `slots.npy` | (n, 8) int32 frame of each of the 8 newest policy slots, oldest first. Absent: rows hold 8 consecutive frames, row i = frames 8i .. 8i + 7 |
| `shipped.npz` | `out` (n, 1086), `plan` (n, 33, 15), `di`, `pi`: the shipped model on these tokens, written by `python -m laosiji.rollout.shipped <part>` for every part |
| `road.npz` | `sdf` (m, 128, 96) float16 signed distance, + inside; `ix` (n) int32 raster of a row, -1 none; `geom` (x0, y0, cell x, cell y); a footprint point outside the canvas reads +20 |
| `agents.npz` | pools only: `box` (n, 9, 32, 5) float32 x, y, yaw, length, width at t0 + 0, 0.5 .. 4 s in the row frame; `valid` (n, 9, 32) bool; `ok` (n) bool |
| `lateral.npy` | parts with oncoming and soft regions: (n, 2, 7, 128, 96) float16 signed distance, + outside, for [oncoming, soft] per heading bin -90 .. +90 deg at 30 deg; canvas x -8 .. 56 m, y -24 .. 24 m |

Parts: `navtrain.00` .. `navtrain.11`, `yawrate.00` .. `yawrate.11`, `nuplan`, `sweep1` .. `sweep4`. `road.npz` of the navtrain parts is also the raster of the yaw-rate parts (`rows.npz` of a yaw-rate part holds `ix` into it through `road_of`, scalar str naming the navtrain part).

## Checkpoint: `runs/<name>/ckpt-final.pt`

`torch.save({"net": {name: tensor}, "adapter": state_dict, "step": int})`. `net` holds the fine-tuned plan pathway, keyed as `OnnxGraph.params`; `adapter` the ego adapter and route branch. The driver takes the path of this file. `model.policy.Policy(onnx_path)` with `load_state(ckpt)` is the single way to build it; `Policy.forward(front, ego, tc)` takes `front` (B, 8, 32, 512), `ego` (B, 220), `tc` (B, 2) and returns the model's full output vector (B, 18452); `shipped.npz` keeps the 1086 columns the loss reads.

## Simulation run

`python -m laosiji.serve.sim --out DIR --scenes FILE --ckpt PT --track pai|nuplan [--dump]` is one AlpaSim run of one scene list: every service as a host process on the one card in `CUDA_VISIBLE_DEVICES`, free ports chosen by the process. It exits non-zero unless every listed scene has a scored rollout; under `--dump` 10 % of a list may be missing. A rerun restarts the whole list. It writes `DIR/aggregate/results-summary.json`, the rollout logs and `DIR/sessions/`. Video is removed. `rollout.asl` stays for zero-score rollouts, and for all rollouts under `--dump`.

## Driver dump: `DIR/sessions/<scene>.npz` (under `--dump`)

One file per rollout, n = decisions, F = encoded frames.

| key | content |
|:--|:--|
| `scene`, `session` | str |
| `t_us` | (n) int64 decision time |
| `tokens` | (F, 32, 512) float16, exactly what the policy read |
| `slots` | (n, 8) int32 into `tokens`, oldest first |
| `ego` | (n, 20) float32 as fed |
| `route` | (n, 200) float32 as fed |
| `anchor` | (n, 3) float64 rear-axle x, y, yaw at t0, rollout local frame |
| `model` | (n, 8, 3) float32 the raw model plan, rear-axle frame of the anchor |
| `served` | (n, 8, 3) float32 the plan the serving layer sent on, same frame |
| `speed` | (n) float32 fed speed |
| `cam_x`, `lht` | scalars |

The serving layer is one setting in code. `--track pai` is the 10 Hz f-theta path with the full serving layer. `--track nuplan` is the 2 Hz pinhole path, whose policy slots are warped from keyframes, with the plan passed through unchanged.

## Sweep: `sweeps/<sweep>/`

`chunks/cNNN.txt` scene lists copied from `manifests/scenes/`; `runs/cNNN/` one simulation run per chunk with `--dump`; after them `python -m laosiji.rollout.rows <sweep>` (one multi-core CPU job, AlpaSim venv) writes `stores/<sweep>/`, then `laosiji.rollout.shipped` (one short GPU job) adds `shipped.npz`. After the store passes its check the sweep's `rollout.asl` files may be removed.

## Recipe

Every training starts from the shipped weights. A stage is the pools that exist so far:

| training | pools | then |
|:--|:--|:--|
| `t0` | none, 10 000 steps | rollouts in nuPlan scenes -> `nuplan` |
| `t1` | `nuplan` | sweep -> `sweep1` |
| `t2` | + `sweep1` | sweep -> `sweep2` |
| `t3` | + `sweep2` | sweep -> `sweep3` |
| `t4` | + `sweep3` | sweep -> `sweep4` |
| `final` | + `sweep4`, seeds 0, 1, 2 | exam |

Rows per batch follow from the pools: 32 hinge-only rows split evenly over the `hinge` parts from step 10 000; max(8, 4 x parts) relabeled rows split evenly over the `relabeled` parts from step 0.

## Job chain

`python -m laosiji.chain` prints the whole chain as JSON: a list of `{"name", "cmd": [argv], "gpu_gb", "cpus", "ram_gb", "after": [names], "timeout_h"}`, 197 jobs. `python -m laosiji.cluster run <jobs.json>` runs such a list ([cluster.md](cluster.md)).

`laosiji/chain.py` is two tables and the job builders. `STAGES` is the Recipe above: one row per training with its pools and either the sweep it fills or, for `final`, its seeds. `BOOKINGS` is what each kind of job books: a training 50 GB (it peaks at 47.6 GiB allocated, 49.6 GB on the card), a PAI rollout 22 GB, a nuPlan rollout 32 GB, shipped outputs 30 GB (it peaks at 29.1 GB), rows 32 cores (passed to it as `--workers`), the score 16 cores. Every GPU job has `timeout_h` 6 against a hung renderer; the longest job takes about 1.4 h. Each training waits for the previous stage's `clean-<sweep>`.

`--offline [--reuse-tokens]` prints stage 2 instead: one CPU job for the rows of every navtrain and yaw-rate part (48 cores), then per part a tokens job (30 GB, it peaks at 29.2 GB; none under `--reuse-tokens`) and a shipped-outputs job. `--from STAGE` starts at a later stage; the stores before it must exist. `--smoke` cuts every training to 100 steps across the pool's entry, every sweep to its first list of 10 scenes and the exam to one list and one seed. It writes those cut lists to `sweeps/<part>.<list>` before printing the jobs, so run it on its own `LAOSIJI_DATA` root.

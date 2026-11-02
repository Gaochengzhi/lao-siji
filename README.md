<div align="center">

<h1>Lao Siji</h1>

<h3>Closed-loop post-training of a production end-to-end driving model</h3>

Chengzhi Gao, Yongzhi Liu, Weichao Zhuang, Jinchang Xu, Fengwei Dong, Ziwei Wang, Keke Geng, Guodong Yin

Southeast University, Team Lao Siji

[Report](assets/laosiji_report.pdf) | [Reproduction guide](AGENTS.md) | [Serving layer](docs/serve.md) | [Rollout labels](docs/rollout.md) | [Exam](docs/eval.md) | [Challenge](https://huggingface.co/spaces/nvidia/AlpasimE2EClosedLoopChallenge2026)

</div>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="System overview: frozen vision encoder, post-trained policy layers, input adapter and route memory, serving layer, AlpaSim rollouts returning to the training data">
</p>

<sub>(a) The vision encoder of the shipped openpilot model stays frozen. An input adapter and the policy layers are post-trained on human logs and on rollouts in AlpaSim, and a rule-based serving layer drives the simulator. (b) The route memory extends the route message back to the ego vehicle (offsets exaggerated). (c) Sample mix of the final training in the report's run. "Self-correction" samples are the relabeled rollout samples below, "target-free" samples the hinge-only ones.</sub>

This repository holds the recipe behind our entry to the PAI-AV track of the AlpaSim E2E Closed Loop Challenge, from public sources to a trained policy: fetch the data, roll out, label, train, evaluate. On the private leaderboard the entry reads a Policy Capability Score (PCS) of 2497 [2427, 2568] at the report's snapshot; [Results](#results) says how to read that number.

> **Status.** Code only, no weights, no rollouts, no derived data. The whole chain was rebuilt from this code on one server and passed: see [Results](#results). What was tested only on small slices is listed in [AGENTS.md](AGENTS.md#what-was-run).

## Main ideas

**Keep the production model, train a small part of it.** The starting point is the shipped openpilot driving model, pre-trained at scale for highway driver assistance. Its vision encoder (352.9 M parameters) stays frozen. Training touches the policy layers and two new input branches: 19.4 M of 384.8 M parameters, about 5 %.

**Input adapter and route memory.** The shipped model takes no route. A small transformer decoder turns ego state into 32 tokens that are added to the encoder's hidden tokens. It starts at zero, and with the adapter off the model is exactly the shipped one. The simulator sends route points only from about 40 m ahead, so a memory carries received points along by ego motion, and a second zero-initialised decoder reads them. A quarter of the samples drop the route in training, so that an empty memory stays in distribution.

**Train on the policy's own states.** Rollouts in AlpaSim give the states the policy actually reaches. They enter training in two forms:

- *Relabeled samples.* A lane-return teacher gives a target from where the policy actually was: the route's lanes plus the human's own lateral offset, reached by a quintic merge whose horizon adapts to the lateral acceleration it needs. The map and the human log build targets only; neither is available at inference. Speed labels are never slower than what was served, so braking stays with the human samples and the serving layer. Labels that would overlap an object the human clears are dropped.
- *Hinge-only samples.* No target at all. Hinge terms, also applied to the relabeled samples, keep the planned ego boxes 0.3 m inside the road edge and clear of other agents.

**Keep what the model could already do.** On retention samples the adapter is off and the plan must match the shipped plan. A distillation term holds the other heads to their shipped outputs. Removing retention on the hinge-only samples costs score (table below).

**Every stage restarts from shipped weights.** A policy never inherits weights from an earlier stage. Earlier policies only produce rollouts, so the chain below is a chain of data, not of checkpoints.

**A rule-based serving layer handles speed and tracking.** The path comes from the plan. An openpilot-style cruise profile and the lead MPC, fed by the model's lead outputs, decide where along the path the poses sit. A re-timed reference keeps the request executable for the simulator's position-tracking controller. Route rules hold the lane at session start and follow the route through reversals of 150 degrees or more. None of it is learned and none of it reads simulator truth, and it contributes part of the score: see [Results](#results). Details are in [docs/serve.md](docs/serve.md).

<p align="center">
  <img src="assets/teacher_hinges.png" width="72%" alt="Left: recovery target from a state outside a turn. Right: hinge gradient moving a plan away from a kerb and a rider">
</p>

<sub>(a) A state of an earlier policy 1.2 m outside a left turn on PAI-AV; arrows join planned poses to the recovery target. (b) A hinge-only state beside a kerb and a rider; the gradient moves the plan across its heading (arrow length illustrative). Look at the arrows: in (a) a target pulls the plan back to the lane, in (b) there is no target and only the clearance terms act.</sub>

Two terms in the report need care. Its title and abstract use "body schema" as framing, but no experiment tested that as a mechanism, so this page states only what each term does. And keeping the encoder frozen is a design choice: the results show how far post-training goes without changing it, not that vision is enough. Front collisions remain the largest loss.

## The chain

All trainings use one recipe, [configs/recipe.toml](configs/recipe.toml), on human samples from nuPlan navtrain plus perturbed yaw-rate samples. A stage is the list of rollout pools that exist so far.

| training | starts from | rollout pools drawn | steps | then | new pool |
|:--|:--|:--|--:|:--|:--|
| `t0` | shipped weights | none | 10 000 | roll out in nuPlan scenes | `nuplan`, hinge-only |
| `t1` | shipped weights | `nuplan` | 19 500 | roll out in PAI-AV scenes | `sweep1`, relabeled |
| `t2` | shipped weights | + `sweep1` | 19 500 | roll out in PAI-AV scenes | `sweep2`, relabeled |
| `t3` | shipped weights | + `sweep2` | 19 500 | roll out in PAI-AV scenes | `sweep3`, hinge-only |
| `t4` | shipped weights | + `sweep3` | 19 500 | roll out in PAI-AV scenes | `sweep4`, relabeled |
| `final` | shipped weights | + `sweep4`, seeds 0, 1, 2 | 19 500 | read the exam, 433 scenes | |

Rollouts cover 719 PAI-AV training scenes and 1 031 listed nuPlan scenes, of which the report's run has samples from 1 020; none of the 433 exam scenes is rolled in training. Relabeled samples enter from step 0, hinge-only samples from step 10 000, when the learning rate of the policy layers and the adapter drops tenfold. PAI-AV supplies most of the data but at most 22 % of a batch. A larger relabeled share brought no gain in closed loop.

This code is a rewrite, not a rerun. The reported numbers come from the original chain, whose recipe changed along the way. Here every stage uses the final labels and every PAI-AV sweep uses the final serving layer, and the held-out monitoring logs are back in training. [Results](#results) compares the rewrite with the original checkpoints.

## Results

**Blind number.** The leaderboard is the only blind read. It runs with the Harmonizer off.

| PAI-AV private leaderboard | PCS [95 %] | mean scene score | km between at-fault incidents | `rank` field |
|:--|--:|--:|--:|--:|
| report snapshot, 2026-10-31 11:15 UTC | 2497 [2427, 2568] | 0.788 | 0.73 | 4 |
| last read, 2026-11-01 16:10 UTC | 2505 [2432, 2578] | 0.788 | 0.73 | 5 |

- The top entries are statistically tied. In the last read the five leading entries span PCS 2505 to 2586, their 95 % intervals overlap, and each one's rank interval reaches 1. One of them is a host entry, which is not eligible for prizes.
- PCS is refitted on every read, and a later entry moved the `rank` field from 4 to 5. That field is not ordered by PCS.
- Our at-fault spacing is the lowest of those five entries, whose others read 1.03 to 1.78 km.
- Final runs, with the Harmonizer on, had not been announced at the last read; the organisers' target is 2026-11-15. No final standing is claimed here.

**Local reads.** These use the 433-scene exam with one rollout per scene and the Harmonizer off. The seed and the serving rules were selected on this exam, so these are not test results. A scene scores zero on an at-fault collision, leaving the road or a corridor exit; otherwise it scores progress.

| local exam | scenes scored | mean | zeros | at-fault zeros |
|:--|--:|--:|--:|--:|
| submitted seed, report's composite read | 431 | 0.928 | 27 | 22 |
| original checkpoints, this repository's serving and scoring code, seed 0 | 432 | 0.9180 | 30 | 24 |
| same, seed 1 (submitted) | 432 | 0.9293 | 27 | 22 |
| same, seed 2 | 433 | 0.9081 | 34 | 29 |
| rebuilt from this code, seed 0 | 433 | 0.9182 | 30 | 25 |
| rebuilt, seed 1 | 433 | 0.9068 | 36 | 29 |
| rebuilt, seed 2 | 433 | 0.9162 | 32 | 26 |
| **rebuilt, three-seed mean** | 433 | **0.9137** | 32.7 | 26.7 |
| original checkpoints, three-seed mean | | 0.9185 | 30.3 | 25.0 |

The rebuild minus the original, per scene over three seeds, is -0.0042 [-0.0175, +0.0090] on 431 shared scenes. The two are not separable, which does not make them equal: a gap under 0.020 cannot be resolved on this exam. The rebuilt checkpoints were not selected on the exam, so no seed was picked from them.

**Each stage of the rebuild.** One exam read per stage, same scorer and serving layer, Harmonizer off.

| stage | mean | zeros | at-fault zeros | step to previous [95 %] |
|:--|--:|--:|--:|--:|
| `t0` | 0.7721 | 89 | 46 | |
| `t1` | 0.8266 | 62 | 43 | +0.0545 [+0.0224, +0.0880] |
| `t2` | 0.8870 | 43 | 36 | +0.0603 [+0.0290, +0.0920] |
| `t3` | 0.9047 | 35 | 31 | +0.0178 [-0.0046, +0.0409] |
| `t4` | 0.9195 | 31 | 27 | +0.0148 [-0.0063, +0.0362] |
| `final`, three seeds | 0.9137 | 32.7 | 26.7 | -0.0058 [-0.0211, +0.0093] |

The first two steps are clear gains. From `t3` on no single step is separable, though the chain gains about +0.027 from `t2` to `final` in total.

The composite read re-reads only the scenes the last serving rule touches and carries the rest over. For it the report also gives a mean calibrated towards the leaderboard, 0.845 [0.758, 0.930], and a predicted PCS of 2619 [2497, 2788]. Against the blind 0.788 and 2497 both overshoot, and the estimated gain did not carry over in full. By our estimate, selection of the seed and the serving rules on this exam explains about a third of the gap. The rest cannot be separated between exam overfitting, the private scenes, the hosted setup and noise. With the Harmonizer on, the mean, calibrated mean and predicted PCS become 0.911, 0.828 and 2569. This repository has no Harmonizer step.

**What each step adds.** Local, on the 274 exam scenes shared by all runs; intervals are 95 % paired scene bootstraps. Additions follow the order of adoption, so they do not isolate independent effects. Each later addition falls within the noise of a single read, though together the steps up to the third sweep are resolved, +0.045 [+0.015, +0.075].

| run | mean | zeros | at-fault | delta [95 %] |
|:--|--:|--:|--:|:--|
| *Baselines as shipped, delta: final minus row* | | | | |
| py123d_garage before post-training, no route | 0.667 | 70 | 35 | +0.267 [+0.210, +0.322] |
| py123d_garage post-trained, organisers' baseline | 0.766 | 42 | 37 | +0.168 [+0.118, +0.218] |
| *Cumulative additions, delta: against the row above* | | | | |
| offline post-training, human logs only | 0.679 | 78 | 47 | |
| + nuPlan rollouts, hinge-only | 0.814 | 38 | 20 | +0.135 [+0.089, +0.181] |
| + relabeled PAI-AV rollouts, two sweeps | 0.882 | 22 | 16 | +0.068 [+0.031, +0.106] |
| + PAI-AV hinge-only samples, relabeling from step 0 | 0.882 | 21 | 11 | 0.000 [-0.031, +0.032] |
| + pace labels, road-edge term, clearance and lane-step filters | 0.905 | 22 | 12 | +0.024 [-0.007, +0.055] |
| + serving fixes | 0.925 | 18 | 9 | +0.019 [-0.001, +0.041] |
| + third relabeled sweep, seed 1 | 0.926 | 17 | 10 | +0.002 [-0.020, +0.024] |
| + U-turn route takeover, **final** | 0.934 | 15 | 10 | +0.007 [0.000, +0.018] |
| *Component removed, delta: against its intact checkpoint, 279 to 281 scenes* | | | | |
| - retention on hinge-only samples | 0.831 | 36 | 31 | -0.037 [-0.063, -0.013] |
| - route memory, emptied at inference | 0.788 | 49 | 25 | -0.096 [-0.133, -0.061] |
| - road and agent hinges on the rollouts | 0.719 | 67 | 33 | -0.086 [-0.128, -0.046] |

Most of the gain comes from training on closed-loop states, which also cuts at-fault zeros from 47 to 16. The serving layer accounts for part of the score. Its two rows above add +0.019 and +0.007, and the cruise profile and lead limit are on in every policy row, so the table does not isolate its total share. Several serving rules were tuned on this exam and have no read outside it.

**Turns.**

<p align="center">
  <img src="assets/turns.png" width="100%" alt="Ten closed-loop nuPlan turns: our final policy against py123d_garage v0.1.0, Latent TransFuser and DiffusionDrive">
</p>

<sub>Closed-loop turns on nuPlan: ten of the 14 turns that the final policy completes and these three baselines fail. Look at where each baseline's box stops: each one marks a first zero-score event, and the letters give its failure.</sub>

Of 24 nuPlan turns selected by route geometry, the final policy completes 21, py123d_garage v0.1.0 one, Latent TransFuser and DiffusionDrive none. This does not show that outside planners cannot turn. The newer route-conditioned py123d_garage v0.2.0, not in the figure, completes 18, and 18 against 21 is not resolved: one seed and one read per model, about ±20 points on 24 turns, 4 discordant scenes against 1. The nuPlan run uses a serving wrapper that differs from the submitted driver.

**Known failures.** Front collisions are the largest loss, followed by offroad events and corridor exits. Turns hold 17 of the 27 zeros in 30 % of the scenes. At intersections with no lead vehicle the policy almost always starts before the human, and nearly one launch in four ends in an at-fault front collision.

## What is released

Code, scene lists, pins and file manifests. No weights, rollouts or derived data are distributed: you obtain the shipped model, the datasets and the simulator from their owners under their own terms, then build everything here. Rollouts are stochastic, so a rebuild gives a new checkpoint from the same recipe, not an identical file. Compare over three seeds.

## Requirements

- A multi-GPU Linux server. Each training needs a GPU with more than 50 GB of memory: it peaks at 49.6 GB on its card. One training takes about one card-hour.
- The two environments download 8.07 GB of wheels (3.14 GB training, 4.93 GB AlpaSim), and the renderer pull is 14.3 GB more. Time depends on your network, so pick a fast package index first.
- Tested on Ubuntu 22.04, x86_64, NVIDIA driver 595.91.07, gcc-11 and CUDA toolkit 12.8. Host packages and disk needs are in [docs/setup.md](docs/setup.md).
- The whole chain took 58.65 job-hours, about 10 hours on six cards with data already on disk. That was at tag `full-build`; PAI simulation, most of those hours, is since about a third faster with the same outputs, not yet timed over a whole chain. Plan for about 435 GB of working disk on top of the data (an estimate made before the run). See [AGENTS.md](AGENTS.md).

## Data

Nothing here ships with the repository. Everything lands under one root, `LAOSIJI_DATA`; [docs/layout.md](docs/layout.md) gives the layout.

| source | owner | access | size | used for |
|:--|:--|:--|--:|:--|
| [shipped openpilot model](https://huggingface.co/commaai/openpilot_driving_models) | comma.ai | open, MIT | 766 MB | encoder, policy start |
| [nuPlan](https://www.nuscenes.org/nuplan) maps and logs | Motional | public archive, nuPlan dataset terms | 1 GB maps, 13 GB logs | rasters, scene cache |
| [OpenScene](https://huggingface.co/datasets/OpenDriveLab/OpenScene) logs and navtrain blobs | OpenDriveLab | open on Hugging Face, CC BY-NC-SA 4.0, nuPlan terms apply | 449 GB blob download | human samples |
| [NAVSIM](https://github.com/autonomousvision/navsim) scene filter | autonomousvision | GitHub, pinned commit | 2 MB | navtrain token list |
| [nuPlan AlpaSim scenes](https://huggingface.co/datasets/OpenDriveLab/AlpasimChallenge2026_nuplan_track) | OpenDriveLab | open on Hugging Face, CC BY-NC-SA 4.0 | 559 GB on disk | nuPlan rollouts |
| [PAI-AV NuRec scenes](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) | NVIDIA | **gated**, accept the licence on the page | about 2.0 TB | PAI-AV rollouts, exam |

The PAI-AV label dataset is not fetched: no step of the chain reads it.

## Quick start

The repository is written so that a coding agent new to the project can follow it alone. [AGENTS.md](AGENTS.md) lists the stages in order, and each stage's check must pass before the next one starts.

Setup, run on a test host from the committed locks. The renderer's full pull is the exception: only a probe of one layer ran from this script, see the gaps in [docs/setup.md](docs/setup.md).

```bash
curl -LsSf https://astral.sh/uv/0.12.15/install.sh | env UV_UNMANAGED_INSTALL=$HOME/uv-bin sh
export PATH=$HOME/uv-bin:$PATH
export LAOSIJI_DATA=/path/to/data
export CUDA_HOME=/path/to/cuda-12.8 PATH=$CUDA_HOME/bin:$PATH CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11 MAX_JOBS=4

bash scripts/setup/train_env.sh
bash scripts/setup/alpasim_env.sh
bash scripts/setup/scorer.sh
bash scripts/setup/renderer.sh
bash scripts/setup/check.sh         # one card in CUDA_VISIBLE_DEVICES
```

Reading the exam takes a checkpoint you have built. Run the first line with the simulation's Python; [docs/eval.md](docs/eval.md) covers scoring and paired comparison.

```bash
python scripts/eval/read.py --ckpt /path/to/ckpt-final.pt --name demo > read.json
python -m laosiji.cluster run read.json --log-dir logs/read
```

The stages:

| stage | goal | guide |
|:--|:--|:--|
| 0 | prepare the server: environments, pinned sources, renderer | [docs/setup.md](docs/setup.md) |
| 1, 2 | download raw data and the shipped model, process training samples | [docs/data.md](docs/data.md) |
| 3 | run the chain: every training, rollout sweep and label step | [AGENTS.md](AGENTS.md), [docs/rollout.md](docs/rollout.md), [configs/recipe.toml](configs/recipe.toml) |
| 4 | read the exam and build the score tables | [docs/eval.md](docs/eval.md) |
| image | build and check the driver image | [docs/docker.md](docs/docker.md) |

Long runs go through the job runner in `laosiji/cluster/`, described in [docs/cluster.md](docs/cluster.md).

## Repository map

```
AGENTS.md    the chain, stage by stage, for a coding agent
laosiji/
  model/     shipped graph, input adapter, route branch, policy
  train/     training loop, losses, row stores
  rollout/   teacher, pace labels, label filters, rasters, row stores from rollouts
  serve/     AlpaSim driver: gRPC plumbing, sessions, planner, route memory, hold and takeover, speed layer, lead MPC, reference, simulation run
  cluster/   multi-GPU job runner: job definition, dependency graph, placement, resume, process cleanup
  store.py   the row store's names, kinds, shapes and raster geometries, for every writer and reader
  chain.py   the chain as a stage table
configs/     the training recipe
scripts/
  setup/     environments, pinned third-party sources, checks
  data/      fetch and process each data source
  eval/      exam reads, scoring, paired comparison
manifests/   scene lists, pins, expected file sizes
docker/      driver image
report/      technical report source and figures
docs/        setup, layout, rollout, serving, exam, job runner
tests/       recipe and job runner checks
assets/      figures and the report PDF for this page
```

## Licence

The code licence is to be decided before public release.

Third-party terms stay with their owners, and you accept them yourself. nuPlan-derived data, including OpenScene, navtrain and the nuPlan AlpaSim scenes, is CC BY-NC-SA 4.0 and subject to the nuPlan dataset terms. PAI-AV and NuRec terms apply to their users. The shipped openpilot model is MIT. This is a summary, not legal advice.

## Citation

```bibtex
@techreport{gao2026laosiji,
  title       = {Lao Siji: Body-Schema Post-Training of a Production {L2} Model in Neural Reconstruction},
  author      = {Gao, Chengzhi and Liu, Yongzhi and Zhuang, Weichao and Xu, Jinchang and
                 Dong, Fengwei and Wang, Ziwei and Geng, Keke and Yin, Guodong},
  institution = {Southeast University},
  year        = {2026},
  note        = {Technical report, AlpaSim E2E Closed Loop Challenge, PAI-AV track}
}
```

## Acknowledgements

We build on [openpilot](https://github.com/commaai/openpilot) by comma.ai and on [AlpaSim](https://github.com/NVlabs/alpasim) by NVIDIA. We thank the organisers of the AlpaSim E2E Closed Loop Challenge, and the owners of nuPlan, OpenScene and NAVSIM, and the PAI-AV and NuRec data.

<div align="center">

<h1>Lao Siji (老司机)</h1>

<h3>Adapting openpilot to Closed-Loop End-to-End Driving in Neural Reconstruction</h3>

<a href="https://scholar.google.com/citations?user=BvSm1kYAAAAJ">Chengzhi Gao</a>, <a href="https://scholar.google.com/citations?user=-y5I_t0AAAAJ">Yongzhi Liu</a>, <a href="https://scholar.google.com/citations?user=SF3xveoAAAAJ">Jinchang Xu</a>, <a href="https://scholar.google.com/citations?user=jQHHrwQAAAAJ">Weichao Zhuang</a>, <a href="https://scholar.google.com/citations?user=ytwCmZEAAAAJ">Guodong Yin</a>

Southeast University

<a href="https://arxiv.org/abs/2611.19922"><b>Paper</b></a> &nbsp;|&nbsp; <a href="paper/"><b>Paper source</b></a> &nbsp;|&nbsp; <a href="assets/laosiji_report.pdf"><b>Challenge report</b></a> &nbsp;|&nbsp; <a href="AGENTS.md"><b>Reproduction</b></a> &nbsp;|&nbsp; <a href="https://huggingface.co/spaces/nvidia/AlpasimE2EClosedLoopChallenge2026"><b>Challenge page</b></a> &nbsp;|&nbsp; <a href="#video"><b>Video</b></a>

</div>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="System overview: frozen vision encoder, post-trained policy layers, input adapter and route memory, serving layer, AlpaSim rollouts returning to the training data">
</p>

This repository holds the full training and serving chain of our AlpaSim E2E Closed Loop Challenge 2026 entry (third place, PAI-AV track) and the source of the paper that describes it, submitted to IEEE IV 2027.

## News

- **2026-11** Third place in the PAI-AV track finals of the [AlpaSim E2E Closed Loop Challenge 2026](https://nvidia-alpasime2eclosedloopchallenge2026.hf.space/#leaderboard) (tab "PAI Finals (Harmonizer Split)").
- **2026-11** The paper is on arXiv: [2611.19922](https://arxiv.org/abs/2611.19922).

<p align="center">
  <img src="assets/leaderboard_finals.jpg" width="90%" alt="Challenge leaderboard, tab PAI Finals (Harmonizer Split): Lao Siji in third place">
</p>

## Video

<p align="center">
  <a href="https://www.youtube.com/watch?v=cjWhrvx0f-E"><img src="https://img.youtube.com/vi/cjWhrvx0f-E/maxresdefault.jpg" width="70%" alt="Interview video (in Chinese)"></a>
  <br>
  Interview (in Chinese)
</p>

## Result

Final standing, PAI-AV track, AlpaSim E2E Closed Loop Challenge 2026: **3rd place**.

| PAI-AV leaderboard, main table | PCS [95 %] | rank interval | mean scene score | km between at-fault incidents |
|:--|--:|--:|--:|--:|
| Lao Siji (submitted 2026-10-31) | 2544 [2468, 2620] | 3-8 | 0.788 | 0.735 |

The PCS interval and the rank interval are the leaderboard's own.

### Turns on three closed-loop benchmarks

Share of turns at junctions completed (%), with the 95 % interval, in three closed-loop simulators that render real camera images. Every model runs as its authors ship it.

| model | AlpaSim (57 turns) | Odyssey (113 turns) | HUGSIM (99 turns x 8 starts) |
|:--|--:|--:|--:|
| UniAD | 4.3 [0, 11] | 9.2 [4, 15] | 57.1 [42, 72] |
| AutoVLA | 18.6 [7, 30] | 12.9 [6, 20] | 41.9 [28, 55] |
| DrivoR | 13.2 [3, 24] | 37.8 [27, 49] | 54.3 [35, 72] |
| WA-JEPA | 8.9 [2, 18] | 33.3 [24, 43] | **68.1** [51, 83] |
| Alpamayo 1.5 | 66.0 [52, 78] | 28.2 [19, 38] | 41.9 [25, 58] |
| garage | 54.2 [40, 69] | 40.6 [32, 50] | 51.3 [34, 67] |
| **Lao Siji** | **75.9** [65, 86] | **56.4** [47, 65] | 46.6 [31, 62] |
| *human driver* | 100 [94, 100] | 89.4 [83, 95] | 88.0 [80, 95] |

A second full build from this code, run end to end through the repository's own job runner (`laosiji.cluster`, 197 of 197 jobs, none failed), then read on the 433-scene exam (Harmonizer off, pinned scorer, three final seeds):

| build | mean scene score | zeros | at-fault |
|:--|--:|--:|--:|
| rerun, 2026-11-03 | 0.9072 (0.9076, 0.9120, 0.9019) | 35.3 | 29.7 |
| first build | 0.9137 (0.9182, 0.9068, 0.9162) | 32.7 | 26.7 |
| submitted recipe, original checkpoints | 0.9185 | 30.3 | 25.0 |

Paired per scene, rerun minus first build: -0.0066 [-0.0171, +0.0040] on 433 scenes; rerun minus the submitted recipe: -0.0095 [-0.0243, +0.0047] on 431 scenes. Both rebuilds sit slightly below the original checkpoints, inside the intervals, so the score held; equality is not shown. The recipe and serving layer were selected on this exam, which favours the original checkpoints. [AGENTS.md](AGENTS.md#what-was-run) has the details.

## Idea

Keep the shipped openpilot model and its frozen vision encoder, and post-train only its policy layers plus a small input adapter and route memory, about 5 % of the parameters. Training mixes human logs with the policy's own closed-loop rollouts in AlpaSim, relabeled by a lane-return teacher or constrained by road and agent clearance terms. A rule-based serving layer handles speed and tracking. The [paper](https://arxiv.org/abs/2611.19922) and the challenge report have the details.

This repository holds code and the paper source: no weights or rollouts; the only derived data are the per-scene scores and figure inputs under `paper/`. The whole chain was rebuilt from it twice on one server, the second time through its own job runner; [AGENTS.md](AGENTS.md#what-was-run) says what ran and what was tested only on small slices.

## Requirements

| item | need |
|:--|:--|
| host | multi-GPU Linux server; tested on Ubuntu 22.04, x86_64, NVIDIA driver 595.91.07, gcc-11, CUDA toolkit 12.8 |
| GPU memory | more than 50 GB per card: a training peaks at 49.6 GB |
| downloads | 8.07 GB of wheels (3.14 GB training, 4.93 GB AlpaSim) plus a 14.3 GB renderer pull |
| data | about 3 TB, see [Data](#data) |
| working disk | about 435 GB on top of the data |
| compute | 47.2 job-hours for the whole chain, measured in the second build (10.6 hours of wall clock, 6 cards then 3); the first build took 58.65 job-hours before the serving forward was replayed from a CUDA graph |
| job runner | `laosiji/cluster`, in the repository; optional: [pinka](https://pypi.org/project/pinka/) >= 0.2.1 to run the lists in a shared GPU pool (`scripts/build.sh WORK --pinka`, [docs/cluster.md](docs/cluster.md)) |

Host packages and disk details are in [docs/setup.md](docs/setup.md).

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
report/      challenge technical report source and figures
paper/       paper source (arXiv 2611.19922): LaTeX, figure and table scripts with their data
docs/        setup, layout, rollout, serving, exam, job runner
tests/       recipe and job runner checks
assets/      figures and the report PDF for this page
```

## Citation

```bibtex
@misc{gao2026laosijiadaptingopenpilot,
      title={Lao Siji: Adapting openpilot to Closed-Loop End-to-End Driving in Neural Reconstruction},
      author={Chengzhi Gao and Yongzhi Liu and Jinchang Xu and Weichao Zhuang and Guodong Yin},
      year={2026},
      eprint={2611.19922},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2611.19922},
}
```

## Licence

The code licence is to be decided before public release.

Third-party terms stay with their owners, and you accept them yourself. nuPlan-derived data, including OpenScene, navtrain and the nuPlan AlpaSim scenes, is CC BY-NC-SA 4.0 and subject to the nuPlan dataset terms. PAI-AV and NuRec terms apply to their users. The shipped openpilot model is MIT. This is a summary, not legal advice.

## Acknowledgements

We build on [openpilot](https://github.com/commaai/openpilot) by comma.ai and on [AlpaSim](https://github.com/NVlabs/alpasim) by NVIDIA. We thank the organisers of the AlpaSim E2E Closed Loop Challenge, and the owners of nuPlan, OpenScene and NAVSIM, and the PAI-AV and NuRec data.

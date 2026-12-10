<div align="center">

<h1>Lao Siji (老司机)</h1>

<h3>Adapting openpilot to Closed-Loop End-to-End Driving in Neural Reconstruction</h3>

<a href="https://scholar.google.com/citations?user=BvSm1kYAAAAJ">Chengzhi Gao</a>, <a href="https://scholar.google.com/citations?user=-y5I_t0AAAAJ">Yongzhi Liu</a>, <a href="https://scholar.google.com/citations?user=SF3xveoAAAAJ">Jinchang Xu</a>, <a href="https://scholar.google.com/citations?user=jQHHrwQAAAAJ">Weichao Zhuang</a>, <a href="https://scholar.google.com/citations?user=ytwCmZEAAAAJ">Guodong Yin</a>

Southeast University

<a href="https://arxiv.org/abs/2611.19922"><b>Paper</b></a> &nbsp;|&nbsp; <a href="paper/"><b>Paper source</b></a> &nbsp;|&nbsp; <a href="assets/laosiji_report.pdf"><b>Challenge report</b></a> &nbsp;|&nbsp; <a href="https://huggingface.co/gaochengzhi/lao-siji"><b>Weights</b></a> &nbsp;|&nbsp; <a href="AGENTS.md"><b>Reproduction</b></a> &nbsp;|&nbsp; <a href="https://huggingface.co/spaces/nvidia/AlpasimE2EClosedLoopChallenge2026"><b>Challenge page</b></a> &nbsp;|&nbsp; <a href="#video"><b>Video</b></a>

</div>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="System overview: frozen vision encoder, post-trained policy layers, input adapter and route memory, serving layer, AlpaSim rollouts returning to the training data">
</p>

Keep the shipped openpilot model and its frozen vision encoder, and post-train only its policy layers plus a small input adapter and route memory, about 5 % of the parameters. Training mixes human logs with the policy's own closed-loop rollouts in AlpaSim, relabeled by a lane-return teacher or constrained by road and agent clearance terms. A rule-based serving layer handles speed and tracking. This repository holds the full training and serving chain and the paper source.

## News

- **2026-11** Third place in the PAI-AV track finals of the [AlpaSim E2E Closed Loop Challenge 2026](https://nvidia-alpasime2eclosedloopchallenge2026.hf.space/#leaderboard) (tab "PAI Finals (Harmonizer Split)").
- **2026-11** The paper is on arXiv: [2611.19922](https://arxiv.org/abs/2611.19922).

<p align="center">
  <img src="assets/leaderboard_finals.jpg" width="90%" alt="Challenge leaderboard, tab PAI Finals (Harmonizer Split): Lao Siji in third place">
</p>

## Video

<table>
  <tr>
    <td width="50%" align="center"><a href="https://youtu.be/E7pyQMsJN94"><img src="assets/video_showcase.jpg" width="100%" alt="Lao Siji driving in Odyssey, AlpaSim PAI and HUGSIM (YouTube)"></a></td>
    <td width="50%" align="center"><a href="https://www.youtube.com/watch?v=cjWhrvx0f-E"><img src="assets/video_interview.jpg" width="100%" alt="Interview, in Chinese (YouTube)"></a></td>
  </tr>
  <tr>
    <td align="center">Driving in three closed-loop simulators (1080p)</td>
    <td align="center">Interview (in Chinese)</td>
  </tr>
</table>

## Result

<p align="center">
  <img src="assets/boards/boards.svg" width="80%" alt="Scores of seven driving models on AlpaSim PAI, Odyssey and HUGSIM">
</p>

This repository covers AlpaSim (PAI-AV and nuPlan). The Odyssey and HUGSIM scores were read in each benchmark's own simulator through a separate adapter repository that is not public yet.

## Requirements

### Training

- **Host:** multi-GPU Linux server (tested on Ubuntu 22.04, x86_64, CUDA 12.8).
- **GPU memory:** more than 50 GB per card.
- **Disk:** about 3 TB of data (see [Data](#data)) plus about 435 GB working space.
- **Compute:** about 47 job-hours for the whole chain (10.6 hours of wall clock on 6 cards, then 3).
- **Job runner:** included (`laosiji/cluster`); optionally [pinka](https://pypi.org/project/pinka/) >= 0.2.1 to run in a shared GPU pool ([docs/cluster.md](docs/cluster.md)).

### Evaluation

- **Policy inference:** one NVIDIA RTX 3090: 3.0 GiB of GPU memory and 19 ms per forward ([Demo](#demo-one-decision-from-camera-images); [Acceleration](docs/serve.md#acceleration)).
- **Closed-loop evaluation (with AlpaSim renderer):** about 22 GB of GPU memory per card (fits on a single 24 GB GPU such as an RTX 3090).

Host packages, downloads and disk details: [docs/setup.md](docs/setup.md).

## Data

Nothing here ships with the repository. Everything lands under one root, `LAOSIJI_DATA`; [docs/layout.md](docs/layout.md) gives the layout.

| data | source / access | size | used for |
|:--|:--|--:|:--|
| shipped openpilot model | [comma.ai](https://huggingface.co/commaai/openpilot_driving_models), open, MIT | 766 MB | encoder, policy start |
| nuPlan maps and logs | [Motional](https://www.nuscenes.org/nuplan), nuPlan dataset terms | 1 GB maps, 13 GB logs | rasters, scene cache |
| OpenScene logs and navtrain blobs | [OpenDriveLab](https://huggingface.co/datasets/OpenDriveLab/OpenScene), CC BY-NC-SA 4.0, nuPlan terms apply | 449 GB download | human samples |
| NAVSIM scene filter | [autonomousvision](https://github.com/autonomousvision/navsim), pinned commit | 2 MB | navtrain token list |
| nuPlan AlpaSim scenes | [OpenDriveLab](https://huggingface.co/datasets/OpenDriveLab/AlpasimChallenge2026_nuplan_track), CC BY-NC-SA 4.0 | 559 GB on disk | nuPlan rollouts |
| PAI-AV NuRec scenes | [NVIDIA](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec), **gated**: accept the licence on the page | about 2.0 TB | PAI-AV rollouts, exam |

The PAI-AV label dataset is not fetched: no step of the chain reads it.

## Quick start

The repository is written so that a coding agent new to the project can follow it alone. [AGENTS.md](AGENTS.md) lists the stages in order, and each stage's check must pass before the next one starts. The chain was rebuilt from this code twice on one server ([what was run](AGENTS.md#what-was-run)). Rollouts do not ship; the weights do, on [Hugging Face](https://huggingface.co/gaochengzhi/lao-siji): `challenge/s1` is the checkpoint of our challenge entry, with its two sibling seeds, and `rebuild/` holds the three seeds rebuilt from this code. They need the shipped openpilot model from `scripts/data/fetch_model.py`.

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

Reading the exam takes a checkpoint, built or downloaded (`hf download gaochengzhi/lao-siji --local-dir weights`). Run the first line with the simulation's Python; [docs/eval.md](docs/eval.md) covers scoring and paired comparison.

```bash
python scripts/eval/read.py --ckpt /path/to/ckpt-final.pt --name demo > read.json
python -m laosiji.cluster run read.json --log-dir logs/read
```

### Demo: one decision from camera images

Front-camera images, a turn command and the ego speed in; the planned trajectory and speed out. No simulator. Needs the training environment, the shipped model in `$LAOSIJI_DATA/models` (`scripts/data/fetch_model.py`) and the weights (`hf` is the Hugging Face CLI).

```bash
hf download gaochengzhi/lao-siji challenge/s1/ckpt-final.pt --local-dir weights
$LAOSIJI_DATA/envs/train/bin/python scripts/demo.py --ckpt weights/challenge/s1/ckpt-final.pt \
    --images f0.jpg f1.jpg f2.jpg f3.jpg --speed 5.76 --png plan.png
```

Images are oldest first, 0.5 s apart; one image also works. It prints JSON per command (left, straight, right): `model`, the policy's plan at 0.5 .. 4 s (x forward and y left of the rear axle in m, yaw in rad, speed in m/s), and `served`, the same path re-timed by the rule-based speed layer. `--png` draws the plans over the newest image. The camera is nuPlan's front camera unless `--camera cam.json` gives another (K, D, R, t). The API is `laosiji.serve.infer.Infer`.

On an RTX 3090: 2.1 s to load, 3.0 GiB on the card, and per decision 19 ms forward, 2 ms speed layer and 20 to 25 ms of image preparation on the CPU (55 to 62 ms when all four images are new).

The stages:

| stage | goal | guide |
|:--|:--|:--|
| 0 | prepare the server: environments, pinned sources, renderer | [docs/setup.md](docs/setup.md) |
| 1, 2 | download raw data and the shipped model, process training samples | [docs/data.md](docs/data.md) |
| 3 | run the chain: every training, rollout sweep and label step | [AGENTS.md](AGENTS.md), [docs/rollout.md](docs/rollout.md), [configs/recipe.toml](configs/recipe.toml) |
| 4 | read the exam and build the score tables | [docs/eval.md](docs/eval.md) |
| image | build and check the driver image | [docs/docker.md](docs/docker.md) |

Long runs go through the job runner in `laosiji/cluster/`, described in [docs/cluster.md](docs/cluster.md).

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

## License

The code in this repository is licensed under the [Apache License 2.0](LICENSE).

Third-party terms stay with their owners, and you accept them yourself. nuPlan-derived data, including OpenScene, navtrain and the nuPlan AlpaSim scenes, is CC BY-NC-SA 4.0 and subject to the nuPlan dataset terms. PAI-AV and NuRec terms apply to their users. The shipped openpilot model is MIT. This is a summary, not legal advice.

## Acknowledgements

We build on [openpilot](https://github.com/commaai/openpilot) by comma.ai and on [AlpaSim](https://github.com/NVlabs/alpasim) by NVIDIA. We thank the organisers of the AlpaSim E2E Closed Loop Challenge, and the owners of nuPlan, OpenScene and NAVSIM, and the PAI-AV and NuRec data.

# Reproducing Lao Siji

Entry point for a coding agent new to this project. Work through the stages in order. Each stage will state its inputs, commands, expected cost, outputs and a check against `manifests/`; do not start a stage until the previous stage's check passes.

Status: skeleton. The stages below are the intended chain; commands are added as each stage is migrated and tested.

| stage | goal | lives in |
|:--|:--|:--|
| 0 | prepare the server: environments, pinned third-party sources, GPU pool | `scripts/setup/`, `laosiji/cluster/` |
| 1 | download raw data and shipped model weights | `scripts/data/` |
| 2 | process data into training samples | `scripts/data/` |
| 3 | build the rollout policies | `laosiji/train/`, `configs/` |
| 4 | roll out in AlpaSim and label the rollouts | `scripts/rollout/`, `laosiji/rollout/` |
| 5 | train the final policy | `laosiji/train/`, `configs/` |
| 6 | read the exam and rebuild the score tables | `scripts/eval/` |
| 7 | build and check the driver image | `docker/`, `tests/` |

## Setup (stage 0)

[docs/setup.md](docs/setup.md) has the commands. The two environments download 8.07 GB of wheels (3.14 GB training, 4.93 GB AlpaSim), and the renderer pull is 14.3 GB more. The time depends on your network, not on the host: pick a fast package index before starting. `scripts/setup/check.sh` is this stage's check.

## Training (stages 3 and 5)

All data lives under one root, the environment variable `LAOSIJI_DATA`; `laosiji/paths.py` lists the layout. Each training is one file in `configs/`, in chain order:

| config | rows | then |
|:--|:--|:--|
| `t0_offline` | navtrain, yaw-rate | roll out in the nuPlan scenes |
| `t1_nuplan` | + hinge-only rows of those rollouts from step 10000 | PAI sweep 1 |
| `t2_sweep1` | + sweep 1 | PAI sweep 2 |
| `t3_sweep2` | + sweep 2 | PAI sweep 3 |
| `t4_relabeled` | sweeps 1, 2 relabeled, + sweep 3, pool rows before step 10000 too | PAI sweep 4 |
| `t5_final` | + sweep 4, seed 1 | the final policy |

```
python -m laosiji.train configs/t5_final.toml --name final
```

A run writes `runs/<name>/` under the root and never overwrites a finished run. Each training starts from the shipped weights: earlier policies are data sources only. One training needs more than 24 GB of card memory and about one card-hour.

`tests/scalar_identity.py REF/events.jsonl NEW/events.jsonl --upto 100` compares two runs bit for bit. Eager runs repeat each other, compiled runs repeat each other, and an eager run does not repeat a compiled one, so `compile` is part of a config.

## Rules for long runs

- Every GPU job goes through the pool in `laosiji/cluster/`; it allocates cards, cores and ports.
- Chain stages through pool dependencies and submit the whole chain at once.
- Do not poll a running job in a loop. Block once on its completion flag.

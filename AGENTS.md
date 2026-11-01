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

## Rules for long runs

- Every GPU job goes through the pool in `laosiji/cluster/`; it allocates cards, cores and ports.
- Chain stages through pool dependencies and submit the whole chain at once.
- Do not poll a running job in a loop. Block once on its completion flag.

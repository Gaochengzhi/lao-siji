# Lao Siji

Post-training for a production end-to-end driving policy. The vision encoder of the shipped openpilot model stays frozen; the policy layers and two small input branches are trained on closed-loop rollouts in AlpaSim, then served through a rule-based speed and tracking layer.

Status: under construction. Code, weights and data are not published yet.

This repository reproduces the final policy from nothing: pull the sources, download and process the data, roll out, train, evaluate. It is written so that a coding agent new to the project can follow it alone; start at [AGENTS.md](AGENTS.md).

## Layout

```
AGENTS.md    the full chain, stage by stage, for a new agent
laosiji/
  model/     input adapter, route memory, policy layers
  train/     training loop, losses, data pool
  rollout/   rollout collection, teacher labels, label filters
  serve/     AlpaSim driver, speed profile, tracker, route handling
  cluster/   multi-GPU job pool: submit, placement, chaining, resume
configs/     the final training recipe and serving settings
scripts/
  setup/     remote server, environments, pinned third-party sources
  data/      download and process each data source
  rollout/   rollout sweeps
  eval/      exam reads and score tables
  box/       long-run helpers on the remote server
manifests/   expected sizes and hashes, scene lists, third-party pins
docker/      driver image
report/      technical report source and figures
docs/        data, remote server and reproduction guides
tests/       identity checks against the submitted driver
```

## What is released

Code only. No weights, rollouts or derived data are distributed: you obtain the shipped openpilot model, the datasets and the simulator from their owners under their own terms, then build everything here. Rollouts are stochastic, so a rebuild gives a new checkpoint from the same recipe, not an identical file; compare its score over three seeds.

You need a multi-GPU server; each training needs a GPU with more than 24 GB (the recipe runs out of memory at 24 GB).

## Licence

To be decided before release.

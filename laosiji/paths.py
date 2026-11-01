"""Every file the code reads or writes lives under one root, the environment variable LAOSIJI_DATA:

  models/cinque.ort.onnx     the shipped openpilot model
  stores/<store>/            one row store: tab.npz, front.npy (or front.parts.json), teacher.npz; pool stores add agent.npz, road.npz, drivable.npz
  route/<store>.npz          route memory features of that store, one row per store row
  labels/...                 rasters, draw weights and label corrections; the configs name them relative to the root
  runs/<name>/               one training: log.txt, events.jsonl, meta.json, checkpoints
"""
from __future__ import annotations

import os
from pathlib import Path


def data(*parts) -> Path:
    return Path(os.environ["LAOSIJI_DATA"]).joinpath(*parts)

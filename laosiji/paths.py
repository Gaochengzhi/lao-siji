"""Everything the code reads or writes lives under one root, the environment variable LAOSIJI_DATA.

docs/layout.md describes the tree. This module is the only place that reads the variable, and LAOSIJI_BASE_MODEL: the base model's
.ort.onnx when it is not the default (set by `python -m laosiji.chain --base`, see BASES).
"""
from __future__ import annotations

import os
from pathlib import Path


def data(*parts) -> Path:
    return Path(os.environ["LAOSIJI_DATA"]).joinpath(*parts)


# Pinned shipped openpilot models (HF commaai/openpilot_driving_models): name -> (file, bytes, sha256 of the file).
# scripts/data/fetch_model.py NAME fetches one; the default writes models/driving_model{,.ort}.onnx, any other models/<name>/.
REPO = "commaai/openpilot_driving_models"
DEFAULT_BASE = "cinque3"
BASES = {
    # "Cinque v3" (openpilot PR #38932): the base of the release
    "cinque3": ("f78ed37d-afad-4dbc-8050-40ea885eedde/12864/big_driving_supercombo.onnx", 766354845,
                "404a18cfd86d29637d20c697dfde245bb47c666ae016730ab674c65f4d1e1aa4"),
    # "Fairy Tale" (openpilot PR #39415, merged 2026-11-22); sha256 = the Hub's LFS oid, read 2026-11-26
    "fairytale": ("3f1a78e6-9a79-4d85-b796-1cd573bd5a3a/32768/big_driving_supercombo.onnx", 766137036,
                  "be6030a8b0c6a5a0d8b77675c6f1bd652ccfc32c818fbb914b2bc4a8799345b7"),
}


def base_dir(name: str = DEFAULT_BASE) -> Path:
    """Where fetch_model.py puts a pinned base: models/ for the default, models/<name>/ for any other."""
    return data("models") if name == DEFAULT_BASE else data("models", name)


def base_model(base: str = "") -> Path:
    """The loadable .ort.onnx of a base given by pinned name or by path ('' = the default)."""
    if not base or base in BASES:
        return base_dir(base or DEFAULT_BASE) / "driving_model.ort.onnx"
    return Path(base).expanduser().absolute()


def model() -> Path:
    """The base driving model: LAOSIJI_BASE_MODEL if set, else the default shipped model."""
    return Path(os.environ["LAOSIJI_BASE_MODEL"]) if os.environ.get("LAOSIJI_BASE_MODEL") else base_model()

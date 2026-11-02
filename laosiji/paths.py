"""Everything the code reads or writes lives under one root, the environment variable LAOSIJI_DATA.

docs/layout.md describes the tree. This module is the only place that reads the variable.
"""
from __future__ import annotations

import os
from pathlib import Path


def data(*parts) -> Path:
    return Path(os.environ["LAOSIJI_DATA"]).joinpath(*parts)


def model() -> Path:
    """The shipped driving model."""
    return data("models", "driving_model.ort.onnx")

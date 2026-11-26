#!/usr/bin/env python3
"""Print the jobs that read a checkpoint on the 433-scene exam: one simulation run per chunk list in manifests/scenes/exam/, then the score.

  python scripts/eval/read.py --ckpt $LAOSIJI_DATA/runs/final/ckpt-final.pt --name final > read.json
  python -m laosiji.cluster run read.json

The lists stay as they are: the simulator repeats a scene only within an identical list. Output goes to $LAOSIJI_DATA/reads/<name>/.
A checkpoint trained on another base model is read on that base: --base NAME|PATH, as in `python -m laosiji.chain --base`.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from laosiji.chain import exam, with_base  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--ckpt", required=True)
p.add_argument("--name", required=True)
p.add_argument("--after", nargs="*", default=[], help="jobs every chunk waits for")
p.add_argument("--base", default="", help="base model the checkpoint was trained on (default: the shipped default)")
a = p.parse_args()

print(json.dumps(with_base(exam(a.name, a.ckpt, a.after), a.base), indent=1))

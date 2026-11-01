#!/usr/bin/env python3
"""Print the jobs that read a checkpoint on the 433-scene exam: one simulation run per chunk list in manifests/scenes/exam/, then the score.

  python scripts/eval/read.py --ckpt $LAOSIJI_DATA/runs/final/ckpt-final.pt --name final > read.json
  python -m laosiji.cluster run read.json

The lists stay as they are: the simulator repeats a scene only within an identical list. Output goes to $LAOSIJI_DATA/reads/<name>/.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from laosiji.chain import exam  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--ckpt", required=True)
p.add_argument("--name", required=True)
p.add_argument("--after", nargs="*", default=[], help="jobs every chunk waits for")
a = p.parse_args()

print(json.dumps(exam(a.name, a.ckpt, a.after), indent=1))

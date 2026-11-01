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
from laosiji.paths import data  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--ckpt", required=True)
p.add_argument("--name", required=True)
p.add_argument("--after", nargs="*", default=[], help="jobs every chunk waits for")
a = p.parse_args()

out, jobs, runs = data("reads", a.name), [], []
for chunk in sorted((ROOT / "manifests/scenes/exam").glob("*.txt")):
    runs.append(str(out / chunk.stem))
    cmd = [sys.executable, "-m", "laosiji.serve.sim", "--out", runs[-1], "--scenes", str(chunk), "--ckpt", a.ckpt, "--track", "pai"]
    jobs.append(dict(name=f"read-{a.name}-{chunk.stem}", cmd=cmd, gpu_gb=22, cpus=6, ram_gb=48, after=a.after))
score = [str(data("third_party/alpasim/.venv/bin/python")), str(ROOT / "scripts/eval/score.py"), "--out", str(out / "score"), "--workers", "16", *runs]
jobs.append(dict(name=f"score-{a.name}", cmd=score, gpu_gb=0, cpus=16, ram_gb=32, after=[j["name"] for j in jobs]))
print(json.dumps(jobs, indent=1))

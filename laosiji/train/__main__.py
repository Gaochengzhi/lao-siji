"""python -m laosiji.train --name NAME --pools nuplan,sweep1,.. --seed S

--steps and --start cut a training short for a smoke test: run N steps from step START of the full schedule."""
import argparse

from .loop import train

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--name", required=True)
ap.add_argument("--pools", default="", help="comma-separated pool parts, none for the first training")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=0)
ap.add_argument("--start", type=int, default=0)
a = ap.parse_args()
train(a.name, [p for p in a.pools.split(",") if p], a.seed, a.steps, a.start)

"""python -m laosiji.train configs/<training>.toml --name <run name> [--set key=value ...] [--stop-after N]

--set overrides a config key (pool.start=300); --stop-after ends the run after step N without a checkpoint, for identity checks."""
import argparse

from .config import load
from .loop import train

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("config")
ap.add_argument("--name", required=True)
ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
ap.add_argument("--stop-after", type=int, default=0)
a = ap.parse_args()
train(load(a.config, a.set), a.name, a.stop_after)

"""The smoke run's own data root: python scripts/smoke_root.py DIR

DIR gets links to models/, scenes/, third_party/, envs/ and raw/ of LAOSIJI_DATA (and its base.json, if any) and a stores/ of its own with a link to every navtrain and
yaw-rate part, so the smoke chain reads the offline rows and writes its pools, sweeps, runs and reads under DIR only. Run it again and it
leaves what exists.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from laosiji import paths, store  # noqa: E402

LINKED = ("models", "scenes", "third_party", "envs", "raw")


def main():
    root = Path(sys.argv[1]).absolute()
    (root / "stores").mkdir(parents=True, exist_ok=True)
    stamp = ["base.json"] if paths.data("base.json").exists() else []     # the base the linked stores are made from (laosiji.chain --base)
    for name in [*LINKED, *stamp, *(f"stores/{p}" for p in store.NAVTRAIN + store.YAW_RATE)]:
        link, target = root / name, paths.data(name)
        if not os.path.lexists(link):
            link.symlink_to(target)
    print(root)


if __name__ == "__main__":
    main()

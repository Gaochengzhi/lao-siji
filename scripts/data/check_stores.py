"""Check of stage 2, training environment, from the repository root: python scripts/data/check_stores.py

Every navtrain and yaw-rate part has rows, 8 token frames per row and one shipped output per row, and the parts hold 103 288 navtrain and 69 572
yaw-rate rows. Exits non-zero, naming the part, otherwise.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laosiji import store  # noqa: E402

EXPECTED = {"navtrain": 103_288, "yawrate": 69_572}


def main():
    total = dict.fromkeys(EXPECTED, 0)
    for part in store.NAVTRAIN + store.YAW_RATE:
        d = store.folder(part)
        n = len(np.load(d / "rows.npz")["lht"])
        frames = np.load(d / "tokens.npy", mmap_mode="r").shape[0]
        shipped = np.load(d / "shipped.npz")["out"].shape[0]
        if frames != store.SLOTS * n or shipped != n:
            sys.exit(f"{part}: {n} rows, {frames} token frames (want {store.SLOTS * n}), {shipped} shipped outputs (want {n})")
        total[part.split(".")[0]] += n
    print(f"rows: {total}")
    if total != EXPECTED:
        sys.exit(f"row counts {total}, want {EXPECTED}")


if __name__ == "__main__":
    main()

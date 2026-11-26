"""Disk gate and image clean-up, run as CPU jobs of the chain's lists (`python -m laosiji.chain --disk-gates`, `--offline --clean-images`).
Standard library only; root = LAOSIJI_DATA.

  python scripts/data/gates.py disk MIN_GB            exit 0 if the disk holding LAOSIJI_DATA has at least MIN_GB free, else 1
  python scripts/data/gates.py clean-images [--dry]   delete the navtrain front images (raw/navtrain/sensor_blobs/trainval) and
                                                      leftover blob archives; only tokens.py reads them, so run it after every tokens job

clean-images lists what it deletes (file count, bytes, the first paths) before deleting; --dry lists only. Only regular files of this root
are deleted: nothing reached through a link, nothing outside raw/navtrain. The fetch markers (raw/navtrain/.done) stay, so a rerun of
fetch_navtrain.py would skip the archives: delete raw/navtrain/.done/navtrain_* first to fetch the images again.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laosiji import paths  # noqa: E402


def disk(a):
    root = paths.data()
    free = shutil.disk_usage(root).free / 1e9
    print(f"free {free:.0f} GB on the disk of {root}, need >= {a.min_gb:.0f} GB", flush=True)
    sys.exit(0 if free >= a.min_gb else 1)


def own_files(top: Path) -> list:
    """Regular files under top, reached without following links."""
    out = []
    for dp, _, fns in os.walk(top, followlinks=False):
        out += [q for q in (Path(dp) / f for f in fns) if not q.is_symlink() and q.is_file()]
    return out


def clean_images(a):
    raw = paths.data("raw", "navtrain")
    blobs = raw / "sensor_blobs" / "trainval"
    for p in (raw.parent, raw, raw / "sensor_blobs", blobs):
        if p.is_symlink():
            sys.exit(f"{p} is a link: its images belong to another root, nothing deleted")
    files = own_files(blobs) if blobs.exists() else []
    if (raw / ".archives").is_dir() and not (raw / ".archives").is_symlink():
        files += [f for f in own_files(raw / ".archives") if f.name.startswith(("navtrain_current_", "navtrain_history_"))]
    size = sum(f.stat().st_size for f in files)
    print(f"{'would delete' if a.dry else 'deleting'}: {len(files)} files, {size / 1e9:.1f} GB under {raw}", flush=True)
    for f in files[:20]:
        print("  ", f)
    if a.dry:
        return
    for f in files:
        f.unlink()
    for dp, dns, _ in os.walk(blobs, topdown=False, followlinks=False):     # the emptied folders; blobs itself stays
        for d in dns:
            q = Path(dp) / d
            if not q.is_symlink():
                try:
                    q.rmdir()
                except OSError:
                    pass
    print("done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True)
    s.add_parser("disk").add_argument("min_gb", type=float)
    s.add_parser("clean-images").add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"disk": disk, "clean-images": clean_images}[a.cmd](a)


if __name__ == "__main__":
    main()

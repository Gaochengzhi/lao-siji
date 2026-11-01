"""Simulator scenes. AlpaSim environment, from the repository root:

  python scripts/data/fetch_scenes.py nurec [--lists manifests/scenes/train manifests/scenes/exam] [--limit N] [--jobs 3]
  python scripts/data/fetch_scenes.py nuplan [--shards 1 2 .. 15]

nurec: gated. Accept the terms on the page of nvidia/PhysicalAI-Autonomous-Vehicles-NuRec on Hugging Face and log in. Only the listed scenes are fetched,
from the release branches 26.01 and 26.04 (`main` has moved on, its scenes are not these), 1.2 to 2.3 GB each, into scenes/nurec/all-usdzs/<uuid>.usdz, the
name the simulator's scene set expects, uuid from the file's metadata.yaml.

nuplan: Hugging Face OpenDriveLab/AlpasimChallenge2026_nuplan_track, no gate on its page. The map cache, the scene configs and the 15 asset shards of 28 to
35 GB, extracted into scenes/nuplan/ and deleted. A rerun skips finished files.
"""
import argparse
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
import hf  # noqa: E402
from laosiji import paths  # noqa: E402

NUREC, NUPLAN = "nvidia/PhysicalAI-Autonomous-Vehicles-NuRec", "OpenDriveLab/AlpasimChallenge2026_nuplan_track"
BRANCHES = ("26.01", "26.04")                             # a scene in both is taken from the first


def one_scene(clip: str, where: dict):
    rev, done = where[clip], paths.data("scenes/nurec/.done", clip)
    if done.exists():
        return
    e = next(x for x in hf.tree(NUREC, f"sample_set/{rev}_release/{clip}", rev) if x["path"].endswith(".usdz"))
    root = paths.data("scenes/nurec")
    f = hf.fetch(NUREC, e["path"], root / "_incoming" / f"{clip}.usdz", e["size"], e["sha256"], rev)
    with zipfile.ZipFile(f) as z:
        uuid = re.search(r"^uuid:\s*['\"]?([0-9a-f-]+)", z.read("metadata.yaml").decode(errors="replace"), re.M).group(1)
    (root / "all-usdzs").mkdir(exist_ok=True)
    f.rename(root / "all-usdzs" / f"{uuid}.usdz")
    done.parent.mkdir(exist_ok=True)
    done.touch()
    print("scene", clip, uuid, flush=True)


def nurec(a):
    clips = sorted({ln.strip().removeprefix("clipgt-") for d in a.lists for f in Path(d).glob("*.txt") for ln in f.read_text().split()})[:a.limit or None]
    where = {}
    for rev in reversed(BRANCHES):
        where |= {Path(e["path"]).name: rev for e in hf.tree(NUREC, f"sample_set/{rev}_release", rev)}
    lost = [c for c in clips if c not in where]
    assert not lost, f"{len(lost)} scenes on neither branch, e.g. {lost[:3]}"
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda c: one_scene(c, where), clips))


def nuplan(a):
    root, done = paths.data("scenes/nuplan"), paths.data("scenes/nuplan/.done")
    done.mkdir(parents=True, exist_ok=True)
    es = hf.tree(NUPLAN, "trajdata_cache") + [e for e in hf.tree(NUPLAN, "MTGS_asset/navtest") if e["type"] == "file"]
    es += [e for e in hf.tree(NUPLAN, "MTGS_asset/navtest/assets") if int(re.search(r"part(\d+)", e["path"]).group(1)) in a.shards]
    for e in es:
        name = Path(e["path"]).name
        if not (done / name).exists():
            f = hf.fetch(NUPLAN, e["path"], root / "_incoming" / name, e["size"], e["sha256"])
            subprocess.run(["tar", "-xzf", f, "-C", root], check=True)
            (done / name).touch()
            f.unlink()
            print("done", name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["nurec", "nuplan"])
    ap.add_argument("--lists", nargs="*", default=["manifests/scenes/train", "manifests/scenes/exam"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--shards", type=int, nargs="*", default=list(range(1, 16)))
    a = ap.parse_args()
    {"nurec": nurec, "nuplan": nuplan}[a.what](a)

"""nuPlan maps, OpenScene log pickles and the navtrain camera blobs. AlpaSim environment (any Python with the standard library and tar).

Access: Hugging Face OpenDriveLab/OpenScene has no gate on its page, the nuPlan terms apply to the data (docs/data.md). The maps come from the public
nuPlan archive, the scene filter from the NAVSIM repository.

  python scripts/data/fetch_navtrain.py maps logs filter navtrain [--only 25] [--cams CAM_F0] [--jobs 8] [--logs trainval test]

Writes under raw/navtrain/: maps/, navsim_logs/trainval/, navtrain.yaml, sensor_blobs/trainval/<log>/<camera>/. An archive is downloaded, checked,
extracted and deleted, 449 GB in all; only the front camera is used, so --cams CAM_F0 keeps about an eighth of it. A rerun skips finished archives.
"""
import argparse
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
import hf  # noqa: E402
from laosiji import paths  # noqa: E402

REPO = "OpenDriveLab/OpenScene"
MAPS = "https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip"
NAVSIM_COMMIT = "0a380a9063d7162ec93d0f51e9990ebac585f720"
FILTER = f"https://raw.githubusercontent.com/autonomousvision/navsim/{NAVSIM_COMMIT}/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml"
ROOT = paths.data("raw/navtrain")


def archive(e: dict, dest: Path, strip: int, cams: list[str]):
    """One tgz: download, check, extract, delete; a .done file marks it finished."""
    name, done = Path(e["path"]).name, ROOT / ".done" / Path(e["path"]).name
    if done.exists():
        return
    f = hf.fetch(REPO, e["path"], ROOT / ".archives" / name, e["size"], e["sha256"])
    dest.mkdir(parents=True, exist_ok=True)
    pick = ["--wildcards", *(f"*/{c}/*" for c in cams)] if cams else []
    subprocess.run(["tar", "-xzf", f, "-C", dest, f"--strip-components={strip}", "--exclude=*/MergedPointCloud*", *pick], check=True)
    done.parent.mkdir(exist_ok=True)
    done.touch()
    f.unlink()
    print("done", name, flush=True)


def maps():
    if (ROOT / "maps").exists():
        return
    size = int(urllib.request.urlopen(urllib.request.Request(MAPS, method="HEAD"), timeout=120).headers["Content-Length"])
    z = hf.download(MAPS, ROOT / ".archives/nuplan-maps-v1.1.zip", size)
    with zipfile.ZipFile(z) as a:
        a.extractall(ROOT / ".maps")
    (ROOT / ".maps/nuplan-maps-v1.0").rename(ROOT / "maps")
    (ROOT / ".maps").rmdir()
    z.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["maps", "logs", "filter", "navtrain"])
    ap.add_argument("--only", type=int, nargs="*", help="navtrain: only these archive numbers (a current and a history archive each)")
    ap.add_argument("--cams", nargs="*", default=["CAM_F0"], help="camera directories to keep")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--logs", nargs="*", default=["trainval"], help="trainval, the rows; test, 476 MB")
    a = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if "maps" in a.parts:
        maps()
    if "filter" in a.parts:
        urllib.request.urlretrieve(FILTER, ROOT / "navtrain.yaml")
    if "logs" in a.parts:
        for e in hf.tree(REPO, "openscene-v1.1"):
            if Path(e["path"]).name in {f"openscene_metadata_{s}.tgz" for s in a.logs}:
                archive(e, ROOT / "navsim_logs", 2, [])
    if "navtrain" in a.parts:
        es = [e for e in hf.tree(REPO, "navsim") if Path(e["path"]).name.startswith(("navtrain_current_", "navtrain_history_"))]
        es = [e for e in es if a.only is None or int(Path(e["path"]).name.split("_")[-1].split(".")[0]) in a.only]
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda e: archive(e, ROOT / "sensor_blobs/trainval", 1, a.cams), es))


if __name__ == "__main__":
    main()

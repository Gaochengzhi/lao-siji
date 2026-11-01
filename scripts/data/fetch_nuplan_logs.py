"""The raw nuPlan test logs behind the AlpaSim scenes: 136 sqlite files, 13 GB, range-read out of the public nuPlan v1.1 test archive. nuPlan's terms apply
(docs/data.md). AlpaSim environment, after fetch_scenes.py nuplan:

  python scripts/data/fetch_nuplan_logs.py [--limit N] [--streams 8]

Writes raw/nuplan/test/<log>.db. The logs are the ones the scene configs name. A rerun skips finished logs.
"""
import argparse
import io
import os
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laosiji import paths  # noqa: E402

URL = "https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-v1.1_test.zip"


class HttpFile(io.RawIOBase):
    """A seekable file over HTTP range requests, read ahead by `block` bytes."""

    def __init__(self, block):
        self.pos, self.block, self.buf, self.at = 0, block, b"", -1
        self.size = self._retry(lambda: int(urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=60).headers["Content-Length"]))

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    @staticmethod
    def _retry(get):
        for attempt in range(40):
            try:
                return get()
            except OSError as e:
                print(f"retry {attempt + 1}: {e}", flush=True)
                time.sleep(min(60, 2 ** min(attempt, 6)))
        raise OSError("the archive did not answer")

    def _get(self, a, b):
        d = self._retry(lambda: urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=120).read())
        assert len(d) == b - a, f"short read at {a}"
        return d

    def read(self, n=-1):
        n = min(self.size - self.pos if n < 0 else n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.at <= self.pos and self.pos + n <= self.at + len(self.buf)):
            self.at, self.buf = self.pos, self._get(self.pos, min(self.size, self.pos + max(n, self.block)))
        o, self.pos = self.pos - self.at, self.pos + n
        return self.buf[o:o + n]

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def one(info, out):
    dst = out / Path(info.filename).name
    if not (dst.exists() and dst.stat().st_size == info.file_size):
        with zipfile.ZipFile(HttpFile(32 << 20)).open(info.filename) as src, open(f"{dst}.part", "wb") as f:      # zipfile checks the CRC at the end
            while b := src.read(32 << 20):
                f.write(b)
        os.replace(f"{dst}.part", dst)
    print(dst.name, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--streams", type=int, default=8)
    a = ap.parse_args()
    logs = sorted({f.stem.rsplit("-", 1)[0] for f in paths.data("scenes/nuplan/navtest/configs").glob("*.yaml")})[:a.limit or None]
    out = paths.data("raw/nuplan/test")
    out.mkdir(parents=True, exist_ok=True)
    infos = {Path(i.filename).stem: i for i in zipfile.ZipFile(io.BufferedReader(HttpFile(1 << 20), 1 << 20)).infolist()}
    with ThreadPoolExecutor(a.streams) as ex:
        list(ex.map(lambda g: one(infos[g], out), logs))


if __name__ == "__main__":
    main()

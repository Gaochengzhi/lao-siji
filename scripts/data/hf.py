"""Files from the Hugging Face Hub with the standard library, so every environment of the release can fetch: listing, resume, size and sha256 check.

The endpoint is HF_ENDPOINT, the access token HF_TOKEN or the file `huggingface-cli login` writes, as for the Hub's own tools. A proxy is the user's
own http(s)_proxy.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
CHUNK = 8 << 20


def headers() -> dict:
    f = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "token"
    token = os.environ.get("HF_TOKEN") or (f.read_text().strip() if f.exists() else "")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _open(url: str, **head):
    return urllib.request.urlopen(urllib.request.Request(urllib.parse.quote(url, safe=":/?=&%"), headers=head), timeout=120)


def base(repo: str, kind: str) -> str:
    return f"{kind}s/{repo}" if kind != "model" else repo


def tree(repo: str, path: str, rev: str = "main", kind: str = "dataset") -> list[dict]:
    """The entries of a directory: {path, type, size, sha256}, sha256 only for large files."""
    out, url = [], f"{ENDPOINT}/api/{kind}s/{repo}/tree/{rev}/{path}"
    while url:
        for attempt in range(6):
            try:
                with _open(url, **headers()) as r:
                    page, link = json.load(r), r.headers.get("Link") or ""
                break
            except (OSError, ValueError) as e:             # a dropped connection, or a body that is not JSON
                if attempt == 5 or getattr(e, "code", 0) in (401, 403):
                    raise SystemExit(f"{url}: {e}. A gated dataset: request access on its page and log in, see docs/data.md") from e
                time.sleep(5 * (attempt + 1))
        out += [dict(path=e["path"], type=e["type"], size=(e.get("lfs") or e).get("size", 0), sha256=(e.get("lfs") or {}).get("oid")) for e in page]
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def content_length(url: str) -> int:
    for attempt in range(20):
        try:
            return int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).headers["Content-Length"])
        except OSError as e:
            print(f"{url}: {e}, retry {attempt + 1}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"{url}: no answer")


def download(url: str, dest: Path, size: int, sha: str | None = None, **head) -> Path:
    """dest, through dest.part (a rerun resumes), renamed once size and sha256 match. A finished dest is skipped."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size == size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(100):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        try:
            with _open(url, **head, Range=f"bytes={have}-") as r, open(part, "ab") as f:
                assert r.status == 206 or have == 0, "the server ignored the range"
                while b := r.read(CHUNK):
                    f.write(b)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SystemExit(f"{url}: access refused ({e.code}). Request access on the dataset page and log in, see docs/data.md") from e
            print(f"{dest.name}: {e}, retry {attempt + 1}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
        except OSError as e:                               # stalled or dropped: the bytes on disk stay, the next try resumes after them
            print(f"{dest.name}: {e}, retry {attempt + 1}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    if part.stat().st_size != size or (sha and sha256(part) != sha):
        part.unlink()
        raise SystemExit(f"{url}: size or sha256 differs from the source's, partial file removed")
    os.replace(part, dest)
    return dest


def fetch(repo: str, path: str, dest: Path, size: int, sha: str | None, rev: str = "main", kind: str = "dataset") -> Path:
    return download(f"{ENDPOINT}/{base(repo, kind)}/resolve/{rev}/{path}", dest, size, sha, **headers())

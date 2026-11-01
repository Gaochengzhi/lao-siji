#!/usr/bin/env python3
"""Do two runs agree bit for bit? Every scalar of the reference run at steps <= --upto (throughput aside) must exist in the new run with the same value.

    python tests/scalar_identity.py REF/events.jsonl NEW/events.jsonl --upto 100 [--allow-new] [--out result.json]

Exit 0 when identical, 2 otherwise."""
import argparse
import json
import sys
from pathlib import Path


def scalars(path, upto):
    out = {}
    for line in Path(path).read_text().splitlines():
        e = json.loads(line)
        if e.get("kind") == "scalar" and e["step"] <= upto and not e["tag"].startswith("throughput/"):
            out[e["tag"], e["step"]] = float(e["value"])
    return out


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("ref")
ap.add_argument("new")
ap.add_argument("--upto", type=int, default=100)
ap.add_argument("--allow-new", action="store_true", help="tags only the new run logs do not fail the check")
ap.add_argument("--out", default="")
a = ap.parse_args()
ref, new = scalars(a.ref, a.upto), scalars(a.new, a.upto)
common = sorted(set(ref) & set(new))
diff = {f"{t}@{s}": abs(ref[t, s] - new[t, s]) for t, s in common if ref[t, s] != new[t, s]}
only_ref, only_new = sorted(f"{t}@{s}" for t, s in set(ref) - set(new)), sorted({t for t, _ in set(new) - set(ref)})
rec = dict(upto=a.upto, steps=sorted({s for _, s in ref}), compared=len(common), identical=len(common) - len(diff), max_abs_diff=max(diff.values(), default=0.0),
           worst=sorted(diff.items(), key=lambda kv: -kv[1])[:12], first_diverging_step=min((int(k.rsplit("@", 1)[1]) for k in diff), default=None),
           only_ref=only_ref[:40], n_only_ref=len(only_ref), only_new_tags=only_new[:40])
rec["bit_identical"] = bool(common and not diff and not only_ref and (a.allow_new or not only_new))
print(json.dumps(rec, indent=1))
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
sys.exit(0 if rec["bit_identical"] else 2)

"""A shipped openpilot model: fetch, check (size + sha256), make it loadable. No gate: public on Hugging Face (MIT on the model page). Training
environment.

  python scripts/data/fetch_model.py [NAME]        NAME: a pinned base of laosiji.paths.BASES, default cinque3 (the release base)

Writes driving_model.onnx (the file the car runs) and driving_model.ort.onnx, the same graph with tinygrad's custom Contiguous node (a layout
hint) as an ONNX Identity so that onnx and onnxruntime load it; into models/ for the default, models/<NAME>/ for another base (use it with
`python -m laosiji.chain --base NAME`).
"""
import argparse
import sys
from pathlib import Path

import onnx

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
import hf  # noqa: E402
from laosiji import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", default=paths.DEFAULT_BASE, choices=sorted(paths.BASES))
    a = ap.parse_args()
    file, size, sha = paths.BASES[a.name]
    out = paths.base_model(a.name)
    src = hf.fetch(paths.REPO, file, out.parent / "driving_model.onnx", size, sha, kind="model")
    m = onnx.load(str(src), load_external_data=False)
    custom = [n for n in m.graph.node if n.domain]
    assert {(n.domain, n.op_type) for n in custom} == {("org.tinygrad", "Contiguous")}, "unexpected custom nodes"
    for n in custom:
        n.op_type, n.domain = "Identity", ""
        del n.attribute[:]
    del m.opset_import[:]
    m.opset_import.append(onnx.helper.make_opsetid("", 20))
    onnx.save(m, str(out))
    print(a.name, out, hf.sha256(out))


if __name__ == "__main__":
    main()

"""The shipped openpilot model: fetch, check, make it loadable. No gate: public on Hugging Face (MIT on the model page). Training environment.

  python scripts/data/fetch_model.py

Writes models/driving_model.onnx (the file the car runs) and models/driving_model.ort.onnx, the same graph with tinygrad's custom Contiguous node (a layout hint) as
an ONNX Identity so that onnx and onnxruntime load it.
"""
import sys
from pathlib import Path

import onnx

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
import hf  # noqa: E402
from laosiji import paths  # noqa: E402

REPO, FILE = "commaai/openpilot_driving_models", "f78ed37d-afad-4dbc-8050-40ea885eedde/12864/big_driving_supercombo.onnx"
SIZE, SHA = 766354845, "404a18cfd86d29637d20c697dfde245bb47c666ae016730ab674c65f4d1e1aa4"


def main():
    src = hf.fetch(REPO, FILE, paths.data("models/driving_model.onnx"), SIZE, SHA, kind="model")
    m = onnx.load(str(src), load_external_data=False)
    custom = [n for n in m.graph.node if n.domain]
    assert {(n.domain, n.op_type) for n in custom} == {("org.tinygrad", "Contiguous")}, "unexpected custom nodes"
    for n in custom:
        n.op_type, n.domain = "Identity", ""
        del n.attribute[:]
    del m.opset_import[:]
    m.opset_import.append(onnx.helper.make_opsetid("", 20))
    onnx.save(m, str(paths.data("models/driving_model.ort.onnx")))
    print(hf.sha256(paths.data("models/driving_model.ort.onnx")))


if __name__ == "__main__":
    main()

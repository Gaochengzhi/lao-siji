"""python -m tests.test_chain from the repo root (or pytest). CPU only, no data: every job list laosiji.chain prints (stage 2, smoke, chain;
the default base and another one; disk gates, image clean-up) loads in laosiji.cluster and, if pinka is installed, in pinka's list loader;
the dependency rules of the gates and clean-ups hold; a root's base stamp is enforced. Needs numpy (laosiji.store)."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
ROOT = Path(tempfile.mkdtemp(prefix="laosiji-chain-test-"))
os.environ["LAOSIJI_DATA"] = str(ROOT)

from laosiji import chain as C, paths  # noqa: E402
from laosiji.cluster.graph import check_graph  # noqa: E402
from laosiji.cluster.jobs import parse  # noqa: E402

try:
    from pinka.batch import parse_list as pinka_parse
except ImportError:                                         # pinka is optional
    pinka_parse = None


def lists():
    """Every list variant, by label."""
    C.write_smoke_lists("t0")
    out = dict(
        offline=C.offline(), offline_reuse=C.offline(reuse_tokens=True), offline_clean=C.offline(clean_images=True),
        offline_fairytale=C.offline(base="fairytale", clean_images=True), smoke=C.chain(smoke=True), chain=C.chain(),
        chain_gates=C.chain(disk=C.DISK_GB), chain_fairytale=C.chain(base="fairytale", disk=C.DISK_GB),
        smoke_fairytale=C.chain(smoke=True, base="fairytale"), from_t2=C.chain(start="t2", disk=C.DISK_GB))
    out["read_fairytale"] = C.with_base(C.exam("x", "/ckpt.pt"), "/models/other.ort.onnx")
    return out


def by_name(jobs):
    return {j["name"]: j for j in jobs}


def test_every_list_loads_in_both_runners():
    for label, jobs in lists().items():
        check_graph({j.name: j for j in (parse(r, i) for i, r in enumerate(jobs))})
        if pinka_parse:
            specs = pinka_parse(json.loads(json.dumps(jobs)))
            assert len(specs) == len(jobs), label
            gpu = [s for s in specs if s.vram_gb > 0]
            assert gpu and all(s.timeout_h == C.GPU_TIMEOUT_H for s in gpu), label


def test_default_base_lists_are_unchanged_in_form():
    for jobs in (C.offline(), C.chain()):
        assert not any(j["cmd"][0] == "env" and "LAOSIJI_BASE_MODEL" in j["cmd"][1] for j in jobs)
    assert C.with_base(C.chain(), "cinque3") == C.chain()


def test_another_base_reaches_every_job_and_forbids_reused_tokens():
    model = f"LAOSIJI_BASE_MODEL={ROOT}/models/fairytale/driving_model.ort.onnx"
    for jobs in (C.offline(base="fairytale"), C.chain(base="fairytale")):
        assert all(j["cmd"][:2] == ["env", model] for j in jobs)
    off = by_name(C.offline(base="fairytale"))
    assert sum(n.startswith("tokens-") for n in off) == 24                     # the full recompute
    for kw in (dict(base="fairytale"), dict(clean_images=True)):
        try:
            C.offline(reuse_tokens=True, **kw)
        except ValueError:
            continue
        raise AssertionError(f"--reuse-tokens accepted with {kw}")
    assert paths.base_model("/x/m.ort.onnx") == Path("/x/m.ort.onnx")
    os.environ["LAOSIJI_BASE_MODEL"] = "/x/m.ort.onnx"
    try:
        assert paths.model() == Path("/x/m.ort.onnx")
    finally:
        del os.environ["LAOSIJI_BASE_MODEL"]
    assert paths.model() == ROOT / "models/driving_model.ort.onnx"


def test_no_gpu_job_waits_for_a_clean_up():
    for label, jobs in lists().items():
        j = by_name(jobs)
        for x in jobs:
            if x["gpu_gb"] > 0:
                assert not any(a.startswith("clean-") for a in x["after"]), (label, x["name"])
    j = by_name(C.chain())
    assert j["t1"]["after"] == ["shipped-nuplan"] and j["final-s2"]["after"] == ["shipped-sweep4"]
    assert j["clean-nuplan"]["after"] == ["shipped-nuplan"]


def test_disk_gates_and_image_clean_up():
    j = by_name(C.chain(disk=dict(t0=1, nuplan=2, sweep=3)))
    assert j["t0"]["after"] == ["disk-t0"] and j["disk-t0"]["cmd"][-2:] == ["disk", "1"] and j["disk-t0"]["gpu_gb"] == 0
    assert j["disk-nuplan"]["after"] == ["t0"] and j["disk-nuplan"]["cmd"][-1] == "2"
    assert j["disk-sweep2"]["after"] == ["t2", "clean-sweep1"] and j["disk-sweep2"]["cmd"][-1] == "3"
    rolls = [x for n, x in j.items() if n.startswith("roll-sweep2-")]
    assert rolls and all(x["after"] == ["disk-sweep2"] for x in rolls)
    t2 = by_name(C.chain(start="t2", disk=C.DISK_GB))
    assert "disk-t0" not in t2 and t2["t2"]["after"] == [] and t2["disk-sweep2"]["after"] == ["t2"]
    assert "disk-t0" not in by_name(C.chain())
    off = by_name(C.offline(clean_images=True))
    assert sorted(off["clean-images"]["after"]) == sorted(n for n in off if n.startswith("tokens-"))
    cmd = off["clean-images"]["cmd"][-1]
    assert cmd.index("clean-images --dry") < cmd.index("&&") and off["clean-images"]["gpu_gb"] == 0
    assert "clean-images" not in by_name(C.offline())


def run_chain(*args, root):
    return subprocess.run([sys.executable, "-m", "laosiji.chain", *args], cwd=REPO, capture_output=True, text=True,
                          env=dict(os.environ, LAOSIJI_DATA=str(root), PYTHONPATH=str(REPO)))


def test_a_root_keeps_one_base():
    root = Path(tempfile.mkdtemp(prefix="laosiji-base-test-"))
    assert run_chain(root=root).returncode == 0 and not (root / "base.json").exists()        # the default writes nothing
    assert run_chain("--offline", "--base", "fairytale", root=root).returncode == 0
    assert json.loads((root / "base.json").read_text())["base"] == "fairytale"
    assert run_chain(root=root).returncode != 0                                           # default lists on a fairytale root
    assert run_chain("--offline", "--reuse-tokens", "--base", "fairytale", root=root).returncode != 0
    r = run_chain("--base", "fairytale", "--disk-gates", "--disk-gb", "t0=500", root=root)
    assert r.returncode == 0 and by_name(json.loads(r.stdout))["disk-t0"]["cmd"][-1] == "500.0"
    other = Path(tempfile.mkdtemp(prefix="laosiji-base-test-"))
    assert run_chain("--base", "fairytale", root=other).returncode != 0                   # no stage 2 on that base yet


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)

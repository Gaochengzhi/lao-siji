#!/usr/bin/env bash
# One short check of a finished setup: prints versions and exits non-zero on any failure. Needs one card in CUDA_VISIBLE_DEVICES.
# The first run compiles gsplat's CUDA kernels; later runs reuse them.
source "$(dirname "$0")/common.sh"
fail=0
ck() {  # name command...
  local name=$1 out; shift
  if out=$("$@" 2>&1); then printf 'ok    %-9s %s\n' "$name" "$(tail -1 <<<"$out")"
  else printf 'FAIL  %-9s %s\n' "$name" "$(tail -1 <<<"$out")"; fail=1; fi
}
commit() { [[ $(git -C "$1" rev-parse HEAD) == "$2" ]] && echo "$2"; }
locked() {  # python lock: every locked package at its locked version
  "$1" - "$2" <<'PY'
import importlib.metadata as m, re, sys
want = dict(re.findall(r"^([A-Za-z0-9._-]+)==(\S+)", open(sys.argv[1]).read(), re.M))
bad = []
for n, v in want.items():
    try: have = m.version(n)
    except m.PackageNotFoundError: have = None
    if have != v: bad.append(f"{n} {have} != {v}")
print(f"{len(want)} packages at their locked versions" if not bad else "; ".join(bad[:5]))
sys.exit(bool(bad))
PY
}
train_gpu() {
  "$TRAIN/bin/python" - <<'PY'
import sys, torch, torchvision, numpy, onnx
x = torch.rand(64, 64, device="cuda")
print(sys.version.split()[0], "torch", torch.__version__, "vision", torchvision.__version__, "numpy", numpy.__version__, "onnx", onnx.__version__,
      "|", torch.cuda.device_count(), "card(s),", torch.cuda.get_device_name(0), f"{(x @ x).sum().item():.0f}")
PY
}
stubs() {  # the driver loads AlpaSim's gRPC stubs from the checkout in its own, newer protobuf
  ALPASIM=$ALPASIM "$TRAIN/bin/python" - <<'PY'
import os, sys, types, google.protobuf
pkg = types.ModuleType("alpasim_grpc")
pkg.__path__ = [os.environ["ALPASIM"] + "/src/grpc/alpasim_grpc"]
sys.modules["alpasim_grpc"] = pkg
from alpasim_grpc.v0 import common_pb2, egodriver_pb2_grpc
print("protobuf", google.protobuf.__version__, "loads", common_pb2.DESCRIPTOR.name)
PY
}
alpasim_gpu() {
  "$ALPASIM/.venv/bin/python" - <<'PY'
import sys, torch, numpy, grpc, warp, utils_rs, alpasim_grpc, alpasim_runtime, alpasim_physics, alpasim_wizard, alpasim_controller, trajdata
torch.rand(8, 8, device="cuda").sum()
print(sys.version.split()[0], "torch", torch.__version__, "numpy", numpy.__version__, "grpcio", grpc.__version__, "warp", warp.__version__)
PY
}
gsplat_gpu() {
  PATH=$ALPASIM/.venv/bin:$PATH "$ALPASIM/.venv/bin/python" - <<'PY'
import gsplat, torch
d = "cuda"
means = torch.tensor([[0.0, 0.0, 1.0]], device=d)
quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=d)
K = torch.tensor([[[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]]], device=d)
image = gsplat.rasterization(means, quats, torch.full((1, 3), 0.1, device=d), torch.ones(1, device=d), torch.ones(1, 3, device=d),
                             torch.eye(4, device=d)[None], K, 16, 16)[0]
assert image.sum() > 0
print("gsplat", gsplat.__version__, "rasterized on the card")
PY
}
scorer() { [[ -f $SCORER/src/eval/src/eval/scenario_evaluator.py ]] && commit "$SCORER" "$SCORER_COMMIT"; }
renderer() {
  [[ $(cat "$NRE_ROOT.pull/DONE") == "$NRE_DIGEST" && -x $NRE_ROOT/app/internal/scripts/pycena/runtime/pycena_nrm_full ]] &&
    echo "$NRE_IMAGE@$NRE_DIGEST"
}

ck uv       uv --version
ck gcc      bash -c 'gcc-11 --version | head -1'
ck nvcc     bash -c 'nvcc --version | grep -o "release [0-9.]*"'
ck driver   nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv,noheader
ck train    train_gpu
ck lock     locked "$TRAIN/bin/python" "$REQ/train.lock"
ck stubs    stubs
ck alpasim  commit "$ALPASIM" "$ALPASIM_COMMIT"
ck venv     alpasim_gpu
ck lock     locked "$ALPASIM/.venv/bin/python" "$REQ/alpasim.lock"
ck gsplat   gsplat_gpu
ck scorer   scorer
ck renderer renderer
exit "$fail"

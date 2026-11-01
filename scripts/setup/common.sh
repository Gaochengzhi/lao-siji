# Sourced by the setup scripts: the pins and the paths under the one root. No proxy, mirror or host is set here;
# the standard variables (UV_INDEX_URL, UV_PYTHON_INSTALL_MIRROR, HTTPS_PROXY, NO_PROXY) pass straight through.
set -euo pipefail
: "${LAOSIJI_DATA:?set LAOSIJI_DATA to the data root}"

REQ=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../requirements" && pwd)
ALPASIM_URL=https://github.com/NVlabs/alpasim
ALPASIM_COMMIT=0bb4c4bfe10951ea5589aa8ea514e422cf3c3506    # branch e2e_challenge
SCORER_COMMIT=1b024f0f065cf96816532a50e71e287bfc27f1f7     # PR 215, the leaderboard's scorer
TRAIN_PYTHON=3.11.16
ALPASIM_PYTHON=3.12.14
RUST_TOOLCHAIN=1.99.0
NRE_IMAGE=nvidia/nre/nre-ga
NRE_DIGEST=sha256:97f43e7130c5636ce3e80ea3184d97f56a87fdd989b05cce42230881dbdea284

TRAIN=$LAOSIJI_DATA/envs/train
ALPASIM=$LAOSIJI_DATA/third_party/alpasim
SCORER=$LAOSIJI_DATA/third_party/scorer
NRE_ROOT=$LAOSIJI_DATA/third_party/nre-rootfs

# Interpreters live under the root too, and only uv's own builds are used, so a venv never leans on a system Python.
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$LAOSIJI_DATA/envs/python} UV_PYTHON_PREFERENCE=only-managed

# Shallow checkout of one AlpaSim commit. LFS objects are upstream's test fixtures and nothing here reads them.
fetch_commit() {  # dest sha
  local dest=$1 sha=$2
  [[ -d $dest/.git && $(git -C "$dest" rev-parse HEAD 2>/dev/null) == "$sha" ]] && return 0
  mkdir -p "$dest"
  git -C "$dest" init -q
  git -C "$dest" remote add origin "$ALPASIM_URL" 2>/dev/null || true
  git -C "$dest" fetch -q --depth 1 origin "$sha"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$dest" checkout -q --detach FETCH_HEAD
  [[ $(git -C "$dest" rev-parse HEAD) == "$sha" ]]
}

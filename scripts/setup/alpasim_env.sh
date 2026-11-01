#!/usr/bin/env bash
# AlpaSim at the pinned commit and its venv: third-party packages from requirements/alpasim.lock, then the workspace members
# the two tracks start as editable installs. Upstream's source is not changed; it has no lock of its own.
source "$(dirname "$0")/common.sh"
fetch_commit "$ALPASIM" "$ALPASIM_COMMIT"

PY=$ALPASIM/.venv/bin/python
uv python install "$ALPASIM_PYTHON"
[[ -x $PY ]] || uv venv --python "$ALPASIM_PYTHON" "$ALPASIM/.venv"

# src/utils_rs is a Rust extension; the toolchain stays inside the venv and is only needed for this build.
export RUSTUP_HOME=${RUSTUP_HOME:-$ALPASIM/.venv/rust/rustup} CARGO_HOME=${CARGO_HOME:-$ALPASIM/.venv/rust/cargo}
export PATH=$CARGO_HOME/bin:$PATH MATURIN_PEP517_ARGS=--locked
[[ -x $CARGO_HOME/bin/cargo ]] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain "$RUST_TOOLCHAIN"

# --no-config: the workspace's own uv settings need upload dates that a mirror may not serve, and the lock replaces them.
uv="uv pip --no-config"
$uv sync --python "$PY" --require-hashes --build-constraints "$REQ/alpasim-build.lock" "$REQ/alpasim.lock"
members=(grpc utils utils_rs runtime eval wizard controller physics plugins trajdata)
$uv install --python "$PY" --no-deps --build-constraints "$REQ/alpasim-build.lock" \
  "${members[@]/#/--editable=$ALPASIM/src/}" --editable="$ALPASIM/plugins/mtgs"
(cd "$ALPASIM/src/grpc" && "$ALPASIM/.venv/bin/compile-protos")
uv pip check --python "$PY"

# The eval video writer looks for ffmpeg on PATH; imageio-ffmpeg ships one.
ln -sf "$("$PY" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$ALPASIM/.venv/bin/ffmpeg"
"$PY" -c 'import torch, gsplat, utils_rs, alpasim_grpc, alpasim_physics; print("torch", torch.__version__, "gsplat", gsplat.__version__)'

#!/usr/bin/env bash
# Rebuild requirements/*.lock from the .in files for Linux x86_64. Pins already in a lock stay unless the .in moves them.
# A lock carries hashes and no index URL, so it installs from any index that serves the same files.
# Usage: scripts/setup/lock.sh [extra uv pip compile arguments, for example -c constraints.txt]
set -euo pipefail
cd "$(dirname "$0")/../../requirements"
args=(--generate-hashes --no-annotate --python-platform x86_64-manylinux_2_35 --custom-compile-command scripts/setup/lock.sh "$@")
uv pip compile -q train.in -o train.lock --python-version 3.11 "${args[@]}"
uv pip compile -q alpasim.in -o alpasim.lock --python-version 3.12 --no-deps "${args[@]}"
uv pip compile -q alpasim-build.in -o alpasim-build.lock --python-version 3.12 "${args[@]}"

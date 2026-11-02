#!/usr/bin/env bash
# Stages 2 to 4 in one command: offline rows, tokens and shipped outputs; their check; the smoke chain on its own root; the full chain with the
# exam reads of the three final seeds. From the repository root, with LAOSIJI_DATA set:
#
#   bash scripts/build.sh WORK [--reuse-tokens] [runner options, e.g. --cpus 120 --retry-failed]
#
# WORK holds the job lists, one log dir per runner (stage2-logs, smoke-logs, chain-logs) and the smoke root (smoke_root). Every step resumes:
# run the same command again after a stop or a fix and done jobs are skipped. Stops at the first step that does not pass.
set -euo pipefail
: "${LAOSIJI_DATA:?set LAOSIJI_DATA}"
(( $# >= 1 )) || { sed -n '2,8p' "$0"; exit 2; }
WORK=$(mkdir -p "$1" && cd "$1" && pwd); shift
OFFLINE=()
if [[ "${1:-}" == "--reuse-tokens" ]]; then OFFLINE=(--reuse-tokens); shift; fi
T=$LAOSIJI_DATA/envs/train/bin/python
export PYTHONPATH=$PWD

echo "== stage 2 $(date '+%F %T')"
$T -m laosiji.chain --offline "${OFFLINE[@]}" > "$WORK/stage2.json"
$T -m laosiji.cluster run "$WORK/stage2.json" --log-dir "$WORK/stage2-logs" "$@"
$T scripts/data/check_stores.py

echo "== smoke $(date '+%F %T')"
$T scripts/smoke_root.py "$WORK/smoke_root"
LAOSIJI_DATA=$WORK/smoke_root $T -m laosiji.chain --smoke > "$WORK/smoke.json"
LAOSIJI_DATA=$WORK/smoke_root $T -m laosiji.cluster run "$WORK/smoke.json" --log-dir "$WORK/smoke-logs" "$@"

echo "== chain $(date '+%F %T')"
$T -m laosiji.chain > "$WORK/chain.json"
$T -m laosiji.cluster run "$WORK/chain.json" --log-dir "$WORK/chain-logs" "$@"
echo "== done $(date '+%F %T')"

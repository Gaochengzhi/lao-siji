#!/usr/bin/env bash
# Stages 2 to 4 in one command: offline rows, tokens and shipped outputs; their check; the smoke chain on its own root; the full chain with the
# exam reads of the three final seeds. From the repository root, with LAOSIJI_DATA set:
#
#   bash scripts/build.sh WORK [--reuse-tokens] [--base NAME|PATH] [--clean-images] [--disk-gates] [--pinka] [runner options, e.g. --cpus 120]
#
# WORK holds the job lists, one log dir per runner (stage2-logs, smoke-logs, chain-logs) and the smoke root (smoke_root). Every step resumes:
# run the same command again after a stop or a fix and done jobs are skipped. Stops at the first step that does not pass.
#
# Build options (before the runner options): --reuse-tokens, --base and --clean-images go to `laosiji.chain --offline` (--base also to the
# smoke and full chain), --disk-gates to the full chain (docs/layout.md, Job chain). --pinka submits each list into a running pinka dispatcher
# and blocks on `pinka wait` instead of running laosiji.cluster (scripts/run_list.sh; docs/cluster.md, Through pinka); the remaining options
# then go to `pinka submit` (e.g. --priority 5).
set -euo pipefail
: "${LAOSIJI_DATA:?set LAOSIJI_DATA}"
(( $# >= 1 )) || { sed -n '2,13p' "$0"; exit 2; }
WORK=$(mkdir -p "$1" && cd "$1" && pwd); shift
OFFLINE=() CHAIN=() SMOKE=() MODE=cluster
while (( $# )); do
  case "$1" in
    --reuse-tokens|--clean-images) OFFLINE+=("$1"); shift ;;
    --base) OFFLINE+=(--base "$2"); CHAIN+=(--base "$2"); SMOKE+=(--base "$2"); shift 2 ;;
    --disk-gates) CHAIN+=(--disk-gates); shift ;;
    --pinka) MODE=pinka; shift ;;
    *) break ;;
  esac
done
T=$LAOSIJI_DATA/envs/train/bin/python
export PYTHONPATH=$PWD
PINKA=${PINKA:-pinka}
PINKA_FLAG=()
if [[ $MODE == pinka ]]; then PINKA_FLAG=(--pinka); fi

# run_list ROOT NAME: run $WORK/NAME.json on data root ROOT, logs in $WORK/NAME-logs (scripts/run_list.sh); extra arguments go to the runner.
run_list() {
  local root=$1 name=$2; shift 2
  T=$T PINKA=$PINKA bash scripts/run_list.sh ${PINKA_FLAG[@]+"${PINKA_FLAG[@]}"} "$root" "$WORK/$name.json" "$WORK/$name-logs" "$@"
}

echo "== stage 2 $(date '+%F %T')"
$T -m laosiji.chain --offline ${OFFLINE[@]+"${OFFLINE[@]}"} > "$WORK/stage2.json"
run_list "$LAOSIJI_DATA" stage2 "$@"
$T scripts/data/check_stores.py

echo "== smoke $(date '+%F %T')"
$T scripts/smoke_root.py "$WORK/smoke_root"
LAOSIJI_DATA=$WORK/smoke_root $T -m laosiji.chain --smoke ${SMOKE[@]+"${SMOKE[@]}"} > "$WORK/smoke.json"
run_list "$WORK/smoke_root" smoke "$@"

echo "== chain $(date '+%F %T')"
$T -m laosiji.chain ${CHAIN[@]+"${CHAIN[@]}"} > "$WORK/chain.json"
run_list "$LAOSIJI_DATA" chain "$@"
echo "== done $(date '+%F %T')"

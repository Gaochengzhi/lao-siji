#!/usr/bin/env bash
# Run one job list (laosiji.chain, scripts/eval/read.py) to its end, through laosiji.cluster or, with --pinka, through a running pinka dispatcher.
#
#   bash scripts/run_list.sh [--pinka] ROOT LIST LOGDIR [runner options]
#
# ROOT is the LAOSIJI_DATA of the jobs. Default: `laosiji.cluster run LIST --log-dir LOGDIR [options]` in the foreground (docs/cluster.md).
# --pinka: the same list, every job given two tries as laosiji.cluster gives it, is written to LIST.pinka.json and queued with
# `pinka submit --list` (pinka >= 0.2.1; jobs named laosiji-<list name>-<job>, logs in LOGDIR/<job>/, name -> id map in
# LIST.pinka.ids.json, options go to `pinka submit`), then `pinka wait` blocks until every job has ended. Its jobs share the dispatcher's cards
# with whatever else it runs. Rerunning resubmits only what is not queued, running or done with the same command. Exit 0 if all are done.
# Environment: PINKA (command, default pinka), PINKA_HOME (its state dir), PINKA_POLL (seconds between pinka wait checks, default 30), T (Python for laosiji.cluster, default the root's train env).
set -euo pipefail
MODE=cluster
if [[ "${1:-}" == "--pinka" ]]; then MODE=pinka; shift; fi
(( $# >= 3 )) || { sed -n '2,12p' "$0"; exit 2; }
ROOT=$1 LIST=$2 LOGDIR=$3; shift 3
T=${T:-$ROOT/envs/train/bin/python}
PINKA=${PINKA:-pinka}

if [[ $MODE == cluster ]]; then
  LAOSIJI_DATA=$ROOT exec "$T" -m laosiji.cluster run "$LIST" --log-dir "$LOGDIR" "$@"
fi
help=$($PINKA submit --help 2>/dev/null || true)          # not piped into grep -q: with pipefail, an early exit of grep fails the pipe
[[ $help == *--list* ]] || { echo "pinka >= 0.2.1 needed (pip install 'pinka>=0.2.1'), or set PINKA"; exit 1; }
$PINKA status > /dev/null || { echo "no pinka dispatcher has run on this state dir: start one (pinka daemon)"; exit 1; }
base=${LIST%.json}
python3 -c 'import json, sys; j = json.load(open(sys.argv[1])); [x.setdefault("tries", 2) for x in j]; json.dump(j, open(sys.argv[2], "w"), indent=1)' \
  "$LIST" "$base.pinka.json"
LAOSIJI_DATA=$ROOT $PINKA submit --list "$base.pinka.json" --prefix "laosiji-$(basename "$base")-" --log-dir "$LOGDIR" "$@"
if ! $PINKA wait --ids-file "$base.pinka.ids.json" --poll "${PINKA_POLL:-30}" > "$base.pinka.wait"; then
  echo "not done (id state):"; grep -v ' done$' "$base.pinka.wait"; exit 1
fi
echo "$(wc -l < "$base.pinka.wait" | tr -d ' ') jobs done; logs in $LOGDIR/<job>/"

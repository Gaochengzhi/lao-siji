#!/usr/bin/env bash
# The scorer: source only, third_party/scorer at its pinned commit. It runs in the AlpaSim venv with PYTHONPATH=$SCORER/src/eval/src.
source "$(dirname "$0")/common.sh"
fetch_commit "$SCORER" "$SCORER_COMMIT"
PYTHONPATH=$SCORER/src/eval/src "$ALPASIM/.venv/bin/python" -c 'import eval.scenario_evaluator as e; print(e.__file__)'

#!/usr/bin/env bash
# Progress of a tier and the end of its latest log.
#   scripts/status.sh configs/A_main_znorm.yaml
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=$PWD
WHAT=${1:?usage: scripts/status.sh <config.yaml>}
if [ -f "$WHAT" ]; then python -m experiments.engine.status "$WHAT"; NAME=kad_$(basename "$WHAT" .yaml); else NAME=kad_D_$WHAT; fi
LAST=$(ls -t logs/${NAME}_*.log 2>/dev/null | head -1 || true)
if [ -n "$LAST" ]; then echo; echo "== $LAST"; tail -5 "$LAST"; fi
echo; echo "my CPU use now: $(ps -u "$USER" -o pcpu= | awk '{s+=$1} END {printf "%.0f%%", s}') (2000% = 20 cores)"

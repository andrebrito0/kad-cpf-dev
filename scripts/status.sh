#!/usr/bin/env bash
# Progress of a tier and the end of its latest log.
#   scripts/status.sh configs/A_main_znorm.yaml
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=$PWD
WHAT=${1:?usage: scripts/status.sh <config.yaml>}
case "$WHAT" in
  s1-diff)       NAME=kad_S1_diff ;;
  s1-resume)     NAME=kad_S1_resume ;;
  scenarios-*)   NAME=kad_D_${WHAT//-/_} ;;
  *)             python -m experiments.engine.status "$WHAT"; NAME=kad_$(basename "$WHAT" .yaml) ;;
esac
LAST=$(ls -t logs/${NAME}_*.log 2>/dev/null | head -1 || true)
if [ -n "$LAST" ]; then echo; echo "== $LAST"; tail -5 "$LAST"; fi
echo; echo "my CPU use now: $(ps -u "$USER" -o pcpu= | awk '{s+=$1} END {printf "%.0f%%", s}') (2000% = 20 cores)"

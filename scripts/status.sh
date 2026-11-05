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
echo; echo "my live CPU (5 s sample): $(LC_ALL=C top -b -n 2 -d 5 -u "$USER" | awk '/^top -/{n++} n==2 && $1 ~ /^[0-9]+$/ {s+=$9} END {printf "%.0f%%", s}') (2000% = 20 cores)"

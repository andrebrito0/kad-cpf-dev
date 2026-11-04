#!/usr/bin/env bash
# Start one tier in a detached tmux session, niced, within the per-user core limit.
#   scripts/launch.sh configs/A_main_znorm.yaml [n_jobs]
#   scripts/launch.sh scenarios-znorm [n_jobs]      # tier D, after tier A
#   scripts/launch.sh scenarios-raw   [n_jobs]      # raw scenarios, after tier C
#   scripts/launch.sh s1-diff   [n_jobs]            # gate 2b: engine vs benchmark.py (raw, B variants, adjusted data)
#   scripts/launch.sh s1-resume [n_jobs]            # gate 2c: kill-and-resume gives identical results
set -euo pipefail
cd "$(dirname "$0")/.."
WHAT=${1:?usage: scripts/launch.sh <config.yaml | scenarios-znorm | scenarios-raw | s1-diff | s1-resume> [n_jobs]}
N=${2:-20}
MAX=${KAD_MAX_CORES:-20}

if (( N > MAX )); then echo "n_jobs $N exceeds the per-user limit KAD_MAX_CORES=$MAX"; exit 1; fi
if pgrep -u "$USER" -f "experiments\.(engine\.run|scenarios\.run_all)" >/dev/null; then
  echo "A run is already active (one tier at a time: they share the $MAX cores):"
  pgrep -u "$USER" -af "experiments\.(engine\.run|scenarios\.run_all)" | head -3
  exit 1
fi

case "$WHAT" in
  scenarios-znorm)
    CMD="python -m experiments.scenarios.run_all --scope runs/A_main_znorm/test_spike_mag6 --sample test --norm znorm --n-jobs $N --out runs/D_scenarios_znorm"
    NAME=kad_D_scenarios_znorm ;;
  s1-diff)
    CMD="python -m experiments.engine.differential --n-jobs $N"
    NAME=kad_S1_diff ;;
  s1-resume)
    CMD="python -m experiments.engine.resume_test --n-jobs $N"
    NAME=kad_S1_resume ;;
  scenarios-raw)
    CMD="python -m experiments.scenarios.run_all --scope runs/C_raw/test_spike_mag6_raw --sample test --norm raw --n-jobs $N --out runs/D_scenarios_raw"
    NAME=kad_D_scenarios_raw ;;
  *)
    [ -f "$WHAT" ] || { echo "no such config: $WHAT"; exit 1; }
    CMD="python -m experiments.engine.run $WHAT --n-jobs $N"
    NAME=kad_$(basename "$WHAT" .yaml) ;;
esac

mkdir -p logs
LOG=logs/${NAME}_$(date +%Y%m%d_%H%M%S).log
ENV="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MPLBACKEND=Agg PYTHONPATH=$PWD"
if command -v tmux >/dev/null 2>&1; then
  tmux new-session -d -s "$NAME" "$ENV; source .venv/bin/activate; nice -n 10 $CMD 2>&1 | tee $LOG"
  echo "started: tmux session $NAME"
  echo "  log      : $LOG"
  echo "  watch    : tmux attach -t $NAME   (leave with Ctrl+B, then D)"
  echo "  stop     : tmux attach -t $NAME, then Ctrl+C"
else
  # no tmux (e.g. turing): detached process group that survives logout
  SETSID=$(command -v setsid || true)
  $SETSID nohup bash -c "$ENV; source .venv/bin/activate; exec nice -n 10 $CMD" > "$LOG" 2>&1 < /dev/null &
  PID=$!
  echo "$PID" > "logs/${NAME}.pid"
  echo "started: background process $PID (no tmux; survives logout)"
  echo "  log      : $LOG"
  echo "  watch    : tail -f $LOG   (Ctrl+C stops watching, not the run)"
  echo "  stop     : kill -- -\$(cat logs/${NAME}.pid)   (whole process group, workers included)"
fi
echo "  progress : scripts/status.sh $WHAT"

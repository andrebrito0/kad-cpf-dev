#!/usr/bin/env bash
# One-time setup on turing: Python environment, data checks, gate 1.
#   scripts/setup_turing.sh                         # environment + tests
#   scripts/setup_turing.sh ~/UCRArchive_2018.zip   # also unzip the archive into data/ (asks for its password)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3.12}
command -v "$PY" >/dev/null 2>&1 || PY=python3
ver=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
case "$ver" in
  3.10|3.11|3.12) ;;
  *) echo "Python $ver found; numpy 1.26.4 needs 3.10-3.12 (the results were made with 3.12)."
     echo "Point PYTHON at a 3.12 interpreter, e.g. PYTHON=~/miniconda3/envs/kad/bin/python $0"; exit 1 ;;
esac

[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

if [ $# -ge 1 ]; then
  unzip -q -n "$1" -d data/
fi
if [ -d data/UCRArchive_2018 ]; then
  python -m data.prepare_ucr
else
  echo "No data yet: unzip UCRArchive_2018.zip into data/ and run  python -m data.prepare_ucr"
fi

export NUMBA_NUM_THREADS=1
python -m kad.kad
pytest -m "not data"
echo
echo "Gate 1 passed. Next: scripts/launch.sh configs/S0_gate.yaml, then  pytest -m data"

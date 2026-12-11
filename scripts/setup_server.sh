#!/usr/bin/env bash
# One-time setup on a Linux server: Python environment, data checks, gate 1.
#   scripts/setup_server.sh                         # environment + tests
#   scripts/setup_server.sh ~/UCRArchive_2018.zip   # also unzip the archive into data/ (asks for its password)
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

if [ ! -x .venv/bin/python ]; then
  rm -rf .venv
  if ! "$PY" -m venv .venv 2>/dev/null; then
    # no ensurepip (Ubuntu without python3.x-venv, no admin): venv without pip, then pip from PyPI
    rm -rf .venv
    echo "python -m venv unavailable; creating the venv without pip and bootstrapping pip from PyPI"
    "$PY" -m venv --without-pip .venv
    if ! { curl -sSL --max-time 60 https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py && .venv/bin/python /tmp/get-pip.py; }; then
      URL=$(curl -s https://pypi.org/pypi/pip/json | .venv/bin/python -c \
        "import sys,json; print([u['url'] for u in json.load(sys.stdin)['urls'] if u['url'].endswith('.whl')][0])")
      F=/tmp/$(basename "$URL")
      curl -sSL -o "$F" "$URL"
      .venv/bin/python "$F/pip" install --no-index "$F"
    fi
  fi
fi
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

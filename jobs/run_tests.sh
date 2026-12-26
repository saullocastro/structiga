#!/bin/bash
# All checks, see run_tests.py. Options go to pytest, for example --durations=10.
cd "$(dirname "$0")/.." && P=${PYTHON:-$HOME/miniconda3/envs/structcad/bin/python}; [ -n "$PYTHON" ] || [ -x "$P" ] || P=python3; exec "$P" jobs/run_tests.py "$@"

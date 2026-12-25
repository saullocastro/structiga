#!/bin/bash
# All checks, see run_tests.py. Options go to pytest, for example --durations=10.
cd "$(dirname "$0")/.." && exec "${PYTHON:-$HOME/miniconda3/envs/structcad/bin/python}" jobs/run_tests.py "$@"

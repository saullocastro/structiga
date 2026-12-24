#!/bin/bash
# all checks in three groups side by side; the exit code is 1 if one fails
cd "$(dirname "$0")/.." || exit 1
P=${PYTHON:-~/miniconda3/envs/structcad/bin/python}; F='^E  |passed|failed|^FAILED|^ERROR'; pids=(); T=$(mktemp -d)
run() { timeout 280 $P -m pytest -q "$@" > "$T/$n" 2>&1; r=$?; grep -E "$F" "$T/$n" | cut -c1-220 | head -40; return $r; }
n=1; run tests/test_nonlinear.py -k "annular or hemisphere or roll" & pids+=($!)
n=2; run tests/test_nonlinear.py -k "not (annular or hemisphere or roll)" & pids+=($!)
n=3; run tests --ignore=tests/test_nonlinear.py & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done; rm -r "$T"; exit $bad

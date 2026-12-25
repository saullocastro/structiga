#!/bin/bash
# all checks in three groups side by side; the exit code is 1 if one fails
cd "$(dirname "$0")/.." || exit 1
P=${PYTHON:-~/miniconda3/envs/structcad/bin/python}; F='^E  |passed|failed|^FAILED|^ERROR'; pids=(); T=$(mktemp -d)
run() { timeout 280 $P -m pytest -q "$@" > "$T/$n" 2>&1; r=$?; grep -E "$F" "$T/$n" | cut -c1-220 | head -40; return $r; }
long="tests/test_nonlinear.py tests/test_structure_nonlinear.py tests/test_structure_gradients.py tests/test_shear.py tests/test_shear_gradients.py tests/test_trimmed_gradients.py"
n=1; run tests/test_structure_nonlinear.py tests/test_shear.py tests/test_shear_gradients.py & pids+=($!)
n=2; run tests/test_nonlinear.py tests/test_structure_gradients.py tests/test_trimmed_gradients.py -k "not wing" & pids+=($!)
n=3; { run tests $(printf -- '--ignore=%s ' $long); a=$?; run tests/test_trimmed_gradients.py -k wing && [ $a = 0 ]; } & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done; rm -r "$T"; exit $bad

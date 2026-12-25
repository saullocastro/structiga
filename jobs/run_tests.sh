#!/bin/bash
# all checks in three groups of about the same time side by side (their files share nothing); the exit code is 1 if one fails
cd "$(dirname "$0")/.." || exit 1
P=${PYTHON:-~/miniconda3/envs/structcad/bin/python}; F='^E  |passed|failed|^FAILED|^ERROR'; pids=(); T=$(mktemp -d)
run() { timeout 280 $P -m pytest -q "$@" > "$T/$n" 2>&1; r=$?; grep -E "$F" "$T/$n" | cut -c1-220 | head -40; return $r; }
g=tests/test_trimmed_gradients.py; long="tests/test_nonlinear.py tests/test_structure_nonlinear.py tests/test_structure_gradients.py tests/test_shear.py tests/test_shear_gradients.py tests/test_contact.py $g"
post="tests/test_postbuckling.py tests/test_imperfect.py tests/test_thermal_relief.py"
n=1; run $long -k "not test_trimmed_gradients or (coarse and xs) or interlaminar" & pids+=($!)
n=2; { run $g -k "wing and not coarse"; a=$?; run $post && [ $a = 0 ]; } & pids+=($!)
n=3; { run tests $(printf -- '--ignore=%s ' $long $post); a=$?; run $g -k "not wing and not (coarse and xs) and not interlaminar" && [ $a = 0 ]; } & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done; rm -r "$T"; exit $bad

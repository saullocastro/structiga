#!/bin/bash
# All checks, three processes side by side. The parts below share nothing and wait in one queue, the longest first; the exit code is 1 if one fails.
# Every test runs once: `rest` takes the files that are not named, and a long test that has its own part is left out of the others by the same words.
# Options go to pytest, for example --durations=10.
cd "$(dirname "$0")/.." || exit 1
export P=${PYTHON:-~/miniconda3/envs/structcad/bin/python} T=$(mktemp -d) MORE="$*"
part() {
    n=$(printf %s "$1" | md5sum | cut -c1-8); eval "timeout 280 $P -m pytest -q $1 $MORE" > "$T/$n" 2>&1; r=$?
    echo "$(tail -1 "$T/$n"): $1" | cut -c1-220
    [ $r = 0 ] || { touch "$T/failed"; grep -E '^E  |^FAILED|^ERROR' "$T/$n" | cut -c1-220 | head -40; }
    [ -z "$MORE" ] || grep -E '^[0-9.]+s ' "$T/$n"
}
export -f part
g=tests/test_trimmed_gradients.py; c=tests/test_contact.py
named="$g $c tests/test_nonlinear.py tests/test_postbuckling.py tests/test_imperfect.py tests/test_structure_gradients.py tests/test_shear_gradients.py tests/test_structure_nonlinear.py"
long=(wing-values5 wing-values6 test_nonlinear_wing shear-values4 curved-values3 high_order)
{
    for k in "${long[@]}"; do echo "$g -k $k"; done
    for k in thin shear; do echo "$c -k 'gradients_of_the_analysis and $k'"; done
    echo "$g -k 'not ($(printf '%s or ' "${long[@]}" | sed 's/ or $//'))'"
    echo "tests/test_nonlinear.py"
    echo "tests/test_postbuckling.py tests/test_imperfect.py"
    echo "tests/test_structure_gradients.py tests/test_shear_gradients.py"
    echo "tests/test_structure_nonlinear.py $c -k 'not gradients_of_the_analysis'"
    echo "tests $(printf -- '--ignore=%s ' $named)"               # rest
} | xargs -P 3 -d '\n' -n 1 bash -c 'part "$0"'
[ -e "$T/failed" ]; bad=$?; rm -r "$T"; exit $((1 - bad))

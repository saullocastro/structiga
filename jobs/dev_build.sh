#!/bin/bash
# Quick development build with GCC or Clang: the extension in place, one object per source, only what changed. CXX: compiler, PYTHON: interpreter with pybind11, DEFS: more options of the compiler
G=${CXX:-/opt/rh/devtoolset-11/root/usr/bin/g++}; P=${PYTHON:-$HOME/miniconda3/envs/structcad/bin/python}; [ -n "$CXX" ] || [ -x "$G" ] || G=g++; [ -n "$PYTHON" ] || [ -x "$P" ] || P=python3
R=$(cd "$(dirname "$0")/.." && pwd)
O=$R/build/obj; mkdir -p "$O"; cd "$R/src" || exit 1
INC="$($P -m pybind11 --includes)"
for f in *.cpp; do
  o=$O/${f%.cpp}.o
  if [ ! -f "$o" ] || [ -n "$(find . -maxdepth 1 \( -name "$f" -o -name '*.hpp' \) -newer "$o")" ]; then
    ( rm -f "$o"; $G -std=gnu++17 -O3 -Wall -pthread -fPIC -fvisibility=hidden $DEFS $INC -c "$f" -o "$o" ) &
    while [ "$(jobs -rp | wc -l)" -ge 3 ]; do sleep 0.1; done
  fi
done; wait
for f in *.cpp; do [ -f "$O/${f%.cpp}.o" ] || { echo "FAILED $f"; exit 1; }; done
$G -shared -pthread -static-libstdc++ -static-libgcc "$O"/*.o -o "../python/structiga/_core$($P -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")" && echo built

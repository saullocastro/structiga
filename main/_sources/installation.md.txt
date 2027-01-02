# Installation

Not on PyPI yet: the first release is planned for January 2027. Until then the commands with `pip install structiga` do not work; install the development version, which needs a compiler (below): `pip install git+https://github.com/saullocastro/structiga`, and for structures from CAD shapes structCAD from `git+https://github.com/saullocastro/structCAD`. Install structCAD first if you want `[cad]` or `[test]`: pip does not find it by its name yet.

structiga needs Python 3.10 or later. NumPy 1.21, SciPy 1.8 and [structsolve](https://github.com/saullocastro/structsolve) 0.14 or later are installed with it:

```
pip install structiga
```

There are wheels for Linux (x86_64 and ARM, glibc 2.28 or newer), macOS (Intel and ARM) and Windows (x86_64). The kernel chooses the instructions of the processor when it is loaded; none newer than SSE2 is required. From the sources, `pip install .` builds the kernel and needs a C++17 compiler: GCC 9 or later, Clang, or on Windows the toolset ClangCL of Visual Studio. The environment variable `CXX` selects it. On Linux with a glibc older than 2.28 add `--only-binary=numpy,scipy`: the newest NumPy and SciPy have no wheels there, and pip then takes the last ones that do.

[structCAD](https://github.com/saullocastro/structCAD) makes the geometry; its first release, 0.1.0, is the oldest that fits. It is needed only for
{meth}`structiga.Structure.from_shape`, {meth}`structiga.Patch.from_face` and {meth}`structiga.Patch.to_structcad`; without it, patches come from arrays and all analyses work:

```
pip install "structiga[cad]"
```

A first check: this prints 0.0189, the deflection of the end of a steel strip. Beam theory gives {math}`F L^3 / (3 E I) = 0.0190`; the clamp also holds the width of the strip, which makes it 0.6 % stiffer.

```python
import structiga as si

strip = si.Patch([[(0, 0, 0), (0, 0.05, 0)], [(1, 0, 0), (1, 0.05, 0)]], degree=1).refine(degree=3, elements=(20, 2))
shell = si.Shell(strip, si.isotropic(E=210e9, nu=0.3, h=0.01, rho=7850))
shell.clamp("u0")
shell.add_edge_force("u1", (0, 0, 1000))                     # force per length: 50 N in all
d = shell.static().d
print(shell.displacement(d, (1, 0.5))[0, 2].round(4))      # one row for each point
```

For development, `jobs/dev_build.sh` builds the extension in place, `jobs/run_tests.sh`
runs all tests (`CXX` and `PYTHON` select compiler and interpreter), `make -C doc check` checks the docstrings and runs their examples, and `make -C doc html` builds these pages.

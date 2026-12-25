# Installation

structiga needs Python 3.9 or later, NumPy and SciPy, and a C++17 compiler to build its kernel:

```
pip install .
```

The analyses use [structsolve](https://github.com/saullocastro/structsolve). [structCAD](https://github.com/saullocastro/structCAD) is needed only for
{meth}`structiga.Structure.from_shape`, {meth}`structiga.Patch.from_face` and {meth}`structiga.Patch.to_structcad`. Without them, matrices, forces and their derivatives are still available.

For development, `jobs/dev_build.sh` builds the extension in place (`CXX` and `PYTHON` select compiler and interpreter), `jobs/run_tests.sh`
runs all tests, `make -C doc check` checks the docstrings and runs their examples, and `make -C doc html` builds these pages.

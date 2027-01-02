# structiga

Isogeometric shell analysis for structural design: the spline surfaces of the CAD model are the finite elements, and the
control points are the unknowns. Geometry comes from [structCAD](https://github.com/saullocastro/structCAD) or from plain
arrays; nonlinear paths and some eigenvalues are solved by [structsolve](https://github.com/saullocastro/structsolve).

- linear static, linear buckling, natural frequency and geometrically nonlinear static analyses, with large displacements and rotations
- exact gradients (of the discrete equations, not differences) of the stiffness, mass and geometric stiffness matrices, of the internal forces and of the results, with respect to
  control points and to the design parameters of the CAD model
- thin shells and shells with transverse shear for thick laminates and sandwiches, free of shear locking
- stresses, limit loads and the strength of laminates (Tsai-Wu, Tsai-Hill, Hashin, largest stress and strain): reserve factors, first ply failure on nonlinear paths, one bound for all plies and points, zones and means where stresses have no limit, with gradients as well
- stability under forces that turn with the shell: flutter and divergence, with damping
- response in time with large displacements, with a scheme that damps fast vibrations or, without contact, with one that conserves momentum and energy; harmonic and random vibration of loaded shells; flutter of panels in supersonic flow; pressures and forces from measurements or from another mesh; all with gradients
- post-buckling: imperfections, limit and branch points told apart, branches, Koiter's coefficients with several modes, load-carrying capacity against the size of an imperfection, with derivatives (not of Koiter's coefficients)
- laminates whose fibre angles and thicknesses vary over the shell, as fields with control values: all analyses, stresses between the plies, contact, and gradients for a thousand values in the time of ten; thickness and curvature of steered tows
- local refinement at holes, joints, supports or anywhere else without a change of the geometry, error estimates for displacements, buckling loads, frequencies and the failure index, and refinement to a tolerance
- frequencies and buckling about loaded states, temperatures, inertia relief
- contact with rigid bodies, between shells and of a shell with itself, with large sliding and friction, with rigid bodies that move on a given way or fly freely (forming, indentation, impact), an estimate of the error of narrow contacts, and gradients through the whole path of the loads
- structures of several patches with different meshes: folded plates, boxes, stiffened panels
- shells directly from the faces of a CAD shape of structCAD, with holes and trimmed faces, joined at their common edges; gradients also for holes, ribs and stiffeners that move over the faces

Not contained: solid and beam elements, plasticity and damage (materials are linear elastic, strength ends at the first failure of a ply), contact with deformable solids, and a user interface: models are Python scripts.

## Install

Not on PyPI yet: the first release is planned for January 2027. Until then the commands with `pip install structiga` do not work; install the development version, which needs a compiler (below): `pip install git+https://github.com/saullocastro/structiga`, and for structures from CAD shapes structCAD from `git+https://github.com/saullocastro/structCAD`. Install structCAD first if you want `[cad]` or `[test]`: pip does not find it by its name yet.

```
python -m pip install "structiga[cad]"
```

This brings structCAD for structures from CAD shapes; `structiga` alone is enough for geometry from arrays. Python 3.10 or newer; wheels exist for Linux (x86_64 and ARM, glibc 2.28
or newer), macOS (Intel and ARM) and Windows (x86_64). NumPy, SciPy and structsolve are installed with it.

## Example

```python
import structiga as si

plate = si.Patch([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], degree=1)   # or si.Patch.from_face(face of structCAD)
shell = si.Shell(plate.refine(degree=3, elements=8), si.isotropic(E=70e9, nu=0.3, h=0.01, rho=2700))
shell.clamp("u0")
shell.add_edge_force("u1", (0, 0, 100))

d = shell.static().d                               # displacements of the control points
print(shell.displacement(d, (1, 0.5)), shell.frequencies(3).values)
path = shell.nonlinear(initialInc=0.25)            # large displacements and rotations
g = shell.frequencies(3).gradient(0)               # g.P: all control points; g.parameters: CAD parameters
```

A CAD shape becomes a structure in one call:

```python
import structcad as sc

m = sc.Model(x=0.4, r=0.05, t=0.002)
skin = (m.rect(1, 0.5) - m.disk(m["r"], (m["x"], 0.25, 0))).tag("skin")
blade = m.line((0, 0.1, 0), (1, 0.1, 0)).extrude((0, 0, 0.03)).tag("blade")
panel = si.Structure.from_shape(m.fragment([skin, blade]), {"skin": si.isotropic(70e9, 0.3, si.cad.value(m, m["t"]), 2700), "blade": si.isotropic(70e9, 0.3, 0.003, 2700)}, size=0.05)
panel.clamp(lambda e: abs(e.midpoint[0]) < 1e-9)
panel.add_edge_force(lambda e: abs(e.midpoint[0] - 1) < 1e-9, (-1e4, 0, 0))
print(panel.buckling(1).gradient(0).parameters)    # {'x': ..., 'r': ..., 't': ...}
```

## Documentation

https://saullocastro.github.io/structiga/ leads to the latest release. Every release keeps its own pages, and the development version has
https://saullocastro.github.io/structiga/main/, built after every push. The menu at the top of the pages changes the version (`doc/deploy.py`).

## State

All of the above works and is tested; the page [What works with what](https://saullocastro.github.io/structiga/main/supported.html) has the tables of analyses, loads and refusals. The package is young: the interface may still change before version 1.0, and `CHANGELOG.md` says so when it does. The comparisons with closed solutions and published values, also those that differ, are on the page [Verification](https://saullocastro.github.io/structiga/main/verification.html). The design is in `docs/DESIGN.md`.

## Build from the source

For the development version or a system without a wheel, with a compiler for C++17 (GCC 9 or later, Clang; on Windows set `CMAKE_GENERATOR_TOOLSET=ClangCL` first). The build takes some minutes. The tests need structCAD, see above. On Linux with a glibc older than 2.28 add `--only-binary=numpy,scipy`, since the newest NumPy and SciPy have no wheels there and pip would try to compile them:

```
git clone https://github.com/saullocastro/structiga && cd structiga
python -m pip install ".[test]"
python -m pytest tests
```

For development: `jobs/dev_build.sh` (in place), `jobs/run_tests.sh`, `make -C doc html`. How a release is made: `docs/RELEASE.md`.

## Authors

| Author | Contribution |
|---|---|
| Claude (Anthropic) | methodology, implementation |
| Saullo G. P. Castro (Delft University of Technology) | conceptualisation, requirements definition |

To cite structiga, use `CITATION.cff`.

Licence: BSD-3-Clause, see `LICENSE`; `licenses/` has the texts for pybind11 and the C++ runtime inside the wheels.

# structiga

Isogeometric shell analysis for structural design: the spline surfaces of the CAD model are the finite elements, and the
control points are the unknowns. Geometry comes from [structCAD](https://github.com/saullocastro/structCAD) or from plain
arrays, solutions from [structsolve](https://github.com/saullocastro/structsolve).

- linear static, linear buckling, natural frequency and geometrically nonlinear static analyses, with large displacements and rotations
- exact gradients of the stiffness, mass and geometric stiffness matrices, of the internal forces and of the results, with respect to
  control points and to the design parameters of the CAD model
- thin shells and shells with transverse shear for thick laminates and sandwiches, free of shear locking
- stresses, failure indices and limit loads, with gradients as well
- structures of several patches with different meshes: folded plates, boxes, stiffened panels

## Example

```python
import structiga as si

plate = si.Patch(1, 1, [0, 0, 1, 1], [0, 0, 1, 1], [[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]])   # or si.Patch.from_face(face of structCAD)
shell = si.Shell(plate.refine(degree=(3, 3), elements=(8, 8)), si.isotropic(E=70e9, nu=0.3, h=0.01, rho=2700))
shell.clamp("u0")
shell.add_edge_force("u1", (0, 0, 100))

d = shell.static().d                               # displacements of the control points
print(shell.displacement(d, (1, 0.5)), shell.frequencies(3).values)
path = shell.nonlinear(initialInc=0.25)            # large displacements and rotations
g = shell.frequencies(3).gradient(0)               # g.P: all control points; g.parameters: CAD parameters
```

## State

Working for untrimmed patches: Kirchhoff-Love and shear deformable shells with laminates, joints of any angle between two or more patches, all analyses above with gradients. Not yet: trimmed patches. The plan is in `docs/DESIGN.md`, the theory, the verification and the worked examples are in `doc/`.

## Build and test

`pip install .` builds the C++17 kernel with CMake. For development: `jobs/dev_build.sh` (in place), `jobs/run_tests.sh`, `make -C doc html`.

Licence: BSD-3-Clause.

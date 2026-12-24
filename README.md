# structiga

Isogeometric shell analysis for structural design: the spline surfaces of the CAD model are the finite elements, and the
control points are the unknowns. Geometry comes from [structCAD](https://github.com/saullocastro/structCAD) or from plain
arrays, solutions from [structsolve](https://github.com/saullocastro/structsolve).

- linear static, linear buckling, natural frequency and geometrically nonlinear static analyses, with large displacements and rotations
- exact gradients of the stiffness, mass and geometric stiffness matrices, of the internal forces and of the results, with respect to
  control points and to the design parameters of the CAD model

Under development. The plan and the theory are in `docs/DESIGN.md`. Licence: BSD-3-Clause.

# Geometry: patches, refinement and parameters

## One surface for design and analysis

A {class}`~structiga.Patch` is an untrimmed NURBS surface: degrees, knots, control points and weights. The weights make circles, cylinders,
cones and spheres exact, so a coarse model of a cylinder is still a cylinder. The knots divide the patch into elements.

The number of elements that describes a shape is usually too small for its deflections. {meth}`~structiga.Patch.refine` raises the degree and
inserts knots; the surface does not change, only the number of functions grows. For the shell, degrees 3 and 4 with equal divisions are good
choices. The degree 2 converges slowly, because the second derivatives in the bending strains are then discontinuous between elements and, in thin
shells, the membrane strains lock.

Refinement is a linear map of the homogeneous control points, kept as the sparse matrix `T` of the refined patch. This has a consequence for
design: a gradient computed on the fine patch can be brought back exactly to the few control points of the design model with
{meth}`~structiga.Patch.pull_back`.

## From structCAD

{meth}`~structiga.Patch.from_face` turns a face with four edges into a patch. The control points then depend on the design parameters of the CAD
model, and the patch carries their derivatives `dP` and `dw` through every refinement. The weights change only when the opening angle of an
arc changes.

What cannot be represented exactly is refused with the reason: trimmed faces, holes, faces with poles or with fewer than four edges, and
spline faces whose derivatives structCAD does not give. A complete cylinder has two faces in structCAD, and each is one patch. Coupling several patches is not
available yet.

## Continuity

The shell element needs continuous tangent planes. Inside a patch this means knots of multiplicity {math}`p - 1` at most, and
{class}`~structiga.Shell` refuses others. Between patches it is the task of a coupling, which is the next step of the plan.

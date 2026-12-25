# Geometry: patches, refinement and parameters

## One surface for design and analysis

A {class}`~structiga.Patch` is a NURBS surface: degrees, knots, control points and weights. The weights make circles, cylinders,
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

A single patch must be a whole NURBS surface; trimmed faces and faces with poles are refused with the reason. {meth}`structiga.Structure.from_shape` takes them, see below. A complete cylinder has two faces in structCAD, and each is one patch; [joints](structures.md) connect them.

## Trimmed faces

A face with a hole or an oblique end is a part of a larger patch, bounded by curves in its {math}`(u, v)` plane. The functions and the elements stay those of the whole patch. Only the integration changes:

- whole elements keep their Gauss points,
- cut elements get points and weights inside the outline, from structCAD, exact for polynomials of the degree {math}`4p - 2` in {math}`u` and {math}`v`,
- elements outside the outline are skipped.

The outline need not follow any knot line, so holes of any shape need no special mesh. The edges on the outline are no longer rows of control points. Supports, loads and joints on them are integrals along the curve.

Elements of which only a sliver is inside would spoil the equations. {func}`structiga.supports.condition` explains the remedy, and [Verification](verification.md) shows its effect.

## Continuity

The shell element needs continuous tangent planes. Inside a patch this means knots of multiplicity {math}`p - 1` at most, and
{class}`~structiga.Shell` refuses others. Between patches, [joints](structures.md) keep the angle.

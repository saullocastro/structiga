# The shell

## Why no rotations

In a thin shell, straight normals stay straight and normal to the deformed surface (Kirchhoff and Love). The position of the
mid-surface then determines everything, and the displacements of the control points are the only unknowns. The bending strain needs second
derivatives of the displacements, which finite elements with continuous but kinked functions do not have; splines do. For large rotations this
is a great simplification: a rotation is contained in the deformed base vectors, so there is no rotation vector to parametrise or to update.

The formulation is given in the Notes of {class}`~structiga.Shell`. In short: half the change of the first fundamental form is the membrane strain, the change of
the second one is the bending strain, both are exact and vanish for every rigid motion, and the material law links them to the resultants through
{math}`A`, {math}`B`, {math}`D`.

## Conventions

- The normal is {math}`X_{,u} \times X_{,v}`. It fixes the sign of a pressure, the order of the plies and the sign of the moments: a positive moment stretches the
  side to which the normal points.
- The material direction 1 is the direction of increasing {math}`u`, or the projection of a given vector, turned by a given angle about the normal.
- Edges are called `u0`, `u1`, `v0`, `v1`, after the parameter that is constant on them and its first or last value.
- Unknowns are ordered x, y, z of the control point `i * nv + j`. Matrices are returned for all unknowns; the supports enter through
  {attr}`~structiga.Shell.reduction`.

## Supports

Control points on an edge are the only ones that move it, so {meth}`~structiga.Shell.fix` on an edge holds the whole edge. Rotations are held by the
second row of control points: {meth}`~structiga.Shell.clamp` and {meth}`~structiga.Shell.symmetry` explain how and what is exact. All supports are linear
constraints that are eliminated, not penalised, so they do not harm the conditioning, and {meth}`~structiga.Shell.constrain` accepts any other.

## Limits

- thin shells: no transverse shear strains. For a plate, the error of a frequency is of the order of {math}`(h/L)^2`, with {math}`L` the half wave length, and larger
  for laminates that are soft in shear;
- small strains with arbitrary rotations, because {math}`A, B, D` are constant between Green strains and second Piola-Kirchhoff resultants;
- full integration with {math}`p + 1` points per direction: no spurious modes, but membrane locking for low degrees and coarse meshes.

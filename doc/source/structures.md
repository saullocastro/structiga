# Structures of several patches

A {class}`~structiga.Structure` joins several shells along curves. It has the same analyses, results and gradients as one shell, and each shell keeps its own
mesh, section, loads and supports:

```python
panel = si.Structure([skin, blade_1, blade_2])       # finds the common curves
d = panel.static().d
panel.displacement(d, (0.5, 0.5), shell=1)
panel.shells[1].resultants(panel.split(d)[1], (0.5, 0.5))
```

## What a joint does

Two sides are kept together (displacement), and the angle between their normals is kept (rotation). The energy and the factors are in the Notes of
{class}`~structiga.Structure`. The angle is compared through its cosine and sine, so the same formula serves smooth joints, kinks of any angle and
joints that turn by any amount. Where three or more shells meet, the first one is the master and each of the others is joined to it, so T and cross joints need nothing special.

The knots of the sides need not match. The points of a joint are Gauss points between all places where the curve crosses a knot line of either side.

With [transverse shear](shell.md) the directors are kept together and not the normals: the surface may form a small kink where the shear force jumps. Thin shells and shells with transverse shear can
be joined to each other.

## Penalty factor, and why there is no Nitsche term

The factor {math}`\alpha` has no unit, because stiffness, thickness and element size are already in the formula. Error of the deflection of the Scordelis-Lo roof,
divided into 2 x 2 patches with four different meshes (`verification/convergence.py penalty`):

| Degree, unknowns | {math}`\alpha = 10` | {math}`10^2` | {math}`10^3` | {math}`10^4` | {math}`10^5` |
|---|---|---|---|---|---|
| 3, 1668 | 5.6e-3 | 5.5e-4 | 1.9e-4 | 7.4e-4 | -1.2e-3 |
| 3, 3132 | 3.7e-3 | 3.7e-4 | 3.7e-5 | 4.1e-6 | -1.8e-4 |
| 4, 1968 | 5.6e-3 | 5.6e-4 | 5.7e-5 | -3.2e-6 | -3.1e-5 |
| 4, 3540 | 3.7e-3 | 3.8e-4 | 3.8e-5 | 3.2e-6 | -3.8e-6 |

The error falls like {math}`1/\alpha`. Large factors make coarse meshes too stiff at the joint, because sides with different functions can then
follow each other only by not deforming. The default of 1000 leaves less than 1e-4 here for all but the coarsest cubic mesh. A Nitsche term would remove the part {math}`1/\alpha`,
but it needs the forces of the shell at the joint, thus third derivatives of the displacements, and their derivatives for finite rotations and for the
gradients. This does not pay for an error of this size.

## Other joints

- **Common control points**: `join(a, b, displacement="shared")` makes the control points of two equal edges move together, exactly. The angle is still kept by the
  penalty.
- **Hinge**: `join(a, b, rotation=False)`.
- **Inside a patch**: a blade may stand on any parameter line of the skin, for example `join((1, "v0"), 0)` or `join((0, ("v", 0.4)), 1)`.
- **Any curve**: {class}`structiga.joints.Joint` takes the points of the curve on each patch, the tangents and the weights as plain arrays, and
  {meth}`~structiga.Structure.add_joint` joins the shells there. This is the only interface between geometry and coupling.

The finder joins every pair of edges that coincide, so it also closes a slit. For such models use `joints="none"` and {meth}`~structiga.Structure.join`.

## Meshes at stiffeners

At a blade the bending moment of the skin jumps. Smooth splines cannot follow this, and the convergence becomes slow. Knots of multiplicity {math}`p - 1` on the
line of the blade allow the jump, or the skin is divided there into two patches. Lowest buckling load of a skin with three blades, degree 4; the finest finite element model, 80 x 72
elements with 44226 unknowns, gives 71923 N:

| Skin | Elements | Unknowns | Load (N) |
|---|---|---|---|
| smooth at the blades | 8 x 9 | 1224 | 75675 |
| smooth at the blades | 16 x 36 | 3588 | 72648 |
| knots of multiplicity {math}`p - 1` | 8 x 12 | 1548 | 72296 |
| knots of multiplicity {math}`p - 1` | 12 x 18 | 2316 | 72172 |

## Gradients

All terms of the joints are contained in the gradients: their factors change with the shape and with the sections. The gradient of a structure has one part for each shell, and
`parameters` sums the shells that share a name.

The points of a joint keep their parameters {math}`(u, v)` on both patches. A design parameter must therefore move both sides alike. The height of a blade does. A blade that slides over
an undivided skin does not, and `parameters` refuses it with the distance by which the sides part. Divide the skin at the blade: then the position of the blade
moves the edges of all three patches. The [example of the stiffened panel](notebooks/stiffened_panel) does this.

## Threads

{func}`structiga.threads` sets the number of threads for the assembly, 1 by default. The results are equal to the last bit for any number.

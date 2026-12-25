# Structures of several patches

A {class}`~structiga.Structure` joins several shells along curves. It has the same analyses, results and gradients as one shell, and each shell keeps its own
mesh, section, loads and supports:

```python
panel = si.Structure([skin, blade_1, blade_2])       # finds the common curves
d = panel.static().d
panel.displacement(d, (0.5, 0.5), shell=1)
panel.shells[1].resultants(panel.split(d)[1], (0.5, 0.5))
```

## From a CAD shape

{meth}`structiga.Structure.from_shape` makes the whole model from a structCAD shape:

```python
s = si.Structure.from_shape(shape, {"skin": skin_section, "rib": rib_section}, size=0.05)
s.clamp("root")                                          # edges by tag
s.add_edge_force(("skin", "rib"), (0, 0, 10.0))          # the edges at which the two meet
s.add_pressure("skin", 1e3)                              # faces by tag
s.fix((0, 0, 0), "xyz")                                  # a vertex
```

Every face is one shell. All edges that faces share become joints, also T and cross joints, kinks, edges on the outline of a hole and lines inside a patch. So the faces must share their edges: use `Shape.fragment` in
structCAD to cut parts at their intersections. Parts that only touch are not connected. {class}`structiga.cad.CadStructure` lists the options and all methods.

### Supports on trimmed edges

An edge that covers a whole side of a patch is held exactly, by its control points. Every other edge is held by the same penalty as a joint. In elements that the edge crosses obliquely, a strong penalty also makes the
functions stiff, because they can vanish along the edge only by vanishing nearly everywhere. Errors of a simply supported square, cut at an angle of 17 degrees from a larger patch, with {math}`n` elements over its side
(`verification/trimmed.py square`):

| Degree, n | Deflection, {math}`\alpha = 10` | {math}`10^2` | {math}`10^3` | Buckling load, {math}`\alpha = 10` | {math}`10^2` | {math}`10^3` |
|---|---|---|---|---|---|---|
| 2, 16 | -3e-3 | -6e-3 | -2.5e-2 | 3e-3 | 7e-3 | 2.6e-2 |
| 3, 8 | 4e-5 | -2e-4 | -1e-3 | 3e-5 | 3e-4 | 1.3e-3 |
| 3, 16 | 4e-5 | 5e-6 | -2e-5 | -8e-5 | -4e-5 | -1e-5 |
| 4, 8 | 7e-5 | 9e-6 | -8e-6 | -1e-4 | -5e-5 | -3e-5 |

Use degree 3 or more. On coarse meshes a smaller factor helps: `s.fix(edge, penalty=100)`.

### Eccentric joints

Shells are modelled at their middle surface, or anywhere else with the `offset` of a section. There are three ways to place a blade on a skin:

- the blade starts at the middle of the skin: a common edge, nothing else is needed. The material overlaps by half the thickness;
- the skin is modelled at its face with an offset section, and the blade starts there;
- the blade starts at the face of the skin while the skin is modelled at its middle: {meth}`~structiga.cad.CadStructure.tie` joins them by rigid arms along the normal of the skin.

The arms turn with the skin, so a rigid rotation of any size strains nothing. The length of the arms comes from the CAD shape with its derivatives. The second and the third way describe the same structure; a test compares them.
{func}`structiga.cad.panel_sections` takes thicknesses and offsets from `structcad.structural.stiffened_panel`.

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

In a structure from a CAD shape the points of a joint move over the patches when the design changes, and the gradients contain this motion: a blade may slide over an undivided skin.

Joints that structiga finds between patches keep their parameters {math}`(u, v)`. A design parameter must then move both sides alike. The height of a blade does. A blade that slides over
an undivided skin does not, and `parameters` refuses it with the distance by which the sides part. Divide the skin at the blade, as the [example of the stiffened panel](notebooks/stiffened_panel) does, or use a CAD shape.

## Threads

{func}`structiga.threads` sets the number of threads for the assembly, 1 by default. The results are equal to the last bit for any number.

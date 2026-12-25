# Local refinement and error estimates

Stresses at the edge of a hole, at a joint or beside a single force need small elements, the rest of the shell does not. {meth}`~structiga.Shell.refined` halves elements in some places only. The geometry does not change, and sections, supports, joints and loads are repeated on the new mesh:

```python
fine = panel.refined("holes", distance=0.01, levels=2)          # also "joints", "supports", "corners", "forces", "outline"; points; tags or rules of CAD edges
fine = shell.refined((0.5, 0.2, 0), distance=0.05, size=0.01)   # until no side is longer than 0.01
fine = shell.refined(elements=[14, 15])                         # the numbers of shell.patch.boxes
other = panel_of_next_design.refined(like=fine)                 # the same division, for an optimisation or a difference
d = panel.transfer(panel.static().d, fine)                      # exact: the coarse displacements are contained in the finer mesh
```

A refined model is a model like any other. All analyses, joints, contacts, imperfections, varying laminates and gradients work on it, for thin shells and for shells with transverse shear, whole or trimmed.


## Knot lines along one direction

`divided` puts new knot lines through whole shells, with different numbers along u and v and for each shell. Joints do not need equal meshes, so the neighbours keep theirs:

```python
finer = s.divided({0: (4, 1)}, knots={0: ((0.02, 0.05), ())})
d = s.transfer(path.d[-1], finer)                                      # the same state, without error
```

It suits states that change along one direction only, as beside a clamped edge or a line of contact. Afterwards elements can be divided in some places with `refined`, but not the other way round.

## Which splines

The basis are truncated hierarchical B-splines, see {class}`~structiga.LocalPatch`: the sum of the functions is 1, they are not negative and are linearly independent, and the control points of an unrefined region stay as they are. The division spreads a little beyond the chosen elements:

- the neighbours of a divided element are divided too, since a single small element contains no new function of degree 3;
- between two sizes that differ by a factor of four there are at least p elements of the size between them, so that no element carries functions of more than two levels;
- at holes, elements without material can be divided as well.

Doing it again with the same elements changes nothing.

## What it brings

Square plate with a hole of a tenth of its width under tension, stress at the rim over the applied stress. Airy's series gives 3.08609:

| Mesh, degree 3 | Unknowns | Stress | Error | Solution |
|---|---|---|---|---|
| uniform, 40 x 40 | 5547 | 2.672 | -13 % | 0.27 s |
| uniform, 80 x 80 | 20667 | 3.054 | -1.0 % | 1.57 s |
| 10 x 10, halved 3 times at the hole | 2091 | 3.054 | -1.0 % | 0.43 s |
| 10 x 10, halved 4 times at the hole | 4431 | 3.0858 | -0.01 % | 0.86 s |
| found by {func}`~structiga.refinement.adapt` | 1839 | 3.0838 | -0.07 % | 5.5 s for all 5 meshes with their estimates |

An element costs the same as in a uniform mesh. On one thread the stiffness matrix takes 0.59 s for 8080 elements of three levels and 0.70 s for 10000 of a uniform mesh.

It does not help everywhere. The work of the loads of a plate with clamped corners gains little from refinement at a hole. For edges that cross the mesh at 45 degrees with degree 2 the error is spread along the edge and over the bending inside: with equal unknowns, refinement at the edge is not better than a uniform mesh. Degree 3 is, by a factor of a
hundred: 8e-5 against 1.8e-2 for the deflection of a supported square on 16 elements.

## How large is the error?

```python
from structiga import refinement as rf

e = rf.estimate(panel, rf.StrengthBound(strength.tsai_wu().away_from("joints", "supports", distance=8e-3)))
e.value, e.error, e.corrected                                   # the result, its estimated error with the sign, and the better value
e.elements(0.6)                                                 # the elements that make 60 % of it
a = rf.adapt(panel, rf.BucklingLoad(), tolerance=1e-3)          # refines until twice the estimated error is below the tolerance
a.model, a.reached, a.history
```

Results are {class}`~structiga.refinement.Compliance`, {class}`~structiga.refinement.Displacement`, {class}`~structiga.refinement.StrengthBound`, {class}`~structiga.refinement.BucklingLoad` and {class}`~structiga.refinement.Frequency`. The model is solved once more with all elements halved, about four times the unknowns. The residual
of the coarse solution on this mesh, weighted with the adjoint state of the result, says which elements cause the error. The equations are in {class}`~structiga.refinement.Estimate`.

Estimate over true error, against closed solutions (for the strength against meshes eight times as fine, for the plate held at one side against degree 4 extrapolated):

| Case | p = 2 | p = 3 |
|---|---|---|
| Frequency and buckling load of a supported plate | 0.75 to 0.76 | 0.94 |
| Deflection under a single force | 0.59 to 0.70 | 0.75 to 0.91 |
| Work of a plate held at one side, singular corners | 0.66 to 0.69 | 0.64 to 0.67 |
| Bound of the failure index, 8 and 16 elements | 0.75, 0.88 | 0.79, 1.25 |
| The same, 4 elements | -2.0 | 0.73 |

**The estimate is not a bound.** It is the distance to the finer mesh, which is the share {math}`1 - 1/q` of the error if halved elements divide the error by q. So it is always somewhat too small, half of the error where the convergence is of the first order; the factor `safety=2` of `adapt` is meant for that. It fails if
neither mesh sees the solution: the row with 4 elements has even the wrong sign. The bound of the failure index is estimated at fixed points, so a peak between them is not seen. At re-entrant corners and under single forces stresses have no limit, and no mesh is fine enough: leave these places out with `away_from`. The errors of the shell theory
are not contained.

## What is refused

- Supports by numbers of control points, `constrain` and `add_load_vector`: a finer mesh has other unknowns. Refine first, or use edges, curves and points.
- Joints and loads along curves given with too few points for the finer elements.
- `refine` and `greville` of a locally refined patch, which has no rows and columns. {meth}`~structiga.LocalPatch.as_tensor` gives the same surface with all lines for other programs.
- Estimates with contacts and for buckling under loads that follow the shell without a potential.
- More levels than the finest one can have elements (about 3e7 over the whole patch).

# Local refinement and error estimates

Stresses at the edge of a hole, at a joint or beside a single force need small elements, the rest of the shell does not. {meth}`~structiga.Shell.refined` halves elements in some places only. The geometry does not change, and sections, supports, joints and loads are repeated on the new mesh:

```python
fine = panel.refined("holes", distance=0.01, levels=2)          # also "joints", "supports", "corners", "forces", "outline"; points; tags or rules of CAD edges
near = shell.refined((0.5, 0.2, 0), distance=0.05, size=0.01)   # until no side is longer than 0.01
near = shell.refined(elements=[14, 15])                         # the numbers of shell.patch.boxes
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

Who does not ask gets a warning, {class}`structiga.AccuracyWarning`, if the strains change so much from element to element that the result is wrong by more than about 1.5 %, or the largest stress by more than about 5 %. It is a cheap look at the solution, see {mod}`structiga.checks`. All values that `buckling` and `frequencies` were asked for are judged, and states of `harmonic`, `random` and `transient`.

This look is blind where a shell has only one or two elements, for inside of an element the strains are always smooth. *One element of degree 2 for the whole web of a box beam* makes the deflection 23 % too small. So models up to 3000 unknowns, and up to 10 000 if they have four elements or less for each shell, are solved once more with halved elements, and a change above 2 %
of the largest displacement, of a load factor or of a frequency is told; `nonlinear` is judged by the linear solution. It also finds elements that are too large for the bending beside a clamped edge, which in a curved shell dies out over about {math}`\sqrt{R h}`: a water tank with elements of three times this length had 7 % too much ring force, although the work of its loads was right to 1.4 %.

**Forces and moments** are less accurate than displacements. In a tube with R / h = 50 under a side load, clamped at one end, with 14 cubic elements along the length 4 R, the membrane force N11 at 0.14 R from the clamp was twice the true one, while halved elements moved the displacements by 1.6 % only. So `static` also tells if halved elements change the membrane forces or the moments by more than 10 % of the largest ones, on more than 2 % of the area. Corners, point forces, springs and the ends of joints and supports, where forces may have no limit, are left out. In 158 models judged by
much finer meshes (`verification/coarse_forces.py`), it spoke in 93 of the 98 whose forces were wrong by more than 10 %; the other 5 were wrong by 10 to 14 %, and one warning was false, at 9 %.

**Silence is no proof.** Errors up to about 4 % of displacements and 14 % of forces pass, in shells of one element 6 % of displacements, and larger ones in models above these sizes, beside holes that are smaller than the elements, and in layers beside clamps that are narrower than 2 % of the area. With 16 elements the same tube is silent: N11, which is a quarter of N22 there, is wrong by 25 %, and the moment at the clamp by half. Forces are compared in `static` only, not on foundations and not on paths. To look at a force of any model, ask for it on halved elements at a few places, not in corners and not below point forces:

```python
finer = shell.divided((2, 2))
N, M = shell.resultants(shell.static().d, at)                  # at: parameters (u, v), or points in space for a structure
N2, M2 = finer.resultants(finer.static().d, at)                # the differences are about the errors
```

The largest change of a displacement, for any size, is

```python
error, place = si.checks.mesh_error(shell.static())             # largest change of a displacement with halved elements, relative to the largest displacement, and where
```

and for another result {func}`structiga.refinement.estimate`, see below.

Results *on an elastic foundation* are compared with those of halved elements, up to 10 000 unknowns, because what large elements smear, a dimple, a lifted edge or short waves, has smooth strains: a tank whose edge rises by 45 mm gave 29 mm, and a strip on 6 elements a buckling load 39 % too large. The warning comes above 3 %: of the largest
displacement in `static` and, by the linear solution, in `nonlinear`, and of the first value in `buckling` and `frequencies`. {func}`structiga.checks.mesh_error` gives the number and the place for a static solution.

*Buckling of sandwiches*: a shell with transverse shear cannot carry more compression than its shear stiffness, {math}`\lambda \le S / N`, at which waves of vanishing length appear. No mesh shows this load before its elements are as small as the waves. `buckling`, also with `state=`, warns if its lowest factor is above it, `nonlinear` if the forces of its path pass it, and {func}`structiga.checks.crimping` gives it: a [sandwich panel](notebooks/sandwich_panel) had the factor 16.9 with 8 elements and 11.1 with 32, and the limit is 7.7.

Moments *on a clamped edge* are the least accurate numbers of a model: a tank with 0.02 % error in its deflection had 4 % in the moment at its base. The analysis stays silent, since most results are good, but `resultants` and `stresses` of `static().d` warn at such places if the error there is above 3 % of what strains the section most, and `strength` does if the clamp governs it. The error comes from the reaction of the clamp, which knows the moment with twice the order, and so a better value comes with it:

```python
r = tank.static()
for x in si.checks.support_moments(r):
    x["shell"], x["edge"], x["error"], x["share"]               # M (1 + error) is the better moment
```

It holds for edges held by `clamp` and for supports that hold the rotation, in linear static analyses. For paths, and for moments at joints, take a finer mesh.

The estimate below solves again on a finer mesh and is one.

```python
from structiga import refinement as rf, strength

e = rf.estimate(panel, rf.StrengthBound(strength.tsai_wu().away_from("joints", "supports", distance=8e-3)))
e.value, e.error, e.corrected                                   # the result, its estimated error with the sign, and the better value
e.elements(0.6)                                                 # the elements that make 60 % of it
a = rf.adapt(panel, rf.BucklingLoad(), tolerance=1e-3)          # refines until twice the estimated error is below the tolerance
a.model, a.reached, a.history
```

Results are {class}`~structiga.refinement.Compliance`, {class}`~structiga.refinement.Displacement`, {class}`~structiga.refinement.PointResult` (stress, force or moment per length at a point), {class}`~structiga.refinement.StrengthBound`,
{class}`~structiga.refinement.BucklingLoad` and {class}`~structiga.refinement.Frequency`. The model is solved once more with all elements halved, about four times the unknowns. The residual
of the coarse solution on this mesh, weighted with the adjoint state of the result, says which elements cause the error. The equations are in {class}`~structiga.refinement.Estimate`.

`error` has a sign and is the distance to the finer model without the error of its joints. `margin` is the cautious figure to quote: twice `error`, or more where the errors of elements and joints cancel. `adapt` compares it with the tolerance.

Measured on nine structures with all five kinds of result, degrees 2 and 3, two meshes each (`verification/estimates.py`). The references are graded meshes of degree 4. Cases in which the reference is not at least 20 times better than the result are left out:

| Structure | `margin` / true error, smallest, median, largest | outside of 0.5 to 5 |
|---|---|---|
| Supported plate | 0.73, 1.5, 2.3 | 0 of 20 |
| Cantilever plate, singular corners | 0.88, 1.5, 4.0 | 0 of 20 |
| Roof of Scordelis and Lo | 1.5, 1.8, 9.7 | 1 of 19 |
| Folded plate, 90 degrees | 0.69, 1.4, 1.6 | 0 of 20 |
| Panel with three blades | 0.86, 1.3, 2.3 | 0 of 20 |
| Box beam | 1.1, 1.3, 2.2 | 0 of 19 |
| Tube of two parts | 0.71, 1.9, 2.8 | 0 of 19 |
| T-shaped cantilever, transverse shear | 0.93, 1.1, 2.5 | 0 of 13 |
| L-shaped plate on supports, corner of 270 degrees | 0.36, 1.1, 3.7 | 1 of 19 |

So the margin is a good figure, but **it is not a bound**. The largest ratios belong to stresses at a point on very coarse meshes. At the supported corner of 270 degrees the error falls only with {math}`h^{2/3}`, and the estimate sees a third to a half of it; there `adapt` with the tolerance 5e-3 stopped at true errors
of 1e-3 to 5.1e-3, so without a reserve. On the other structures, all results that `adapt` reported as reached had true errors within the tolerance. With singular corners a tolerance of 1e-3 can need more than 12 000 unknowns, and `adapt` says so.
At the rim of a hole of a tenth of the width it gives 3.0858 with the estimated error 8e-5, against 3.08609 from Airy's series.

The estimate fails if neither mesh sees the solution. The bound of the failure index is estimated at fixed points, so a peak between them is not seen. At re-entrant corners and under single forces stresses have no limit, and no mesh is fine enough: leave these places out with `away_from`. The errors of the shell theory
are not contained.

## The order of convergence, and what spoils it

For smooth solutions, thin shells of degree p have errors of the order {math}`2 (p - 1)` in frequencies, buckling loads and compliances. `verification/strips.py` has exact solutions for plates that meet at 0, 30, 90 and 120 degrees, a blade, a T, a hat and a panel with three blades. Two things spoil the order:

**The penalty of the joints**, with `coupling="penalty"`; joints by Nitsche's method, the default, do not have this error (see [Structures](structures.md)), but the displacements of supports and the joints that stay penalties do. It is only of the first order in h, about 1e-4 on usual meshes, whatever the degree and the angle. {func}`~structiga.refinement.joint_error` gives it on the same mesh for the price of a product or two, and the order returns. Relative errors for two plates at 90 degrees, 4, 8 and 16 elements across a plate:

| Degree 3 | as computed | with `joint_error` added |
|---|---|---|
| buckling | 1.2e-4, -3.7e-5, -2.2e-5 | 3.0e-4, 9.9e-6, 5.9e-7 |
| frequency | -9.7e-5, -5.4e-5, -2.7e-5 | 1.3e-5, 7.3e-7, 4.3e-8 |
| compliance | 2.7e-4, 2.2e-4, 1.2e-4 | -2.2e-4, -1.3e-5, -8.3e-7 |

With degree 4 the errors end at some 1e-9, the second order in the penalty.

**Singular corners.** A blade with a free end that stops at the supported edge of a skin makes the error halve with the elements, for every degree and penalty. Graded meshes help, but only if they are graded along all three directions, along the blade, across the skin and up the blade (`verification/corner_panel.py`, degree 4):

| Mesh of the panel | Unknowns | Load, N | Error |
|---|---|---|---|
| uniform, 16 x 24 | 2 910 | 72 128 | 1.3e-3 |
| uniform, 32 x 48 | 8 506 | 72 082 | 6.4e-4 |
| 16 x 24, halved 3 and 2 times at the corners | 5 178 | 72 055 | 2.7e-4 |
| halved 5 and 4 times | 7 570 | 72 041 | 6e-5 |
| halved 9 and 8 times | 13 650 | 72 036 | |

`refined("corners", levels=4)` does the same with fewer elements.

## What is refused

- Supports by numbers of control points, `constrain` and `add_load_vector`: a finer mesh has other unknowns. Refine first, or use edges, curves and points.
- Joints and loads along curves given with too few points for the finer elements.
- `refine` and `greville` of a locally refined patch, which has no rows and columns. {meth}`~structiga.LocalPatch.as_tensor` gives the same surface with all lines for other programs.
- Estimates with contacts and for buckling under loads that follow the shell without a potential.
- More levels than the finest one can have elements (about 3e7 over the whole patch).

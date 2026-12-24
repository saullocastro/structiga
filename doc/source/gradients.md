# Gradients with respect to the shape

## What is differentiated

The derivatives are those of the discrete equations, for fixed knots: they agree with differences of the computed results to rounding, on any mesh. They are
taken with respect to the control points and weights, and by the chain rule to the control points before the refinement and to the design parameters of the
CAD model:

```python
g = shell.frequencies(3).gradient(0)
g.P, g.w           # all control points and weights of the analysis patch
g.base             # those of the patch before the refinement
g.parameters       # {name: derivative} for the parameters of structCAD
```

## Sections

The same objects hold the derivatives with respect to the stiffness and mass of the section: `g.A`, `g.B`, `g.D`, `g.shear` and `g.mass`. A thickness becomes a design parameter by its
name, `si.isotropic(..., name="h")` or `si.Ply(..., h_name="t", angle_name="a")`, and appears in `g.parameters` beside those of the shape. {meth}`structiga.Section.vary` does this for any section whose matrices have known
derivatives. A thickness and a length with the same name are one parameter. The direct form exists for the shape only.

## Two forms

For many design variables and one result, the adjoint form is right: {math}`a^T (\partial K / \partial P)\, b` for all control points together costs less than one assembly
of {math}`K`. Nothing of third order is stored. All results below use it. For one design variable and many results, the direct form gives
{math}`\partial K / \partial p` as a sparse matrix. Both are in {mod}`structiga.gradients`.

## Results

- compliance and displacements: {class}`~structiga.analyses.Static`
- frequencies: {class}`~structiga.analyses.Frequencies`
- buckling loads, where the stresses before buckling change with the shape: {class}`~structiga.analyses.Buckling`
- frequencies of a loaded shell, linear or nonlinear, with the change of the state
- displacements of a nonlinear state at a fixed load: {class}`~structiga.analyses.Nonlinear`
- strains, resultants, stresses and failure indices of linear and nonlinear states: below
- limit loads: {class}`~structiga.analyses.LimitPoint`
- mass and area: {func}`structiga.gradients.d_mass`

## Stresses and strength

{mod}`structiga.measures` names what is to be evaluated, and `measure_gradient` of a result gives the value and its gradient, at a point or over the whole shell:

```python
from structiga import measures
static.measure_gradient(measures.stress("11", ply=0, position="bottom"), (0.5, 0.5))
index = measures.FailureIndex(dict(Xt=1500, Xc=1200, Yt=50, Yc=200, S12=80, S13=80))
static.measure_gradient(index)                         # p-norm over all quadrature points, plies and positions
static.measure_gradient(index, how="ks", parameter=50)
```

The maximum over a shell has no derivative where its place jumps, so a p-norm or the function of Kreisselmeier and Steinhauser takes its place. Both are upper bounds for the values at the quadrature
points. They grow slowly with the number of points: a p-norm with {math}`p = 20` by up to 7 % when each element is divided into four. Keep the mesh fixed during a design, and compare the largest value itself when
the mesh changes. The failure index is the inverse of the factor by which the stresses can grow, so it is proportional to the load. The
[sandwich panel](notebooks/sandwich_panel) uses it as a constraint.

## Where no gradient exists

*Repeated eigenvalues.* The modes of a repeated eigenvalue are not unique, and its branches cross with different slopes. A single one is refused with a
{class}`~structiga.RepeatedEigenvalueError`. {meth}`~structiga.analyses.Eigenvalues.cluster_gradient` gives what does exist: the gradient of the mean of the group and the slopes of
all branches along a given direction. Optimised shells often have such eigenvalues, so this is not a rare case.

*Limit points.* At a limit point the displacements at a fixed load have no derivative; the tangent is checked and the state refused. The limit load itself has a gradient.

*Supports.* The supports are held as linear conditions with constant coefficients. For fixed points, clamped rows and planes of symmetry that stay where they are, this is the full
derivative. The exact clamp and the clamp of a shell with transverse shear have coefficients that turn with the surface; their part is contained as well.

*Joints* whose sides would move apart: see [Structures](structures.md).

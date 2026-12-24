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

The same objects hold the derivatives with respect to the stiffness and mass of the section: `g.A`, `g.B`, `g.D` and `g.mass`. A thickness becomes a design parameter by its
name, `si.isotropic(..., name="h")`, and appears in `g.parameters` beside those of the shape. {meth}`structiga.Section.vary` does this for any section whose matrices have known
derivatives, for example with respect to a ply angle. A thickness and a length with the same name are one parameter. The direct form exists for the shape only.

## Two forms

For many design variables and one result, the adjoint form is right: {math}`a^T (\partial K / \partial P)\, b` for all control points together costs less than one assembly
of {math}`K`. Nothing of third order is stored. All results below use it. For one design variable and many results, the direct form gives
{math}`\partial K / \partial p` as a sparse matrix. Both are in {mod}`structiga.gradients`.

## Results

- compliance and displacements: {class}`~structiga.analyses.Static`
- frequencies: {class}`~structiga.analyses.Frequencies`
- buckling loads, where the stresses before buckling change with the shape: {class}`~structiga.analyses.Buckling`
- displacements of a nonlinear state at a fixed load: {class}`~structiga.analyses.Nonlinear`
- mass and area: {func}`structiga.gradients.d_mass`

## Where no gradient exists

*Repeated eigenvalues.* The modes of a repeated eigenvalue are not unique, and its branches cross with different slopes. A single one is refused with a
{class}`~structiga.RepeatedEigenvalueError`. {meth}`~structiga.analyses.Eigenvalues.cluster_gradient` gives what does exist: the gradient of the mean of the group and the slopes of
all branches along a given direction. Optimised shells often have such eigenvalues, so this is not a rare case.

*Limit points.* At a limit point the displacements at a fixed load have no derivative; the tangent is checked and the state refused.

*Supports.* The supports are held as linear conditions with constant coefficients. For fixed points, clamped rows and planes of symmetry that stay where they are, this is the full
derivative. The exact clamp has coefficients that turn with the surface, so gradients are refused with it.

*Joints* whose sides would move apart: see [Structures](structures.md).

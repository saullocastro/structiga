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
name, `si.isotropic(..., h_name="h")` or `si.Ply(..., h_name="t", angle_name="a")`, and appears in `g.parameters` beside those of the shape. {meth}`structiga.Section.vary` does this for any section whose matrices have known
derivatives. A thickness and a length with the same name are one parameter. The direct form exists for the shape only.

### Loads

Forces, moments, pressures and accelerations are per length, area and mass, and the gradients contain the change of these. Their numbers are constants unless they are given as a {class}`structiga.Value`: a total force F on an edge of the length b is `si.cad.value(m, F / m["b"])`. With the plain number `F / b` the derivative by b is that of a load that grows with the edge.
Values can be computed with, `2 * si.Value(...)`, except by functions such as `math.sqrt`; numbers for which the gradients have no term, as a prescribed displacement or a damping, refuse them.
A force that turns with the shell can change its size but not its direction. Pressures and forces along edges and on surfaces can be functions of the place, see [](analyses.md); see [Dynamics](dynamics.md) for pressures and forces at given points.

### Points

A point given in space, for a force, spring, mass, support or result, is a constant like other numbers: `(0.8, 0.5, 0)` stays there while the surface below it changes, as in a model that is built again with the same line. `(0.8 * m["w"], 0.5, 0)` moves with the parameter w. On an edge the point goes with the edge, and a corner is a corner. Parameters (u, v) belong to the surface and move with it.

### Fields

The derivatives with respect to the control values of a {class}`~structiga.SplineField` are in `g.fields["theta"]`, in the shape of the values. The kernel gives the derivatives of a result with respect to the stiffness at every quadrature point, and these
are led back through the laminate once for all plies. So their number does not matter: for a plate with 5547 unknowns the gradient of a buckling load takes 0.49 s for 800 control values, 0.53 s for 50, and 0.31 s without fields.
The gradient for the shape contains the slope of fields that stay in space. {meth}`~structiga.Shell.fiber_curvature_gradient` differentiates the curvature of the fibre paths. The [steered panel](notebooks/steered_panel) uses all of this in an optimisation.

## Trimmed shells

Three things move when a parameter of a CAD shape changes, and the gradients contain all of them:

- *the surface*: the control points and weights, as above;
- *the outline in the (u, v) plane*, for a hole that grows. The integration points stay, and the area swept by the outline adds the integrand there times its normal velocity. This is the derivative of the exact integral. It equals
  that of the computed one, because the quadrature is exact for the stiffness and the mass of flat patches and nearly so for curved ones;
- *the points of joints, supports and loads*, for a rib that moves inside a wing.

Compare with rebuilt models on the same knot lines, `Structure.from_shape(..., elements=s.elements)`. Three effects can show then. Where an edge ends exactly on a knot line or runs along it, results have a tiny jump, about
1e-7 of the value, that spoils differences with small steps. Where an outline that is a joint or a support by the default method cuts elements, the element that gives its forces, or the factor of a penalty,
changes at some designs, and the results jump there by a part of the error of the mesh: on quite coarse meshes (5 to 7 elements across, changes of 4 to 9 % when all are halved) 1e-4 to 4e-3 of the compliance. A difference across such a place says nothing, however small its step;
the derivatives on its two sides are right. Compare several step sizes. Stresses are not polynomials: see below.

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
- reserve factors and the load of first ply failure on a nonlinear path: [](strength.md)
- critical loads of flutter: {class}`~structiga.flutter.Flutter`, and critical densities of a supersonic flow: {class}`~structiga.flutter.PanelFlutter`
- displacements, velocities and stresses at given times, and their integrals and bounds over time: {class}`~structiga.dynamics.Transient`
- amplitudes under harmonic loads and root mean squares under random loads: {class}`~structiga.vibration.Harmonic`, {class}`~structiga.vibration.Random`
- mass and area: {func}`structiga.gradients.d_mass`

## Stresses and strength

{mod}`structiga.measures` names what is to be evaluated, and `measure_gradient` of a result gives the value and its gradient, at a point or over the whole shell:

```python
from structiga import measures
static.measure_gradient(measures.stress("11", ply=0, position="bottom"), (0.5, 0.5))
index = measures.FailureIndex(dict(Xt=1500, Xc=1200, Yt=50, Yc=200, S12=80))         # S13 and S23 as well with theory="shear"
static.measure_gradient(index)                         # p-norm over all quadrature points, plies and positions
static.measure_gradient(index, how="ks", parameter=50)
```

The maximum over a shell has no derivative where its place jumps, so a p-norm or the function of Kreisselmeier and Steinhauser takes its place. Both are upper bounds for the values at the quadrature
points. They grow slowly with the number of points: a p-norm with {math}`p = 20` by up to 7 % when each element is divided into four. Keep the mesh fixed during a design, and compare the largest value itself when
the mesh changes. In a trimmed shell the quadrature points appear and vanish, and a maximum over them has no derivative. There, `how="integral"` gives the mean of order p over the area instead, which lies below the largest value, and `how="cells"` a bound over the middles of cells that stay in their places, see [](strength.md).
Other choices are refused if the outline moves.

In a trimmed shell the points in the cut elements are refined until the mean no longer changes. Then the derivative of the integral is also that of the returned number. The points of the stiffness alone are too few for high orders: for a wing with
2424 unknowns and p = 8 the derivative was off by a factor of six. Now orders from 2 to 40 agree with rebuilt wings to about 1e-6. If the integral still changes by more than 1e-4, the mean is refused; in the test of a plate with a hole this happens at
the order 10000. The elements must still be fine enough for the stresses at the peaks. `how="ks_integral"` is the same for the function of Kreisselmeier and Steinhauser.

Stresses between the plies come from the equilibrium of the layers: `measures.interlaminar("13", ply, position)` for one stress and `measures.delamination(S13, S23)` for the index
{math}`\sqrt{(\tau_{13}/S_{13})^2 + (\tau_{23}/S_{23})^2}` at all interfaces, linear or nonlinear, also with a moving outline.

The failure index is the inverse of the factor by which the stresses can grow, so it is proportional to the load. The
[sandwich panel](notebooks/sandwich_panel) uses it as a constraint.

## Where no gradient exists

*Repeated eigenvalues.* The modes of a repeated eigenvalue are not unique, and its branches cross with different slopes. A single one is refused with a
{class}`~structiga.RepeatedEigenvalueError`. {meth}`~structiga.analyses.Eigenvalues.cluster_gradient` gives what does exist: the gradient of the mean of the group and the slopes of
all branches along a given direction. Optimised shells often have such eigenvalues, so this is not a rare case.

For an optimisation, a smooth function of several eigenvalues that does not depend on their order, such as {math}`-\ln \sum_i e^{-\rho \lambda_i} / \rho`, has a gradient also where they are equal: add the gradients of the single ones, `gradient(i, gap=0)`, with
the derivatives of this function. The sum must contain the whole group.

*Limit points.* At a limit point the displacements at a fixed load have no derivative; the tangent is checked and the state refused. The limit load itself has a gradient.

*Supports.* The supports are held as linear conditions with constant coefficients. For fixed points, clamped rows and planes of symmetry that stay where they are, this is the full
derivative. The exact clamp and the clamp of a shell with transverse shear have coefficients that turn with the surface; their part is contained as well.

*Contact*: linear results and limit points of a structure with contact, see [Structures](structures.md).

*Joints* whose sides would move apart: see [Structures](structures.md).

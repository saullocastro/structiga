# Analyses

One shell and a structure of several shells have the same analyses. The linear equations and most eigenvalues are solved by solvers of structiga, see [](speed.md). The nonlinear paths follow [structsolve](https://github.com/saullocastro/structsolve), which also takes over eigenvalue problems that are small or that the fast solver cannot confirm. Frequencies are angular, in radians per time.

| Method | Problem | Result |
|---|---|---|
| {meth}`~structiga.Shell.static` | {math}`K d = f` | {class}`~structiga.analyses.Static` |
| {meth}`~structiga.Shell.buckling` | {math}`(K + \lambda K_G)\,\phi = 0` | {class}`~structiga.analyses.Buckling` |
| {meth}`~structiga.Shell.flutter` | {math}`(K + \lambda S)\,\phi + s\, C \phi + s^2 M \phi = 0`, with {math}`S = K_G - K_L` not symmetric | {class}`~structiga.flutter.Flutter` |
| {meth}`~structiga.Shell.frequencies` | {math}`K \phi = \omega^2 M \phi` | {class}`~structiga.analyses.Frequencies` |
| {meth}`~structiga.Shell.nonlinear` | {math}`f_{int}(d) = \lambda f_{ext}(d)` | {class}`~structiga.analyses.Nonlinear` |

What comes after buckling, and what imperfections do, has its own page: [](postbuckling.md). So have loads that change in time, vibrations and panels in a supersonic flow: [](dynamics.md).

## Accuracy of the linear equations

`static()` reports two numbers. `backward_error` says how well the solution fulfils the equations, against the size of the terms in each row; iterative refinement brings it to rounding, else the analysis is refused. `accuracy`
estimates the relative error of the displacements that rounding in the stiffness matrix causes. It solves again with entries changed in the last place. A slender structure is sensitive although its equations are solved well: a cantilever 4 m long
with a section of 50 mm, modelled as shells, has a backward error of 1e-14 and an accuracy of 2e-5, and agrees with beam theory. If `accuracy` is not small enough, use fewer or larger elements of a higher degree.

A linear state knows nothing of buckling: `static()` gives the same displacements per load far beyond the critical one, and says nothing, since loads are often units that are scaled later. **For thin walls look at `shell.buckling(1).values[0]`: below 1 the linear state is not reached.** The skin of a wing box that buckled at 0.4 of the load let it twist by a third more than the linear solution.

The force of the supports is `static().support_force()`, with its moment about a point, and `static().support_force(lambda x: x[:, 0] < 0.5)` that of the supports in a part of the space. Paths have the same method for each step.

## Linear buckling

The geometric stiffness contains the stresses of the linear solution and not its displacements. This is the classical definition, also used by finite element programs. With `displacements=True` the derivative of the complete
tangent along the linear solution is taken instead. For flat plates loaded in their plane both agree up to the strain at buckling. Where the shell bends before it buckles, the second is misleading, because it contains the linear
part of an effect whose quadratic part is as large:

| Lowest load factor (`tests/cad_shapes.py`) | stresses only | with displacements | Quad4 |
|---|---|---|---|
| Panel with cutout and blades | 2.395 | 0.71 | 2.389 |
| Pinched cylinder with windows | 16.27 | 3.05 | 16.41 |
| Wing box | 11.89 | 1.43 | 11.95 |

If the rotations before buckling are large, linear buckling is the wrong question, and the nonlinear path answers the right one.

(constant-loads)=
### Loads that stay while others grow

A shell carries a pressure that does not change, and then an axial force grows until it buckles. {meth}`~structiga.Shell.hold_loads` keeps the loads that the model has at that moment; those added afterwards grow:

```python
shell.add_pressure(2e4)                 # stays
shell.hold_loads()
shell.add_edge_force("v1", (0, -1e5, 0))   # grows with the load factor
b = shell.buckling(1)                   # (K + K_G(pressure) + lambda K_G(force)) phi = 0
b.gradient(0).parameters                # also by the numbers of the pressure, if it is a Value
path = shell.nonlinear()                # path.d[0]: the pressure alone, load factor 0
shell.frequencies(3, state=(path, 0))   # vibration under the pressure
```

The same call exists for one shell, for structures and for structures from CAD. `static` has all loads. Limit points, branches, first failure, `flutter` and the estimates of the error know the constant loads too. The load factor 0 is the state under them, and a negative one belongs to the reversed growing load. If the constant loads alone buckle the
shell, `buckling` refuses; if no equilibrium is found under them, `nonlinear` does. Prescribed displacements always grow. Koiter's method needs a state of a path then. In time, `shell.constant_loads()` is a load case with the factor 1. The [fuselage panel](notebooks/pressurised_fuselage_panel) shows all of this in a design task.

| Case (`tests/test_hold_loads.py`) | Reference | Deviation |
|---|---|---|
| Column, constant tension of 40 % of Euler's load | 1.4 | 3e-5 |
| Plate, constant force across, growing force along | {math}`N_x (m/a)^2 + N_y (n/b)^2 = \pi^2 D ((m/a)^2 + (n/b)^2)^2` | below 2e-4 |
| Cylinder, constant pressure inside, growing axial force | own solution with waves in both directions | below 2e-3 |
| Beck's column, constant dead force | own beam elements | below 1e-3 |

Pressure inside a cylinder raises the axial buckling load only as far as the axisymmetric mode, {math}`0.605\, E h / R`, which no pressure moves (NACA Report 1027, 1951).

## Nonlinear paths

Load control (`"NR"`) is enough while the load grows. At a limit point it stops, and the message says where; the arc length methods go through:

```python
path = shell.nonlinear("arc_length_crisfield", initialInc=0.02, maxInc=0.1, maxArcLength=60)
```

Near a limit point, load control may also jump to a distant state. That state is in equilibrium, but it is not on the path. The mixed iteration below converges from farther
away, so it jumps where the plain one stops: it passes the limit point of the hinged roof. Use an arc length method when the load can have a limit.

### Limit loads

{meth}`~structiga.analyses.Nonlinear.limit_point` finds the limit points of a path exactly, not only to the size of a step:

```python
limit = path.limit_point(0)          # the first change between growing and falling load
limit.load_factor, limit.gradient().parameters
```

The equilibrium and the condition that the tangent is singular are solved together, in 3 or 4 iterations. A bifurcation is refused here: there the load does no work on the mode.
{meth}`~structiga.analyses.Nonlinear.critical_points` finds both kinds and tells them apart.

### Iterations in thin shells

A correction moves the control points along straight lines, while the surface rotates. It therefore stretches the surface, and the stiff membrane answers with large forces that the
next iterations remove. The default `mixed=True` takes the forces in the geometric stiffness from the strains linearised at the last iterate, as if the
stresses were unknowns at the integration points; the Notes of {class}`~structiga.analyses.Nonlinear` give the source. The equilibrium equations are not changed, and neither are
the results. Tangent matrices until the final load (`verification/convergence.py newton`):

| Problem | Increment | plain | mixed |
|---|---|---|---|
| Cantilever, large deflection | 0.1 | 64 | 48 |
| | 1 | 15 | 8 |
| Cantilever rolled up to a circle | 0.1 | 125 | 69 |
| | 0.25 | 111 | 101 |
| | 1 | 67 | 135 |
| Hemisphere | 0.1 | 72 | 50 |
| | 1 | 141 | 38 |
| Slit ring | 0.1 | 162 | 61 |
| | 0.25 | 233 | 131 |
| | 1 | 393 | 202 |

Where steps are cut, as with the increment 1, the number depends on rounding.

The exception is the cantilever that rolls up in one step: there the mixed iteration fails and the step is cut, while the plain one goes through. If steps are cut, try `mixed=False`.
The residual of a thin shell may go up and down before it falls. By default load control takes this for a failure and cuts the step, since near a limit point it is one; with `too_slow_TOL=-1e9, maxNumIter=80` the iterations go on, as in this table. The slit ring needs it.

## Vibration of a loaded shell

`shell.frequencies(k, state=path)` gives the frequencies about the last state of a nonlinear path, `state=(path, i)` about step i, and `state=shell.static()` about a linear state, for loads that hardly bend
the shell: a linear state leaves out the second effect of the displacements, and a cantilever whose end sinks by a quarter of its thickness gets a frequency 25 % too low. An `AccuracyWarning` comes when this part reaches 3 % of the stiffness of a mode, in `frequencies` and wherever a `state` is given; a nonlinear path is right then. Loads in the plane of a plate may come close to buckling. The square of the lowest frequency of a column falls in proportion to the load and is zero at the buckling load. A state that is not stable is refused.
`path.frequencies(k)` returns the frequencies of all stable states of a path. `shell.buckling(k, state=(path, i))` estimates the buckling load from such a state: the rotations up to there are in it, and the estimate becomes better the closer the state is. All have gradients,
which contain the change of the state.

With transverse shear the rotary inertia is included by default, because the shear variables have no other mass.

## Elastic foundation

`shell.add_foundation(normal, tangential)` spreads springs over a shell, `panel.add_foundation("skin", normal, tangential)` over faces from CAD. Both numbers are forces per area and displacement, along the normal of the undeformed surface and along the surface. Each is a number, a {class}`structiga.Value`, a field or a function of the place:

```python
slab.add_foundation(lambda x: 5e7 * (1 + x[:, 0]), 1e7)
r = slab.foundation_results(slab.static().d)[0]
r["pressure"], r["force"], r["energy"]               # at the points r["x"], and the resultants
```

It belongs to the stiffness in all analyses: static, buckling, frequencies, flutter, paths and their critical points, and in time. All gradients contain it, by the stiffness and by the shape. It has no mass and does not damp. A foundation is a support: a plate on one needs supports in its plane only, or a tangential stiffness.

**It pulls as well as it pushes.** A ground from which the shell lifts off is not offered: the contact of structiga is with rigid bodies and with other shells, and takes no stiffness per area. Look at the sign of the pressure. Where it pulls, the bed can be taken away point by point and the analysis repeated until nothing changes, since the stiffness may be a function of the place: the [tank on soil](notebooks/tank_on_soil) does this under an earthquake, and its edge rises twelve times as far as on the bed that pulls.

The deflection dies out over the length {math}`(4 D / k)^{1/4}`. Elements longer than half of it are too coarse. At a free edge the moment converges more slowly than the deflection: with elements of 0.4 of this length, 8 % of the largest moment were left where it should be zero, while the deflection was right to 2e-4.

| Case (`tests/test_foundation.py`) | Reference | Deviation |
|---|---|---|
| Long strip, force at the free end | {math}`w = 2 P \beta / k\; e^{-\beta x} \cos \beta x`, {math}`\beta^4 = k / 4 E I` | 2e-4 |
| Plate on simple supports, sine load | {math}`D (\nabla^2)^2 w + k w = p` | below 1e-5 |
| The same, four frequencies; buckling | the same equation | below 1e-3; 2e-3 |
| Beck's column on a bed | critical force that does not depend on k (Smith and Herrmann, 1972) | below 1e-4 |

## Loads that change from place to place

A pressure, and each component of a force on a surface or along an edge, can be a function of the position on the undeformed surface or a {class}`structiga.FunctionField`, whose numbers are design parameters. When the shape changes, the load takes the values at the new places; a force given with `total=True` keeps its resultant. The gradients contain both, see {mod}`structiga.placed`. Refused are functions for moments, temperatures, weights and forces that turn with the shell.

## Loads that follow the shell

Pressures with `follower=True` and edge moments depend on the displacements. Their load stiffness is part of the tangent. It is symmetric only if
the load is conservative, for example for a pressure on a shell whose edges are fixed. Buckling loads of other cases come from a matrix that is not symmetric,
and their gradients use the left modes as well. Nonlinear paths, critical points, the branches from them and their gradients take such loads too. Koiter's method and buckling about a loaded state need a symmetric matrix and refuse them.

Forces along edges, on surfaces and along curves turn with the shell too: `add_edge_force(..., follower=True)`, `add_surface_force(..., follower=True)`, `add_curve_force(..., follower=True)`. The force keeps its size per undeformed length or area and its components along the tangents and the normal of the shell. Forces at single points
cannot do this here, because a thin shell has no rotation of its own at a point.

## Flutter

Under loads without a potential a structure can lose its stability by a vibration that grows, while its stiffness is not singular. A static analysis then finds nothing or a wrong load:

```python
column.add_edge_force("u1", (-1, 0, 0), follower=True)
f = column.flutter()                                 # no damping
f.load_factor, f.frequency, f.kind                   # kind: "flutter" or "divergence"
f.gradient().parameters
column.flutter(damping=(0, 1e-4)).load_factor        # C = a M + b K
```

Without damping two frequencies meet at the critical load and become a pair of complex numbers. With damping a pair of roots crosses the imaginary axis. The load factor is refined with the matrices of the whole model, and its gradient uses the left and the right mode at the critical point.

| Column | no damping | {math}`b = 10^{-4}` | {math}`b = 10^{-2}` | a = 0.1, {math}`b = 10^{-3}` | a = 0.1, b = 0 |
|---|---|---|---|---|---|
| Beck, force at the end, {math}`P L^2 / EI` | 20.051 | 10.939 | 10.966 | 17.550 | 20.051 |

**A small damping of the material halves the critical load.** This is a property of the equations, known since Ziegler, and no error of the solution: as b falls to zero the load tends to 10.94 and not to 20.05. A damping proportional to the mass works against it, and their ratio decides. The value without damping is not on the safe side. If the
damping is not known, vary both numbers. The frequencies of a real structure also depend on what makes the force: a jet brings its own mass and damping, which are not modelled. For the pressure of a supersonic flow along a panel see [](dynamics.md).

The state before the instability is linear, as in linear buckling. If the load has a potential, `flutter` finds divergence at the buckling load, and `buckling` is faster.

## Temperature

`shell.add_temperature(change, slope)` heats a shell by `change` at its reference surface and by `slope` per length along the normal. Like every load it is multiplied by the load factor. The plies need coefficients of expansion:
`isotropic(..., alpha=)`, `Ply(..., alpha1=, alpha2=)`. The strains that the temperature would cause in a free ply are taken off before the stresses are computed. Integrated over the thickness this is a load made of six resultants,

```{math}
\Pi_T = -\lambda \int (N_T \cdot \varepsilon + M_T \cdot \kappa)\, dA, \qquad (N_T, M_T) = \int \bar Q\, \alpha\, (1, z)\,(T_0 + z T_1)\, dz .
```

In a laminate that is not symmetric a constant temperature bends the shell. The strains depend on the displacements, so {math}`\Pi_T` has second derivatives: a load stiffness, which is exact and symmetric. Linear buckling therefore gives the
temperature at which a held plate buckles. Stresses, resultants and failure indices contain the free strains; a function that is called with displacements alone takes the load factor 1, `load_factor=` changes it. Interlaminar stresses with a temperature are refused.
All results have gradients with respect to the geometry, the thicknesses, the angles and the temperatures. Material constants do not depend on the temperature.

## Inertia relief

An aircraft in flight has no supports. `shell.static(inertia_relief=True)` balances the loads by the inertia forces of the acceleration that they cause:

```{math}
K d = f - M R\, a, \qquad (R^T M R)\, a = R^T f, \qquad R^T M d = 0,
```

with the six rigid motions {math}`R`. The last equation fixes the displacements, which are then those relative to the mean motion; no point has to be chosen. The result gives the linear and angular acceleration, and gradients that contain the
change of the mass. Supports may hold some of the motions, as planes of symmetry do. If they hold all, or if displacements are prescribed, the analysis is refused.

# Post-buckling and imperfections

Linear buckling gives a load factor and a shape. It does not say whether the shell carries more or fails there, nor what a real shell with small deviations of its shape carries. The tools of this page answer both questions.

| Question | Call | Result |
|---|---|---|
| What does a shell with an imperfection look like? | {meth}`~structiga.Shell.imperfect` | a new model without stress |
| Where does a path become unstable, and how? | {meth}`~structiga.analyses.Nonlinear.critical_points` | {class}`~structiga.analyses.LimitPoint`, {class}`~structiga.postbuckling.BranchPoint` |
| Where does the path go after buckling? | {meth}`~structiga.postbuckling.BranchPoint.branch` | {class}`~structiga.postbuckling.Branch` |
| Is the shell sensitive to imperfections? | {class}`~structiga.postbuckling.Koiter`, {meth}`~structiga.postbuckling.BranchPoint.expansion` | the coefficients a and b |
| What load does it carry? | {func}`~structiga.postbuckling.knockdown` | load against amplitude, with gradients |

## Imperfections

```python
modes = shell.buckling(3).modes
real = shell.imperfect(modes[:, 0], 0.2 * h)                      # a mode, scaled to its largest displacement
real = shell.imperfect(lambda X: 1e-4 * np.sin(20 * X[:, 0]))     # any function: along the normal, or vectors
real = shell.imperfect(mesh.field(mesh.imperfection(U, 1e-4)))    # an imperfection of a structCAD mesh
```

Displacements and geometry use the same functions, so a mode is an exact change of the control points. Strains are counted from the moved surface: the imperfect shell has no stress before it is loaded. The amplitude is a design parameter. When the geometry changes, the gradient
holds the control points of the imperfection; the change of a mode with the design is not in it.

## Critical points

Along a stable path all eigenvalues of the tangent stiffness {math}`J` are positive. Where one becomes zero, with the mode {math}`\phi`, there are two cases:

- **Limit point**: the load does work on the mode. The path itself turns back, and the load falls.
- **Branch point**: the load does no work on the mode. The path goes on, but is not stable any more, and a second path crosses it. The shell follows that one.

`critical_points()` counts the negative eigenvalues at each step by the signs of the pivots, halves the intervals where the count changes, tells the two cases by the direction of the load, and computes the point with a quadratically convergent iteration. A few remarks from experience:

- An imperfection dissolves a branch point: two paths come close and do not touch. A long arc length step jumps over the gap, and the solver goes on along a path that the shell never reaches. This is detected and told with a warning.
- A long arc-length step can end on another branch. A step that turns by more than about 37 degrees against the last one is taken back and repeated with half the length (`returns` counts this). If five halvings do not help, the
  last step before may have cut a bend: states are put between until the turn is resolved, and only if this fails there is a warning. The first step has no other before it; under loads of constant direction it is halved while it ends on an unstable state, because then it has passed a critical point. This finds many jumps, not all: far beyond buckling, where branches lie close together, a panel reached the limit load 2.618 with long steps and 2.571 with
  `maxInc` of 0.2 or 0.15. Compare two step lengths before you trust a collapse load.
- Two points in one step can undo each other, as in an arch that buckles sideways and comes back. The number of negative eigenvalues is then the same at both ends. The lowest eigenvalues and their exact slopes at both ends show it, and the step is divided.
- A pressure that follows a free edge has no potential, and {math}`J` is not symmetric. Then the real negative eigenvalues are counted themselves. A stability loss by growing oscillations (flutter) is not a point of this kind and is not looked for: check `path.frequencies` if the load is of this type.
- Several limit points can lie close together. A point is accepted only if it fits between the two states where the count changed.
- If several modes become unstable together, as in a perfect cylinder, there are many branches. The point is reported as {class}`~structiga.postbuckling.MultiplePoint` and no branch is chosen. Use a model of one symmetric part, an imperfection, or Koiter's method with all modes.

## What Koiter's coefficients say

With the amplitude {math}`\xi` of the buckling mode the load on the branch is

```{math}
\frac{\lambda}{\lambda_c} = 1 + a\, \xi + b\, \xi^2 + \dots
```

If {math}`a = 0` and {math}`b > 0`, as for plates, the shell carries more after buckling and small imperfections do no harm. If {math}`a \ne 0` or {math}`b < 0`, the load falls, and the shell with an imperfection {math}`\bar\xi` fails at {math}`\Lambda < 1` before it reaches {math}`\lambda_c`:

```{math}
(1 - \Lambda)^2 \approx 4\, |a \bar\xi|\, \Lambda \quad (a \ne 0), \qquad (1 - \Lambda)^{3/2} = \tfrac{3 \sqrt 3}{2} \sqrt{-b}\; |\bar\xi|\, \Lambda \quad (a = 0,\ b < 0) .
```

The powers 1/2 and 2/3 are the reason why a tiny imperfection matters: the first thousandth of a thickness costs the most. They are also the reason why the critical load has no derivative with respect to the amplitude at zero; it is refused there.

There are two ways to the coefficients. `BranchPoint.expansion()` takes a point of the nonlinear path, with all rotations before buckling. `Koiter(model, modes)` starts from linear buckling, or from a state of a path, and takes several modes, which can interact although each alone is harmless.
Its reduced energy has one unknown for each mode, and `limit()` gives the load for any imperfection at once. It holds for small amplitudes. The derivatives of the energy are exact, no shallow shell theory is used. The coefficients themselves have no gradients here. The second order fields resolve membrane stresses with twice the wave number of the mode, so b needs a finer
mesh than the critical load.

## Load-carrying capacity

`knockdown` follows the path of each imperfect shell to its first critical point:

```python
from structiga.postbuckling import knockdown

k = knockdown(shell, modes[:, 0], [0.1 * h, 0.5 * h, h])
k.factors                                    # parts of the linear buckling load
k.gradient(1).parameters                     # derivatives, also {"imperfection": ...}
```

The sign of an imperfection matters if the shell has a preferred direction, so try both. The first mode is a usual choice for the shape, not the worst one. A model of a symmetric part contains only symmetric buckles. This can be on the unsafe side:

| Cylinder of the [example](notebooks/knockdown_cylinder), R / t = 100 | one eighth | whole shell |
|---|---|---|
| closed, linear buckling | 0.975 | 0.928, five waves around |
| closed, imperfection 0.02 t in the shape of the first mode of the eighth | 0.786 | 0.771, branches into another class |
| two windows, linear buckling | 0.3175 | 0.304, antisymmetric about two planes |
| two windows, first mode, 0.1 t, 0.3 t, 1 t | 0.323, 0.282, 0.244 | 0.286, 0.253, 0.208 |

All modes of a shell with planes of symmetry can be found on the part, with symmetric or antisymmetric supports at each plane for the mode and symmetric ones for the state before buckling (`verification/symmetry_classes.py`). An imperfection in the shape of an unsymmetric mode needs the larger model.

## Supports in a plane of symmetry

In such a plane the normal of the shell may turn in the plane but not leave it. A buckle that crosses the plane does turn it. A clamp holds the normal altogether. In linear analyses it makes no difference if a penalty holds both, as the unwanted part is of the fourth order in the rotation; after buckling
it makes the shell too stiff, and more so for a larger penalty. Use `symmetry()` of a CAD structure or `add_support(..., rotation="plane")`, not `rotation=True`.

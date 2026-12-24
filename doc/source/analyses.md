# Analyses

All solvers come from structsolve. structiga gives them the matrices on the free displacements and turns the results back.

| Method | Problem | Result |
|---|---|---|
| {meth}`~structiga.Shell.static` | {math}`K d = f` | {class}`~structiga.analyses.Static` |
| {meth}`~structiga.Shell.buckling` | {math}`(K + \lambda K_G)\,\phi = 0` | {class}`~structiga.analyses.Buckling` |
| {meth}`~structiga.Shell.frequencies` | {math}`K \phi = \omega^2 M \phi` | {class}`~structiga.analyses.Frequencies` |
| {meth}`~structiga.Shell.nonlinear` | {math}`f_{int}(d) = \lambda f_{ext}(d)` | {class}`~structiga.analyses.Nonlinear` |

## Linear buckling

The geometric stiffness is the derivative of the complete tangent along the linear solution. It therefore contains the small change of the geometry
before buckling besides the stresses. For flat plates loaded in their plane both definitions agree up to the strain at buckling. If the prebuckling
rotations are large, linear buckling is the wrong question, and the nonlinear path answers the right one.

## Nonlinear paths

Load control (`"NR"`) is enough while the load grows. At a limit point it stops, and the message says where; the arc length methods go through:

```python
path = shell.nonlinear("arc_length_crisfield", initialInc=0.02, maxInc=0.1, maxArcLength=60)
```

Near a limit point, load control may also jump to a distant state. That state is in equilibrium, but it is not on the path.

Very thin shells need many Newton iterations for large steps. The correction moves the control points along straight lines, while the
surface rotates, so it stretches the surface, and the stiff membrane answers with large forces that the next iterations remove. The residual goes up
and down before it converges quadratically. structsolve takes this for a failure and cuts the step; `too_slow_TOL=-1e9` together with
`maxNumIter=80` lets the iterations go on, and is faster in such cases.

## Loads that follow the shell

Pressures with `follower=True` and edge moments depend on the displacements. Their load stiffness is part of the tangent. It is symmetric only if
the load is conservative, for example for a pressure on a shell whose edges are fixed.

# Analyses

One shell and a structure of several shells have the same analyses. All solvers come from structsolve. structiga gives them the matrices on the free displacements and turns the results back.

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

Near a limit point, load control may also jump to a distant state. That state is in equilibrium, but it is not on the path. The mixed iteration below converges from farther
away, so it jumps where the plain one stops: it passes the limit point of the hinged roof. Use an arc length method when the load can have a limit.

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
| | 1 | 67 | 145 |
| Hemisphere | 0.1 | 72 | 50 |
| | 1 | 94 | 39 |
| Slit ring | 0.1 | 162 | 61 |
| | 0.25 | 233 | 126 |
| | 1 | 393 | 144 |

The exception is the cantilever that rolls up in one step: there the mixed iteration fails and the step is cut, while the plain one goes through. If steps are cut, try `mixed=False`.
structsolve also takes a residual that goes up and down for a failure; `too_slow_TOL=-1e9` together with `maxNumIter=80` lets the iterations go on, as in this table.

## Loads that follow the shell

Pressures with `follower=True` and edge moments depend on the displacements. Their load stiffness is part of the tangent. It is symmetric only if
the load is conservative, for example for a pressure on a shell whose edges are fixed. Buckling loads of other cases come from a matrix that is not symmetric,
and their gradients use the left modes as well.

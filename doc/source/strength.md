# Strength of laminates

{mod}`structiga.strength` checks every ply at its bottom, its middle and its top, tells how far the loads can grow, and gives derivatives with respect to the geometry, the laminate and the fields. The gradients of single stresses are described in [](gradients.md).

```python
from structiga import strength

r = shell.static().strength(strength.tsai_wu())            # the strengths are those of the plies: Ply(..., strengths=dict(Xt=, Xc=, Yt=, Yc=, S12=))
r.reserve_factor, r.place                                  # load factor of first ply failure, and where
r.reserve_gradient().parameters                            # derivatives of a value on the safe side
path.first_failure(strength.tsai_hill(), "pnorm").load_factor   # on a nonlinear path
```

## Criteria

| Function | Condition of failure |
|---|---|
| {func}`~structiga.strength.tsai_wu` | {math}`F_1 \sigma_1 + F_2 \sigma_2 + F_{11} \sigma_1^2 + F_{22} \sigma_2^2 + F_{66} \tau^2 + 2 F_{12} \sigma_1 \sigma_2 = 1` |
| {func}`~structiga.strength.tsai_hill` | {math}`\sigma_1^2/X^2 - \sigma_1 \sigma_2/X^2 + \sigma_2^2/Y^2 + \tau^2/S^2 = 1` with the strengths for the signs of the stresses |
| {func}`~structiga.strength.hashin` | four modes: fibre and matrix, in tension and in compression. The plies need the strength `S23` as well; if it was not measured, {math}`S_{23} = Y_c / 2` leaves {math}`(\sigma_2 / Y_c)^2 + (\tau / S)^2 = 1` for the matrix in compression |
| {func}`~structiga.strength.max_stress`, {func}`~structiga.strength.max_strain` | each component on its own |
| {func}`~structiga.measures.von_mises` | the equivalent stress, for metals, over the `limit` of the section or a given one |

The strengths `S13` and `S23` of the plies may be given for all criteria. Those that do not need them, and thin shells, leave them out.

The failure index is not the left side of these conditions. It is the number I for which the stresses {math}`\sigma / I` fulfil the condition. So it is proportional to the load, 1 at failure, and {math}`1 / I` is the factor by which all stresses can grow. For a condition with linear and quadratic terms,
{math}`a I^{-2} + b I^{-1} = 1`, the index is {math}`I = b/2 + \sqrt{b^2/4 + a}`.

## Three load factors

*Linear states*: `reserve_factor` is the load factor of first ply failure.

*Loads that stay*, such as the cooling after curing: `static.reserve_factor(criterion, fixed=other)` finds r with {math}`I(\sigma_0 + r \sigma_1) = 1` at every place. The gradient needs one adjoint solution for each of the two states.

*Nonlinear paths*: the stresses do not grow in proportion, so the index of a state is a distance and not a load. {meth}`~structiga.analyses.Nonlinear.first_failure` solves the equilibrium and I = 1 together. The result does not depend on the steps of the path, and its derivative needs one adjoint solution.

## One number for all places

The largest index has no derivative where its place jumps. The p-norm and the function of Kreisselmeier and Steinhauser do, and they are never below it:

```{math}
\max_k I_k \le \Big(\sum_k g_k I_k^p\Big)^{1/p} \le n^{1/p} \max_k I_k, \qquad \max_k I_k \le \frac1\rho \ln \sum_k g_k e^{\rho I_k} \le \max_k I_k + \frac{\ln n}{\rho} .
```

`excess` says how much too high the bound is for the state at hand, and `most` how much it can be. One adjoint solution gives the gradient for all plies, points and modes. For whole shells the points are the quadrature points and {math}`g = 1`.

The quadrature points of a trimmed shell move with its outline, so elements that are cut are watched at the middles of small cells that stay where they are. The weight follows the share of the cell that lies in the shell: 1 from a half on, 0 up to a quarter. The bound holds for the cells with a half or more, and it changes smoothly as the outline moves over the cells;
the right-hand inequalities hold if no cell with a smaller share has a larger value. The bound says nothing about places between the points, and all of them lie inside the elements. On a clamped edge, at a joint and at the rim of a hole the stress is larger: a shelf with ribs had an index 16 % below the largest stress in its file for ParaView, which shows these places. {meth}`~structiga.strength.Strength.at_edges` gives the
largest index at the corners of the elements and on cut outlines, and a warning comes if it is more than 10 % above `index`. The difference vanishes with smaller elements where the stress has a limit. In an optimisation of a rim that moves, take the mean `how="integral"` of {meth}`structiga.analyses.Static.measure_gradient`, see [](first_tasks.md).

## Where the stresses have no limit

At re-entrant corners, at the ends of joints, at supports that end inside an edge and under point forces the stresses of the theory are infinite. The largest index of a mesh then says only how small the elements are. Two ways out, which can be combined:

```python
c = strength.tsai_wu().away_from("joints", "supports", "corners", distance=10e-3)
c = strength.tsai_wu().averaged(10e-3)                     # mean of the stresses over a disk of this radius
```

Largest index of an L-shaped plate in tension with a sharp corner, and of a skin with a blade that ends inside, for elements of halved size (`verification/strength.py corner`, `joint`; lengths in mm):

| | n = 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| Corner, everywhere | 0.230 | 0.273 | 0.323 | 0.384 |
| farther than 10 | 0.184 | 0.183 | 0.187 | 0.189 |
| farther than 20 | 0.161 | 0.167 | 0.170 | 0.171 |
| mean over 10 | | | 0.213 | 0.215 |
| mean over 20 | | 0.181 | 0.183 | 0.185 |
| Joint, everywhere | 0.348 | 0.405 | 0.474 | 0.560 |
| farther than 10 | 0.266 | 0.288 | 0.274 | 0.273 |
| farther than 20 | 0.266 | 0.264 | 0.264 | 0.262 |
| mean over 10 | | | 0.330 | 0.334 |
| mean over 20 | | 0.290 | 0.294 | 0.295 |

The values everywhere grow by 16 to 19 % with every halving and have no limit. The others settle. The distance is a choice and belongs to the criterion, as a strength does: the mean over a distance is only comparable with a strength that was measured with the same distance. A mean is refused if the disk holds too few points.

The zones move with the geometry, and the gradients contain this. What is left out must be checked by other means; shells do not give the stresses in a fillet or an adhesive.

## Limits

First ply failure only: no damage that grows, no loss of stiffness. Stresses between the plies are a measure of their own, {func}`structiga.measures.delamination`. At the free edges of laminates they are three-dimensional and not contained in a shell.
The index of a path is looked for at its steps, so a peak inside one step is missed.

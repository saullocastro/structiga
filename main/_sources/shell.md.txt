# The shell

Two theories share one class: the thin shell, described first, and the shell with [transverse shear](#transverse-shear), which adds to it.

## Why no rotations

In a thin shell, straight normals stay straight and normal to the deformed surface (Kirchhoff and Love). The position of the
mid-surface then determines everything, and the displacements of the control points are the only unknowns. The bending strain needs second
derivatives of the displacements, which finite elements with continuous but kinked functions do not have; splines do. For large rotations this
is a great simplification: a rotation is contained in the deformed base vectors, so there is no rotation vector to parametrise or to update.

The formulation is given in the Notes of {class}`~structiga.Shell`. In short: half the change of the first fundamental form is the membrane strain, the change of
the second one is the bending strain, both are exact and vanish for every rigid motion, and the material law links them to the resultants through
{math}`A`, {math}`B`, {math}`D`.

## Conventions

- The normal is {math}`X_{,u} \times X_{,v}`. It fixes the sign of a pressure, the order of the plies and the sign of the moments: a positive moment stretches the
  side to which the normal points.
- The material direction 1 is the direction of increasing {math}`u`, or the projection of a given vector, turned by a given angle about the normal. Stresses, strains and resultants are counted along it too. In faces from CAD {math}`u` can run anywhere,
  so give `direction=` to `Laminate` and `isotropic` there.
- Units are those of the user, if they fit together: N, m, kg, s, Pa, or N, mm, t, s, MPa. Frequencies are angular (radians per time), ply angles are in degrees and derivatives with respect to them per degree.
- Results at points have one row for each point, also for a single one: `shell.displacement(d, (1, 0.5))` has the shape (1, 3).
- Strains, resultants and stresses are those of the analysis that gave the displacements: linear for `static().d`, for modes and for small vibrations (`transient(linear=True)`, `harmonic`), complete for the states of a nonlinear path. The array remembers where it comes from, also after `2 * d`, `d[:n]`, `d1 + d2`, `sum([d1, d2])` or `modes @ q`; copied into a plain array
  (`np.array(d)`, a file) it does not, and needs `linear=True`. Modes and small vibrations *about a state of a nonlinear path* have strains that depend on that state: they are refused with the way to compute them. The terms of second order in a linear solution are an error: a panel that bent under a force beside its axis showed 5 % more force than there was.
- Edges are called `u0`, `u1`, `v0`, `v1`, after the parameter that is constant on them and its first or last value.
- Unknowns are ordered x, y, z of the control point `i * nv + j`. Matrices are returned for all unknowns; the supports enter through
  {attr}`~structiga.Shell.reduction`.

## Supports

Control points on an edge are the only ones that move it, so {meth}`~structiga.Shell.fix` on an edge holds the whole edge. Rotations are held by the
second row of control points: {meth}`~structiga.Shell.clamp` and {meth}`~structiga.Shell.symmetry` explain how and what is exact. All supports are linear
constraints that are eliminated, not penalised, so they do not harm the conditioning, and {meth}`~structiga.Shell.constrain` accepts any other.
The directions of {meth}`~structiga.Shell.fix` are those of space, or with `"normal"`, `"across"` and `"along"` those of the shell at every point of the edge. {meth}`~structiga.Shell.straight` keeps an edge straight and lets it move.

With transverse shear a support is *soft* or *hard*: on a soft one the director can turn along the edge. Handbooks and the thin theory mean the hard one, `hard=True`. The difference is some tenths of a percent in thin plates and 5 to 15 % in sandwiches; without a choice the support is soft, and the analysis estimates the effect and warns above 2 %, see {mod}`structiga.checks`.

## Transverse shear

`Shell(patch, section, theory="shear")` adds the transverse shear strains. Use it for sandwiches at any usual thickness, for laminates that are soft in shear, and for thick shells. All analyses,
gradients and joints are the same, and a {class}`~structiga.Structure` may mix both theories.

The two covariant shear strains {math}`\gamma_\alpha` are the new unknowns, as in the hierarchic shells of the group of Bischoff (references in {class}`~structiga.Shell`), and not a rotation.
Three reasons:

- *No shear locking.* A thin shell has {math}`\gamma \to 0`, and this puts no condition on the displacements. With a rotation as unknown, {math}`\gamma` is the difference between a rotation
  and a slope, and different functions must cancel. Here a plate or a hinged curved shell with {math}`h/a = 10^{-4}` differs from the thin shell by less than
  1e-6 on any mesh. At a clamped or free edge of a curved shell the difference is larger while the mesh does not resolve the edge zone of width {math}`\sqrt{Rh}`, but more than a hundred times
  smaller than the error of the mesh, and it vanishes with it.
- *Rotations stay contained in the base vectors.* The shear strains are measured against the deformed surface, so they need no parametrisation of finite rotations and no update formula.
- *Symmetry.* Forces and tangent are derivatives of one energy, so the tangent is symmetric for all states.

The director is a unit vector made of the shear strains and the normal. This matters in sandwiches: the slope of the surface against the director is held by the shear stiffness alone. With a
director that is linear in {math}`\gamma`, a cantilever with a shear angle of 0.1 became unstable at the clamp, on finer meshes earlier. With the unit vector it follows
the exact beam to ten digits at a shear angle of 0.2.

The price is two more unknowns per control point: the stiffness matrix has 2.8 times as many entries and takes 2.3 times as long.

Supports hold the director instead of the normal. {meth}`~structiga.Shell.fix_shear` holds single components: on an edge that is supported along the normal, the component *along* the edge (hard
support), as in the solutions of Navier. `fix_shear(edges, "along")` does this for whole edges. Left free, it is a soft support, with a boundary layer as wide as the thickness; a sandwich plate of 0.8 x 1 m with a core of 20 mm (30 MPa) deflects 14 % more. {meth}`~structiga.Shell.clamp` and
{meth}`~structiga.Shell.symmetry` do what is needed for both theories.

## Poles

At a pole, as in the middle of a disk or a dome, one side of the patch is a point. The normal there is one vector, and so must be the director, although every control point of the side has its own shear strains. {meth}`~structiga.Shell.pole` ties them to one
tilt. `Structure.from_shape` does this by itself. A thick disk with a lateral load, whose shear force at the pole is not zero, agrees with the closed solution to 6e-8 for degree 4 and 8 elements. At the tip of a cone there is no
normal, and `theory="shear"` is refused.

## Laminates and sandwiches

{class}`~structiga.Laminate` takes the plies and computes {math}`A, B, D`, the mass and the transverse shear stiffness. The shear stiffness follows from the equilibrium of the layers, not
from a factor of 5/6: this factor holds for one homogeneous layer, for which the same formula returns it. Shear stresses come in two ways:

- {meth}`~structiga.Shell.stresses` distributes the shear forces over the plies. It has gradients and enters the failure indices. For plates bent in both directions, the smaller of the two
  components can be a quarter too large, because each force is assumed to come from bending in its own direction.
- {meth}`~structiga.Shell.interlaminar` integrates the equilibrium with the computed change of the strains. It converges to the three-dimensional solution of thin laminates, also with
  `theory="thin"`, but needs degree 3. Its gradients come from `measures.interlaminar` and `measures.delamination`, see [Gradients](gradients.md).

Error of the first-order theory against three-dimensional elasticity, simply supported square plates under a sinusoidal pressure, materials of Pagano:

| a / h | deflection, 0/90/0 | sandwich | frequency, 0/90/0 | the same, thin theory |
|---|---|---|---|---|
| 4 | +10 % | +3 % | | |
| 5 | | | -2.8 % | +91 % |
| 10 | +1.4 % | +0.5 % | -0.6 % | +33 % |
| 20 | +0.2 % | +0.1 % | -0.07 % | +10 % |
| 100 | < 0.01 % | < 0.01 % | | |

## Laminates that vary over the shell

An angle, a thickness or the offset can be a field in the place of a number:

```python
theta = si.SplineField("theta", np.full((5, 5), 45.0), chart=si.PlaneChart(), domain=((0, a), (0, b)))
t = si.SplineField("t", np.full((4, 4), 0.2e-3))
plies = [si.Ply(t, angle=x, **carbon) for x in (theta, -theta, -theta, theta)]
shell = si.Shell(patch, si.Laminate(plies))
shell = shell.with_fields(theta=new_values)                # the next design, without building the model again
```

- {class}`~structiga.SplineField` has control values and functions of its own, usually far fewer than the displacements. Without a chart it lies on the parameters (u, v) of the patch and moves with the surface. With a chart,
  such as {class}`~structiga.PlaneChart` or {class}`~structiga.CylinderChart`, it lies in space and one field covers many shells, also trimmed ones.
- {class}`~structiga.FunctionField` is a formula of the position with named numbers.
- Fields can be added and multiplied, so plies share them.

Every quadrature point then has its own stiffness, mass and thermal forces. All analyses work as before, and a constant field gives the numbers of a constant laminate to rounding. Joints take the stiffness at their own points.

A steered tow has a constant width. Where neighbouring paths are shifted copies along an axis, they come closer by the cosine of the angle, and the overlaps, taken as smeared, make the ply thicker: {func}`~structiga.steered_thickness` gives
{math}`t = t_0 / \lvert \cos(\theta - \varphi) \rvert` as a field. It warns if the angle changes across that axis, where the formula does not hold.
{meth}`~structiga.Shell.fiber_curvature` gives the curvature of the paths, which a machine limits, and their divergence, which tells how fast gaps and overlaps grow. Both have gradients.

### Stresses between the plies

`interlaminar` follows from the equilibrium of the layers, {math}`\tau_{\alpha 3} = -\int \sigma_{\alpha\beta,\beta}\, dz`. In a laminate that varies, the stiffness of a ply changes from point to point, and this loads the interfaces even where the resultants are constant. The equation is integrated up to surfaces at a constant share t of each ply, which are
inclined if the thickness changes:

```{math}
T_\alpha = -\Big(\int_{z_0}^{z(t)} \sigma_{\alpha\beta}\, dz\Big)_{,\beta} = \tau_{\alpha 3} - \sigma_{\alpha\beta}\, z_{,\beta} ,
```

where T is the traction on such a surface per area of the reference surface. It is zero at both faces, and only first derivatives of integrals are needed. The result has the stresses in the axes of the laminate at that point. The mean over the thickness is no longer the shear force divided by the thickness, because an inclined ply carries a part of it with
its membrane force. A wedge under a force and a moment at its tip agrees with the exact solution of Michell up to the square of the angle.

The theory is that of slow changes: thickness and angle must vary over lengths that are large against the thickness. A ply that ends (a drop) has a stress concentration at its end that this theory does not contain. The direct form of the gradients is refused for fields with a chart.

## Membrane locking

A thin curved shell bends almost without stretching. Splines of low degree cannot do this on a coarse mesh, and are far too stiff. This has nothing to do with transverse shear, and both theories
behave alike. Error of the compliance for {math}`R/h = 1000` (`verification/convergence.py locking`):

| Problem | Degree | full, 4 x 4 | 8 x 8 | 16 x 16 | Greville, 4 x 4 | 8 x 8 | 16 x 16 |
|---|---|---|---|---|---|---|---|
| pinched hemisphere | 2 | -100 % | -98 % | -72 % | -98 % | -46 % | -3.5 % |
| | 3 | -95 % | -25 % | -1.1 % | -37 % | -1.9 % | -0.6 % |
| | 4 | -23 % | -1.4 % | -0.1 % | -2.6 % | -0.8 % | -0.04 % |
| | 5 | -3.5 % | -0.6 % | -0.03 % | -2.3 % | -0.4 % | -0.04 % |
| Scordelis-Lo roof, thinner | 2 | -72 % | -40 % | -7.1 % | -15 % | -0.5 % | -0.1 % |
| | 3 | -28 % | -2.7 % | -0.04 % | -11 % | -0.9 % | -0.07 % |
| | 4 | -5.3 % | -0.1 % | < 0.01 % | -2.0 % | -0.08 % | 0.08 % |
| | 5 | -0.8 % | < 0.01 % | < 0.01 % | -0.5 % | 0.02 % | 0.09 % |

The first remedy is a higher degree. For degrees 2 and 3, `quadrature="greville"` takes one point per function instead of {math}`(p+1)^2` per element. It removes most of the locking, keeps
the rank of the stiffness (six rigid motions and no other mode without energy), and the assembly is about eight times faster. Because the integrals are no longer exact, an error of 0.1 to 0.4 % remains at free edges, so with fine meshes or degrees 4 and 5 full integration is better.

`quadrature` also takes any list of points and weights. This is the interface for trimmed patches.

## Limits

- `theory="thin"`: no transverse shear strains. For a plate, the error of a frequency is of the order of {math}`(h/L)^2`, with {math}`L` the half wave length, and larger
  for laminates that are soft in shear;
- small strains with arbitrary rotations, because {math}`A, B, D` are constant between Green strains and second Piola-Kirchhoff resultants. A shear angle ends the model at 90 degrees, and this is
  refused;
- thick curved shells: terms of the order {math}`h/R` in the stiffness are neglected. The frequencies of a cylinder with three waves around are 0.6 % low at {math}`R/h = 10` and 2.1 % at 5;
- very soft cores, with {math}`D / (H L^2)` above 1: the solution is almost pure shear, and coarse meshes are too stiff. At 10 the error with 8 x 8 elements is 1.2 % for degree 3 and 0.05 % for
  degree 4;
- one director for all layers: a very soft core between thick faces, wrinkling of the faces and stresses across the thickness need another model.

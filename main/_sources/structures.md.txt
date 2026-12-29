# Structures of several patches

A {class}`~structiga.Structure` joins several shells along curves. It has the same analyses, results and gradients as one shell, and each shell keeps its own
mesh, section, loads and supports:

```python
panel = si.Structure([skin, blade_1, blade_2])       # finds the common curves
d = panel.static().d
panel.displacement(d, (0.5, 0.5), shell=1)
panel.shells[1].resultants(panel.split(d)[1], (0.5, 0.5))
```

## From a CAD shape

{meth}`structiga.Structure.from_shape` makes the whole model from a structCAD shape:

```python
s = si.Structure.from_shape(shape, {"skin": skin_section, "rib": rib_section}, size=0.05)
s.clamp("root")                                          # edges by tag
s.add_edge_force(("skin", "rib"), (0, 0, 10.0))          # the edges at which the two meet
s.add_pressure("skin", 1e3)                              # faces by tag, along their normals: out of a solid
s.add_pressure("skin", 1e3, along=(0, 0, -1))            # the same downwards, whatever the normals are
s.fix((0, 0, 0), "xyz")                                  # a vertex, or any other point of a face
s.displacement(s.static().d, (0.3, 0.1, 0))              # at a point in space
```

Every face is one shell. All edges that faces share become joints, also T and cross joints, kinks, edges on the outline of a hole and lines inside a patch. So the faces must share their edges: use `Shape.fragment` in
structCAD to cut parts at their intersections. Parts that only touch are not connected. `fragment` cuts a skin along its ribs, so one part can be several shells: {meth}`~structiga.cad.CadStructure.shells_at` gives their numbers, and places in space need none. {class}`structiga.cad.CadStructure` lists the options and all methods.

The normals of faces that were drawn one by one, or mirrored, can be opposite. A pressure on both then pushes against itself, and a laminate that is not symmetric, an `offset` or the slope of a temperature lies on the other side. A warning names the faces.

After `shape.rebuild(...)` the thicknesses and loads of the design come from the model of the new shape, `si.cad.value(shape.model, expression)`. Numbers that were taken at other values of the parameters are refused.

### Supports on trimmed edges

An edge that covers a whole side of a patch is held exactly, by its control points. Every other edge is held by the same penalty as a joint. Errors of a simply supported square, cut at an angle of 17 degrees from a larger patch,
with {math}`n` elements over its side (`verification/trimmed.py square`):

| Degree, n | Deflection, {math}`\alpha = 10^2` | {math}`10^3` (default) | {math}`10^4` | Buckling load, {math}`\alpha = 10^2` | {math}`10^3` | {math}`10^4` |
|---|---|---|---|---|---|---|
| 2, 8 | 3.0e-2 | -5.3e-3 | -1.1e-2 | -2.2e-2 | 7.1e-3 | 1.2e-2 |
| 2, 16 | 4.6e-3 | -1.7e-3 | -2.7e-3 | -3.3e-3 | 2.1e-3 | 3.0e-3 |
| 3, 8 | 8.2e-4 | 9.5e-5 | -9.9e-5 | -7.0e-4 | -3.1e-5 | 2.1e-4 |
| 3, 16 | 1.7e-4 | 2.3e-5 | -4e-7 | -2.0e-4 | -6.2e-5 | -3.7e-5 |
| 4, 8 | 2.3e-5 | 1.2e-6 | -3.6e-5 | -6.6e-5 | -3.9e-5 | 9e-6 |

An untrimmed mesh of degree 2 has the errors 4.7e-3 and 1.2e-3 for 8 and 16 elements. The factor needs no tuning, because a joint is softer across the shell than along it, see below. With one stiffness for all directions the
deflection was 34 % too small for degree 2 and 8 elements.

The direction of the mesh against the edge has its own price, also without any support. At 45 degrees the error of degree 2 is up to 4.6 times that of a mesh along the edges. There the solution is still within 1.35 times the best
approximation that this mesh can give, in the norm of the energy.

### Eccentric joints

Shells are modelled at their middle surface, or anywhere else with the `offset` of a section. There are three ways to place a blade on a skin:

- the blade starts at the middle of the skin: a common edge, nothing else is needed. The material overlaps by half the thickness;
- the skin is modelled at its face with an offset section, and the blade starts there;
- the blade starts at the face of the skin while the skin is modelled at its middle: {meth}`~structiga.cad.CadStructure.tie` joins them by rigid arms along the normal of the skin.

The arms turn with the skin, so a rigid rotation of any size strains nothing. The length of the arms comes from the CAD shape with its derivatives. The second and the third way describe the same structure; a test compares them.
{func}`structiga.cad.panel_sections` takes thicknesses and offsets from `structcad.structural.stiffened_panel`.

## What a joint does

Two sides are kept together (displacement), and the angle between their normals is kept (rotation). The energy and the factors are in the Notes of
{class}`~structiga.Structure`. The angle is compared through its cosine and sine, so the same formula serves smooth joints, kinks of any angle and
joints that turn by any amount.

The displacements are held by springs in series, one for each side, and each side is as soft as its shell: {math}`A / h` in the plane of the shell and {math}`D / h^3` along its normal, with {math}`h` the size of the elements. This removes the locking of
oblique lines: functions that vanish along such a line vanish nearly everywhere, so a support with the stiffness {math}`A / h` along the normal takes the bending from the elements.

At a pole the elements have no width, and {math}`D / h^3` would have no limit along a joint that ends there. There {math}`h` stops falling inside the first row of elements. The factor depends only on the place in the patch, so the derivatives stay exact. A dome of degree 4 whose equations could not be solved to the needed accuracy before is now solved with an estimated rounding error of 3e-5.

The soft spring must not lie in the way of forces that another shell carries in its plane. A rib that ends at a skin which goes on as a web would hand its load over by the bending of the skin. So at a line where several shells meet

- shells that continue each other are joined directly, the others to the first shell;
- a side is soft along its normal only if every shell connected behind it continues it. Otherwise it has the stiffness of the plane in all directions;
- the same holds if the line runs into a support of this shell that the others lack: a blade that ends at the supported edge of a skin hands its reaction over there. Before this rule a panel of quadratic elements was 17 % too soft instead of 6 % too stiff; cubic ones changed by 0.4 %;
- the same holds if only this shell is supported there while others hang at it, or if a force acts on it that the others carry in their planes.

`add_edge_force` of a CAD structure puts the force on the shell that carries it best in its plane. A coarse wing box with degree 2 (elements of 0.1 for a chord of 1) is 0.6 % off the converged work.

The knots of the sides need not match. The points of a joint are Gauss points between all places where the curve crosses a knot line of either side.

With [transverse shear](shell.md) the directors are kept together and not the normals: the surface may form a small kink where the shear force jumps. Thin shells and shells with transverse shear can
be joined to each other.

## Penalty factor

The factor {math}`\alpha` has no unit, because stiffness, thickness and element size are already in the formula. Error of the deflection of the Scordelis-Lo roof,
divided into 2 x 2 patches with four different meshes (`verification/convergence.py penalty`):

| Degree, unknowns | {math}`\alpha = 10` | {math}`10^2` | {math}`10^3` | {math}`10^4` | {math}`10^5` |
|---|---|---|---|---|---|
| 3, 1668 | 6.3e-3 | 6.7e-4 | -5.9e-6 | -6.2e-4 | -3.3e-3 |
| 3, 3132 | 4.1e-3 | 4.4e-4 | 4.4e-5 | -1.7e-5 | -1.3e-4 |
| 4, 1968 | 5.6e-3 | 5.7e-4 | 5.8e-5 | 9.9e-6 | 3.0e-5 |
| 4, 3540 | 3.8e-3 | 3.8e-4 | 3.8e-5 | 3.6e-6 | -1.3e-6 |

The error falls like {math}`1/\alpha`. Large factors make coarse meshes too stiff at the joint, because sides with different functions can then
follow each other only by not deforming. The default of 1000 leaves less than 1e-4 here. This table holds for joints that are penalties (`coupling="penalty"`, or whenever `penalty` is given), and for the displacements of supports; the default, described below, does not have this error.

Whatever the factor, the error of the penalty is of the first order in the size of the elements. {func}`structiga.refinement.joint_error` gives it, see [](refinement.md).

## Joints by the forces of one side: the default

A penalty lets a joint open, with an error of about h / alpha of the first order. By default (`coupling="nitsche"` of `Structure` and `Structure.from_shape`) the forces {math}`q` and the moments {math}`m_b, m_t` of one shell, s, act at its edge on the opening:

```{math}
\Pi_J = \Pi_{penalty} - \int [\, q \cdot j + (m_b - e\, q \cdot b)\, \sin\theta + (m_t - e\, q \cdot t)\, z \,]\, dt
```

{math}`j` is the jump with the rigid arms, {math}`\theta` the change of the angle, {math}`z` the tilt of the normal against the line, {math}`e` the arm. The exact solution then satisfies the equations of the joint, so the results themselves, their gradients
and the forces of the joint have the order 2 (p - 1). The penalty that remains only keeps the energy positive. Its factor follows from the largest quotient of edge and area for polynomials on an element and is no option. Only one side gives its forces,
so several shells can meet at a line.

| three plates (blade), degree 3, 4 / 8 / 16 elements | penalty | `"nitsche"` |
|---|---|---|
| buckling | 1.1e-1, 8.5e-3, 7.7e-5 | 6.5e-2, 1.9e-3, 8.4e-5 |
| frequency | 4.3e-5, -7.0e-6, -4.7e-6 | 6.9e-5, 2.0e-6, 1.0e-7 |
| compliance | -2.0e-4, -3.8e-6, 2.8e-6 | -2.3e-4, -1.0e-5, -6.0e-7 |

The method works for thin shells and shells with transverse shear, for sections that vary, with a temperature, for shells that are both trimmed at the line, and in all schemes in time. For a disc set into a supported plate (both sides trimmed, meshes that do not fit), 6, 12 and 24 elements, the
energy differs from the series of Navier by

| degree | thin, penalty | thin, `"nitsche"` | shear, `"nitsche"` |
|---|---|---|---|
| 2 | -1.2e-2, -3.3e-3, -8.2e-4 | -1.3e-2, -3.4e-3, -8.7e-4 | -1.3e-2, -3.3e-3, -8.3e-4 |
| 3 | -8.6e-5, 5.6e-5, 3.4e-5 | -2.5e-4, -1.5e-5, -9.1e-7 | -2.3e-4, -1.5e-5, -8.6e-7 |
| 4 (4, 8, 16 elements) | 1.8e-4, 1.0e-4, 5.2e-5 | -2.7e-5, -5.8e-7, -1.7e-8 | -2.6e-5, -5.6e-7, -1.6e-8 |

(`verification/joint_orders.py`.) If the plate is five times as thick as the disc, the first meshes give no better results with either method: the edge of the disc is then nearly clamped, and a plate with a clamped hole and no joint has the same errors. From 24 elements on the order is back
(degree 3, 36 elements: -1.1e-5 against 9.1e-5 with the penalty).

### Which one to use

| errors of structiga, buckling / frequency / compliance | penalty | `"nitsche"` |
|---|---|---|
| blade, degree 2, 6 elements | 1.6e-1 / 1.1e-3 / -5.1e-3 | 7.0e-2 / 2.0e-3 / -6.9e-3 |
| blade, degree 3, 8 elements | 8.5e-3 / -7.0e-6 / -3.8e-6 | 1.9e-3 / 2.0e-6 / -1.0e-5 |
| hat, degree 2, 6 elements | 2.6e-1 / 2.5e-3 / -5.0e-3 | 1.2e-1 / 2.2e-3 / -4.5e-3 |
| hat, degree 3, 8 elements | 6.5e-2 / -2.3e-5 / 2.8e-5 | 1.5e-2 / 1.2e-6 / -4.3e-6 |
| hat, degree 4, 4 elements | 1.9e-1 / -5.0e-5 / 6.6e-5 | 1.5e-1 / 9.8e-8 / -1.7e-7 |

- **The default** for buckling at any mesh, for errors below about 1e-4, and for the forces in joints. In post-buckling, in contact across a joint and for coupled laminates with transverse shear the mesh of the shells sets the error, and the default is as good as the penalty or up to 20 % better.
- **`coupling="penalty"`** when time counts more than the error of the joints: by default the internal forces and a tangent take 1.1 to 1.4 times as long, most in small models with many joints, whole analyses 1.0 to 1.5 times (see [](speed.md)). Also for frequency and compliance on the coarsest quadratic meshes, where the penalty that the default needs for a positive energy
  makes the joint stiffer (blade above; hardly with 12 elements), and where results of nearly equal designs are subtracted: a web that is stiff in its plane and moves far with its skin leaves rounding of up to about 3e-9 of the result with the default, a tenth of that or less with the penalty. The derivatives themselves are not touched by it.

**Supports** by `add_support`, `fix` and `clamp` on trimmed edges hold the displacements by penalties and the rotation by the moment of the shell, unless `penalty` is given. Error of the energy of a clamped round plate whose edge cuts the elements, and of a supported plate with a disc,
elements refined locally at the line (`verification/penalty_places.py`):

| degree 4, 4 / 8 / 16 elements | penalty | default |
|---|---|---|
| clamped edge | 3.0e-3, 1.5e-3, 7.5e-4 | 7.9e-6, 1.7e-6, 5.6e-7 |
| locally refined joint | 1.8e-4, 1.0e-4, 5.1e-5 | -2.7e-5, -5.8e-7, -3.8e-7 |
| supported edge, displacements only (always a penalty) | 2.5e-6, 4.3e-7, 1.2e-7 | the same |

Penalties stay in these places; `Structure.nitsche_joints()` says which joints keep them:

- the displacements of supports: the last row shows what they cost;
- where two shells both go on over the line. There the mesh sets the error, not the penalty: smooth functions cannot follow the jump of the forces. Penalty factors of 1e3 and 1e5 give the same error, for a plate and a blade that cross 6.6e-4 at degree 4 with 16 elements, and 3.4e-7 if both are divided at the line. Divide them;
- the rotation at a support that holds two shells at one line, or that leaves the displacement along the normal free (the normal could then tilt along the line);
- beside a support or load of the shell's own along the line, beside a pole, and for elements about a thousand times narrower than the shell is thick. There the error of the first order is left.

`edge_force` needs some more control points across a shell at such a joint, and says so if they are missing.

At a line where shells meet at an angle, each holds the director of the other. `verification/director_3d.py` compares this with the exact three-dimensional solution of a skin with a blade: the frequencies differ by 4e-6 to 2.4e-3 for 4 and 8 half waves,
against 2.2e-3 to 1.1e-2 if the directors are free. For one half wave both treatments agree.

## Forces through a joint

{meth}`~structiga.Structure.joint_results` gives force and moment per length at the points of a joint, from its opening. {meth}`static().edge_force <structiga.analyses.Static.edge_force>` recovers the force from the equilibrium of the shell at the joint; it is more accurate, its resultant balances the loads to rounding, and
it has derivatives. Moments and membrane forces beside the joint come from `resultants`, their derivatives from `measure_gradient`. Supported plate, divided into 12 and 24 cubic elements, with `coupling="penalty"` against the closed solution: force 9e-3 and 1.2e-4 (3.7e-5 on the finer mesh by default), moment from the joint 2e-2 and 2.7e-3, moment from
`resultants` 3.3e-3 and 8.5e-4 (`tests/test_edge_force.py`).

## Before the first analysis

- Edges that miss each other by more than the tolerance, 1e-6 of the size of the two patches, are not joined. If they are closer than 1e-4 of that size, a warning says so.
- Of two shells at a joint the softer one gives its forces, and of equally stiff ones the one with the larger elements: errors were 4 to 14 % smaller than with the other side (`verification/joint_sides.py`). Only between elements
  whose sizes differ by less than a tenth the order of the shells decides; another order is then another discretisation, whose difference vanishes with the error of the mesh. Where three or more shells meet, the others are joined to the first of them, with differences of the same kind (5e-4 with 2 elements, 3e-5 with 8). A spring or a mass at a joint sits on the shell to which the others are joined, of two on the stiffer one, whatever the order.
  Another orientation of a patch, another unit of length and the number of threads change nothing but rounding.
- Contacts and transferred loads belong to the structure: a shell that is a member refuses them. Loads, supports and temperatures are given to the shells.
- The kernel works with copies of the control points and sections. They are read-only: a changed design is a new model, or one made by `with_fields` or `imperfect`.

## Contact

In the nonlinear analysis shells may touch rigid bodies or each other. Without friction:

```python
s.add_contact(0, si.contact.Cylinder(1.0, (0, 0, -1), (0, 1, 0)))      # shell 0 and a rigid body
s.add_contact([1, 2], 0)                                               # shells 1 and 2 above or below shell 0
path = s.nonlinear(initialInc=0.1)
s.contact_results(path.d[-1])                                          # pressures, gaps and forces
```

The faces touch, not the reference surfaces. The pressure is the overlap times a stiffness that follows from the sections and the mesh; there is nothing to choose, see {mod}`structiga.contact`. Rigid bodies allow any sliding. Between
shells the opponent of a point is found once, before the load: the shells may move and turn as far as they like together, but slide little. A warning says when they slide farther than an element.

The solver sees the shell only at the ends of a load step. A step in which it jumps over a sphere or a cylinder, or over itself, is refused by `nonlinear`: take a smaller `initialInc` and `maxInc`. `quasistatic` and `transient` shorten the step themselves. A body that is smaller than the distance of the watched points can still slip through.

### Large sliding and friction

With `sliding=True` the closest points are found again in every state, on all shells that are given as opponents. With `friction` they slide in any case:

```python
s.add_contact(0, [1, 2], sliding=True)                                 # over the joint of the shells 1 and 2
s.add_contact([0], [0], sliding=True)                                  # a shell and itself; for a single Shell: add_contact("self")
s.add_contact(0, body, friction=0.2, shear_limit=2e6)
from structiga.dynamics import Point

path = s.quasistatic((0, 1, 2), loads=[(s, press), (pull, drag)])      # factors as functions of the time
path.gradient(Point((1, 0.5), (0, 0, 1)), time=2.0)                    # back through all steps
path.contact_results(2.0)                                              # tractions, slip, places of the closest points
```

The distance to a surface with its borders is a continuous function of the place, so the force has no jump at the borders of elements, patches and trimmed faces; at a free edge it turns around the edge, as if this were round. Both sides of a shell can be touched.
Opponents that are joined smoothly and have equal faces form one surface; others are touched one by one, so a point in a corner feels both walls.

With friction the state depends on the way of the loads. `nonlinear` refuses it; `quasistatic` and `transient` follow the way. The slip is measured from step to step at the faces, not in the reference surfaces, and turns with the opponent. The formulas are in
{mod}`structiga.sliding`.

The gradients are those of the discrete path. Where a point opens, closes, sticks or starts to slip exactly at the end of a step, the result has a kink and no derivative: this is refused. The attribute `nearest` of the path tells how close a point came. A large
change of the design crosses such kinks.

### Moving and free rigid bodies

A body may move on a given way: its displacement and its turn are functions of the time in `quasistatic` and `transient`, and of the load factor in `nonlinear`. In `transient` it may also fly freely, with a mass and an inertia:

```python
punch = si.contact.Sphere(0.1, (0.5, 0.5, 0.11)).moving(lambda t: (0, 0, -0.02 * t), turn=lambda t: (0, 0, 0.3 * t))
s.add_contact(0, punch, friction=0.1)                                  # shell 0; for a single Shell: add_contact(punch, ...)
path = s.quasistatic((0, 1))                                           # the way against the force: path.contact_results(1.0)[0]["force"]

ball = si.contact.Sphere(si.Value(0.01, {"R": 1}), (0.5, 0.5, 0.02)).free(mass=si.Value(0.03, {"m": 1}), velocity=(0, 0, si.Value(-5.0, {"v": -1})))
panel.add_contact(0, ball)
hit = panel.transient(times, step=1e-5)
hit.bodies[0]["velocity"], hit.momentum(), hit.energies()              # with those of the ball
hit.gradient(Point((0.5, 0.5), (0, 0, 1)), how="pnorm").parameters     # for m, v and R
from structiga.bodies import RigidMotion
hit.gradient(RigidMotion((0, 0, 1), of="velocity"), time=times[-1])    # of the ball itself
```

A sphere has the inertia of a full ball by default; other bodies turn only if `inertia` is given. Mass times acceleration, less the constant force, is the force of the contact. The bodies are rigid: the flattening after Hertz is not contained. With a moving
body `nonlinear` knows load control alone, without limit points, branches, frequencies and first failure. Rigid bodies touch shells, not each other, and the functions of a given way have no derivatives.

### Enough points?

The force can only act at the watched points. If the contact is narrower than an element, as at a small support or under a ball, it is wrong. Every analysis estimates this error from its own solution (`error` in `contact_results` of the analysis). With `density="auto"`, the default, it
solves again with more points near the contact where the error is above 2 % (5 % for the force in a time step). If that is not enough, or the density is given, a warning names the pair, the place, the error and the density that is enough. The estimate does not contain the error of the
shell itself: a ball on a coarse mesh needs small elements as well. In long time integrations it is made at one step, that with the largest pressures. For differences or an optimisation give the density that was found, see {mod}`structiga.resolution`.

Where a shell touches itself, the points of both faces are watched, and each face gives half of the force. The pressure between the faces is the sum of the `pressure` of both, about twice each of them.

Limits: the opponents need sections that do not vary and functions without corners at knots. A shell that touches itself does not see an opponent closer than about five thicknesses along the surface, and two of its edges that meet edge on are not looked for from afar.
Refused as well: the energy-momentum scheme, a damping by the stiffness, and all linear analyses.

Checked with a belt on a drum, a block on an incline, a strip between two round supports and a hairpin, see [Verification](verification.md). The [panel over a support](notebooks/panel_over_support) is sized with friction, and a [panel that buckles](notebooks/panel_onto_support) comes down on one.

With laminates that vary, the face follows the thickness and the offset at every point, and the stiffness of the contact those of the sections there. The gradients contain both.

Gradients of nonlinear results contain the contact, also for the numbers of the rigid body and for moving outlines. The linear analyses do not know the contact, and refuse gradients in a structure that has one. A strip pressed on a floor and
a strip wrapped around a cylinder agree with the beam solutions to 2e-5 and 1e-8 (`tests/test_contact.py`). The [example](notebooks/contact) shows both kinds.

## Other joints

- **Common control points**: `join(a, b, displacement="shared")` makes the control points of two equal edges move together, exactly. The angle is still kept by the
  penalty.
- **Hinge**: `join(a, b, rotation=False)`.
- **Inside a patch**: a blade may stand on any parameter line of the skin, for example `join((1, "v0"), 0)` or `join((0, ("v", 0.4)), 1)`.
- **Any curve**: {class}`structiga.joints.Joint` takes the points of the curve on each patch, the tangents and the weights as plain arrays, and
  {meth}`~structiga.Structure.add_joint` joins the shells there. This is the only interface between geometry and coupling.

The finder joins every pair of edges that coincide, so it also closes a slit. For such models use `joints="none"` and {meth}`~structiga.Structure.join`.

## Meshes at stiffeners

At a blade the bending moment of the skin jumps. Smooth splines cannot follow this, and the convergence becomes slow. Knots of multiplicity {math}`p - 1` on the
line of the blade allow the jump, or the skin is divided there into two patches. Lowest buckling load of a skin with three blades, degree 4; the finest finite element model, 80 x 72
elements with 44226 unknowns, gives 71923 N:

| Skin | Elements | Unknowns | Load (N) |
|---|---|---|---|
| smooth at the blades | 8 x 9 | 1224 | 75675 |
| smooth at the blades | 16 x 36 | 3588 | 72648 |
| knots of multiplicity {math}`p - 1` | 8 x 12 | 1548 | 72296 |
| knots of multiplicity {math}`p - 1` | 12 x 18 | 2316 | 72172 |

## Gradients

All terms of the joints are contained in the gradients: their factors change with the shape and with the sections. The gradient of a structure has one part for each shell, and
`parameters` sums the shells that share a name.

In a structure from a CAD shape the points of a joint move over the patches when the design changes, and the gradients contain this motion: a blade may slide over an undivided skin.

Joints that structiga finds between patches keep their parameters {math}`(u, v)`. A design parameter must then move both sides alike. The height of a blade does. A blade that slides over
an undivided skin does not, and `parameters` refuses it with the distance by which the sides part. Divide the skin at the blade, as the [example of the stiffened panel](notebooks/stiffened_panel) does, or use a CAD shape.

## Threads

{func}`structiga.threads` sets the number of threads for the matrices, the gradients and the solution of the equations, see [](speed.md). The results are equal to the last bit for any number. The threads of the BLAS that NumPy uses are another matter: they change the last digits of what is done outside of structiga, and an optimiser that is stopped early can end at a slightly other design; `OPENBLAS_NUM_THREADS=1` or `MKL_NUM_THREADS=1` holds them.

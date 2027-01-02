# Design of structiga

## Decisions
- **Own package** (author, 2026-12-24). structCAD supplies geometry and its derivatives, structsolve the solution algorithms; laminates enter as
  A, B, D matrices and mass per area, e.g. from structfea. Neither is needed to import structiga: the kernel takes plain arrays
  (degrees, knots, control points, weights).
- **C++17 kernel with a Python interface**, as structCAD. The strain and energy functions are templates of the number type, so that the derivatives with
  respect to the geometry come from the same code as the matrices. Matrices are returned in SciPy sparse form.
- **Checks of the documentation**: `doc/check_docs.py` holds docstrings, defaults and the API page together, `tests/test_docs.py` runs the examples and looks for files and lists, `tests/test_supported.py` tries every cell of the tables in `doc/source/supported.md`. The numbers of the other tables come from the script that the text names; nothing compares them by itself.
- **Documentation**: Sphinx with MyST-NB, four levels as in structfea, hosted on GitHub Pages with one folder for each release and one for the development version (`doc/deploy.py`, the same in structfea and structCAD).

## Rules of the public interface
The rules of structCAD (its `docs/DESIGN.md`) hold here too, so that both read as one tool. In addition:
- *Order of arguments.* Sizes, place, directions, options: `Sphere(radius, center)`, `Cylinder(radius, origin, axis)`, `Plane(origin, normal)`, `Patch(control, degree, knots, weights)`. What has an obvious default may be left out; rare options are for keywords only.
- *One word for one thing.* Loads are `force`, `moment`, `pressure`, `acceleration`; materials `E`, `nu`, `rho`, `alpha`; the name of a design parameter ends with `_name` (`h_name`). American spelling in names (`centers`, `fiber_curvature`, `generalized-alpha`).
- *Numbers with a derivative.* What defines the design (thickness, angle, material constant) takes a number, a `Value` or a field. A derivative that cannot be given is refused and never left out in silence.
- *Places on a patch* are pairs `uv` of its parameters; edges are `"u0"`, `"u1"`, `"v0"`, `"v1"`, corners `"u0v0"`. A result for one point keeps the shape of a list with one point.
- *Units.* Any consistent set; angles of plies in degrees, as in the notation of laminates, all other angles in radians.
- *No wrong result without a message.* An argument that would have no effect, or a load that is zero because of its shape, is an error that names the function, the argument and the call that works.
- *Results do not depend on rounding.* The first component of a mode larger than half of the largest one is positive.

## First element: Kirchhoff-Love shell, total Lagrangian, three displacements per control point
No rotations as unknowns, so finite rotations need no parametrisation and no update formula: they are contained in the deformed base vectors.
- mid-surface X(u, v) = sum R_i P_i, deformed x = X + sum R_i d_i; base vectors a_1, a_2, unit normal a_3
- membrane strain: half the change of the first fundamental form; bending strain: the change of the second fundamental form; both exact for any displacement
- St. Venant-Kirchhoff law through A, B, D in a local orthonormal frame with a material direction: small strains, arbitrarily large rotations
- internal force = first variation of the energy, tangent stiffness = second variation, both complete (material and geometric part), so Newton converges quadratically
- linear stiffness K = tangent at d = 0; geometric stiffness KG = derivative of the tangent along the linear solution; consistent mass matrix
- needs C1 between elements: degree 2 or more inside a patch; between patches: coupling (below)

## Gradients
Unknowns q, control points P, design parameters p. All are exact derivatives of the discrete equations, not of the continuous ones.
- dK/dP, dM/dP, dKG/dP, dfint/dP, dfext/dP. The full third-order objects are large: the main form is the product that design needs, computed element by element without
  storing them: `a' (dK/dP) b` for all P at once (adjoint, eigenvalues), and `(dK/dp) ` as a sparse matrix for one given direction dP/dp
- structCAD gives dP/dp (and dw/dp); the chain rule gives gradients with respect to CAD parameters
- results: compliance, displacement, stress, volume and mass, natural frequencies, buckling loads (with the derivative of the prestress), repeated eigenvalues,
  points on a nonlinear path at given load, and limit loads

## Order of work
1. Kernel, single patches, all analysis types, all gradients of the matrices (agent `iga_core`)
2. Coupling of patches (penalty with a parameter that scales with material and size; then Nitsche), also non-matching, kinks and T-joints: stiffened panels
3. Trimmed patches: quadrature on the cut elements from structCAD, stable small cuts, conditions on trimmed edges
4. Reissner-Mindlin shell with finite rotations for thick laminates; higher-order integration rules; locking
5. Shape optimisation examples, results back to structCAD (deformed CAD directly from the control points)

## How the first step is built (`iga_core`)
- **Point functions** (`src/shell.hpp`): the energy of a point depends on the derivatives of the reference and of the deformed position, G and g (15 numbers each). Its gradient
  with respect to both and its Hessian with respect to g are written by hand, as templates of the number type. Everything else is these two functions with nested dual numbers:
  KG is the Hessian along the linear solution, dK/dp the Hessian along dP/dp, and `a' (dK/dP) b` the *gradient* along a and b. The last is why the adjoint form is cheap: one evaluation gives
  the derivative with respect to all 30 inputs, less than one assembly of K for cubic elements.
- **Assembly** (`src/assemble.hpp`): surfaces, edges and points are tensor products of one-dimensional rules, so all loads share one loop. The sparsity is known from the degrees,
  so entries are added in place and no triplets are sorted.
- **Weights**: their derivatives are included, because the opening angle of an arc changes them: `df/dw_i = R_i (f_i - f) / w_i` for every field f.
- **Faces of structCAD** give corner points and edge middles as expressions; the net is an analytic function of them and is differentiated by complex steps. For spline
  faces the derivatives were missing in structCAD at that time. Step 3 replaced this.
- **Supports** are eliminated constraints with constant coefficients, so they need no derivative. The exact clamp turns with the geometry; step 4 added its part.
- **Newton in thin shells** needs many iterations for large steps (see `doc/source/analyses.md`); step 2 added the mixed iteration.

## How the second step is built (`iga_coupling`)
- **One kernel model for all**: `Model` in C++ holds patches and joints, one sparsity and one numbering; a `Shell` is a model with one patch. Analyses and gradients are written
  once, in the Python class `Model`, so a structure has everything that a shell has.
- **Joints** (`src/joint.hpp`): the energy of a point depends on the first derivatives of both sides. As for the shell, its gradient and Hessian are templates, and the derivatives of all
  matrices come from nested dual numbers. The penalty factors are functions of the geometry and the sections and are differentiated too.
- **Interface**: a joint is points (u, v) on each patch, tangents and weights (`structiga.joints.Joint`). Whoever finds a curve, the finder here or the CAD kernel, fills these arrays. For trimmed
  patches nothing in the coupling changes.
- **Penalty, no Nitsche** (until `iga_joint3`, see there): measured in `doc/source/structures.md`. The error is below 1e-4 at the default factor. Step 5 separated the factors along and across the shell.
- **Fixed joint points** (step 3 added the motion): (u, v) do not change with the design. A blade that slides over a skin needs d(u, v)/dp from the geometry; the term to add is the derivative of the joint energy with
  respect to (u, v), which needs one more derivative of the functions.
- **Threads**: strips of elements in two colours. The strips depend on the mesh only, so the results do not depend on the number of threads.
- **Mixed Newton**: the forces in the geometric stiffness come from the strains linearised at the last iterate. Only the tangent changes. Treating the membrane part alone was tried and left out.

## How the third step is built (`iga_trimmed`)
- **All geometry from structCAD** (`python/structiga/cad.py`): `splines`, `trimmed_quadrature` and `edge_quadrature` give patches, points and their derivatives. structiga only turns them into the arrays that the kernel
  already had. `Patch.from_face` uses the same data; the former guess of control points from corner points is gone.
- **Moving outline**: Reynolds transport. The integrand of every adjoint form is evaluated once more at the points of the outline and multiplied by the swept area. Moving the quadrature points instead would need their derivatives inside
  cut elements, where the topology of the cut can change.
- **Moving joints**: the energy of a joint point is differentiated with respect to 11 numbers per side (the place, the tangent, ...), which need second and third derivatives of the functions. Supports and loads along curves are joints with one side.
- **Cut elements**: extension of inner functions only for slivers, else diagonal scaling. Ghost penalties were left out: they add a stiffness that must be tuned for membrane and bending, and every matrix and gradient would need
  it. Extension of all outer functions, as in the original method, was left out: it lowers the accuracy of coarse meshes and jumps by more when a function changes its class.
- **Buckling**: the shapes from CAD bend before they buckle, and there the derivative of the complete tangent gives load factors that are far too low. The default is now the stiffness of the stresses only.
- **Rigid arms** compare the ends `u + e (a3 - A3)`, so they need no rotation variable.
- **Edges**: Gauss rules of the degree 3p. With 2p + 1 points, results had a kink where the end of an edge passed a knot line.
- **Left out**: derivatives of a maximum over points of a trimmed shell (points come and go). Shear deformable shells at poles and weaker penalties along the normal came with step 5.

## How the fourth step is built (`iga_shear`)
- **Formulation**: hierarchic. The covariant transverse shear strains are unknowns with the functions of the patch, on top of the displacements of the thin shell. A rotated director would need a
  parametrisation of rotations and lock in thin shells; here the thin limit puts no condition on the displacements. The reasons are in `doc/source/shell.md`.
- **Unit director**: `t = y_al a^al + (1 - y.y)^(1/2) a3`. The version linear in y was built first and left out: its error y^2 / 2 times the moment loads the surface at a clamp, where only the
  shear stiffness holds it, and Newton stopped earlier on finer meshes. With the unit vector the row of a clamp, `a_1 . A3 = y_1`, is linear and exact.
- **Kernel**: the same two point functions with six more inputs (y and its first derivatives); all matrices and derivatives follow from them as before. The unknowns y follow after all
  displacements, so results and loads of the displacements keep their places, and thin and shear shells mix in one model.
- **Joints** compare directors in the place of normals.
- **Quadrature** is an input of a patch: rules per direction, or a list of points and weights, which the kernel sorts into elements. Elements without points are skipped. Step 3 needs only to make this list.
- **Locking of the membrane**: Greville points for degrees 2 and 3, else a higher degree. Gauss rules with p points help only for p = 2; Gauss-Greville rules had no clear gain and some negative weights.
- **Measures** (`measures.py`) are linear maps of the strains, then a function of them; so one kernel function (derivative of a weighted sum of strains) serves all stress gradients.
- **Limit points**: Newton for the equilibrium together with a bordered singular tangent; the derivative of the tangent along two vectors existed already for the eigenvalues.
- **Left out**: terms of the order h/R in the stiffness of thick curved shells, stretch across the thickness, the shear angle in the rotary inertia of a loaded state.

## How the fifth step is built (`iga_robust`)
- **Joints**: compliances of the two sides in series, `K^-1 = sum_s (h / (2 a A) I + (h^3 / (f D) + h / H) / (2 a) n n')`. f was measured by degree (0.1, 10, 1000 for 2, 3, 4) and is no option. The normals turn with the shell, so rigid motions cost nothing.
- **Which side is soft** (`joints._soft`): the spring along the normal is a bending stiffness, so it must not carry what another shell carries in its plane. The first version had it on all sides, and a coarse quadratic wing was seven times too soft. The rule looks at
  everything that meets at a line, once after each change of the model. The flags are constants for the gradients.
- **Means of high order**: the points in the cut elements are refined until the mean has converged, so that the transport of the exact integral is the derivative of the returned number. A mean that does not converge to 1e-4 is refused.
- **Linear equations**: equilibration, iterative refinement, componentwise backward error. The accuracy is estimated from three solutions with rounding noise in the *full* stiffness matrix: large terms cancel when constraints are eliminated, and noise in the reduced matrix
  missed this at poles by a factor of 100.
- **Poles**: linear constraints between the shear variables of the side; their coefficients depend on the geometry and are differentiated.
- **Interlaminar stresses**: resultants interpolated at Greville points, then differentiated. This is smoother than derivatives inside the elements and gives a linear map with an exact adjoint.
- **Contact**: the penalty is the missing stiffness across the thickness, plus a term of the element for curved opponents. Cut elements are watched at fixed cells whose area changes, because moving points have no simple derivative.
- **Left out**: contact in linear analyses, shear theory at the tips of cones. Friction and large sliding came with `iga_contact`, Nitsche's method with `iga_joints`.

## How the sixth step is built (`iga_postbuckling`)
- **Imperfections** (`imperfect.py`) move control points; the kernel copies the model with its joints and rules. Conditions that depend on the geometry (clamps, poles) are made again. Amplitudes are ordinary design parameters. On trimmed shells functions are fitted inside the material.
- **Fourth derivative of the energy**: adjoint kind 4 in the kernel, by one more level of dual numbers. It gives the exact b and the derivatives of the buckling load about a loaded state. No difference quotients.
- **Critical points** (`postbuckling.py`): inertia of the tangent from the pivots of a symmetric factorisation, bisection, then Newton. Branch points use a system with one unfolding force along the mode; its value at the end tells whether the path branches. The transposed system gives the gradient, and refuses parameters that act as imperfections.
- **Checked against the path**: Newton can run to a neighbouring critical point. A maximum must not lie below its two states, a branch point must lie between them. A jump of the solver to another path is found by going on from the last good state with short steps. A continuation of the critical point from one amplitude to the next was built and
  removed: it was ten times faster but could not tell whether another point comes first.
- **Koiter's method** with several modes: exact third and fourth derivatives, second order fields orthogonal to all modes, a small arc length solver for the reduced energy.
- **Temperature**: a load, linear in the strains, so all derivatives of the energy serve it as well. Its load stiffness is symmetric.
- **Inertia relief**: orthogonality to the rigid motions in the mass instead of a chosen support.
- **Plane of symmetry**: the penalty of a clamp also held the turn of the normal in the plane, with an energy of the fourth order. Linear results did not show it; limit loads were 3 to 4 % too high and grew with the penalty. The comparison with finite elements found it.
- **Left out**: edge moments in the expansions, gradients of the buckling load about a loaded state with a follower pressure. Laminates that vary along the shell came with the seventh step.

## How the seventh step is built (`iga_tailored`)
- **A law at every point**: a table of 33 numbers for each quadrature point (21 of A, B, D, 3 of the transverse shear, 3 of the density, 6 of the temperature) takes the place of the one law of a patch; without a table nothing changes. The kernel does not know fields.
- **Gradients**: the adjoint forms return the derivatives with respect to the numbers of the table. `varying.Laminates` leads them back through the laminate, once for all plies, and `fields` through the matrix of the functions. The transverse shear stiffness, an inverse of an integral over the
  thickness, has a derivative written backwards. The number of control values does not enter the time. Fields with a chart depend on the position, so they add to the derivative of the shape.
- **Fields are functions of (u, v) or of the position**, not values at quadrature points: joints, outlines, measures and other meshes evaluate the same field at their own points.
- **Curvature of the paths** is a measure without displacements; its derivative needs the slope of the field and the second derivatives of the surface.
- **Loads without a potential** (a pressure that follows a free edge): no law of inertia. The negative real eigenvalues are counted; the symmetric part of the tangent bounds how far from zero they can lie (theorem of Bendixson), so the count is complete. The systems for critical points had left and right vectors from the start.
- **Two opposite points in one step**: the quotient w . J v for the three lowest modes of the later state with its exact slope at both ends. Matching the modes of both ends does not work at the first state of a path, where all eigenvalues are 1.
- **DTRSV**: a Newton iteration for a limit point that diverges gives a matrix with NaN. SuperLU finds no pivot in it, goes on with a supernode of more columns than rows, and calls BLAS with a negative size. Its error was caught, so results were never wrong. `analyses._lu` refuses such matrices before
  SuperLU sees them.
- **Contact with line search**: full Newton steps wander while points close and open. A change of a thickness by 1e-13 decided whether they arrive. The line search is now the default with contacts.
- **`knockdown`** stops at the first critical point and does not compute the others in the same step.
- **Tests**: a queue of independent parts for three processes. Models that are built again for a difference start from the state of the model itself (`tests/cad_shapes.py`, `state_next_to`).
- **Left out**: changes of the laminate in steps (ply drops) inside an element, Koiter's method for loads without a potential. Stresses between the plies and flutter came with the eighth step.

## How the eighth step is built (`iga_strength`)
- **Index of the first degree**: every criterion is solved for the factor of the stresses, so the index is proportional to the load, and 1 / index is the reserve factor. Limits of a p-norm mean the same for all criteria.
- **Points in cut elements**: the p-norm needs points that stay while the outline moves. They are the middles of cells, as for the contact. The first weight, twice the share of the cell, let cells with a few per cent of material into the bound with nearly full weight, since 0.05^(1/20) = 0.86; the stresses there are extrapolated and gave a bound 1.5 times the largest
  value inside, at every order p. The example with the hole found it. The weight is now zero up to a quarter of the cell.
- **First failure on a path**: a bordered system for equilibrium and index 1, from the nearest state of the path, by indices in between if one step fails. The bracket of the path is checked afterwards.
- **Zones and means** belong to the criterion and move with the geometry. The nearest point on a joint is found again in each evaluation; its derivative along the joint drops out.
- **Stresses between plies**: tractions on surfaces at a constant share of the ply, so only first derivatives of integrals over the thickness occur, and fields enter through their slopes. A constant laminate takes the old way.
- **Contact with fields**: heights and stiffness per point.
- **Forces that turn**: two kinds of load in the kernel. The direction is written with the tangents and the normal, and normalised, so the size stays.
- **Flutter**: search with the lowest natural modes, on loads 1 % apart, then Newton on the bordered matrix of the whole model. The double root without damping is g = 0 and dg/dmu = 0; no eigenvalue solver is trusted near it, because it finds a double eigenvalue only to the square root of the rounding error.
- **Left out**: flutter about a nonlinear state, forces at single points that turn, progressive failure, stresses between plies with a temperature, ply drops inside an element, `"largest"` as the measure of the first failure in trimmed shells (no derivative; the bound is used).

## How the ninth step is built (`iga_refine`)
- **Truncated hierarchical B-splines, not divided patches.** Three ways were open. Patches cut in two with joints between them need a penalty inside smooth shells, new joints and outlines for every refinement, and lose the smoothness that thin shells need. T-splines need special meshes to be linearly independent, and exact refinement can
  spread. Truncated hierarchical splines keep the sum 1, the sign, independence and the control points of the coarse mesh, and the coarse space is contained in the fine one, which the error estimate uses. Their price is a varying number of functions per element.
- **One matrix per element**: on its element every function is a fixed combination of the tensor B-splines of the level. The kernel gets all functions in one place (`Shell::basis2`), so matrices, joints, loads, contacts and gradients needed no new formula. Patches without local refinement take the old way.
- **Transfer without a solution**: coefficients of a finer level are values of the polar form of the coarse polynomial on one element.
- **Rules of the masks**: blocks of at least 3 x 3, at most two levels on an element, and elements without material that are divided with those beside them. Without the third rule K was singular after two levels at a hole. The extension must leave a complete mask as it is; the first version crept over the whole patch when it was repeated.
- **The model is replayed**: each call that defines supports, loads and joints is noted and repeated on the new mesh. Rules given as functions are replaced by the edges that they chose, and arrays are copied, at the time of the call. The first version called the rules again; a rule that used the variable of a loop chose other edges, and the loads
  cancelled without a message.
- **Planes of symmetry**: the ratio of the weights of the first two rows is not the same on all levels; the ratio less 1 times the slope is.
- **Error estimate by a finer model**, not by residuals and jumps inside the elements: it needs no strong form of the shell equations, holds for joints, supports and transverse shear, and gives a better value besides. It costs one larger solution, and it is no bound.
- **Joints at poles**: see `Structure._grow`.
- **Left out**: coarsening, different division along u and v, other degrees in some places, estimates for nonlinear paths.

## How the tenth step is built (`iga_dynamics`)
- **Two schemes in time.** Generalised-alpha is the default because it damps what the steps cannot follow and needs no new force. It is written with equilibrium at the end of the step and an auxiliary acceleration, so stresses, contact and adjoint need no state between the steps. The energy-momentum scheme is for free and tumbling shells.
- **Discrete gradient of the normal**: the known idea of mean stresses is exact for strains that are quadratic in the displacements. The curvature of a thin shell contains the unit normal and is not. The change of the normal over a step is a linear function of the changes of the base vectors with mean vectors as coefficients, and its transpose gives the force (`src/motion.*`).
  Quotients of the energy difference along the step, the other known way, were not taken: they divide by the size of the step and spoil the last digits of small steps.
- **Steps are pure functions** of the last state, so states that were dropped are computed again with the same bits, and the adjoint does not know whether a state was kept.
- **Start of an iteration**: the state predicted from the acceleration can stretch a thin skin, which cost up to 13 iterations and divided steps. The last state or the prediction is taken, by the smaller unbalanced force.
- **Many outer products, one gradient**: the derivative of a sum over the steps of x' M' y is a low rank matrix product. `linearized.Pairs` keeps few columns by a singular value decomposition, so the kernel is called a few times and not once per step. The nonlinear forces need one call for each step.
- **One linear model about a state** (`linearized.Linear`): harmonic and random vibration and panel flutter share its matrices and the adjoint of the state. The third derivatives of the energy come from the kernel as for the frequencies of loaded shells.
- **Random vibration** by the covariance as a product Q Q' and not by a spectrum of every result. The root mean square of von Mises stresses is a norm of a few displacement vectors, so the measures and bounds of the static analysis serve it.
- **Flow as a load**: piston theory gives a load stiffness and a load damping without symmetry, and `flutter` was generalised for the damping. So trimmed, stiffened and heated panels needed nothing of their own, and limit cycles come from the integration in time.
- **Transfer by rigid arms** and not by the shape functions of the source: the resultant, the moment and the work are exact for any two meshes. Measured pressures have no areas; they get a smooth function through the points instead.
- **Quadrature rules for means of stresses are kept** (`analyses._finer`): the states of a motion ask for the same divided rules again and again.
- **Left out**: energy conservation in contact, prescribed motions of the supports in time, derivatives by the size of the steps, loss factors that depend on the frequency, linear potential flow around Mach 1.

## How the contact with sliding is built (`iga_contact`)
- **Distance to a surface with its borders**, not a projection that ends at the border. It is continuous, so the force is, over joints, trimmed edges and free ends. The tangent changes there, which Newton's method with a line search bears.
- **Stiffness from the watched shell alone.** The spring of a moving opponent would jump from element to element.
- **Sides are remembered** from the last accepted state. A step of Newton's method can push a point through a thin shell; without the memory it stays there. For a shell that touches itself the opponent is the closest place above or below; the first version took the closest place at all, which was a neighbour, and the legs of a hairpin went through each other. Steps that are too long to
  see an opponent are refused.
- **Slip as the motion of two material points** that touched at the start of the step, at the faces. No coordinates of the surface enter, so joints need nothing special, and both tractions act at one place in space, which keeps the angular momentum to rounding.
- **Formulas at one point, derivatives by complex steps**, many inputs at once in numpy. One place holds the law, and tangent, adjoint and derivatives by the design follow from it. The closest point enters by one step of Newton's method, which is exact to the first order.
- **The elastic slip is part of the state** of a step, for `quasistatic` and `transient`, so steps stay pure functions and the adjoint with checkpoints works as before.
- **Newton's method for thin shells wants full steps, contact wants a line search.** Full steps for six iterations, then a strict line search. Without it points change between stick and slip without end when a load turns round.
- **Force at points**: a line contact narrower than an element is found only as well as the points are dense. For the strip on round supports 16 times more points lowered the error from 14 % to 5e-4 on the same mesh; more elements did not help.
- **Points against narrow zones**: an analysis solves its last step again with 4, 16, ... times the points until nothing changes; the first idea, a rule from the width of the zone, failed when a body passed between all points. The softness of an element in k made point contacts wrong by up to the
  deflection itself, whatever the density; it now belongs to the piece between the points. The estimate costs some per cent of ordinary analyses, but a quarter or more of a time integration of few steps.
- **Bodies that move** are the same formulas in the axes of the body: 24 more inputs of the law, the pose now and at the last state, give all derivatives by complex steps. A free body adds six unknowns, its shift and the turn of the step in its own axes, so there are no singular angles and the inertia is constant. The adjoint
  carries the matrix of the turn as part of the state. A body has no place outside of its analysis, and then refuses to answer.
- **Friction at the start in time** acts only after a slip. A trial of the first step gives acceleration and slip; a trial that only set the slip left 0.6 % of error.
- **Knot lines along one direction** use the refinement of whole patches; the transfer is the product of two matrices of polar forms.
- **Left out**: friction with a coefficient that depends on the speed, contact of rigid bodies with each other, their deformation after Hertz, derivatives by a given way, opponents with varying thickness, contact in linear analyses, an energy-conserving scheme.

## How the accuracy was examined (`iga_accuracy`)
- **Joints stay with the penalty, and its error is removed afterwards** (until `iga_joint3`, which made Nitsche's method the default). One step of the method of multipliers, to the first order in 1 / alpha, needs only the stiffness of the joints and known vectors. A larger factor locks meshes that do not fit; a Nitsche term needs third derivatives in every kind of analysis. Results themselves keep the penalty, so
  no gradient changes.
- **Estimates solve the eigenvalue problem of the finer mesh.** The first version iterated from the coarse mode and found the finer version of that mode, not the lowest one. For coarse meshes of tubes and boxes it gave a hundredth of the error.
- **`margin` separates elements and joints**, because their errors have opposite signs and can cancel on one mesh and not on the next.
- **Forces at an edge** come from the nodal forces of two rows of control points, so that the moment does no work, and from the joints alone: the reactions of supports at the ends of the line would spread along it.
- **Left out**: `edge_force` for trimmed and locally refined edges and moments by the same way; estimates for nonlinear paths.

## How the speed was gained (`iga_speed`)
- **An own sparse solver.** SuperLU took 80 to 95 % of large analyses: one thread, minimum degree, small blocks. CHOLMOD, MUMPS or PARDISO would be new dependencies with licences or sizes that do not fit a small package. `src/sparse.cpp` and
  `src/order.hpp` are about 400 lines: nested dissection by multilevel separators, multifrontal LDL' or LDU, tiles for the threads.
- **No pivoting outside of the last front.** The tangents of shells have a stable order of elimination except next to singular points, and there the small pivot lies in the last front, together with the borders of the bordered systems. This front has
  partial pivoting. Every solution is checked by its backward error, and SuperLU takes over if refinement does not help.
- **Equal bits.** Tiles, subtrees and blocks of elements depend on the pattern and the mesh only, and sums are made in a fixed order.
- **structsolve gets the factorisation by exchange of its functions `splu` and `spsolve`** for the time of one analysis (`eigen.fast_solver`). An option of structsolve for a solver from outside would be cleaner.
- **"arch=haswell" is true for one family of processors only.** All others, AMD as well, ran the loops without AVX. The kernel now asks for "avx2"; "fma" is not reported by older versions of libgcc.
- **Sum factorisation was not built.** With the dense products the arithmetic is no longer the larger part of the assembly for degrees 2 to 5; the energy at the points and the way into the sparse matrix are.
- **Left out**: complex matrices (still SuperLU), threads in contacts and in the evaluation of stresses.

## Joints without the error of the penalty (`iga_joints`)
- **Nitsche with the forces of one side**, chosen on paper. A mortar with condensed unknowns has no slave functions on trimmed edges, makes chains of slaves where lines cross, and its conditions for angles and arms are nonlinear in large
  rotations. A projected penalty that grows with refinement spoils the conditioning. Nitsche's term is an energy: tangents are symmetric and the adjoint forms stay as they are.
- **No new mechanics**: the boundary work by parts needs only the derivatives of the energy by the base vectors and second derivatives, which `strain_t` gives, and one more derivative along the surface by a dual number. The twisting moment works on the
  slope of the jump, so there are no corner forces.
- **One function and a tape** (`src/flux.hpp`) in place of a reverse sweep by hand. Columns that follow from linearity are not computed.
- **One side, not a mean**: with three shells on a line the forces of two are not equal. The side must be a leaf among all joints of the line; the first version chose it joint by joint, and the blade converged at first order.
- **Stiffness of the stresses**: the product of strain, turn and opening may count once only; the sum over the three permutations must give the third derivative of the energy.
- **Left out** at this step: transverse shear, varying sections, two trimmed sides and a mean force for the energy-momentum scheme, which came with `iga_joint2`, and supports, which came with `iga_joint4`.

## The default joints and the assembly made faster (`iga_speed3`)
- **Operations at a point are recorded once and followed for four points at a time** (`src/program.hpp`). The functions of the joints and shells are templates. Run once with a symbol as the number they give a list of operations: equal ones are found by their hash, products with zero or one vanish, and what no result needs is dropped.
  The list is followed with vectors of four points. A tape inside the symbols gives the derivatives, so there is still one description of the mechanics and no derivative by hand. A program depends on the kind of the joint and on the shear, not on the model; a few dozen are kept.
- **The program loop is compiled without fused products and sums.** Only some products of a list join their sums, so with fused instructions (Intel, ARM) equal terms of two states were rounded differently, and the force at zero displacement was 1e-15 in place of zero.
- **One program and one product for a side**: penalties and Nitsche's terms enter one small matrix at a point. Before, each had its own product with the functions.
- **Functions at the joints are kept in the model**, with their derivatives up to the fourth. They change with control points and weights, not with displacements. Those of the surfaces are not kept: they take more memory than the time is worth.
- **Zeros at a point are left out of the products.** In flat panels 41 % of the entries of the stiffness are exact zeros, since membrane and bending do not meet.
- **What did not scale with the threads** was the serial rest: the joints, zeroing and adding into the arrays, the comparison of the matrix with its transposed one, and Z' K Z by SciPy. All run in the kernel now, in parallel where the order of sums permits. The factorisation was limited by its last fronts; see the notes on large models.
- **Z' K Z is a selection** if the constraints only choose and scale unknowns, as with clamps. Then it takes one pass. Hinges and rigid parts take a general product in the kernel.
- **Tried without gain**: other orders of the operations of a program, fewer page faults in the factorisation.
- **Left out**: the change of the forces with the design (`dfint`) still goes point by point; an analysis rarely needs it.

## Large models (`iga_speed4`)
- **The order was twice as dear as that of METIS**, seen by counting the entries of the factors against SuperLU and PARDISO. Two causes. At the finest graph all edges had the weight 1, and the first neighbour was merged: for cubic splines a
  control point three rows away. Edges now weigh the number of common neighbours. And one search depends on chance: the better one of two is taken from the coarse graphs, where it is cheap. The gains in the improvement are changed, not summed again. A third less work for the factors, and less time for the order.
- **Tiles that wait only for each other** (`Tiled` in `src/sparse.cpp`). Large fronts were worked off one after the other, with loops for the threads inside. Now each tile of 144 x 144 takes its updates in the order of the columns as soon as they are ready, and fronts and subtrees
  run side by side. Which thread does what changes from run to run, the order of the sums in a tile does not: equal bits.
- **Smaller tiles were slower with threads**, by traffic to the memory, although hardly any thread waited. New pages from the system took a fifth of the time with 8 threads; large blocks are therefore kept for the next factorisation, at most the size of the last factors.
- **Pivots only in bordered systems.** Newton's method without a border had partial pivoting in the last front as well, which cannot use symmetry. A matrix without a border that is singular has no other pivots to offer. The backward error is checked as before.
- **Lanczos with blocks of four, without a shift.** Four vectors go through the factors in little more than the time of one, and half as many passes are needed. For buckling the factors of K are there already; a shift saves a quarter of the passes and costs a factorisation, so it is made only if 160 vectors do not suffice.
- **The last step of the modes** needs three things, or the residuals of the higher modes are four to ten times those of ARPACK: two more solutions (with one, the mean on the wing box was still 1.7 times that of ARPACK), the refinement of the last with a residual in twice the precision, and a small eigenvalue problem that separates the modes again.
- **A block is orthogonalised again** if its smallest eigenvalue is below 0.2 of the largest. With 1e-4 the division made rounding up to a hundred times larger. It showed only with fused products and sums, on one mesh in four, as residuals three
  times those of ARPACK: small parts of many higher modes, which one last step did not remove. Neither a stricter limit for the end of the iteration nor another method for the small problem helped.
- **Residuals in twice the precision must not be fused.** A compiler that fuses products and sums took away the second half of the digits in `_core.residual`, for static solutions too. The function is now compiled as it is written.
- **The order of K for K + lambda G** is taken only if it needs at most 15 % more work. In flat panels K does not couple membrane and bending and K + lambda G does: there its order needs five times the work. The hint is a part of the key under which orders are kept, so that no result depends on what was solved before.
- **Derivatives at joints are led back through the laminates once**, after all terms are added, as those of the surfaces. The key is the object of the laminates, which the entry keeps alive.
- **Tried without gain**: starting the eigenvalues from the modes of the last design (a tenth fewer passes with four old modes, no time gained with eight, even for a change of 0.2 %), and leaving out the product with K in the method of Lanczos (it comes to a halt before it is accurate).

## Contact on large models, and the joints again (`iga_contact3`)
- **The contact in full, the shell linear** (`structiga/condensed.py`). Counting showed that the springs that became stiffer failed at a step of the trimmed panel after 46 factorisations, and that the whole path was then followed again. Now every step of Newton's method for the shell contains the contact with its true
  forces. The unknowns outside of the zone are eliminated by the factors that exist already; `Factor.flexibility` gives the part of the inverse for less than a factorisation, since only fronts between the zone and the root take part.
- **No wide zone at the start.** The line search along the energy stops where the first points carry, and the zone grows from there. A coarse mesh as predictor was not needed.
- **Factors live as long as they help**: through the last iterations, into the next step, and through the estimate with more points, since they do not contain the contact.
- **The common way takes over** if the shell alone is not stable, the matrix is not symmetric (follower loads), a body is free, or the zone has more than 6 000 unknowns, and below 5 000 unknowns, where a factorisation is cheap.
- **Points far from a rigid body** are left out by a bound: the gap changes by no more than the control points move.
- **The constant of Nitsche's method can fail** for coupled laminates: the normal force and the moment then grow together. How much more is needed depends on the distance from the reference surface against the size of the elements, so no closed form does it. `joints._more` solves the eigenvalue problem of one
  element for eight directions of the edge and rounds the factor up to a power of two, which has no derivative.
- **Record of the operations**: a number knows the record it belongs to, for looking up that of the thread took three quarters of the time; second derivatives are swept along the record in place of recording with numbers of 13 parts.

## Joints by Nitsche's method for every shell (`iga_joint2`)
- **Transverse shear.** The energy is W(x_a, x_ab, y, y_b) with the shear strains y. By parts, the work at the edge is `q . dx + m . dt`, with the director t in the place of the normal, `m = M^ab nu_a x_b`, and q from the moments as in a thin shell. The shear stiffness does not
  appear in q, so the penalty along the normal stays that of bending, D / h^3, and does not lock.
- **Tilt of the directors along the line.** In a smooth joint both directors tilt alike, and the moment `m . t` of side s acts on the difference. If any shells on the line meet at an angle, every director is held by itself, and each needs its own moment. The shell to which all others are joined has it if it ends at the line; if it goes on, a penalty is left.
- **Sections that vary** enter q with their slopes along the surface. These are difference quotients of the fourth order within an element, sums over laminates, so that their derivatives with respect to the design are exact.
- **Temperature**: `N = C e - N_T`, so the same function with N_T in the place of C e gives its forces, on the side of the loads.
- **Cut elements.** The quotient of edge and area grows without a bound when a cut gets small. The forces are then taken from the polynomials of a neighbour, continued to the edge (exact for polynomials), and one factor for the degree, 2^(p + 3), covers the quotient. The first version rounded each quotient to a power of two; results
  then jumped with the shape. The choice of a side among equal ones must not depend on rounding, for the same reason.
- **Outer normal of a trimmed curve**: from the quadrature points beside it. If they lie on both sides, the shell goes on.
- **Energy-momentum scheme.** `F = g(mean) + c G`, `G_k = 2 sum_l dS_kl v_l(mean)`, with dS the change of the products of all vectors v at the point (jump and derivatives) and `c = (W1 - W0 - g . step) / |dS|^2`. g and G are gradients of functions that a rigid motion does not change, so they have no resultant and no moment about the mean state; the work is W1 - W0.
- **Speed**: four points are recorded and swept side by side, the inputs that cannot matter are left out, and the zero rows of the functions at an edge are skipped.
- **Not the default** at that time: on a wing whose joints trim both shells results scattered by 1e-8, see the next section.

## Nitsche's method becomes the default (`iga_joint3`)
- **The scatter of 1e-8 was rounding**, not geometry. Between two shapes 1e-13 apart the points, tangents, weights, charts and matrices agree to 5e-13, the compliance only to 4e-9. A single factor for cut elements (64 to 256) made joints up to 250 times stiffer than needed in the plane of a web, and a web that is
  stiff and moves far with its skin turns that into rounding. Now the forces in the surface with the moments and the shear force have a factor each, from the polynomials that act there, not less than 8; and the solver refines with residuals in twice the precision. Scatter 6e-11; derivative against differences 1.2e-6 (1.2e-4 before, penalty 6e-7).
- **Half the factor.** The reserve above the smallest factor with positive energy is 2, not 4. Coarse meshes become less stiff in every case; no negative eigenvalue for degrees 2 to 4, elements 10 times longer than wide, and thicknesses up to the size of the elements. Thick shells needed the stiffness along the normal
  of bending alone (it was in series with that of the surface), and shells with shear a larger factor in elements that are short along the line.
- **Factors in powers of two** have no derivative, but the results jump by about 1e-6 where a factor changes. These places lay at round proportions (thickness 0.2 of an element, elements twice as wide as long), where the difference of two designs then said nothing about the derivative. They are moved by 2^0.1.
- **Mixed Newton for the whole joint**: the forces and the openings, linear from the last iteration, take the place of those of the displacements in the second derivatives. 9 iterations in place of 14.
- **Second derivatives by a compiled list.** The forward sweep, the terms of second order and the backward sweep are one list of sums. It is made once from the structure of the record; multiples and numbers used once are folded away. A quarter of the time before. It must not use which numbers happen to be zero: then the rounding depends on what a
  thread has done before. Products of four points at once, one half of the symmetric matrix.
- **`coupling=None`** means Nitsche unless `penalty` is given: a factor that is asked for is never ignored without a word.
- **Left out**: joints at which both shells go on, a wider vector unit. Supports came with `iga_joint4`.
- **Energy-momentum scheme in fast rotations** was open here; see the next section.

## Joints by Nitsche's method everywhere (`iga_joint4`)
- **Energy-momentum scheme.** The mean of two states that are turned against each other by the angle phi is shorter by phi^2 / 8. The first scheme took the forces of this mean state, so false strains with the stiffness of the membrane acted on the joint, and a correction along dS / |dS|, whose direction changed with every iteration, had to take their
  work back: Newton's method failed in half of the steps. Now the energy is a function of numbers that no rigid motion changes (products of all vectors at the point with a_1, a_2 and the normal of one side), its mean gradient between the two sets of numbers comes from Gauss points, and the changes of the products are exact at the mean vectors, as for the
  shell and the penalties. The state in which the energy is evaluated is made from the numbers in a frame of its own, so the false strains never exist. Tumbling ring: 64 steps, 351 iterations, none divided, as with penalties; 175 s became 3.5 s (penalty 2.5 s).
  The repair sketched before (turn both states half way, F = C g(v*)) keeps a correction and needs the derivatives of the turn. The adjoint is one record of the whole expression, not four parts by hand.
- **Cost of that scheme**: two, four or eight Gauss points by the change of the metric (errors of the fourth or eighth power of it), as lanes of one queue. Newton's method takes the second derivatives of the energy in the middle of the line only; the iterations stay the same. The adjoint takes all of them.
- **Supports**: only the rotation has the forces of the shell. The displacements lose 1e-7 to 1e-6 by their penalty, the rotation lost 1e-3, and with the moment alone a prescribed displacement stays linear and projectors on some directions do not matter. In the kernel the ground is the shell itself at rest, a set of functions without displacements.
- **Cut elements of locally refined patches** take the forces from a leaf beside them, of any level. Elements are known by their numbers and boxes now, so `joints._support` is one function for both kinds of patches.
- **Two shells that both go on**: nothing was built. The error is that of smooth functions at a jump of the forces and does not depend on the penalty (`verification/penalty_places.py cross`).
- **Paths that jump.** With the joints of the default one arc-length step of `sized_panel` ended on another branch. The solver of structsolve accepts any equilibrium at the right distance, so `Nonlinear._followed` looks at each step before it is accepted: if the displacements turn by more than acos 0.8 against the last step (good steps of that panel: 0.86 to 1,
  the jump: 0.72), the path starts again from the last good state with half the length, at most five times in a row, since a true corner does not get smoother. The balance of energy and work, asked as well, was right to 0.4 % in that jump: branches that lie close to each other cannot be told by it. The sign of the determinant changes at every branch point
  that is passed rightly, and is not used. Not checked: paths with contact, and load control, where `_jumps` warns.
- **Quadratic elements, coarse meshes**: frequency and compliance of the blade at 6 elements are worse than with penalties because of the penalty that Nitsche's method needs for a positive energy. Factor times 0.5, 1, 4, 16: errors of the frequency 1.5e-3, 2.0e-3, 4.6e-3, 1.2e-2. It is locking: the quadratic functions of two sides cannot follow each other. The
  opening of the plain penalty makes the joint softer and hides a part of it. Less than the factor 1 has no reserve. With 12 elements the difference is nearly gone (3.0e-4 against 2.5e-4), with degree 3 the default is better from 12 elements on (3e-7 against 6e-6).
- **Scatter** of the buckling load of a skin with fields, a moving hole and a blade: 2e-8 (penalty 5e-10). Derivatives are compared in `tests/test_default_joints.py` with a cubic through six designs.

## Audit before the first release (`audit_iga2`)
- **What a joint remembers.** Laminates, factors and thermal forces at joint points are handed to the kernel once and renewed when `Model._state` changes. A model made from another one (`imperfect._moved`) starts without that state, and the temperatures themselves belong to it.
- **Programs under a key**: a number may be folded as one only if it is the same all along the joint; the factors 17, 18, 23, 24 of `flux.cpp` can vary, and for them only zero is folded.
- **Copies in the kernel** (`_fixed.py`): attributes that the kernel has copied cannot be set and their arrays are read-only. Internal code takes `_loose()` copies.
- **Exact clamp as the default.** The row of control points suppressed the membrane strain at the clamp, an error of the first order: 2 to 12 % in simple cases with coupling or tension. `"row"` stays for comparisons with beams that do not stretch.
- **Rows of constraints along a joint** are counted by control points. Counting displacements made the choice between Nitsche's method and the penalty depend on coefficients of 1e-17.

## Second audit (`audit_iga3`)
- **Knots of fields in cut elements.** The derivative for a moving outline is the flow of the integrand over it, which is the derivative of the exact integral and not of the sum over the points. Both agree only if the rule is exact. A field with a kink inside a cut
  element broke this (derivatives wrong by up to 4 %), so cut elements are divided at the knots of fields on the parameters of the patch. Whole elements keep their points: these do not move.
- **Jumps of the arc-length method.** The arch with exact clamps that "jumped" (`audit_iga2`, fault 9) did not: a continuation of its own with steps of 1/90 found all states on one smooth curve. A long step had cut a bend with a cosine of 0.85, and every step from its end
  turned against it, however short. Taking accepted steps back as well was built and left out: at the corner of a nearly perfect shell the shorter steps cross the gap to the other curve without any turn. Instead the bend is resolved by states in between, only where a warning would come. The true jump was the first step.
  The sign of a pivot shows it for the price of one factorisation for each path. The balance of energy and work of the notes above had never been active, since `[0.0, 0.0]` is true in Python. Active, it found no jump and stopped a good step of the hinged roof, where the path snaps back and the work vanishes. It is removed.
- **Side of a joint.** The softer side was the rule already; for equal ones the order of the shells decided and changed results by up to 3e-3. Now the larger elements do, measured on 78 pairs (`verification/joint_sides.py`). The choice costs one evaluation of the surface for each side.
- **Order of three or more shells on a line** still matters: all are joined to the first one if every shell ends there. The orders differ by less than the error of the mesh (`verification/joint_order.py`: 3e-3 of 1.4e-2 to 1.8e-2 with 2 cubic elements, 3e-5 to 7e-5 of 2e-4 to 3e-4 with 8 where the thicknesses are 1 : 1 or 1 : 2; up to 6e-4 of 1e-3 with 8 if a shell of a sixth of the
  thickness comes first). The mean of the energies of all orders is consistent, positive and free of the order, but it is about as wrong as the worst order, and takes n (n - 1) pairs in place of n - 1. The stiffest shell first is best in these cases but made a coarse wing worse. So nothing was changed.
- **Left as they are**: `sparse._canonical` takes a matrix for symmetric below 1e-13 of its largest entry. Beside a part that is 1e8 times stiffer this hides the stiffness of follower loads: a gradient was wrong by 5.5e-7. A scale for each row would take rounding for asymmetry. `_settled` leaves 1e-8 with halving steps, as at a double root, where rounding allows no more; a rate of 0.9 leaves 8e-8.

## Places, loads that depend on the design, and guesses

- A place is `(u, v)` or `(x, y, z)`. `Model._spot` turns both into parameters and a shell, in one place for all functions; `Model.locate` is its public part. The closest point comes from the projection that finds joints, and only patches whose box of control points holds the point are asked. A point on a joint gives one displacement but several stresses, so stresses need the shell. A gradient belongs to the point with these `(u, v)`.
- The numbers of a load are a `patch._Par`: three numbers and `rates`, their derivatives by name. Loads are linear in them, so `gradients._by_numbers` adds the work of the load with the rates in the place of the numbers. Forces that turn are only homogeneous, so only their size may depend on the design.
- Curves of loads have numbers of the kernel, which `without_loads` does not start again: look them up by number, not by position.
- Names that users guess are refused with the right one (`_fixed.spelled` for keywords, `_fixed.pointing` for members of results, `model._WORDS` for methods). Add a word there when a user meets it; no aliases.

## Loads by functions, springs, warnings, files

- `placed.py`: loads with other numbers at every point are bound like the transferred ones (`_Bound`): pressures go to the kernel as values at the quadrature points, dead forces are vectors made in Python, with their gradients there. A shell in a structure keeps its own; `Structure._carried` binds them again to the numbers of the structure. Edge loads are told to `joints._seats`, since forces along a joint decide how it is coupled.
- A spring is a support by penalty at one point whose laminate is replaced by `placed.Law`: the way of varying laminates to hand stiffnesses to a joint makes the penalty equal to the given number, so all analyses, damping and gradients have it without new terms in the kernel. A point mass is a sparse matrix added in `calc_M`, `d_M`, `mass`, `d_mass` and in the weight.
- `supports.Along` is another `Tilt`: rows at the Greville points with a direction that depends on the geometry. Trimmed rims are refused: exact rows there would lock, and the kernel has one projector per support.
- Hard or soft: the default stays soft, since it is what a wall does and what was there. The estimate is the stiffness of the edge layer times the square of the turn; against solutions with both supports it is right within a third.
- The estimate of the mesh is that of Zienkiewicz and Zhu with a few steps of conjugate gradients. It runs once per model and kind of result, not above 40 000 unknowns, and not where the warning is switched off.
- Moments at clamps (`checks.support_moments`): the reaction is compared with the moment as one number per edge, weighted with the moment itself. Recovering the moment point by point from the nodal reactions was tried first and left out: it oscillates beside corners with a free edge (24 % wrong where the moment itself was 7 % wrong). `static()` stays silent, because no limit separates the
  tank that was missed (4 % in the moment) from a clamped plate with 8 x 8 cubic elements (5 %), which nobody calls coarse: the warning belongs to those who read the moment. `static().d` carries the reactions as `_reactions` for this; parts, copies and sums do not.
- `how="integral"` on locally refined trimmed shells: only cut elements need the fine rule, because only their points move. The lines of the smallest elements through the whole patch gave some 1e7 points.


## Third audit (`audit_iga5`)

- **Marks of linear states** (`model.LinearState`, `SmallState`). Sums, products with numbers and the functions in `_LINEAR` keep the mark; plain copies lose it and then need `linear=True`. A mode about a state of a nonlinear path is neither: its strains depend on that state, so they are refused with the way to compute them.
- **Closest points** (`joints._Surface`): one start of Newton's method per point is not enough on patches that bend back. Several starts from a grid whose density follows the control points, steps that are halved until the distance falls, and the best of all ends.
- **Elastic foundations**: the estimate of Zienkiewicz and Zhu does not see that a bed is not followed, since the stresses are smooth. `checks._on_bed` solves on halved elements, once per model, up to 10 000 unknowns. The energy of the bed belongs into the denominator of `roughness`: an even pressure on an even bed strains nothing, and rounding was called a coarse mesh.
- **Vibration about a linear state** (`checks.bent`): the stiffness that `static()` leaves out is measured on the modes, by the tangent at the state against that of the linear theory. In about 25 cases it found every error of the frequency above 1.6 %, and no good case.
- **Steps over a body** (`contact._passed`). The solver sees only the ends of a step. A point is refused behind a sphere or a cylinder if the straight way from its last place goes through the body and the direction from the centre has turned by more than 90 degrees, or if it lies deeper than half the radius. A shell that slides around more than a quarter of the body in one step is
  refused as well. Between shells the side of the last state does this work; for a shell on itself `follows` limits the step, now also the last one of a path. Points between the watched ones are not seen: a ball smaller than their distance can slip through.
- **Moments at clamps** where a moment is applied, or handed over by a joint on the same line, are left out of `support_moments`: the reaction contains both.
- **`energy(d)`** stays that of the exact strains. A warning tells where it is not half the work of a linear analysis.
- **Higher modes and vibrations** (`checks.look`, `checks.motion`) are judged by the same `roughness` as the first mode; random vibrations by the principal parts of the covariance, weighted with their energy.

## Constant loads and elastic foundation

- `hold_loads` moves the lists of loads of the model and its shells into `_other`. `Model._constant()` swaps them back for the length of a block, so that every function of loads (`calc_fext`, `calc_KL`, `gradients.d_fext`, `d_KL`) serves both kinds. No second model is copied.
- Paths and all that follows from them use `_inner_force` = internal force less constant loads, `_inner_tangent`, `gradients.d_inner` and `d_inner_tangent`. Use these, not `calc_fint`, wherever a load factor multiplies `calc_fext`. The public `calc_fint` stays the force of the strains.
- The solver counts the free displacements of a path from the state under the constant loads, which comes from a path of its own and is polished to rounding.
- Once loads are held, calls on the shells of a structure are noted by the structure (`_on_shell`): a replay on another mesh must keep their order.
- `_state()` counts both kinds, so a swap does not make the structure compute its joints again; only a varying laminate with a temperature does.
- `foundation.Bed` is a sparse matrix made in Python once: linear in the displacements, so it has no part in the third derivatives. `Model._tangent` adds it; do not call `_k.tangent` directly. One-sided beds were left out: they need the iterations of the contact with a stiffness given by the user.

## Checks of forces (`repairs_iga1`)

- `checks._Fields` holds states at the quadrature points of the coarse mesh, so meshes are compared at the same (u, v). The energy norms of N and M are taken apart: forces of a plate in bending are rounding, and neither may hide the other.
- Singular places are not recognised from two solutions: a layer that is too thin for the mesh grows like a singularity. They are taken from the model (`checks._singular`), and the share of the area does the rest.
- `checks._doubled` is a Galerkin solution in a subspace: `T' K T` with the matrix of knot insertion, so joints, loads and supports need not be made again. The rows of `Extension` of cut shells are left out there: they tie functions across a hole, and the larger functions around it with them (6 % of the energy).
- `checks._Seen` knows a design by a key, what an optimiser cannot change, and a vector, what it changes in small steps. Each design is kept as it was told and as it was seen last, so a slow walk never hears a warning twice and the number of warnings is bounded.
- The limit of `at_edges` is 10 %. The message of commit 92d1325 says 5 %, which is wrong: of 29 meshes whose forces were right to 5 %, 11 had an index at the edges more than 5 % above that inside, 2 more than 10 %.

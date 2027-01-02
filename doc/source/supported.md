# What works with what

The tables of this page are a test: `tests/test_supported.py` tries every cell on a small model.

## Analyses

Each analysis of the first table, with its gradient, takes thin shells and shells with transverse shear, laminates of any layup, also with angles and thicknesses that vary, sandwiches, joined patches, trimmed faces, local refinement, temperatures, elastic foundations, springs and masses at points. The material is linear elastic. The rest depends on the analysis:

| Analysis | constant loads | prescribed displacements | turning forces | contact | friction | moving body | free body |
|---|---|---|---|---|---|---|---|
| {meth}`~structiga.Shell.static` | yes | yes | yes | no | no | no | no |
| {meth}`~structiga.Shell.buckling` | yes | yes | yes | no | no | no | no |
| {meth}`~structiga.Shell.frequencies` | yes | state | yes | no | no | no | no |
| {meth}`~structiga.Shell.flutter` | yes | no | yes | no | no | no | no |
| {meth}`~structiga.Shell.nonlinear` | yes | yes | yes | yes | no | yes | no |
| {class}`~structiga.postbuckling.Koiter` | state | yes | no | no | no | no | no |
| {meth}`~structiga.Shell.quasistatic` | case | yes | yes | yes | yes | yes | no |
| {meth}`~structiga.Shell.transient` | case | start | yes | yes | yes | yes | yes |
| `energy-momentum` | case | start | yes | no | no | no | no |
| {meth}`~structiga.Shell.harmonic` | state | state | yes | no | no | no | no |
| {meth}`~structiga.Shell.random` | state | state | yes | no | no | no | no |
| {meth}`~structiga.Shell.panel_flutter` | yes | state | yes | no | no | no | no |

- *yes*: the analysis and its gradient; for Koiter's method the analysis alone, which has no gradient.
- *state*: about a loaded state that is given, `state=(path, i)`; for `Koiter` `state=(path.d[i], path.load_factors[i])`. If displacements are prescribed, the load cases come from the same model made without them.
- *case*: `loads=[(model.constant_loads(), lambda t: 1.0), ...]`, see [](analyses.md).
- *start*: the motion begins at a loaded state, `start=model.static()`.
- *no*: refused with a message.

*Constant loads* are those before `hold_loads()`. *Turning forces* are edge forces with `follower=True`, which have no potential; vibrations about a *nonlinear state* under them and buckling from such a state are refused. `energy-momentum` is the other scheme of `transient`. Contact is that with rigid bodies, between shells and of a shell with itself.

Further refusals: gradients of limit points with contact, stresses between the plies with a temperature, `theory="shear"` at the tip of a cone, error estimates with contacts (see [](refinement.md)) and single gradients of repeated eigenvalues (see [](gradients.md)).

## Loads and supports

What the number of a load can be. `Value` means that the gradients contain the derivative by it, see [](gradients.md):

| Call | Unit | Value | function of the place | follower | total |
|---|---|---|---|---|---|
| {meth}`~structiga.Shell.add_edge_force` | force / length | yes | yes | yes | yes |
| {meth}`~structiga.Shell.add_edge_moment` | moment / length | yes | no | no | no |
| {meth}`~structiga.Shell.add_surface_force` | force / area | yes | yes | yes | no |
| {meth}`~structiga.Shell.add_pressure` | force / area | yes | yes | yes | no |
| {meth}`~structiga.Shell.add_point_force` | force | yes | no | no | no |
| {meth}`~structiga.Shell.add_gravity` | length / time^2 | yes | no | no | no |
| {meth}`~structiga.Shell.add_temperature` | temperature | yes | no | no | no |
| {meth}`~structiga.Shell.add_foundation` | force / length^3 | yes | yes | no | no |
| {meth}`~structiga.Shell.add_spring` | force / length | yes | no | no | no |
| {meth}`~structiga.Shell.add_mass` | mass | yes | no | no | no |
| {meth}`~structiga.Shell.fix` with a displacement | length | no | no | no | no |
| {meth}`~structiga.Shell.add_flow` | force / area | no | no | no | no |

An edge moment turns with the shell by itself. A function of the place cannot be combined with `total`, and with `follower` only in a pressure. Loads along any curve of a structure are {meth}`~structiga.Structure.add_curve_force` and {meth}`~structiga.Structure.add_curve_moment`; loads measured at points or on another mesh are in [](dynamics.md).

Supports are {meth}`~structiga.Shell.fix`, {meth}`~structiga.Shell.clamp`, {meth}`~structiga.Shell.symmetry`, {meth}`~structiga.Shell.straight`, {meth}`~structiga.Shell.fix_shear` and {meth}`~structiga.Shell.constrain`, and {meth}`~structiga.Structure.add_support` along a curve. Their stiffness is not modelled; take springs for that.

## Matrices

For own analyses the vectors and matrices are returned for all unknowns: {meth}`~structiga.Shell.calc_fext`, {meth}`~structiga.Shell.calc_fint`, {meth}`~structiga.Shell.calc_K0`, {meth}`~structiga.Shell.calc_KT`, {meth}`~structiga.Shell.calc_KG`, {meth}`~structiga.Shell.calc_KL` (stiffness of loads that follow the shell) and {meth}`~structiga.Shell.calc_M`. {attr}`~structiga.Shell.reduction` brings in the supports, and {mod}`structiga.gradients` has the derivatives.

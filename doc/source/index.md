# structiga

Isogeometric shell analysis for structural design. The spline surfaces of the CAD model are the finite elements, and the
control points are the unknowns: there is no mesh between the geometry and the analysis, and the derivative of a result with respect to the
shape is the derivative with respect to numbers that the CAD model already has.

A model has three parts: a {class}`~structiga.Patch` (geometry), a {class}`~structiga.Section` (stiffness and mass) and a
{class}`~structiga.Shell` (supports, loads, analyses, results). Several shells form a {class}`~structiga.Structure`, which can be made
from a CAD shape in one call.

```{toctree}
:maxdepth: 2

installation
geometry
shell
structures
analyses
refinement
postbuckling
dynamics
strength
gradients
verification
speed
examples
api
documentation_levels
```

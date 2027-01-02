# structiga

Isogeometric shell analysis for structural design. The spline surfaces of the CAD model are the finite elements, and the
control points are the unknowns: elements are divisions of the surface itself, so that a coarse model still has the exact shape, and the derivative of a result with respect to the
shape is the derivative with respect to numbers that the CAD model already has. How fine the divisions must be is still a question for [every result](refinement.md).

A model has three parts: a {class}`~structiga.Patch` (geometry), a {class}`~structiga.Section` (stiffness and mass) and a
{class}`~structiga.Shell` (supports, loads, analyses, results). Several shells form a {class}`~structiga.Structure`, which can be made
from a CAD shape in one call.

Start with [the installation and a first check](installation.md), then the [first tasks](first_tasks.md) and the [worked examples](examples.md). The source is on [GitHub](https://github.com/saullocastro/structiga); [llms.txt](https://saullocastro.github.io/structiga/main/llms.txt) is a short guide for language models.

**Authors.** Claude (Anthropic): methodology, implementation. Saullo G. P. Castro (Delft University of Technology): conceptualisation, requirements definition.

```{toctree}
:maxdepth: 2

installation
first_tasks
geometry
shell
structures
analyses
supported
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

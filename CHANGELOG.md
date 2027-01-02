# Changelog

The versions follow [semantic versioning](https://semver.org). Before 1.0 a minor version may change the interface; such changes are listed first.

## Unreleased

The first release: isogeometric analysis of shells on the spline surfaces of the CAD model. For Python 3.10 or later on Linux, macOS and Windows.

- **Shells.** Thin and shear deformable shells of any degree from 2 on; laminates and sandwiches, also with angles, thicknesses and tows that vary over the shell; exact clamps, planes of symmetry, trimmed faces.
- **Structures.** From arrays, or in one call from the faces of a structCAD shape, with loads and supports by tags or rules. Patches with different meshes joined at any angle by Nitsche's method or by penalties, hinges, eccentric blades, clamps on trimmed edges.
- **Static analyses and stability.** Linear static, buckling, frequencies, also about loaded states; large displacements and rotations, loads that follow the shell, flutter and divergence; temperatures, inertia relief.
- **Post-buckling.** Imperfections, limit and branch points, branches, Koiter's method with several modes, knock-down factors.
- **Dynamics.** Response in time with a damped scheme or one that conserves momentum and energy; harmonic and random vibration; flutter of panels in supersonic flow.
- **Contact.** Large sliding and friction, with rigid bodies that are fixed, moved or fly freely, between shells and of a shell with itself; points are added where the zone is narrow.
- **Strength.** Tsai-Wu, Tsai-Hill, Hashin, largest stress and strain, von Mises; stresses between the plies, reserve factors, first ply failure on nonlinear paths, zones and means where stresses have no limit, bounds for optimisation.
- **Gradients.** Matrices and results of all these analyses with respect to control points, parameters of the CAD model, layup, material and loads, except of Koiter's coefficients. Where none exists, as at a repeated eigenvalue, it is refused.
- **Accuracy.** Error estimates for results, local refinement, refinement to a tolerance.
- **Loads and supports of daily use.** Loads as functions of the place, total forces, pressures and forces measured at points or from another mesh, supports along the normal, straight edges, hard and soft supports, springs and masses at points, elastic foundations, loads that stay constant while others grow.
- **Results.** Force and moment of the supports. At points in space, also along lines through several shells; files for ParaView, pictures and interactive views with structCAD.
- **Warnings.** Each is told once for a model with the size of the effect: coarse meshes, by a comparison with halved elements in small models, of displacements, forces and moments, also on elastic foundations and for the bending beside clamped edges, moments read on clamped edges, soft supports, buckling loads and paths of sandwiches above the limit of shear crimping, stresses on the edges of elements above the index of the strength, pressures that push against each other, and vibrations about a linear state that bends too much. Silence is no proof of accuracy.
- **Refusals.** States of another mesh, strains of modes about a nonlinear state without saying which ones, and load steps in which a shell jumps over a rigid body or over itself.
- **Speed.** A sparse solver with threads; on one computer results do not depend on their number.
- **What works with what.** A page with the tables of analyses, loads, supports and refusals, which a test holds to the program.
- **For language models.** The guide `llms.txt` in the documentation, whose examples are tested.

Known limits: linear elastic materials, no solid or beam elements, no damage after the first ply failure, elastic foundations that also pull, contact with rigid bodies and shells only.

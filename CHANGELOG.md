# Changelog

The versions follow [semantic versioning](https://semver.org). Before 1.0 a minor version may change the interface; such changes are listed first.

## Unreleased

The first release: isogeometric analysis of shells on the spline surfaces of the CAD model.

- **Shells.** Thin and shear deformable shells of any degree; laminates and sandwiches with varying angles and thicknesses; trimmed faces; structures directly from shapes of structCAD.
- **Joints and supports.** Patches with different meshes joined at any angle by Nitsche's method, or by penalties; clamps on trimmed edges.
- **Static analyses and stability.** Linear static, buckling, frequencies, large displacements and rotations, post-buckling with imperfections and branches, temperatures, inertia relief.
- **Dynamics.** Response in time with conserved momentum and energy, harmonic and random vibration, flutter of panels.
- **Contact.** Large sliding and friction, with rigid bodies, between shells and of a shell with itself.
- **Strength.** Failure criteria of laminates, stresses between the plies, reserve factors, bounds for optimisation.
- **Gradients.** Matrices and results with respect to control points, parameters of the CAD model, layup and material.
- **Accuracy.** Error estimates, local refinement, refinement to a tolerance.
- **Loads and supports of daily use.** Loads as functions of the place, total forces, supports along the normal, straight edges, hard and soft supports, springs and masses at points, elastic foundations, loads that stay constant while others grow.
- **Results out.** Files for ParaView, pictures and interactive views with structCAD.
- **Warnings.** Coarse meshes, also on elastic foundations, moments read on clamped edges, soft supports, pressures that push against each other, and vibrations about a linear state that bends too much are told once with the size of the effect.
- **Refusals.** States of another mesh, strains of modes about a nonlinear state without saying which ones, and load steps in which a shell jumps over a rigid body or over itself.
- **Speed.** A sparse solver with threads; results do not depend on their number.
- **For language models.** The guide `llms.txt` in the documentation, whose examples are tested.

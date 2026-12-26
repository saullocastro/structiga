# Changelog

The versions follow [semantic versioning](https://semver.org). Before 1.0 a minor version may change the interface; such changes are listed first.

## Unreleased

The first release.

- **Shells on the CAD surface.** Kirchhoff-Love and shear deformable shells of any degree, laminates with varying angles and thicknesses, several patches, trimmed faces,
  structures directly from shapes of structCAD, local refinement with error estimates.
- **Arc-length paths go back after a jump** to another branch and repeat the step with half the length (`Nonlinear.returns`).
- **Supports hold the rotation by the moment of the shell**: clamps on trimmed edges no longer have an error of the first order. Results of clamped structures change by it (1e-3 in a clamped round plate).
- **Energy-momentum scheme** with the default joints: as many steps as with penalties in fast rotations. Cut elements of locally refined patches have the default joints too.
- **Joints by Nitsche's method**, the default (`coupling="penalty"` for penalties, which also hold whenever `penalty` is given), for thin shells and shells with transverse shear, varying sections, temperatures, two trimmed sides and the energy-momentum scheme: full order in results, gradients and forces of the joints, exact for constant curvature, with a penalty from a local eigenvalue problem for coupled laminates.
- **Speed.** The default joints cost 1.0 to 1.5 times the time of penalties in whole analyses. Contact condensed to the unknowns of the zone on large models. Own sparse solver with threads, eigenvalues checked by the law of inertia; times and a comparison in the documentation.
- **Accuracy.** Error estimates with a cautious margin for all linear results, stresses at points, refinement to a tolerance; the error of the joints and its correction; forces per length through joints with derivatives.
- **Analyses.** Static, buckling, natural frequencies, large displacements and rotations, post-buckling with imperfections and branches, contact with large sliding and friction, moving and free rigid bodies,
  response in time, harmonic and random vibration, flutter of panels, temperatures, inertia relief.
- **Strength.** Failure criteria of laminates, interlaminar stresses, reserve factors, bounds for optimisation.
- **Gradients.** Matrices and results of these analyses with respect to control points, parameters of the CAD model, and layup.
- **Materials.** Thicknesses, ply angles and the constants of the materials can be design parameters.
- **For language models.** A short guide, `doc/source/llms.txt`, whose examples are tested.

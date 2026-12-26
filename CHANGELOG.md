# Changelog

The versions follow [semantic versioning](https://semver.org). Before 1.0 a minor version may change the interface; such changes are listed first.

## Unreleased

The first release.

- **Shells on the CAD surface.** Kirchhoff-Love and shear deformable shells of any degree, laminates with varying angles and thicknesses, several patches, trimmed faces,
  structures directly from shapes of structCAD, local refinement with error estimates.
- **Joints by Nitsche's method** (`coupling="nitsche"`) for thin shells: full order in results, gradients and forces of the joints, exact for constant curvature, with a penalty from a local eigenvalue problem for coupled laminates.
- **Speed.** Contact condensed to the unknowns of the zone on large models. Own sparse solver with threads, eigenvalues checked by the law of inertia; times and a comparison in the documentation.
- **Accuracy.** Error estimates with a cautious margin for all linear results, stresses at points, refinement to a tolerance; the error of the joints and its correction; forces per length through joints with derivatives.
- **Analyses.** Static, buckling, natural frequencies, large displacements and rotations, post-buckling with imperfections and branches, contact with large sliding and friction, moving and free rigid bodies,
  response in time, harmonic and random vibration, flutter of panels, temperatures, inertia relief.
- **Strength.** Failure criteria of laminates, interlaminar stresses, reserve factors, bounds for optimisation.
- **Gradients.** Matrices and results of these analyses with respect to control points, parameters of the CAD model, and layup.

Changes since the first public state:

- `add_contact`: `density="auto"` is the default, and watches more points where a contact is narrower than the elements. A given `density` no longer means `sliding=True`; the analysis warns if it is not enough.
- The bending of the shell in the stiffness of the contact belongs to the piece between the watched points, not to the element. Forces of point contacts change, those of wide contacts do not.
- With friction the first acceleration in time contains the friction.
- `contact_results` is also a method of `nonlinear` results, with the estimated error.

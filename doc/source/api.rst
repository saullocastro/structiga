API
===

Model
-----

.. autoclass:: structiga.Patch
   :members:

.. autoclass:: structiga.Section
   :members:

.. autoclass:: structiga.Ply

.. autoclass:: structiga.Laminate
   :members:

.. autofunction:: structiga.isotropic

.. autoclass:: structiga.Value
   :members:

.. automodule:: structiga.varying

.. autoclass:: structiga.varying.VaryingLaminate
   :members:

.. autoclass:: structiga.varying.Laminates
   :members:

.. autoclass:: structiga.Shell
   :members:
   :inherited-members:

.. autoclass:: structiga.Structure
   :members:
   :inherited-members:

.. automodule:: structiga.cad

.. autoclass:: structiga.cad.CadStructure
   :members:

.. autofunction:: structiga.cad.value

.. autofunction:: structiga.cad.panel_sections

.. autofunction:: structiga.threads

.. autofunction:: structiga.shell.greville_rule

Loads given by functions or totals
----------------------------------

.. automodule:: structiga.placed

Elastic foundation
------------------

.. automodule:: structiga.foundation

Warnings
--------

.. automodule:: structiga.checks

.. autoexception:: structiga.AccuracyWarning

.. autofunction:: structiga.checks.roughness

.. autofunction:: structiga.checks.softness

.. autofunction:: structiga.checks.mesh_error

.. autofunction:: structiga.checks.support_moments

.. autofunction:: structiga.checks.crimping

.. autofunction:: structiga.checks.bent

.. autofunction:: structiga.checks.foundation_error

.. autofunction:: structiga.checks.motion

.. autofunction:: structiga.checks.read

.. autofunction:: structiga.checks.look

.. autofunction:: structiga.checks.quiet

Files and pictures
------------------

.. automodule:: structiga.view

.. autoclass:: structiga.view.Shown
   :members:

.. autoclass:: structiga.view.Grid
   :members:

Fields for laminates that vary
------------------------------

.. automodule:: structiga.fields

.. autoclass:: structiga.SplineField
   :members:
   :inherited-members:

.. autoclass:: structiga.FunctionField
   :members:

.. autoclass:: structiga.fields.Field
   :members:

.. autoclass:: structiga.PlaneChart
   :members:

.. autoclass:: structiga.CylinderChart
   :members:

.. autofunction:: structiga.steered_thickness

Stresses and strength
---------------------

.. automodule:: structiga.measures

.. autofunction:: structiga.measures.strain
.. autofunction:: structiga.measures.resultant
.. autofunction:: structiga.measures.stress
.. autofunction:: structiga.measures.von_mises
.. autofunction:: structiga.measures.interlaminar
.. autofunction:: structiga.measures.delamination
.. autofunction:: structiga.measures.fiber_curvature
.. autofunction:: structiga.measures.smooth_maximum

.. autoclass:: structiga.measures.FailureIndex

.. autoclass:: structiga.measures.Measure
   :members:

.. automodule:: structiga.strength

.. autofunction:: structiga.strength.tsai_wu
.. autofunction:: structiga.strength.tsai_hill
.. autofunction:: structiga.strength.hashin
.. autofunction:: structiga.strength.max_stress
.. autofunction:: structiga.strength.max_strain

.. autoclass:: structiga.strength.Criterion

.. autoclass:: structiga.strength.Strength
   :members:

.. autoclass:: structiga.strength.ReserveWithFixed
   :members:

.. autoclass:: structiga.strength.FirstFailure
   :members:

Joints
------

.. automodule:: structiga.joints

.. autoclass:: structiga.joints.Joint

.. autoclass:: structiga.joints.Curve

.. autofunction:: structiga.joints.find_joint
.. autofunction:: structiga.joints.find_joints

Contact
-------

.. automodule:: structiga.contact

.. autoclass:: structiga.contact.Plane
   :members: moving, free
   :inherited-members:

.. autoclass:: structiga.contact.Sphere

.. autoclass:: structiga.contact.Cylinder

.. automodule:: structiga.sliding

.. autoclass:: structiga.sliding.Sliding

.. autofunction:: structiga.sliding.groups

.. automodule:: structiga.quasistatic

.. autoclass:: structiga.quasistatic.Quasistatic

.. autoclass:: structiga.quasistatic.ContactForce

.. automodule:: structiga.resolution

.. automodule:: structiga.bodies

.. autoclass:: structiga.bodies.RigidMotion

Local refinement
----------------

.. automodule:: structiga.refinement

.. autoclass:: structiga.LocalPatch
   :members:

.. autofunction:: structiga.refinement.estimate
.. autofunction:: structiga.refinement.joint_error
.. autofunction:: structiga.refinement.adapt
.. autofunction:: structiga.refinement.transfer

.. autoclass:: structiga.refinement.Estimate
   :members:

.. autoclass:: structiga.refinement.Adapted

.. autoclass:: structiga.refinement.Compliance

.. autoclass:: structiga.refinement.Displacement
.. autoclass:: structiga.refinement.PointResult

.. autoclass:: structiga.refinement.StrengthBound

.. autoclass:: structiga.refinement.BucklingLoad

.. autoclass:: structiga.refinement.Frequency

Results of the analyses
-----------------------

.. automodule:: structiga.analyses

.. autoclass:: structiga.analyses.Static
   :members:

.. autoclass:: structiga.analyses.Eigenvalues
   :members:

.. autoclass:: structiga.analyses.Frequencies

.. autoclass:: structiga.analyses.Buckling

.. autoclass:: structiga.analyses.Nonlinear
   :members:

.. autoclass:: structiga.analyses.LimitPoint
   :members:

.. autoclass:: structiga.analyses.InertiaRelief
   :members:

.. automodule:: structiga.flutter

.. autoclass:: structiga.flutter.Flutter
   :members:

.. autoclass:: structiga.flutter.PanelFlutter
   :members:

.. autofunction:: structiga.flutter.piston_theory

Dynamics
--------

.. automodule:: structiga.dynamics

.. autoclass:: structiga.dynamics.Transient
   :members:

.. autoclass:: structiga.dynamics.Point

.. autoclass:: structiga.dynamics.Bound

.. automodule:: structiga.vibration

.. autoclass:: structiga.vibration.Harmonic
   :members:

.. autoclass:: structiga.vibration.Random
   :members:

.. automodule:: structiga.linearized

Loads from measurements and other programs
------------------------------------------

.. automodule:: structiga.transfer

.. autoclass:: structiga.transfer.PressurePoints

.. autoclass:: structiga.transfer.PressureMesh

.. autoclass:: structiga.transfer.ForcePoints

.. autofunction:: structiga.transfer.d_values

Post-buckling
-------------

.. automodule:: structiga.postbuckling

.. autofunction:: structiga.postbuckling.critical_points

.. autoclass:: structiga.postbuckling.BranchPoint
   :members:

.. autoclass:: structiga.postbuckling.MultiplePoint
   :members:

.. autoclass:: structiga.postbuckling.Branch
   :members:

.. autoclass:: structiga.postbuckling.Koiter
   :members:

.. autofunction:: structiga.postbuckling.knockdown

.. autoclass:: structiga.postbuckling.Knockdown
   :members:

.. autoclass:: structiga.postbuckling.StateBuckling
   :members:

.. automodule:: structiga.imperfect

.. autofunction:: structiga.imperfect.largest

Derivatives
-----------

.. automodule:: structiga.gradients

.. autoclass:: structiga.gradients.ShapeGradient
   :members:

.. autoclass:: structiga.gradients.StructureGradient
   :members:

.. autoexception:: structiga.RepeatedEigenvalueError

.. autofunction:: structiga.gradients.d_fint
.. autofunction:: structiga.gradients.d_KT
.. autofunction:: structiga.gradients.d_KT_along
.. autofunction:: structiga.gradients.d_KG
.. autofunction:: structiga.gradients.d_M
.. autofunction:: structiga.gradients.d_fext
.. autofunction:: structiga.gradients.d_KL
.. autofunction:: structiga.gradients.d_mass
.. autofunction:: structiga.gradients.d_strains
.. autofunction:: structiga.gradients.dK_dp
.. autofunction:: structiga.gradients.dKG_dp
.. autofunction:: structiga.gradients.dM_dp
.. autofunction:: structiga.gradients.dfint_dp
.. autofunction:: structiga.gradients.dfext_dp

Supports
--------

.. autofunction:: structiga.supports.reduce

.. autofunction:: structiga.supports.condition

.. autoclass:: structiga.supports.Extension
   :members:

.. autoclass:: structiga.supports.Tilt
   :members:

.. autoclass:: structiga.supports.Pole
   :members:

Equations and eigenvalues
-------------------------

.. automodule:: structiga.sparse

.. autoclass:: structiga.sparse.Factor
   :members:

.. automodule:: structiga.eigen

.. autofunction:: structiga.eigen.frequencies

.. autofunction:: structiga.eigen.buckling

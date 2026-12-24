API
===

Model
-----

.. autoclass:: structiga.Patch
   :members:

.. autoclass:: structiga.Section
   :members:

.. autofunction:: structiga.isotropic

.. autoclass:: structiga.Shell
   :members:
   :inherited-members:

.. autoclass:: structiga.Structure
   :members:
   :inherited-members:

.. autofunction:: structiga.threads

Joints
------

.. automodule:: structiga.joints

.. autoclass:: structiga.joints.Joint

.. autofunction:: structiga.joints.find_joint
.. autofunction:: structiga.joints.find_joints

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
.. autofunction:: structiga.gradients.d_KG
.. autofunction:: structiga.gradients.d_M
.. autofunction:: structiga.gradients.d_fext
.. autofunction:: structiga.gradients.d_KL
.. autofunction:: structiga.gradients.d_mass
.. autofunction:: structiga.gradients.dK_dp
.. autofunction:: structiga.gradients.dKG_dp
.. autofunction:: structiga.gradients.dM_dp
.. autofunction:: structiga.gradients.dfint_dp
.. autofunction:: structiga.gradients.dfext_dp

Supports
--------

.. autofunction:: structiga.supports.reduce

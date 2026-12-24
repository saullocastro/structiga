"""What a single shell and a structure of several have in common: matrices, constraints and analyses."""
import numpy as np
import scipy.sparse as sp

from .supports import reduce


def _flat(d):
    return [] if d is None else np.asarray(d, float).ravel()


class Model:
    """Equations of one or more patches. Not used directly: see :class:`Shell` and :class:`Structure`.

    Derived classes set `shells` (the shells, one or more), `_first` (the number of the first control point of each), `n` and the kernel `_k`.
    """

    def _start(self, shells):
        self.shells = shells
        self._first = np.cumsum([0] + [s.patch.n for s in shells])
        self.n = m = 3 * int(self._first[-1])                   # the displacements of all shells, then the shear variables of those that have them
        self._shear = []
        for s in shells:
            self._shear.append(m if s.theory == "shear" else None)
            self.n += 2 * s.patch.n * (s.theory == "shear")
            m = self.n
        self._rows, self._values, self._vector, self._red, self._supports = [], [], np.zeros(self.n), None, []

    def _places(self, i):
        """Places of the unknowns of the shell i in the vectors of the model."""
        a = np.arange(3 * self._first[i], 3 * self._first[i + 1])
        return a if self._shear[i] is None else np.r_[a, self._shear[i] + np.arange(2 * self.shells[i].patch.n)]

    def _load_list(self):
        r = []
        for i, s in enumerate(self.shells):
            for kind, where, par, u, v in s._loads:
                r.append((i, "surface", where, s.section.mass[0] * par, u, v) if kind == "gravity" else (i, kind, where, par, u, v))
        return r

    def _nodal(self):
        """Forces given at the control points."""
        return self._vector

    def _constraints(self):
        """Rows and values of all constraints."""
        return self._rows, self._values

    @property
    def geometric_supports(self):
        """Supports whose coefficients depend on the geometry, so that gradients are refused.

        Returns
        -------
        list of str
            Names of the supports.
        """
        return self._supports

    # -- matrices
    def _csr(self, t):
        return sp.csr_matrix(t, shape=(self.n, self.n))

    def calc_fint(self, d):
        """Internal force, the gradient of the strain energy.

        Parameters
        ----------
        d : array_like
            Unknowns of the model, shape (n,): the displacements of the control points and, with transverse shear, the shear variables.

        Returns
        -------
        numpy.ndarray
            Shape (n,).
        """
        return self._k.fint(_flat(d))

    def calc_KT(self, d):
        """Tangent stiffness, the complete second derivative of the strain energy.

        Parameters
        ----------
        d : array_like
            Displacements, shape (n,).

        Returns
        -------
        scipy.sparse.csr_matrix
            Symmetric matrix, shape (n, n), without supports.
        """
        return self._csr(self._k.tangent(_flat(d), []))

    def calc_K0(self):
        """Linear stiffness, the tangent of the undeformed model.

        Returns
        -------
        scipy.sparse.csr_matrix
            Symmetric matrix, shape (n, n), without supports.
        """
        return self._csr(self._k.tangent([], []))

    def calc_KG(self, d):
        r"""Geometric stiffness for the linear prebuckling displacements `d`.

        Parameters
        ----------
        d : array_like
            Displacements of the linear solution, shape (n,).

        Returns
        -------
        scipy.sparse.csr_matrix
            Symmetric matrix, linear in `d`.

        Notes
        -----
        :math:`K_G(d) = \frac{d}{dt} K_T(t d)` at :math:`t = 0`. It contains the effect of the stresses and that of the prebuckling displacements, which is
        left out in many codes. For plates loaded in their plane the difference is of the order of the prebuckling strain.
        """
        return self._csr(self._k.geometric(_flat(d)))

    def calc_M(self, rotary=None, d=None):
        r"""Consistent mass matrix.

        Parameters
        ----------
        rotary : bool, optional
            Include the first and second moments of the density over the thickness. By default only in shells with transverse shear.
        d : array_like, optional
            Displacements of the state about which the shell vibrates, shape (n,). By default the undeformed shell. They matter for rotary inertia only.

        Returns
        -------
        scipy.sparse.csr_matrix
            Symmetric matrix, shape (n, n).

        Notes
        -----
        A point at the distance :math:`z` from the mid-surface has the velocity :math:`\dot x + z\, \dot a_3`, so the kinetic energy per area is
        :math:`(I_0\, \dot x^2 + 2 I_1\, \dot x \cdot \dot a_3 + I_2\, \dot a_3^2)/2`, here for small vibrations. With
        transverse shear the director, with its strains, takes the place of :math:`a_3`. Without rotary inertia the shear variables have no mass, so that there are fewer frequencies than
        unknowns.
        """
        return self._csr(self._k.mass(self._inertia(rotary), _flat(d)))

    def _inertia(self, rotary):
        return np.concatenate([s.section.mass * f for s, f in zip(self.shells, self._moments(rotary))])

    def _moments(self, rotary):
        return [np.array([1.0, 1, 1]) if (s.theory == "shear" if rotary is None else rotary) else np.array([1.0, 0, 0]) for s in self.shells]

    def mass(self):
        """Mass of the model.

        Returns
        -------
        float
            Mass per area of the sections times the areas.
        """
        return float(np.sum(self._k.load([(i, "surface", "surface", [s.section.mass[0], 0.0, 0.0], 0.0, 0.0) for i, s in enumerate(self.shells)], [])))

    # -- external forces
    @property
    def follower(self):
        """Whether loads depend on the displacements.

        Returns
        -------
        bool
            True with a follower pressure or an edge moment.
        """
        return any(l[0] in ("follower", "moment") for s in self.shells for l in s._loads)

    def calc_fext(self, d=None):
        """External force of all loads.

        Parameters
        ----------
        d : array_like, optional
            Displacements, for loads that follow the shell. Zero by default.

        Returns
        -------
        numpy.ndarray
            Shape (n,).
        """
        return self._nodal() + self._k.load(self._load_list(), _flat(d))

    def calc_KL(self, d=None):
        """Load stiffness, the derivative of :meth:`calc_fext` with respect to the displacements.

        Parameters
        ----------
        d : array_like, optional
            Displacements. Zero by default.

        Returns
        -------
        scipy.sparse.csr_matrix
            Shape (n, n), not symmetric in general; to be subtracted from the tangent stiffness.
        """
        follow = [l for l in self._load_list() if l[1] in ("follower", "moment")]
        return self._csr(self._k.load_tangent(follow, _flat(d))) if follow else sp.csr_matrix((self.n, self.n))

    # -- constraints
    def constrain(self, C, values=None):
        r"""Impose linear constraints :math:`C d = \lambda c`.

        Parameters
        ----------
        C : array_like or scipy.sparse.spmatrix
            Coefficients, shape (m, n).
        values : array_like, optional
            Right-hand sides at the load factor 1, shape (m,). Zero by default.

        Raises
        ------
        ValueError
            If the shapes do not fit.
        """
        C = sp.csr_matrix(C)
        v = np.zeros(C.shape[0]) if values is None else np.asarray(values, float).ravel()
        if C.shape[1] != self.n or len(v) != C.shape[0]:
            raise ValueError(f"constraints of shape {C.shape} with {len(v)} values: {self.n} columns and one value per row are needed")
        self._rows.append(C)
        self._values.append(v)

    @property
    def reduction(self):
        r"""Free displacements: :math:`d = Z q + \lambda d_0`.

        Returns
        -------
        tuple
            Sparse matrix `Z` and vector `d0`.
        """
        rows, values = self._constraints()
        if self._red is None or self._red[0] != len(rows):
            r = reduce(sp.vstack(rows), np.concatenate(values), self.n) if rows else (sp.identity(self.n, format="csr"), np.zeros(self.n))
            self._red = (len(rows),) + r
        return self._red[1:]

    # -- analyses
    def static(self):
        """Linear static analysis.

        Returns
        -------
        structiga.analyses.Static
            Displacements, reactions, and gradients of functions of them.
        """
        from .analyses import Static
        return Static(self)

    def buckling(self, k=5):
        """Linear buckling analysis for the loads and prescribed displacements of the model.

        Parameters
        ----------
        k : int, optional
            Number of load factors, 5 by default.

        Returns
        -------
        structiga.analyses.Buckling
            Load factors, modes, and gradients of the load factors.
        """
        from .analyses import Buckling
        return Buckling(self, k)

    def frequencies(self, k=5, rotary=None, state=None):
        """Natural frequencies, on request about a loaded state.

        Parameters
        ----------
        k : int, optional
            Number of frequencies, 5 by default.
        rotary : bool, optional
            Include rotary inertia. By default only in shells with transverse shear.
        state : Static, Nonlinear or tuple, optional
            Loaded state of the same model about which it vibrates: the result of :meth:`static` for small prestresses, or of :meth:`nonlinear`, there the last step or, as ``(path, i)``,
            the step i. By default the unloaded shell.

        Returns
        -------
        structiga.analyses.Frequencies
            Angular frequencies, modes, and gradients of the frequencies.
        """
        from .analyses import Frequencies
        return Frequencies(self, k, rotary, state)

    def nonlinear(self, method="NR", mixed=True, **options):
        """Geometrically nonlinear static analysis with structsolve.

        Parameters
        ----------
        method : str, optional
            ``NL_method`` of ``structsolve.Analysis``: ``"NR"`` for load control, the default, ``"arc_length_riks"``,
            ``"arc_length_crisfield"``, ``"displacement_control"`` and others.
        mixed : bool, optional
            Take the stresses of the geometric stiffness from the linearised law of the material, as if they were unknowns at the integration points. The
            solution is the same; in thin shells the iterations are far fewer. True by default, False for the plain Newton method.
        **options
            Other attributes of ``structsolve.Analysis``, e.g. ``initialInc``, ``maxInc``, ``final_load_factor`` or ``stop_criterion``.

        Returns
        -------
        structiga.analyses.Nonlinear
            Load factors and displacements of the converged steps, and gradients at them.
        """
        from .analyses import Nonlinear
        return Nonlinear(self, method, options, mixed)

"""Structures of several shells that are joined along curves."""
import numpy as np
import scipy.sparse as sp

from . import _core
from .joints import Joint, _Line, _size, find_joint, find_joints
from .model import Model
from .patch import EDGES
from .shell import Shell


class Structure(Model):
    r"""Several shells joined along curves: folded plates, boxes, stiffened panels.

    Parameters
    ----------
    shells : sequence of Shell
        The shells, each with its patch, section, loads and supports. Loads and supports can also be added to them later.
    joints : str, optional
        ``"auto"``, the default: find all joints at common edges and at edges that lie on another patch (:func:`structiga.joints.find_joints`).
        ``"none"``: joints are added by :meth:`join` or :meth:`add_joint`.
    penalty : float, optional
        Factor :math:`\alpha` of the coupling, 1000 by default.
    tol : float, optional
        Largest distance between shells that are joined. By default 1e-6 of the size of the two patches.

    Attributes
    ----------
    shells : list of Shell
        The shells.
    joints : list of structiga.joints.Joint
        The joints in the order in which they were added.

    Raises
    ------
    ValueError
        If there is no shell or an option is unknown.

    See Also
    --------
    Shell : One patch.
    structiga.threads : Number of threads for the assembly.

    Notes
    -----
    Displacements are ordered shell after shell, then the shear variables of the shells that have them; :meth:`split` separates the shells. Thin shells and shells with transverse shear can be
    joined to each other. Along a joint of the sides a and b the energy

    .. math::

        \Pi = \frac12 \int \left\{ k_d\, |u_a - u_b|^2 + k_r \left[ (c - C)^2 + (s - S)^2 \right] \right\} dL, \qquad
        c = a_3^a \cdot a_3^b, \quad s = t \cdot (a_3^a \times a_3^b),

    is added to that of the shells [1]_. The cosine and sine of the angle between the normals about the tangent :math:`t` of the joint are compared with those of the
    reference, :math:`C, S`. The second bracket is :math:`4 \sin^2(\delta / 2)` for a change :math:`\delta` of the angle: it vanishes for rotations of any
    size in which the angle is kept, for smooth joints as for kinks, and neither the first nor the second derivative degenerates at any angle. The factors follow from the
    stiffness of the two sides as springs in series,

    .. math::

        k_d = \frac{2 \alpha}{h_a / \bar A_a + h_b / \bar A_b}, \qquad k_r = \frac{2 \alpha}{h_a / \bar D_a + h_b / \bar D_b},

    with :math:`\bar A = (A_{11} + A_{22}) / 2`, :math:`\bar D = (D_{11} + D_{22}) / 2` and the width :math:`h` of the elements across the joint. For equal sides of one
    isotropic material they are those of [1]_, :math:`\alpha E t / (h (1 - \nu^2))` and :math:`\alpha E t^3 / (12 h (1 - \nu^2))`. All are smooth functions of
    the geometry and the sections, so the gradients contain them.

    With transverse shear the directors take the place of the normals, which may form a kink where the shear strains jump. The tilts :math:`z = \gamma_\alpha r^\alpha / |T|` of the directors along the
    joint add :math:`k_r (z_a^2 + z_b^2 - 2 C z_a z_b)`: both sides of a smooth joint tilt alike, and at a kink each shell holds the director of the other one.

    The penalty lets a joint open by about :math:`1/\alpha` of the strain times the size of an element. :meth:`joint_results` gives the opening and the forces.

    References
    ----------
    .. [1] A. J. Herrema, E. L. Johnson, D. Proserpio, M. C. H. Wu, J. Kiendl and M.-C. Hsu, "Penalty coupling of non-matching isogeometric Kirchhoff-Love shell
       patches with application to composite wind turbine blades", *Computer Methods in Applied Mechanics and Engineering* 346 (2019) 810-840.
       doi:10.1016/j.cma.2018.08.038

    Examples
    --------
    An angle section of two strips, clamped at one end:

    >>> import structiga as si
    >>> flat = lambda a, b, c: si.Patch(1, 1, [0, 0, 1, 1], [0, 0, 1, 1], [[a, (a[0] + b[0], a[1] + b[1], a[2] + b[2])], [(a[0] + c[0], a[1] + c[1], a[2] + c[2]),
    ...     (a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2])]])
    >>> section = si.isotropic(E=70e9, nu=0.3, h=0.002, rho=2700)
    >>> flange = si.Shell(flat((0, 0, 0), (0, 0.1, 0), (1, 0, 0)).refine((3, 3), (10, 2)), section)
    >>> web = si.Shell(flat((0, 0, 0), (0, 0, 0.1), (1, 0, 0)).refine((3, 3), (7, 3)), section)      # another mesh
    >>> angle = si.Structure([flange, web])
    >>> angle.joints
    [Joint(patches (0, 1), 64 points)]
    >>> for s in angle.shells:
    ...     s.clamp("u0")
    >>> flange.add_edge_force("u1", (0, 0, 100.0))
    >>> d = angle.static().d
    >>> d.shape == (angle.n,)
    True
    """

    def __init__(self, shells, joints="auto", penalty=1e3, tol=None):
        shells = list(shells)
        if not shells or not all(isinstance(s, Shell) for s in shells):
            raise ValueError("a structure needs a list of Shell")
        if len({id(s) for s in shells}) < len(shells):
            raise ValueError("a shell is in the list twice")
        if joints not in ("auto", "none"):
            raise ValueError(f"joints {joints!r}: use 'auto' or 'none'")
        self._k = _core.Model()
        for i, s in enumerate(shells):
            s._into(self._k)
            self._k.material(i, *s._material())
        self._start(shells)
        self.joints, self.penalty, self.tol, self._pairs = [], float(penalty), tol, []
        if joints == "auto":
            for j in find_joints([s.patch for s in shells], tol):
                self.add_joint(j)

    def _nodal(self):
        f = self._vector.copy()
        for i, s in enumerate(self.shells):
            f[self._places(i)] += s._vector
        return f

    def _constraints(self):
        rows, values = list(self._rows), list(self._values)
        for i, s in enumerate(self.shells):
            a = self._places(i)
            for C, c in zip(s._rows, s._values):
                rows.append(sp.csr_matrix((C.data, a[C.indices], C.indptr), shape=(C.shape[0], self.n)))
                values.append(c)
        return rows, values

    @property
    def geometric_supports(self):
        """Supports whose coefficients depend on the geometry, so that gradients are refused.

        Returns
        -------
        list of str
            Names of the supports.
        """
        return [f"{n} of shell {i}" for i, s in enumerate(self.shells) for n in s._supports]

    # -- joints
    def join(self, a, *others, displacement="penalty", rotation=True, penalty=None):
        """Join shells along a curve.

        Parameters
        ----------
        a : tuple
            Curve ``(shell, where)``, where the shell is given by its number and `where` is the name of an edge or a parameter line
            ``("u", value)`` or ``("v", value)``.
        *others
            The other shells, each as a number, or as a curve if the shell meets the first curve several times.
        displacement : str, optional
            ``"penalty"``, the default. ``"shared"``: the control points of the two edges move together, exactly and without a penalty. This needs edges with
            the same knots, control points and weights. ``"none"``: only the rotation is coupled.
        rotation : bool, optional
            Keep the angle between the shells, True by default. False makes a hinge.
        penalty : float, optional
            Factor of this joint. By default that of the structure.

        Raises
        ------
        ValueError
            If the curve does not lie on a shell, or an option does not fit.

        See Also
        --------
        structiga.joints.find_joint : Finds the points.
        """
        if not others:
            raise ValueError("a joint needs at least two shells")
        if displacement not in ("penalty", "shared", "none"):
            raise ValueError(f"displacement {displacement!r}: use 'penalty', 'shared' or 'none'")
        P = [s.patch for s in self.shells]
        found = [find_joint(P, a, b, self.tol) for b in others]
        if displacement == "shared":
            for b, j in zip(others, found):
                self._share(a, b, j)
        for j in found:
            self.add_joint(j, displacement == "penalty", rotation, penalty)

    def add_joint(self, joint, displacement=True, rotation=True, penalty=None):
        """Join shells at given points.

        Parameters
        ----------
        joint : structiga.joints.Joint
            Points on the patches of the shells, which have the numbers of the shells.
        displacement, rotation : bool, optional
            Couple the displacements, and keep the angle. True by default.
        penalty : float, optional
            Factor of this joint. By default that of the structure.

        Raises
        ------
        ValueError
            If the points do not coincide within the tolerance, or a shell does not exist.
        """
        if not isinstance(joint, Joint):
            raise ValueError("add_joint needs a structiga.joints.Joint; join() takes edges")
        f = self.penalty if penalty is None else float(penalty)
        if not f > 0:
            raise ValueError(f"penalty {f}: it must be positive")
        if min(joint.patches) < 0 or max(joint.patches) >= len(self.shells):
            raise ValueError(f"{joint!r}: the structure has {len(self.shells)} shells")
        X = [self.shells[p].patch.evaluate(uv) for p, uv in zip(joint.patches, joint.uv)]
        tol = 1e-6 * _size([self.shells[p].patch for p in joint.patches]) if self.tol is None else self.tol
        gap = np.max([np.linalg.norm(x - X[0], axis=1).max() for x in X])
        if gap > tol:
            raise ValueError(f"{joint!r}: the points of the patches are {gap:.3g} apart, the tolerance is {tol:.3g}")
        for k in range(1, len(joint.patches)):
            self._k.join(joint.patches[0], joint.patches[k], joint.uv[0], joint.uv[k], joint.tangents[0], joint.tangents[k], joint.weights, f * displacement, f * rotation)
            self._pairs.append((len(self.joints), k, X[0], bool(displacement), bool(rotation)))
        self.joints.append(joint)

    def _share(self, a, b, joint):
        """Constraints that make the control points of two equal edges move together."""
        A, i = self.shells[a[0]].patch, a[0]
        j = b if isinstance(b, (int, np.integer)) else b[0]
        B = self.shells[j].patch
        if a[1] not in EDGES:
            raise ValueError(f"displacement='shared' needs an edge, not {a[1]!r}")
        uv = joint.uv[1]
        f = [e for e in EDGES if np.all(np.abs(uv[:, "uv".index(e[0])] - _Line(B, e).value) < 1e-9)]
        if not f:
            raise ValueError(f"displacement='shared': the curve {a[1]!r} of shell {i} is not an edge of shell {j}")
        k, m = A.edge(a[1]), B.edge(f[0])
        same = False
        for m in (m, m[::-1]):
            if len(k) == len(m):
                x, y, v, w = A.P.reshape(-1, 3)[k], B.P.reshape(-1, 3)[m], A.w.ravel()[k], B.w.ravel()[m]
                same = np.abs(x - y).max() < 1e-9 * _size([A, B]) and np.ptp(v / w) < 1e-9 * (v / w).max()
            if same:
                break
        U, V = ((P.V if e[0] == "u" else P.U) for P, e in ((A, a[1]), (B, f[0])))
        U, V = (U - U[0]) / (U[-1] - U[0]), (V - V[0]) / (V[-1] - V[0])
        if not same or len(U) != len(V) or min(np.abs(U - V).max(), np.abs(U - 1 + V[::-1]).max()) > 1e-9:
            raise ValueError(f"displacement='shared': the edges {a[1]!r} of shell {i} and {f[0]!r} of shell {j} do not have the same knots, control points and weights; use 'penalty'")
        r = np.arange(3 * len(k))
        p, q = ((3 * (self._first[s] + e)[:, None] + np.arange(3)).ravel() for s, e in ((i, k), (j, m)))
        self.constrain(sp.csr_matrix((np.r_[np.ones(len(r)), -np.ones(len(r))], (np.r_[r, r], np.r_[p, q])), shape=(len(r), self.n)))

    def _check_parameters(self, names=None):
        """Refuse design parameters that move the two sides of a joint apart: the points on the patches are held in the gradients."""
        for j in self.joints:
            P = [self.shells[p].patch for p in j.patches]
            for n in sorted({n for p in P for n in p.names if names is None or n in names}):
                v = []
                for p, uv in zip(P, j.uv):
                    if n not in p.names:
                        v.append(np.zeros((len(uv), 3)))
                        continue
                    k, R = p.names.index(n), p.functions(uv)[0]
                    r = p.dw[k].ravel() / p.w.ravel()
                    v.append(R @ (p.dP[k].reshape(-1, 3) + r[:, None] * p.P.reshape(-1, 3)) - (R @ r)[:, None] * (R @ p.P.reshape(-1, 3)))
                for p, x in zip(j.patches[1:], v[1:]):
                    off = np.linalg.norm(x - v[0], axis=1).max()
                    if off > 1e-6 * max(np.linalg.norm(v[0], axis=1).max(), np.linalg.norm(x, axis=1).max(), 1e-300):
                        raise ValueError(f"the parameter {n!r} moves the shells {j.patches[0]} and {p} apart at their joint ({off:.3g} per unit): the points of a joint keep their parameters on both patches. "
                                         "Divide the shell at the joint, or let its control points move with it")

    # -- results
    def split(self, d):
        """Displacements of the single shells.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).

        Returns
        -------
        list of numpy.ndarray
            One vector per shell, for the methods ``strains``, ``resultants`` and ``deformed`` of the shells.
        """
        d = np.asarray(d, float).ravel()
        return [d[self._places(i)] for i in range(len(self.shells))]

    def displacement(self, d, uv, shell=0):
        """Displacements at points of one shell.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        uv : array_like
            Parameters of the points, shape (m, 2).
        shell : int, optional
            Number of the shell, the first by default.

        Returns
        -------
        numpy.ndarray
            Shape (m, 3).
        """
        return self.shells[shell].displacement(self.split(d)[shell], uv)

    def joint_results(self, d, joint=None):
        r"""Opening of the joints, and the forces that they transmit.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        joint : int, optional
            Number of one joint. By default all.

        Returns
        -------
        dict
            Arrays with one row per point of each pair of shells: ``joint`` and ``side`` (numbers of the joint and of the side that is joined to the first one), ``x`` (reference
            position), ``jump`` (:math:`u_a - u_b`), ``angle`` (change of the angle between the shells, radians), ``force`` (on side b from side a, per length),
            ``moment`` (about the tangent, per length), ``energy`` (per length) and ``length`` (the length that belongs to the point).

        Raises
        ------
        ValueError
            If the joint does not exist.
        """
        if joint is not None and not 0 <= joint < len(self.joints):
            raise ValueError(f"joint {joint} does not exist: there are {len(self.joints)}")
        r = {k: [] for k in ("joint", "side", "x", "jump", "angle", "force", "moment", "energy", "length")}
        for i, (n, side, X, *_) in enumerate(self._pairs):
            if joint is not None and n != joint:
                continue
            x, jump, angle, force, moment, energy, length = self._k.joint(i, np.asarray(d, float).ravel())
            for k, v in zip(r, (np.full(len(length), n), np.full(len(length), side), x.reshape(-1, 3), jump.reshape(-1, 3), angle, force.reshape(-1, 3), moment, energy, length)):
                r[k].append(v)
        return {k: np.concatenate(v) if v else np.zeros(0) for k, v in r.items()}

    def energy(self, d):
        """Strain energy of the shells and the energy of the joints.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).

        Returns
        -------
        float
            Energy. The share of the joints, ``sum(r["energy"] * r["length"])`` of :meth:`joint_results`, should be small.
        """
        r = self.joint_results(d)
        return sum(s.energy(e) for s, e in zip(self.shells, self.split(d))) + float(np.sum(r["energy"] * r["length"]))

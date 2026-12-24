r"""Exact derivatives of matrices, forces and results with respect to the geometry.

Two forms exist. The *adjoint* form gives the derivative of one number, such as :math:`a^T K b`, with respect to all control points,
weights and sections at once (:func:`d_fint`, :func:`d_KT`, :func:`d_KG`, :func:`d_M`, :func:`d_fext`, :func:`d_KL`, :func:`d_strains`, :func:`d_mass`). The *direct* form gives the derivative of a
whole matrix or vector for one design parameter (:func:`dK_dp`, :func:`dKG_dp`, :func:`dM_dp`, :func:`dfint_dp`, :func:`dfext_dp`).

Notes
-----
The derivatives are those of the discrete quantities, for fixed knots and fixed displacements of the control points. The energy of the element is a
function of the derivatives of the reference and deformed positions at the quadrature points. Its gradient is written by hand as a
template of the number type; evaluated with nested dual numbers along the directions of the vectors :math:`a` and :math:`b`, it gives the
derivative of :math:`a^T K b` with respect to all inputs in one evaluation. The weights enter through the rational functions,
:math:`\partial f / \partial w_i = R_i (f_i - f) / w_i` for every field :math:`f = \sum_i R_i f_i`.
"""
import numpy as np

from .model import _flat

__all__ = ["ShapeGradient", "StructureGradient", "RepeatedEigenvalueError", "d_fint", "d_KT", "d_KG", "d_M", "d_fext", "d_KL", "d_strains", "d_mass", "dK_dp", "dKG_dp", "dM_dp", "dfint_dp", "dfext_dp"]


class RepeatedEigenvalueError(ValueError):
    """The derivative of a single eigenvalue was asked for, but the eigenvalue is repeated or nearly so."""


class ShapeGradient:
    r"""Derivatives of one number with respect to the control points, the weights and the section of a shell.

    Parameters
    ----------
    shell : Shell
        Shell with the patch and the section.
    value : float
        The number itself.
    P, w : numpy.ndarray
        Derivatives with respect to the control points, shape (nu, nv, 3), and the weights, shape (nu, nv).
    d : numpy.ndarray, optional
        Partial derivatives with respect to the displacements, shape (n,), where they apply.
    C, I, S : numpy.ndarray, optional
        Derivatives with respect to the stiffness of the section in the axes of the kernel, shape (6, 6), to the moments of its mass, shape (3,), and to the transverse shear stiffness in
        the axes of the kernel, shape (2, 2).
    own : dict, optional
        Derivatives with respect to parameters of the section that do not act through its matrices, as those of a stress at a height that moves with the thickness.

    Attributes
    ----------
    A, B, D : numpy.ndarray
        Derivatives with respect to the matrices of the section, shape (3, 3): a change gives ``sum(g.A * dA)`` over all nine entries.
    mass : numpy.ndarray
        Derivatives with respect to the mass per area and its first and second moments, shape (3,).
    shear : numpy.ndarray
        Derivatives with respect to the transverse shear stiffness, shape (2, 2).

    See Also
    --------
    Patch.pull_back, Patch.chain
    StructureGradient : The same for several shells.

    Notes
    -----
    Gradients can be added and multiplied by numbers; the values follow. The energy is linear in the stiffness :math:`C`,
    :math:`W = \frac12 \int e^T C e\, dA`, so its derivative is :math:`\frac12 \int e e^T dA`, and those of the matrices follow by the same
    directional derivatives as for the geometry.
    """

    def __init__(self, shell, value, P, w, d=None, C=None, I=None, S=None, own=None):
        self.shell, self.patch, self.value, self.d = shell, shell.patch, float(value), d
        self.P, self.w = np.reshape(P, self.patch.P.shape), np.reshape(w, self.patch.w.shape)
        self._C = np.zeros((6, 6)) if C is None else np.reshape(C, (6, 6))
        self.mass = np.zeros(3) if I is None else np.reshape(I, 3)
        self._S = np.zeros((2, 2)) if S is None else np.reshape(S, (2, 2))
        self._own = dict(own or {})
        t = shell.section.turn_shear
        self.shear = t @ (self._S + self._S.T) @ t.T / 2
        t = shell.section.turn
        G = t @ self._C @ t.T
        G = (G + G.T) / 2
        self.A, self.B, self.D = G[:3, :3], G[:3, 3:] + G[3:, :3], G[3:, 3:]

    def __add__(self, o):
        return ShapeGradient(self.shell, self.value + o.value, self.P + o.P, self.w + o.w, None if self.d is None or o.d is None else self.d + o.d, self._C + o._C, self.mass + o.mass,
                             self._S + o._S, {k: self._own.get(k, 0.0) + o._own.get(k, 0.0) for k in {**self._own, **o._own}})

    def __mul__(self, s):
        return ShapeGradient(self.shell, self.value * s, self.P * s, self.w * s, None if self.d is None else self.d * s, self._C * s, self.mass * s, self._S * s, {k: v * s for k, v in self._own.items()})

    __rmul__ = __mul__

    def __sub__(self, o):
        return self + o * -1.0

    @property
    def parameters(self):
        """Derivatives with respect to the design parameters of the patch and of the section.

        Returns
        -------
        dict
            ``{name: derivative}``. A name that both have is one parameter, and its two parts are added.
        """
        r = dict(zip(self.patch.names, self.patch.chain(self.P, self.w).tolist()))
        s = self.shell.section
        for n, dC, dm, dH in zip(s.names, s.dC, s.dmass, s.dshear):
            r[n] = r.get(n, 0.0) + float(np.sum(self.A * dC[:3, :3]) + np.sum(self.B * dC[:3, 3:]) + np.sum(self.D * dC[3:, 3:]) + self.mass @ dm + np.sum(self.shear * dH)) + self._own.get(n, 0.0)
        return r

    @property
    def base(self):
        """Derivatives with respect to the control points and weights before the refinement.

        Returns
        -------
        tuple of numpy.ndarray
            Shapes of ``patch.base.P`` and ``patch.base.w``.
        """
        return self.patch.pull_back(self.P, self.w)


class StructureGradient:
    r"""Derivatives of one number with respect to all shells of a structure.

    Parameters
    ----------
    structure : Structure
        The structure.
    value : float
        The number itself.
    shells : list of ShapeGradient
        Derivatives with respect to the control points, weights and section of every shell, with the share of the joints.
    d : numpy.ndarray, optional
        Partial derivatives with respect to the displacements, shape (n,), where they apply.

    Notes
    -----
    The points of a joint keep their parameters (u, v) on every patch when the geometry changes. This is the full derivative if the patches stay together
    at these points, for example if a skin is divided at the stiffener, or if its control points move with the stiffener. A design parameter
    that would tear a joint apart is refused by :attr:`parameters`.
    """

    def __init__(self, structure, value, shells, d=None):
        self.structure, self._value, self.shells, self.d = structure, float(value), shells, d

    @property
    def value(self):
        """The number itself.

        Returns
        -------
        float
            Its value.
        """
        return self._value

    @value.setter
    def value(self, v):
        self._value = float(v)

    def __add__(self, o):
        return StructureGradient(self.structure, self.value + o.value, [a + b for a, b in zip(self.shells, o.shells)], None if self.d is None or o.d is None else self.d + o.d)

    def __mul__(self, s):
        return StructureGradient(self.structure, self.value * s, [a * s for a in self.shells], None if self.d is None else self.d * s)

    __rmul__ = __mul__

    def __sub__(self, o):
        return self + o * -1.0

    @property
    def P(self):
        """Derivatives with respect to all control points.

        Returns
        -------
        numpy.ndarray
            Shape (number of control points, 3), shell after shell.
        """
        return np.concatenate([g.P.reshape(-1, 3) for g in self.shells])

    @property
    def w(self):
        """Derivatives with respect to all weights.

        Returns
        -------
        numpy.ndarray
            Shape (number of control points,), shell after shell.
        """
        return np.concatenate([g.w.ravel() for g in self.shells])

    @property
    def parameters(self):
        """Derivatives with respect to the design parameters of all patches and sections.

        Returns
        -------
        dict
            ``{name: derivative}``. Equal names in several shells are one parameter.

        Raises
        ------
        ValueError
            If a parameter moves the patches of a joint apart.
        """
        self.structure._check_parameters()
        r = {}
        for g in self.shells:
            for n, v in g.parameters.items():
                r[n] = r.get(n, 0.0) + v
        return r


def _get(model, t):
    v, P, w, d, C, I, S = t
    if model.shells[0] is model:
        return ShapeGradient(model, v, P, w, d, C, I, S)
    a = model._first
    return StructureGradient(model, v, [ShapeGradient(s, 0.0, P[3 * a[i]:3 * a[i + 1]], w[a[i]:a[i + 1]], None, C[36 * i:36 * i + 36], I[3 * i:3 * i + 3], S[4 * i:4 * i + 4]) for i, s in enumerate(model.shells)], d)


def _embed(model, i, value, P, w, d=None, own=None):
    """Gradient of a model from the one of its shell i."""
    s = model.shells[i]
    if s is model:
        return ShapeGradient(s, value, P, w, d, own=own)
    e = None
    if d is not None:
        e = np.zeros(model.n)
        e[model._places(i)] = d
    zero = lambda x: ShapeGradient(x, 0.0, np.zeros_like(x.patch.P), np.zeros_like(x.patch.w))
    return StructureGradient(model, value, [ShapeGradient(s, 0.0, P, w, own=own) if k == i else zero(x) for k, x in enumerate(model.shells)], e)


def d_fint(shell, d, a):
    """Derivative of the work ``a . fint(d)``.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d, a : array_like
        Displacements and a fixed vector, shape (n,).

    Returns
    -------
    ShapeGradient or StructureGradient
        Its member `d` is ``KT(d) a``.
    """
    return _get(shell, shell._k.adjoint(0, _flat(d), _flat(a), []))


def d_KT(shell, d, a, b):
    """Derivative of ``a' KT(d) b``.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d : array_like or None
        Displacements; None for the linear stiffness.
    a, b : array_like
        Fixed vectors, shape (n,).

    Returns
    -------
    ShapeGradient or StructureGradient
        Its member `d` is the derivative with respect to the displacements.
    """
    return _get(shell, shell._k.adjoint(1, np.zeros(shell.n) if d is None else _flat(d), _flat(a), _flat(b)))


def d_KG(shell, d, a, b):
    """Derivative of ``a' KG(d) b`` for fixed prebuckling displacements `d`.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d : array_like
        Prebuckling displacements, shape (n,).
    a, b : array_like
        Fixed vectors, shape (n,).

    Returns
    -------
    ShapeGradient or StructureGradient
        Its member `d` is the derivative with respect to the prebuckling displacements, needed for the derivative of the prestress.
    """
    return _get(shell, shell._k.adjoint(2, _flat(d), _flat(a), _flat(b)))


def d_M(shell, a, b, rotary=None, d=None):
    """Derivative of ``a' M b``.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    a, b : array_like
        Fixed vectors, shape (n,).
    rotary : bool, optional
        As in ``Shell.calc_M``.
    d : array_like, optional
        As in ``Shell.calc_M``.

    Returns
    -------
    ShapeGradient or StructureGradient
        Derivatives with respect to control points and weights.
    """
    t = list(shell._k.adjoint_mass(shell._inertia(rotary), _flat(d), _flat(a), _flat(b)))
    t[5] = np.asarray(t[5]) * np.concatenate(shell._moments(rotary))          # moments that are left out of M have no effect
    return _get(shell, t)


def d_fext(shell, a, d=None):
    """Derivative of ``a . fext(d)`` for all loads of the model.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    a : array_like
        Fixed vector, shape (n,).
    d : array_like, optional
        Displacements, for loads that follow the shell. Zero by default.

    Returns
    -------
    ShapeGradient or StructureGradient
        Loads per length, area and mass change with the size of the shell; forces at points move with the point.
    """
    g = _get(shell, shell._k.load_adjoint(shell._load_list(), _flat(d), _flat(a), []))
    g.value += shell._nodal() @ _flat(a)
    for i, s in enumerate(shell.shells):                        # a weight is proportional to the mass per area
        for kind, where, par, u, v in s._loads:
            if kind == "gravity":
                (g if shell is s else g.shells[i]).mass[0] += shell._k.load_adjoint([(i, "surface", where, par, u, v)], [], _flat(a), [])[0]
    return g


def d_KL(shell, d, a, b):
    """Derivative of ``a' KL(d) b``, with the stiffness of the loads that follow the shell.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    d : array_like or None
        Displacements; None for zero.
    a, b : array_like
        Fixed vectors, shape (n,).

    Returns
    -------
    ShapeGradient or StructureGradient
        Its member `d` is the derivative with respect to the displacements.
    """
    return _get(shell, shell._k.load_adjoint(shell._load_list(), _flat(d), _flat(a), _flat(b)))


def d_strains(shell, d, uv, c, linear=False):
    """Derivative of a sum of strains at points, ``sum(c * shell.strains(d, uv, linear)[0])``.

    Parameters
    ----------
    shell : Shell
        One shell.
    d : array_like
        Solution, shape (n,).
    uv : array_like
        Parameters of the points, shape (m, 2).
    c : array_like
        Fixed factors of the strains in the material axes, shape (m, 6) or, with transverse shear, (m, 8).
    linear : bool, optional
        As in ``Shell.strains``.

    Returns
    -------
    ShapeGradient
        Its member `d` is the derivative with respect to the solution.
    """
    uv, c = np.atleast_2d(np.asarray(uv, float)), np.atleast_2d(np.asarray(c, float))
    e = shell.strains(d, uv, linear)[0]
    g = _get(shell, shell._k.strains_adjoint(0, uv, c @ shell._turn, _flat(d), linear))
    g.value = np.sum(c * e)
    return g


def d_mass(shell):
    """Derivative of the mass of the shell.

    Parameters
    ----------
    shell : Shell or Structure
        Model.

    Returns
    -------
    ShapeGradient or StructureGradient
        Its value is the mass.
    """
    unit = [(i, "surface", "surface", [1.0, 0.0, 0.0], 0.0, 0.0) for i in range(len(shell.shells))]
    g = _get(shell, shell._k.load_adjoint([(i, k, w, [s.section.mass[0], 0.0, 0.0], u, v) for s, (i, k, w, _, u, v) in zip(shell.shells, unit)], [], np.ones(shell.n), []))
    for i, l in enumerate(unit):
        (g if shell.shells[i] is shell else g.shells[i]).mass[0] = np.sum(shell._k.load([l], []))
    return g


def _direction(model, p):
    if isinstance(p, tuple):
        return np.asarray(p[0], float).ravel(), np.zeros(sum(s.patch.n for s in model.shells)) if p[1] is None else np.asarray(p[1], float).ravel()
    for s in model.shells:
        if p in s.section.names:
            raise ValueError(f"{p!r} is a parameter of a section: the direct form is for the geometry only, use the adjoint form")
    if not any(p in s.patch.names for s in model.shells):
        raise ValueError(f"unknown parameter {p!r}, the patches have {sorted({k for s in model.shells for k in s.patch.names})}")
    if model.shells[0] is not model:
        model._check_parameters([p])
    pick = lambda s, D, k: D[s.patch.names.index(p)].ravel() if p in s.patch.names else np.zeros(k * s.patch.n)
    return np.concatenate([pick(s, s.patch.dP, 3) for s in model.shells]), np.concatenate([pick(s, s.patch.dw, 1) for s in model.shells])


def dK_dp(shell, p, d=None, dd=None):
    """Derivative of the stiffness matrix for one parameter.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    p : str or tuple
        Name of a parameter of the geometry, or a direction ``(dP, dw)`` of all control points and weights, where dw may be None.
    d : array_like, optional
        Displacements of the tangent stiffness. By default zero: the linear stiffness.
    dd : array_like, optional
        Derivative of the displacements with respect to the parameter, zero by default.

    Returns
    -------
    scipy.sparse.csr_matrix
        Symmetric matrix, shape (n, n).

    Raises
    ------
    ValueError
        If the parameter is unknown.
    """
    d = np.zeros(shell.n) if d is None and dd is not None else d
    return shell._csr(shell._k.dmatrix(False, _flat(d), *_direction(shell, p), _flat(dd)))


def dKG_dp(shell, p, d, dd=None):
    """Derivative of the geometric stiffness for one parameter.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    p : str or tuple
        As in :func:`dK_dp`.
    d : array_like
        Prebuckling displacements, shape (n,).
    dd : array_like, optional
        Their derivative with respect to the parameter, zero by default.

    Returns
    -------
    scipy.sparse.csr_matrix
        Symmetric matrix, shape (n, n).
    """
    return shell._csr(shell._k.dmatrix(True, _flat(d), *_direction(shell, p), _flat(dd)))


def dM_dp(shell, p, rotary=None, d=None, dd=None):
    """Derivative of the mass matrix for one parameter.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    p : str or tuple
        As in :func:`dK_dp`.
    rotary : bool, optional
        As in ``Shell.calc_M``.
    d, dd : array_like, optional
        Displacements as in ``Shell.calc_M``, and their derivative with respect to the parameter.

    Returns
    -------
    scipy.sparse.csr_matrix
        Symmetric matrix, shape (n, n).
    """
    return shell._csr(shell._k.dmass(shell._inertia(rotary), _flat(d), *_direction(shell, p), _flat(dd)))


def dfint_dp(shell, p, d):
    """Derivative of the internal force for one parameter, at fixed displacements.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    p : str or tuple
        As in :func:`dK_dp`.
    d : array_like
        Displacements, shape (n,).

    Returns
    -------
    numpy.ndarray
        Shape (n,).
    """
    return shell._k.dfint(_flat(d), *_direction(shell, p))


def dfext_dp(shell, p, d=None):
    """Derivative of the external force for one parameter, at fixed displacements.

    Parameters
    ----------
    shell : Shell or Structure
        Model.
    p : str or tuple
        As in :func:`dK_dp`.
    d : array_like, optional
        Displacements, for loads that follow the shell. Zero by default.

    Returns
    -------
    numpy.ndarray
        Shape (n,).
    """
    return shell._k.dload(shell._load_list(), _flat(d), *_direction(shell, p))

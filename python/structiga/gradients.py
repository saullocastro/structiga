r"""Exact derivatives of matrices, forces and results with respect to the geometry.

Two forms exist. The *adjoint* form gives the derivative of one number, such as :math:`a^T K b`, with respect to all control points
and weights at once (:func:`d_fint`, :func:`d_KT`, :func:`d_KG`, :func:`d_M`, :func:`d_fext`, :func:`d_mass`). The *direct* form gives the derivative of a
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

from .shell import _flat

__all__ = ["ShapeGradient", "RepeatedEigenvalueError", "d_fint", "d_KT", "d_KG", "d_M", "d_fext", "d_mass", "dK_dp", "dKG_dp", "dM_dp", "dfint_dp", "dfext_dp"]


class RepeatedEigenvalueError(ValueError):
    """The derivative of a single eigenvalue was asked for, but the eigenvalue is repeated or nearly so."""


class ShapeGradient:
    """Derivatives of one number with respect to the control points and weights of a patch.

    Parameters
    ----------
    patch : Patch
        Patch of the shell.
    value : float
        The number itself.
    P, w : numpy.ndarray
        Derivatives with respect to the control points, shape (nu, nv, 3), and the weights, shape (nu, nv).
    d : numpy.ndarray, optional
        Partial derivatives with respect to the displacements, shape (n,), where they apply.

    See Also
    --------
    Patch.pull_back, Patch.chain

    Notes
    -----
    Gradients can be added and multiplied by numbers; the values follow.
    """

    def __init__(self, patch, value, P, w, d=None):
        self.patch, self.value, self.P, self.w = patch, float(value), np.reshape(P, patch.P.shape), np.reshape(w, patch.w.shape)
        self.d = d

    def __add__(self, o):
        return ShapeGradient(self.patch, self.value + o.value, self.P + o.P, self.w + o.w, None if self.d is None or o.d is None else self.d + o.d)

    def __mul__(self, s):
        return ShapeGradient(self.patch, self.value * s, self.P * s, self.w * s, None if self.d is None else self.d * s)

    __rmul__ = __mul__

    def __sub__(self, o):
        return self + o * -1.0

    @property
    def parameters(self):
        """Derivatives with respect to the design parameters of the patch.

        Returns
        -------
        dict
            ``{name: derivative}``.
        """
        return dict(zip(self.patch.names, self.patch.chain(self.P, self.w).tolist()))

    @property
    def base(self):
        """Derivatives with respect to the control points and weights before the refinement.

        Returns
        -------
        tuple of numpy.ndarray
            Shapes of ``patch.base.P`` and ``patch.base.w``.
        """
        return self.patch.pull_back(self.P, self.w)


def _get(shell, t):
    return ShapeGradient(shell.patch, *t)


def d_fint(shell, d, a):
    """Derivative of the work ``a . fint(d)``.

    Parameters
    ----------
    shell : Shell
        Model.
    d, a : array_like
        Displacements and a fixed vector, shape (n,).

    Returns
    -------
    ShapeGradient
        Its member `d` is ``KT(d) a``.
    """
    return _get(shell, shell._k.adjoint(0, _flat(d), _flat(a), []))


def d_KT(shell, d, a, b):
    """Derivative of ``a' KT(d) b``.

    Parameters
    ----------
    shell : Shell
        Model.
    d : array_like or None
        Displacements; None for the linear stiffness.
    a, b : array_like
        Fixed vectors, shape (n,).

    Returns
    -------
    ShapeGradient
        Its member `d` is the derivative with respect to the displacements.
    """
    return _get(shell, shell._k.adjoint(1, np.zeros(shell.n) if d is None else _flat(d), _flat(a), _flat(b)))


def d_KG(shell, d, a, b):
    """Derivative of ``a' KG(d) b`` for fixed prebuckling displacements `d`.

    Parameters
    ----------
    shell : Shell
        Model.
    d : array_like
        Prebuckling displacements, shape (n,).
    a, b : array_like
        Fixed vectors, shape (n,).

    Returns
    -------
    ShapeGradient
        Its member `d` is the derivative with respect to the prebuckling displacements, needed for the derivative of the prestress.
    """
    return _get(shell, shell._k.adjoint(2, _flat(d), _flat(a), _flat(b)))


def d_M(shell, a, b, rotary=False):
    """Derivative of ``a' M b``.

    Parameters
    ----------
    shell : Shell
        Model.
    a, b : array_like
        Fixed vectors, shape (n,).
    rotary : bool, optional
        As in ``Shell.calc_M``.

    Returns
    -------
    ShapeGradient
        Derivatives with respect to control points and weights.
    """
    return _get(shell, shell._k.adjoint_mass(shell._inertia(rotary), _flat(a), _flat(b)))


def d_fext(shell, a, d=None):
    """Derivative of ``a . fext(d)`` for all loads of the model.

    Parameters
    ----------
    shell : Shell
        Model.
    a : array_like
        Fixed vector, shape (n,).
    d : array_like, optional
        Displacements, for loads that follow the shell. Zero by default.

    Returns
    -------
    ShapeGradient
        Loads per length, area and mass change with the size of the shell; forces at points move with the point.
    """
    g = ShapeGradient(shell.patch, shell._vector @ _flat(a), np.zeros(shell.n), np.zeros(shell.patch.n), np.zeros(shell.n))
    for l in shell._loads:
        g = g + _get(shell, shell._k.load_adjoint(*l, _flat(d), _flat(a)))
    return g


def d_mass(shell):
    """Derivative of the mass of the shell.

    Parameters
    ----------
    shell : Shell
        Model.

    Returns
    -------
    ShapeGradient
        Its value is the mass.
    """
    return _get(shell, shell._k.load_adjoint("surface", "surface", [shell.section.mass[0], 0.0, 0.0], 0.0, 0.0, [], np.ones(shell.n)))


def _direction(shell, p):
    s = shell.patch
    if isinstance(p, tuple):
        return np.asarray(p[0], float).ravel(), np.zeros(s.n) if p[1] is None else np.asarray(p[1], float).ravel()
    i = s.names.index(p) if p in s.names else None
    if i is None:
        raise ValueError(f"unknown parameter {p!r}, the patch has {s.names}")
    return s.dP[i].ravel(), s.dw[i].ravel()


def dK_dp(shell, p, d=None, dd=None):
    """Derivative of the stiffness matrix for one parameter.

    Parameters
    ----------
    shell : Shell
        Model.
    p : str or tuple
        Name of a parameter of the patch, or a direction ``(dP, dw)`` of the control points and weights, where dw may be None.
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
    shell : Shell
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


def dM_dp(shell, p, rotary=False):
    """Derivative of the mass matrix for one parameter.

    Parameters
    ----------
    shell : Shell
        Model.
    p : str or tuple
        As in :func:`dK_dp`.
    rotary : bool, optional
        As in ``Shell.calc_M``.

    Returns
    -------
    scipy.sparse.csr_matrix
        Symmetric matrix, shape (n, n).
    """
    return shell._csr(shell._k.dmass(shell._inertia(rotary), *_direction(shell, p)))


def dfint_dp(shell, p, d):
    """Derivative of the internal force for one parameter, at fixed displacements.

    Parameters
    ----------
    shell : Shell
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
    shell : Shell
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
    f = np.zeros(shell.n)
    for l in shell._loads:
        f += shell._k.dload(*l, _flat(d), *_direction(shell, p))
    return f

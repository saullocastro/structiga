r"""Transverse shear stresses of laminates from the equilibrium of the plies, and their derivatives. Used through ``Shell.interlaminar``, ``measures.interlaminar`` and ``measures.delamination``.

With the strains :math:`e` and their derivatives along the material directions,

.. math::

    \tau_{\alpha 3}(z) = -\int \sigma_{\alpha\beta|\beta}\, dz = \sum_i Y_i(z)\, e_{,i} + \sum_i \omega_i\, W_i(z)\, e ,

where :math:`\omega_i` is the turn of the axes on the surface along the direction i. The matrices Y, W belong to the laminate; the rest is linear in the strains at fixed points, up to the axes. So the derivative is exact.
"""
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import BSpline
from scipy.sparse.linalg import splu

from . import gradients as gr
from .section import Laminate
from .supports import _by_weights


def _through(z, Q, R):
    """Matrices (Y, W) of a laminate, shape (plies, 3 heights, 2 stresses, 2 directions, 6 strains), from the heights of the interfaces, the stiffness and the turn of the plies. All arrays may be complex."""
    # the derivatives s_ab|b by the directions 1, 2 in terms of the stresses 11, 22, 12, and the same from the turn of the axes
    flat, turn = np.zeros((2, 2, 2, 3))
    flat[0, 0, 0] = flat[0, 1, 2] = flat[1, 0, 2] = flat[1, 1, 1] = 1
    turn[0, 0, 2], turn[1, 1, 2], turn[0, 1, :2], turn[1, 0, :2] = -2, 2, (1, -1), (1, -1)
    at, r = z[:-1, None] + np.diff(z)[:, None] * np.array([0, 0.5, 1]), []
    for a in flat, turn:
        s = -np.einsum("cis,ksj->kcij", a, Q)
        s = np.stack([np.concatenate([s, 0 * s], -1), np.concatenate([0 * s, s], -1)])         # constant and linear part over the thickness
        t = s[0][:, None] * (at - z[:-1, None])[..., None, None, None] + s[1][:, None] * (at**2 - z[:-1, None]**2)[..., None, None, None] / 2
        t = t + np.concatenate([0 * t[:1, 2], np.cumsum(t[:-1, 2], 0)])[:, None]
        t = t - t[-1, 2] * ((at - z[0]) / (z[-1] - z[0]))[..., None, None, None]               # the rest at the top is spread over the height
        r.append(np.einsum("kab,ktbij->ktaij", R, t))
    return r


def _axes(A, section):
    """Material axes on the surface with the base vectors A, shape (..., 2, 3), which may be complex: as the kernel has them."""
    unit = lambda v: v / np.sqrt(np.sum(v * v, -1, keepdims=True))
    n = unit(np.cross(A[..., 0, :], A[..., 1, :]))
    m = A[..., 0, :] if section.direction is None else section.direction - n * np.sum(n * section.direction, -1, keepdims=True)
    m = unit(m)
    k, c, s = np.cross(n, m), np.cos(np.radians(section.angle)), np.sin(np.radians(section.angle))
    return c * m + s * k, c * k - s * m


def _slopes(f, A):
    """Derivatives of sum f(A), one number per point, with respect to the base vectors A of the points, by complex steps."""
    g = np.zeros(A.shape)
    for i in np.ndindex(2, 3):
        B = A.astype(complex)
        B[(slice(None),) + i] += 1e-30j
        g[(slice(None),) + i] = np.imag(f(B)) / 1e-30
    return g


class _Recovery:
    """Transverse shear stresses at points of one shell for one state, `value` (m, plies, 3, 2), and the way back to the derivatives.

    The strains and the axis 1 are interpolated at the Greville points by the B-splines of the patch, and the interpolation is differentiated: this is far more accurate than the derivatives inside one element."""

    def __init__(self, shell, d, uv, linear):
        s, P = shell.section, shell.patch
        if shell._varies:
            raise ValueError("interlaminar stresses from the equilibrium of the plies are not available for a laminate that varies over the shell: the change of its stiffness adds terms that are not computed")
        if not isinstance(s, Laminate):
            raise ValueError("stresses need the plies: use a Laminate or isotropic as the section")
        if min(P.p, P.q) < 3:
            raise ValueError(f"degrees {P.p}, {P.q}: the change of the curvatures needs at least 3")
        self.shell, self.d, self.uv, self.linear = shell, d, P._places(uv), linear
        x = [np.array(k) for k in P.greville()]
        X = P.P
        for k, c in enumerate(x):                               # at a pole there are no axes: the end of the points moves inside
            ends = [np.take(X, i, k) for i in (0, -1)]
            for i, j, e in (0, 1, ends[0]), (-1, -2, ends[1]):
                if np.ptp(e, 0).max() <= 1e-9 * np.ptp(X.reshape(-1, 3), 0).max():
                    c[i] = (c[i] + c[j]) / 2
        N = [BSpline.design_matrix(c, U, p).tocsr() for c, U, p in zip(x, (P.U, P.V), (P.p, P.q))]
        self.lu = splu(sp.csc_matrix(sp.kron(*N)))
        self.g = np.stack(np.meshgrid(*x, indexing="ij"), -1).reshape(-1, 2)
        line = [[_values(U, p, c, k) for k in (0, 1)] for U, p, c in zip((P.U, P.V), (P.p, P.q), self.uv.T)]
        self.N = _rows(line[0][1], line[1][0]), _rows(line[0][0], line[1][1])
        self.RG, self.R = P.functions(self.g), P.functions(self.uv)
        self.AG, self.A = (np.stack([R[1] @ X.reshape(-1, 3), R[2] @ X.reshape(-1, 3)], 1) for R in (self.RG, self.R))
        J, size = np.linalg.norm(np.cross(self.A[:, 0], self.A[:, 1]), axis=1), np.linalg.norm(self.A, axis=2)
        if not np.all(J > 1e-9 * size.max(0).prod()):
            raise ValueError(f"the point (u, v) = {tuple(self.uv[J.argmin()].tolist())} is a pole, where the material axes have no direction: take a point beside it")
        self.e = shell.strains(d, self.uv, linear)[0][:, :6]
        c = self.lu.solve(np.hstack([shell.strains(d, self.g, linear)[0][:, :6], _axes(self.AG, s)[0]]))
        c = np.stack([M @ c for M in self.N], 1)
        self.E, self.H = c[..., :6], c[..., 6:]                 # derivatives of the strains and of the axis 1 with respect to u, v
        self.up, turn = self._along(self.A)
        self.D, self.turn = self.up @ self.E, turn
        self.Y = _through(s.z, s._r["Q"], s._r["R"])
        self.value = self._stresses(self.Y)

    def _along(self, A):
        """Derivatives along the axes from those along u, v, and the turn of the axes, for the base vectors A."""
        f = _axes(A, self.shell.section)
        M = np.sum(A[:, :, None] * np.stack(f, 1)[:, None], -1)
        up = np.stack([np.stack([M[:, 1, 1], -M[:, 0, 1]], 1), np.stack([-M[:, 1, 0], M[:, 0, 0]], 1)], 1) / (M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0])[:, None, None]
        return up, np.einsum("mia,mak,mk->mi", up, self.H, f[1])

    def _stresses(self, Y):
        return np.einsum("ktcij,mij->mktc", Y[0], self.D) + np.einsum("ktcij,mi,mj->mktc", Y[1], self.turn, self.e)

    def gradient(self, k):
        """Derivative of sum(k * value) for fixed factors k."""
        s, P, X, w = self.shell, self.shell.patch, self.shell.patch.P.reshape(-1, 3), self.shell.section
        p, y = np.einsum("mktc,ktcij->mij", k, self.Y[0]), np.einsum("mktc,ktcij->mij", k, self.Y[1])
        q, f2 = np.einsum("mij,mj->mi", y, self.e), _axes(self.A, w)[1]
        back = np.concatenate([np.einsum("mia,mij->maj", self.up, p), np.einsum("mia,mi,mk->mak", self.up, q, f2)], -1)
        b = self.lu.solve(self.N[0].T @ back[:, 0] + self.N[1].T @ back[:, 1], "T")

        def at_points(A):                                       # E and H fixed
            up, turn = self._along(A)
            return np.einsum("mia,maj,mij->m", up, self.E, p) + np.sum(turn * q, 1)
        pad = lambda c: np.hstack([c, np.zeros((len(c), 2))]) if s.theory == "shear" else c
        g = gr.d_strains(s, self.d, np.vstack([self.g, self.uv]), pad(np.vstack([b[:, :6], np.einsum("mij,mi->mj", y, self.turn)])), self.linear)
        gP, gw = g.P.reshape(-1, 3), g.w.ravel()
        for R, G in (self.R, _slopes(at_points, self.A)), (self.RG, _slopes(lambda A: np.sum(b[:, 6:] * _axes(A, w)[0], 1), self.AG)):
            for j in (1, 2):
                gP, gw = gP + R[j].T @ G[:, j - 1], gw + _by_weights(P, R, j, G[:, j - 1], X)
        own = {}
        for n, dr in zip(w.names, w._d):
            h = 1e-30j
            own[n] = float(np.sum(k * self._stresses([np.imag(x) / 1e-30 for x in _through(w.z + h * dr["z"], w._r["Q"] + h * dr["Q"], w._r["R"] + h * dr["R"])])))
        return gr.ShapeGradient(s, np.sum(k * self.value), gP, gw, g.d, own=own)


def _values(U, p, x, k):
    """Values of the functions, or of their derivatives (k = 1), at places in any order."""
    if k == 0:
        return BSpline.design_matrix(x, U, p).tocsr()
    D = BSpline(U, np.eye(len(U) - p - 1), p).derivative()
    return sp.csr_matrix(BSpline.design_matrix(x, D.t, D.k) @ sp.csr_matrix(D.c[:len(D.t) - D.k - 1]))


def _rows(A, B):
    """Products of the functions of both directions, point by point."""
    A, B = sp.csr_matrix(A), sp.csr_matrix(B)
    a, b = np.diff(A.indptr), np.diff(B.indptr)
    r = np.repeat(np.arange(A.shape[0]), a)                     # every entry of a row of A times all entries of the row of B
    m = b[r]
    first = np.repeat(np.arange(len(r)), m)
    j = np.repeat(B.indptr[r] - np.r_[0, np.cumsum(m)[:-1]], m) + np.arange(m.sum())
    return sp.csr_matrix((A.data[first] * B.data[j], (r[first], A.indices[first] * B.shape[1] + B.indices[j])), shape=(A.shape[0], A.shape[1] * B.shape[1]))

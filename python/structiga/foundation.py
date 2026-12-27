r"""Elastic foundation: springs spread over a shell, with a stiffness per area along the normal and along the surface.

Notes
-----
The foundation of Winkler answers at every point to the displacement of that point alone. Its energy is

.. math::

    W = \frac12 \int k_n (u \cdot N)^2 + k_t\, |u - (u \cdot N) N|^2\, dA

with the normal :math:`N` and the area of the undeformed surface, so the force per area, :math:`-k_n (u \cdot N) N - k_t (u - (u \cdot N) N)`, is linear in the displacements of any size and does not turn with the shell. It pulls as well
as it pushes. For a beam it gives :math:`E I w'''' + k w = 0` [1]_. All derivatives of this energy are written here: with :math:`T = X_{,u} \times X_{,v}`, :math:`J = |T|` and :math:`N = T / J`,

.. math::

    a^T K_f\, b = \int \left[ k_t\, J\, a \cdot b + (k_n - k_t) (a \cdot T)(b \cdot T) / J \right] du\, dv .

References
----------
.. [1] Indian Institute of Technology Madras, NPTEL course 105106049, lecture 11, "Beams on elastic foundation": the equation of the beam and the solution under a force.
   https://archive.nptel.ac.in/content/storage2/courses/105106049/lecnotes/mainch11.html
"""
import numpy as np
import scipy.sparse as sp

from . import gradients as gr
from .fields import _constant, _Place, _Sink
from .patch import _number
from .placed import _field, changes
from .supports import _by_weights


def stiffness(x, what):
    """A stiffness per area: a number, a Value, a field or a function of the place, as a field."""
    if changes(x):
        return _field(x)
    k = _number(x, what)
    if not 0 <= float(k) < np.inf:
        raise ValueError(f"{what} {float(k):g}: it must be positive or zero, and finite")
    return _constant(k)


class Bed:
    """The foundation of one shell. fields: the stiffnesses along the normal and along the surface."""

    def __init__(self, shell, fields):
        self.fields = list(fields)
        uv, w = shell.points
        self.p, self.w, self.uv = _Place(shell.patch, uv), w, uv
        self.T, self.J, self.N = self._normal(self.p)
        self.at = [f._at(self.p) for f in self.fields]
        for (k, _), what in zip(self.at, ("normal", "tangential")):
            if len(k) and not (np.all(np.isfinite(k)) and np.min(k) >= 0):
                x = tuple(np.round(self.p.X[np.argmin(np.where(np.isfinite(k), k, -np.inf))], 6).tolist())
                raise ValueError(f"the {what} stiffness of the foundation is {np.min(k):g} at the point {x}: it must be positive or zero, and finite")
        if not any(np.any(k) for k, _ in self.at):
            raise ValueError("the stiffness of the foundation is zero everywhere: it would have no effect")
        self.out = None if shell.outline is None else _Place(shell.patch, shell.outline[0])
        self.K = self._matrix(shell)

    @staticmethod
    def _normal(p):
        T = np.cross(p.A[:, 0], p.A[:, 1])
        J = np.linalg.norm(T, axis=1)
        return T, J, T / np.where(J > 0, J, 1)[:, None]

    def again(self, shell):
        """The same foundation on another shell with the same places (u, v)."""
        return Bed(shell, self.fields)

    def _matrix(self, shell):
        R, (kn, kt) = sp.csr_matrix(self.p.R[0]), (k for k, _ in self.at)
        C = (self.w * self.J)[:, None, None] * (kt[:, None, None] * np.eye(3) + (kn - kt)[:, None, None] * self.N[:, :, None] * self.N[:, None, :])
        m = np.arange(len(C) + 1)
        B = sp.bsr_matrix((R.data[:, None, None] * np.eye(3), R.indices, R.indptr), shape=(3 * R.shape[0], 3 * R.shape[1]))         # products by blocks of three
        return sp.csr_matrix(B.T @ (sp.bsr_matrix((C, m[:-1], m), shape=(3 * len(C),) * 2) @ B))

    def matrix(self, model, i):
        """The stiffness in the unknowns of a model, in which the shell has the number i."""
        K, a = sp.coo_matrix(self.K), 3 * model._first[i]
        return sp.csr_matrix((K.data, (K.row + a, K.col + a)), shape=(model.n, model.n))

    def _net(self, model, i, a):
        return np.asarray(a)[3 * model._first[i]:3 * model._first[i + 1]].reshape(-1, 3)

    @staticmethod
    def _density(p, kn, kt, a, b):
        """Integrand a . k b over the parameters (u, v)."""
        _, J, N = Bed._normal(p)
        x, y = p.R[0] @ a, p.R[0] @ b
        return J * (kt * np.sum(x * y, 1) + (kn - kt) * np.sum(x * N, 1) * np.sum(y * N, 1))

    def gradient(self, model, i, a, b):
        """Derivative of a . K b for fixed vectors a and b of the model."""
        a, b, P = self._net(model, i, a), self._net(model, i, b), model.shells[i].patch
        R, N, c, w = self.p.R, self.N, self.w * self.J, self.w
        (kn, back_n), (kt, back_t) = self.at
        x, y = R[0] @ a, R[0] @ b
        xn, yn, xy = np.sum(x * N, 1), np.sum(y * N, 1), np.sum(x * y, 1)
        force = lambda u, un: c[:, None] * (kt[:, None] * u + ((kn - kt) * un)[:, None] * N)
        sink = _Sink(self.p)
        back_n(c * xn * yn, sink), back_t(c * (xy - xn * yn), sink)
        G = (w * (kt * xy - (kn - kt) * xn * yn))[:, None] * N + (w * (kn - kt) * yn)[:, None] * x + (w * (kn - kt) * xn)[:, None] * y         # by T
        A = self.p.A
        A = np.stack([np.cross(A[:, 1], G), np.cross(G, A[:, 0])], 1)
        gP, gw = 0.0, _by_weights(P, R, 0, force(x, xn), b) + _by_weights(P, R, 0, force(y, yn), a)
        for k, g in enumerate((sink.X, *np.moveaxis(sink.A + A, 1, 0))):
            q = self.p.to_net(g, k)
            gP, gw = gP + q[0], gw + q[1]
        moved = None
        if self.out is not None and len(self.out.X):
            f = self._density(self.out, *(f._at(self.out)[0] for f in self.fields), a, b)
            moved = dict(zip(P.names, (f @ model.shells[i].outline[1]).tolist()))
        return gr._embed(model, i, float(w @ (self.J * (kt * xy + (kn - kt) * xn * yn))), gP, gw, own=sink.own, moved=moved, fields=sink.fields)

    def results(self, model, i, d):
        """What the foundation does to the shell in a state."""
        u = self.p.R[0] @ self._net(model, i, d)
        (kn, _), (kt, _) = self.at
        w = np.sum(u * self.N, 1)
        t = -kt[:, None] * (u - w[:, None] * self.N)
        f, area = t - (kn * w)[:, None] * self.N, self.w * self.J
        return dict(shell=i, uv=self.uv, x=self.p.X, normal=self.N, pressure=-kn * w, shear=t, traction=f, area=area, force=area @ f, moment=area @ np.cross(self.p.X, f), energy=float(-0.5 * area @ np.sum(f * u, 1)))

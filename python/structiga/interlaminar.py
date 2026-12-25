r"""Transverse shear stresses of laminates from the equilibrium of the plies, and their derivatives. Used through ``Shell.interlaminar``, ``measures.interlaminar`` and ``measures.delamination``.

With the strains :math:`e` and their derivatives along the material directions,

.. math::

    \tau_{\alpha 3}(z) = -\int \sigma_{\alpha\beta|\beta}\, dz = \sum_i Y_i(z)\, e_{,i} + \sum_i \omega_i\, W_i(z)\, e ,

where :math:`\omega_i` is the turn of the axes on the surface along the direction i. The matrices Y, W belong to the laminate; the rest is linear in the strains at fixed points, up to the axes. So the derivative is exact.

If the laminate varies, the equilibrium of the part of the laminate below a surface at the same share t of a ply everywhere, with the height :math:`z_t(x)`, gives the traction on this surface,

.. math::

    T_\alpha(t) = -\Big( \int_{z_0(x)}^{z_t(x)} \sigma_{\alpha\beta}\, dz \Big)_{|\beta} = \tau_{\alpha 3}(z_t) - \sigma_{\alpha\beta}(z_t)\, z_{t,\beta} .

It is what an interface has to carry, continuous from ply to ply and zero at the free surface below. The derivative of the integral contains the changes of the angles and of the heights of the interfaces, :math:`\theta_{k,\beta}` and :math:`z_{k,\beta}`,
from the exact derivatives of the fields.
"""
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import BSpline
from scipy.sparse.linalg import splu

from . import gradients as gr
from .fields import _Place
from .hierarchy import LocalPatch
from .section import Laminate, _turned
from .supports import _by_weights

# the derivatives s_ab|b by the directions 1, 2 in terms of the stresses 11, 22, 12, and the same from the turn of the axes
FLAT, TURN = np.zeros((2, 2, 2, 3))
FLAT[0, 0, 0] = FLAT[0, 1, 2] = FLAT[1, 0, 2] = FLAT[1, 1, 1] = 1
TURN[0, 0, 2], TURN[1, 1, 2], TURN[0, 1, :2], TURN[1, 0, :2] = -2, 2, (1, -1), (1, -1)


def _through(z, Q, R):
    """Matrices (Y, W) of a laminate, shape (plies, 3 heights, 2 stresses, 2 directions, 6 strains), from the heights of the interfaces, the stiffness and the turn of the plies. All arrays may be complex."""
    at, r = z[:-1, None] + np.diff(z)[:, None] * np.array([0, 0.5, 1]), []
    for a in FLAT, TURN:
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


class _Projection:
    """Least squares in the place of the interpolation: a locally refined patch has no rows of points at which its functions are independent. Used as the factors of a matrix."""

    def __init__(self, N, w):
        self.NW = sp.csr_matrix(N.T @ sp.diags(w))
        self.lu = splu(sp.csc_matrix(self.NW @ N))

    def solve(self, b, trans="N"):
        return self.lu.solve(self.NW @ b) if trans == "N" else self.NW.T @ self.lu.solve(b)


class _Recovery:
    """Transverse shear stresses at points of one shell for one state, `value` (m, plies, 3, 2), and the way back to the derivatives.

    The strains and the axis 1 are interpolated at the Greville points by the B-splines of the patch, and the interpolation is differentiated: this is far more accurate than the derivatives inside one element."""

    _sink = _slid = None                                        # derivatives by fields of the laminate, and by their slopes

    def __init__(self, shell, d, uv, linear):
        s, P = shell.section, shell.patch
        if not isinstance(s, Laminate):
            raise ValueError("stresses need the plies: use a Laminate or isotropic as the section")
        if min(P.p, P.q) < 3:
            raise ValueError(f"degrees {P.p}, {P.q}: the change of the curvatures needs at least 3")
        self.shell, self.d, self.uv, self.linear = shell, d, P._places(uv), linear
        X, local = P.P, isinstance(P, LocalPatch)
        x = [] if local else [np.array(k) for k in P.greville()]
        for k, c in enumerate(x):                               # at a pole there are no axes: the end of the points moves inside
            ends = [np.take(X, i, k) for i in (0, -1)]
            for i, j, e in (0, 1, ends[0]), (-1, -2, ends[1]):
                if np.ptp(e, 0).max() <= 1e-9 * np.ptp(X.reshape(-1, 3), 0).max():
                    c[i] = (c[i] + c[j]) / 2
        if local:
            g = P._gauss(P.p + 1, P.q + 1)
            self.g = np.stack(g[:2], 1)
            self.lu, self.N = _Projection(P._plain.functions(self.g)[0], g[2]), P._plain.functions(self.uv)[1:3]
        else:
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
        self._through()

    def _through(self):
        w = self.shell.section
        self.Y = _through(w.z, w._r["Q"], w._r["R"])
        self.value = self._stresses(self.Y)

    def _back(self, k):
        """Derivatives of sum(k * value) with respect to the changes of the strains along the axes, the strains and the turn of the axes."""
        p, y = np.einsum("mktc,ktcij->mij", k, self.Y[0]), np.einsum("mktc,ktcij->mij", k, self.Y[1])
        return p, np.einsum("mij,mi->mj", y, self.turn), np.einsum("mij,mj->mi", y, self.e)

    def _own(self, k):
        """Derivatives with respect to the parameters of the section."""
        w, own, h = self.shell.section, {}, 1e-30j
        for n, dr in zip(w.names, w._d):
            own[n] = float(np.sum(k * self._stresses([np.imag(x) / 1e-30 for x in _through(w.z + h * dr["z"], w._r["Q"] + h * dr["Q"], w._r["R"] + h * dr["R"])])))
        return own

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
        (p, pe, q), f2 = self._back(k), _axes(self.A, w)[1]
        back = np.concatenate([np.einsum("mia,mij->maj", self.up, p), np.einsum("mia,mi,mk->mak", self.up, q, f2)], -1)
        b = self.lu.solve(self.N[0].T @ back[:, 0] + self.N[1].T @ back[:, 1], "T")

        def at_points(A):                                       # E and H fixed
            up, turn = self._along(A)
            r = np.einsum("mia,maj,mij->m", up, self.E, p) + np.sum(turn * q, 1)
            return r if self._slid is None else r + np.einsum("mia,maj,mij->m", up, self.slopes, self._slid)
        pad = lambda c: np.hstack([c, np.zeros((len(c), 2))]) if s.theory == "shear" else c
        g = gr.d_strains(s, self.d, np.vstack([self.g, self.uv]), pad(np.vstack([b[:, :6], pe])), self.linear)
        gP, gw = g.P.reshape(-1, 3), g.w.ravel()
        for R, G in (self.R, _slopes(at_points, self.A)), (self.RG, _slopes(lambda A: np.sum(b[:, 6:] * _axes(A, w)[0], 1), self.AG)):
            for j in (1, 2):
                gP, gw = gP + R[j].T @ G[:, j - 1], gw + _by_weights(P, R, j, G[:, j - 1], X)
        if self._sink is None:
            return gr.ShapeGradient(s, np.sum(k * self.value), gP, gw, g.d, own=self._own(k))
        for j, G in enumerate((self._sink.X, self._sink.A[:, 0], self._sink.A[:, 1])):
            x, y = self.place.to_net(G, j)
            gP, gw = gP + x, gw + y
        return gr.ShapeGradient(s, np.sum(k * self.value), gP, gw, g.d, own=self._sink.own, fields=self._sink.fields)


class _Varying(_Recovery):
    """The same for a laminate that varies: tractions on the surfaces at the shares 0, 1/2 and 1 of every ply."""

    def _through(self):
        w = self.shell.section
        self.place = _Place(self.shell.patch, self.uv)
        self.lam = w.at(self.shell.patch, self.uv, False)
        slopes, self.back_slope = zip(*[f._slope(self.place) for f in w._parts])
        self.slopes = np.stack(slopes, 2)                       # of the thickness and the angle of every ply and of the offset, along u, v
        S = np.einsum("mia,mak->mki", self.up, self.slopes)
        dh, self.da = S[:, :-1:2], S[:, 1:-1:2]
        self.dz = np.concatenate([0 * dh[:, :1], np.cumsum(dh, 1)], 1) - dh.sum(1)[:, None] / 2 + S[:, -1:]
        self.z, self.Q = self.lam._z, np.array([p._Q() for p in w.plies])
        a = self.lam.angle * (np.pi / 180)
        c, s = np.cos(a), np.sin(a)
        self.toply = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)
        half, full = (self._piece(t) for t in (0.5, 1.0))
        below = np.cumsum(full, 1) - full
        T = np.stack([below, below + half, below + full], 2)
        self.T, self.top = T, T[:, -1, 2]                       # the rest at the top is spread over the height
        size = self.z[:, -1:] - self.z[:, :1]
        self.share = (self.lam._levels() - self.z[:, :1, None]) / size[..., None]
        self.free = T - self.top[:, None, None] * self.share[..., None]
        self.value = np.einsum("mkac,mktc->mkta", self.toply, self.free)

    def _stiffness(self, d=0):
        """Stiffness of the plies in the axes of the section, or its first or second derivative with respect to the angle."""
        a = self.lam.angle + (1e-30j if d else 0)
        T = _turned(a)
        r = np.swapaxes(T, -1, -2) @ self.Q @ T if d < 2 else 0
        if d == 2:
            D = _turned(a, True)
            r = np.swapaxes(D, -1, -2) @ self.Q @ T
            r = r + np.swapaxes(r, -1, -2)
        return r if d == 0 else np.imag(r) / 1e-30

    def _heights(self, t):
        """The heights a, b between which the share t of every ply lies, with their slopes."""
        z, dz = self.z, self.dz
        return z[:, :-1], z[:, :-1] * (1 - t) + z[:, 1:] * t, dz[:, :-1], dz[:, :-1] * (1 - t) + dz[:, 1:] * t

    def _piece(self, t):
        """What the share t of every ply adds to the traction, shape (m, plies, 2)."""
        a, b, da, db = (x[..., None] for x in self._heights(t))
        e, D = self.e, self.D
        v = (b - a) * e[:, None, :3] + (b * b - a * a) / 2 * e[:, None, 3:]
        Q, dQ = self._stiffness(), self._stiffness(1)
        s, ds = np.einsum("mkij,mkj->mki", Q, v), np.einsum("mkij,mkj->mki", dQ, v)
        r = -np.einsum("cis,mi,mks->mkc", TURN, self.turn, s)
        for i in (0, 1):
            x = (b - a) * D[:, None, i, :3] + (b * b - a * a) / 2 * D[:, None, i, 3:] + (db - da)[:, :, i] * e[:, None, :3] + (b * db[:, :, i] - a * da[:, :, i]) * e[:, None, 3:]
            r -= np.einsum("cs,mks->mkc", FLAT[:, i], np.einsum("mkij,mkj->mki", Q, x) + self.da[:, :, i, None] * ds)
        return r

    def _back(self, k):
        G = np.einsum("mkac,mkta->mktc", self.toply, k)
        above = np.cumsum(G.sum(2)[:, ::-1], 1)[:, ::-1] - G.sum(2)
        n, top = G.shape[1], -np.einsum("mktc,mkt->mc", G, self.share)
        p, pe, q = np.zeros(self.D.shape), np.zeros(self.e.shape), np.zeros(self.turn.shape)
        gz, ga, gdz, gda = np.zeros(self.z.shape), np.zeros((len(G), n)), np.zeros(self.dz.shape), np.zeros(self.da.shape)
        dR = np.stack([self.toply[..., 1, :], -self.toply[..., 0, :]], -2) * (np.pi / 180)
        ga += np.einsum("mkta,mkac,mktc->mk", k, dR, self.free)
        c, size = -np.einsum("mktc,mc->mkt", G, self.top), (self.z[:, -1] - self.z[:, 0])       # the shares of the height
        c = c / size[:, None, None]
        gz[:, :-1] += c[..., 0] + c[..., 1] / 2
        gz[:, 1:] += c[..., 2] + c[..., 1] / 2
        rest = np.sum(c * self.share, (1, 2))
        gz[:, 0] -= c.sum((1, 2)) - rest
        gz[:, -1] -= rest
        Q, dQ, ddQ, e, D = self._stiffness(), self._stiffness(1), self._stiffness(2), self.e, self.D
        by = lambda M, u: np.einsum("mkji,mkj->mki", M, u)
        for t, w in (0.5, G[:, :, 1]), (1.0, G[:, :, 2] + above + top[:, None]):
            a, b, da, db = self._heights(t)
            h1, h2 = b - a, (b * b - a * a) / 2
            v = h1[..., None] * e[:, None, :3] + h2[..., None] * e[:, None, 3:]
            r = -np.einsum("mkc,cis,mi->mks", w, TURN, self.turn)
            q -= np.einsum("mkc,cis,mks->mi", w, TURN, np.einsum("mkij,mkj->mki", Q, v))
            ga += np.sum(by(dQ, r) * v, 2)
            X, A1, A2 = by(Q, r), 0.0, 0.0                      # with respect to v; and to h1 and h2
            for i in (0, 1):
                u = -np.einsum("mkc,cs->mks", w, FLAT[:, i])
                x, y = by(Q, u), by(dQ, u)
                d1, d2 = db[..., i] - da[..., i], b * db[..., i] - a * da[..., i]
                X = X + self.da[..., i, None] * y
                p[:, i, :3] += np.sum(h1[..., None] * x, 1)
                p[:, i, 3:] += np.sum(h2[..., None] * x, 1)
                pe[:, :3] += np.sum(d1[..., None] * x, 1)
                pe[:, 3:] += np.sum(d2[..., None] * x, 1)
                ga += np.sum(y * (h1[..., None] * D[:, None, i, :3] + h2[..., None] * D[:, None, i, 3:] + d1[..., None] * e[:, None, :3] + d2[..., None] * e[:, None, 3:]), 2)
                ga += self.da[..., i] * np.sum(by(ddQ, u) * v, 2)
                gda[..., i] += np.sum(y * v, 2)
                A1, A2 = A1 + np.sum(x * D[:, None, i, :3], 2), A2 + np.sum(x * D[:, None, i, 3:], 2)
                B1, B2 = np.sum(x * e[:, None, :3], 2), np.sum(x * e[:, None, 3:], 2)
                for g, m in (B2 * db[..., i], t), (-B2 * da[..., i], 0.0):
                    gz[:, :-1] += g * (1 - m)
                    gz[:, 1:] += g * m
                for g, m in (B1 + B2 * b, t), (-B1 - B2 * a, 0.0):
                    gdz[:, :-1, i] += g * (1 - m)
                    gdz[:, 1:, i] += g * m
            pe[:, :3] += np.sum(h1[..., None] * X, 1)
            pe[:, 3:] += np.sum(h2[..., None] * X, 1)
            A1, A2 = A1 + np.sum(X * e[:, None, :3], 2), A2 + np.sum(X * e[:, None, 3:], 2)
            for g, m in (A1 + A2 * b, t), (-A1 - A2 * a, 0.0):
                gz[:, :-1] += g * (1 - m)
                gz[:, 1:] += g * m
        # back to the fields: values, and slopes along u, v
        sink, S = self.lam._to_fields(self.lam._heights(gz), ga, gz.sum(1)), np.zeros(self.slopes.shape)
        for i in (0, 1):
            S[:, i, :-1:2], S[:, i, 1:-1:2], S[:, i, -1] = self.lam._heights(gdz[..., i]), gda[..., i], gdz[..., i].sum(1)
        for j, b in enumerate(self.back_slope):
            b(np.einsum("mia,mi->ma", self.up, S[..., j]), sink)
        self._slid, self._sink = S, sink
        return p, pe, q


def recover(shell, d, uv, linear):
    """Stresses between the plies at points of a shell, for a constant or a varying laminate. See ``Shell.interlaminar``.

    Parameters
    ----------
    shell : Shell
        The shell.
    d : numpy.ndarray
        Displacements, shape (n,).
    uv : numpy.ndarray
        Parameters of the points, shape (m, 2).
    linear : bool
        Linear strains.

    Returns
    -------
    object
        The stresses, and what their derivatives need.
    """
    return (_Varying if shell._varies else _Recovery)(shell, d, uv, linear)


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

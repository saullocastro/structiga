"""Curves shared by patches: the interface for the points of a joint, and a finder for untrimmed patches."""
import functools
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .patch import EDGES

CLOSE = 1e-4                                                    # of the size of two patches: edges that are closer than this but not joined are told
STATIONS = 33                                                   # points of a curve that are looked for on another patch


def _motion(what, names, n, **parts):
    """Derivatives of the places with respect to parameters, as arrays with the parameters on the last axis; zero where they are not given."""
    names = tuple(names)
    r = []
    for k, (d, shape) in parts.items():
        d = np.zeros(shape + (len(names),)) if d is None else np.array(d, float)
        if d.shape != shape + (len(names),) or not np.all(np.isfinite(d)):
            raise ValueError(f"{what}: {k} of shape {d.shape}, but {shape + (len(names),)} is needed, with finite values")
        r.append(d)
    return (names, *r)


def _places(what, el, shape):
    if el is None:
        return None
    el = np.array(el, np.int32)
    if el.shape != shape or el.min() < 0:
        raise ValueError(f"{what}: elements of shape {el.shape}, but {shape} is needed, with numbers from 0")
    return el


class Joint:
    r"""Points of a curve that several patches share, as plain arrays.

    This is the interface between the geometry and the coupling: :func:`find_joint` fills it for untrimmed patches, ``Structure.from_shape`` for all edges of
    a CAD shape, and any other program can fill it as well.

    Parameters
    ----------
    patches : sequence of int
        Numbers of the patches, two or more. Shells that continue each other are joined directly, the rest to the first one.
    uv : array_like
        Parameters of the points on every patch, shape (len(patches), m, 2).
    tangents : array_like
        Derivatives of `uv` with respect to a parameter t of the curve that is common to all patches, the same shape.
    weights : array_like
        Weights of the quadrature in t, shape (m,). The length of the curve is ``sum(weights * |dX/dt|)``.
    elements : array_like, optional
        Numbers (i, j) of the elements between the knot lines in which the points lie, shape (len(patches), m, 2). They tell the side of points on a knot line. By default
        they are found from `uv`.
    arms : array_like, optional
        Lengths of rigid arms along the normals of the patches, shape (len(patches),), zero by default: the points :math:`X + e\, A_3` of all patches coincide.
    names : sequence of str, optional
        Design parameters that move the points on the patches.
    d_uv, d_tangents, d_weights, d_arms : array_like, optional
        Total derivatives of `uv`, `tangents`, `weights` and `arms` with respect to them, with the parameters on the last axis. Zero by default.

    Raises
    ------
    ValueError
        If the arrays do not fit together, or a value is not finite.

    See Also
    --------
    structiga.Structure.add_joint : Join the patches at these points.
    Curve : Points on one patch, for loads and supports.

    Notes
    -----
    The points should be Gauss points between the places where the curve crosses a knot line of any of the patches, because the functions are smooth
    only between them, and points of the same elements should follow each other. The parameter t may be any; its scale cancels between tangents and weights.

    With the derivatives the gradients of a structure contain the sliding of a joint over its patches, for example of a stiffener over a skin.
    """

    def __init__(self, patches, uv, tangents, weights, elements=None, arms=None, names=(), d_uv=None, d_tangents=None, d_weights=None, d_arms=None):
        self.patches = tuple(int(p) for p in patches)
        self.uv, self.tangents, self.weights = np.array(uv, float), np.array(tangents, float), np.array(weights, float).ravel()
        what, shape = f"joint of the patches {self.patches}", (len(self.patches), len(self.weights), 2)
        if len(self.patches) < 2 or self.uv.shape != shape or self.tangents.shape != shape or shape[1] == 0:
            raise ValueError(f"{what}: points {self.uv.shape}, tangents {self.tangents.shape} and {len(self.weights)} weights; "
                             "(patches, points, 2) is needed for the first two, with at least two patches")
        self.arms = np.zeros(shape[0]) if arms is None else np.array(arms, float)
        if self.arms.shape != shape[:1]:
            raise ValueError(f"{what}: {self.arms.size} arms, one per patch is needed")
        if not all(np.all(np.isfinite(a)) for a in (self.uv, self.tangents, self.weights, self.arms)) or not np.all(self.weights > 0):
            raise ValueError(f"{what}: values that are not finite, or weights that are not positive")
        self.elements = _places(what, elements, shape)
        self.names, self.d_uv, self.d_tangents, self.d_weights, self.d_arms = _motion(what, names, shape[1], d_uv=(d_uv, shape), d_tangents=(d_tangents, shape), d_weights=(d_weights, shape[1:2]), d_arms=(d_arms, shape[:1]))

    def __repr__(self):
        return f"Joint(patches {self.patches}, {len(self.weights)} points)"

    def _pair(self, i, k):
        """Derivatives of the numbers that the kernel knows of a point: (u, v) and tangents of the sides i and k, the weight and the arms; shape (m, 11, n_params)."""
        m, n = len(self.weights), len(self.names)
        s = [i, k]
        return np.concatenate([np.moveaxis(self.d_uv[s], 0, 1).reshape(m, 4, n), np.moveaxis(self.d_tangents[s], 0, 1).reshape(m, 4, n), self.d_weights[:, None], np.broadcast_to(self.d_arms[s], (m, 2, n))], 1)


class Curve:
    r"""Points along a curve on one patch, or single points, as plain arrays: the place of a load or a support.

    Parameters
    ----------
    patch : int
        Number of the patch.
    uv : array_like
        Parameters of the points, shape (m, 2).
    tangents : array_like, optional
        Derivatives of `uv` with respect to a parameter t of the curve, shape (m, 2). Without them the points are single points and not a curve.
    weights : array_like, optional
        Weights of the quadrature in t, shape (m,), needed for a curve.
    elements, names, d_uv, d_tangents, d_weights : optional
        As in :class:`Joint`, without the axis of the patches.

    Raises
    ------
    ValueError
        If the arrays do not fit together, or a value is not finite.

    See Also
    --------
    structiga.Structure.add_support, structiga.Structure.add_curve_force
    """

    def __init__(self, patch, uv, tangents=None, weights=None, elements=None, names=(), d_uv=None, d_tangents=None, d_weights=None):
        self.patch, self.uv, self.single = int(patch), np.atleast_2d(np.array(uv, float)), tangents is None
        m = len(self.uv)
        what, shape = f"curve on the patch {self.patch}", (m, 2)
        self.tangents = np.tile([1.0, 0.0], (m, 1)) if self.single else np.array(tangents, float)
        self.weights = np.ones(m) if weights is None else np.array(weights, float).ravel()
        if self.uv.shape != shape or self.tangents.shape != shape or self.weights.shape != (m,) or m == 0 or (self.single != (weights is None)):
            raise ValueError(f"{what}: points {self.uv.shape}, tangents {self.tangents.shape} and {len(self.weights)} weights; (m, 2), (m, 2) and (m,) are needed, or points alone")
        if not all(np.all(np.isfinite(a)) for a in (self.uv, self.tangents, self.weights)) or not np.all(self.weights > 0):
            raise ValueError(f"{what}: values that are not finite, or weights that are not positive")
        self.elements = _places(what, elements, shape)
        self.names, self.d_uv, self.d_tangents, self.d_weights = _motion(what, names, m, d_uv=(d_uv, shape), d_tangents=(d_tangents, shape), d_weights=(d_weights, (m,)))

    def __repr__(self):
        return f"Curve(patch {self.patch}, {len(self.weights)} {'single ' if self.single else ''}points)"

    def _load(self):
        """Derivatives of (u, v), the tangent and the weight, shape (m, 5, n_params)."""
        return np.concatenate([self.d_uv, self.d_tangents, self.d_weights[:, None]], 1)

    def _support(self):
        """The same in the order of a joint with the ground, which lies at the same place."""
        return np.concatenate([self.d_uv, self.d_uv, self.d_tangents, self.d_tangents, self.d_weights[:, None], np.zeros((len(self.weights), 2, len(self.names)))], 1)


class _Line:
    """Parameter line of a patch: an edge, or ('u', value) or ('v', value) with an optional range of the other parameter."""

    def __init__(self, patch, where):
        self.patch = patch
        if isinstance(where, str) and where in EDGES:
            self.fixed, U = "uv".index(where[0]), (patch.U, patch.V)["uv".index(where[0])]
            self.value, ends = float(U[0] if where[1] == "0" else U[-1]), ()
        else:
            try:
                name, value, *ends = () if isinstance(where, str) else where
                self.fixed, self.value = "uv".index(name), float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{where!r} is not a curve of a patch: use one of {EDGES}, or ('u', value) or ('v', value)") from None
            U = (patch.U, patch.V)[self.fixed]
            if not U[0] <= self.value <= U[-1]:
                raise ValueError(f"{where!r} is outside the patch, which goes from {U[0]} to {U[-1]}")
        K = np.unique((patch.V, patch.U)[self.fixed])
        self.a, self.b = ends if ends else (K[0], K[-1])
        if not K[0] <= self.a < self.b <= K[-1]:
            raise ValueError(f"{where!r}: the range must be increasing and inside {K[0]} to {K[-1]}")
        self.knots = np.r_[self.a, K[(K > self.a) & (K < self.b)], self.b]

    def uv(self, t):
        r = np.full((len(t), 2), self.value)
        r[:, 1 - self.fixed] = t
        return r

    def points(self, t, order=0):
        """Points of the curve and their first `order` derivatives."""
        R = self.patch.functions(self.uv(t))
        P = self.patch.P.reshape(-1, 3)
        return [R[k] @ P for k in ((0, 2, 4) if self.fixed == 0 else (0, 1, 3))[:order + 1]]

    def project(self, X):
        """Parameters t of the closest points, and the distances."""
        p = max(self.patch.p, self.patch.q)
        s = np.unique(np.concatenate([np.linspace(a, b, max(9, 2 * p + 1, 33 // (len(self.knots) - 1))) for a, b in zip(self.knots[:-1], self.knots[1:])]))
        S = self.points(s)[0]
        gap = np.linalg.norm(np.diff(S, axis=0), axis=1)
        reach = 1.5 * np.maximum(np.r_[gap, 0], np.r_[0, gap])  # nothing between a sample and its neighbours is closer than the sample less this
        D = np.linalg.norm(S[None] - np.asarray(X)[:, None], axis=2)
        t, r = self._descend(X, s[D.argmin(1)])
        low = np.ones(D.shape, bool)                            # the curve may bend back: other samples that are closer than their neighbours
        low[:, 1:] &= D[:, 1:] <= D[:, :-1]
        low[:, :-1] &= D[:, :-1] <= D[:, 1:]
        i, k = np.nonzero(low & (D - reach < r[:, None] - 1e-9 * reach.max()))
        if len(i):
            u, q = self._descend(X[i], s[k])
            for a in np.argsort(-q, kind="stable"):             # the closest one is written last
                if q[a] < r[i[a]] * (1 - 1e-9):
                    t[i[a]], r[i[a]] = u[a], q[a]
        return self.uv(t), r

    def _descend(self, X, t):
        """Newton's method from the starts t, with steps that do not go away from the points."""
        small = (1e-13 * np.linalg.norm(np.ptp(self.patch.P.reshape(-1, 3), 0)))**2
        for _ in range(60):
            x, d, dd = self.points(t, 2)
            r = x - X
            g, h, now = np.sum(r * d, 1), np.sum(d * d, 1), np.sum(r * r, 1)
            full = h + np.sum(r * dd, 1)
            step = g / np.where(full > 0.1 * h, full, h)
            new = np.clip(t - step, self.a, self.b)
            for _ in range(20):
                far = np.sum((self.points(new)[0] - X)**2, 1) > now * (1 + 1e-12) + small
                if not far.any():
                    break
                step[far] *= 0.5
                new = np.clip(t - step, self.a, self.b)
            done = np.abs(new - t).max(initial=0) < 1e-15 * (self.b - self.a)
            t = new
            if done:
                break
        return t, np.linalg.norm(self.points(t)[0] - X, axis=1)


def _surface(patch):
    """The patch as a place to look for points, made once."""
    known = patch.__dict__.get("_surface")
    if known is None or known.patch is not patch:               # a copy with other control points has the surface of the first
        known = patch.__dict__["_surface"] = _Surface(patch)
    return known


class _Surface:
    """The whole patch as the place where a curve is looked for."""

    def __init__(self, patch):
        self.patch = patch
        self.lo, self.hi = np.array([patch.U[0], patch.V[0]]), np.array([patch.U[-1], patch.V[-1]])
        g = [np.unique(np.concatenate([np.linspace(a, b, max(2 * p, 32 // (len(k) - 1)) + 1) for a, b in zip(k[:-1], k[1:])])) for k, p in ((np.unique(patch.U), patch.p), (np.unique(patch.V), patch.q))]
        g = [x if len(x) < 65 else np.linspace(x[0], x[-1], 65) for x in g]
        self.grid = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 2)
        self.S = patch.evaluate(self.grid)
        self.shape = tuple(len(x) for x in g)
        S = self.S.reshape(*self.shape, 3)
        reach = np.zeros(self.shape)                            # of every point of the grid to its neighbours: nothing between them is closer than the point less this
        for k in (0, 1):
            d = np.linalg.norm(np.diff(S, axis=k), axis=2)
            for part in ((slice(1, None), slice(None)), (slice(None, -1), slice(None))):
                part = part if k == 0 else part[::-1]
                reach[part] = np.maximum(reach[part], d)
        self.reach = 1.5 * reach.ravel()

    def _starts(self, X):
        """Points of the grid that are closer to a point than their neighbours: (point, place in the grid, distance), for each point the closest one first."""
        r, (m, n), mid = [], self.shape, self.S.mean(0)
        S = self.S - mid
        square = np.sum(S * S, 1)
        for a in range(0, len(X), 256):
            x = X[a:a + 256] - mid
            d = np.maximum(square - 2 * (x @ S.T) + np.sum(x * x, 1)[:, None], 0).reshape(len(x), m, n)
            low = np.ones(d.shape, bool)
            low[:, 1:] &= d[:, 1:] <= d[:, :-1]
            low[:, :-1] &= d[:, :-1] <= d[:, 1:]
            low[:, :, 1:] &= d[:, :, 1:] <= d[:, :, :-1]
            low[:, :, :-1] &= d[:, :, :-1] <= d[:, :, 1:]
            d = np.sqrt(d.reshape(len(x), -1))
            i, k = np.nonzero(low.reshape(len(x), -1) & (d - self.reach <= d.min(1)[:, None]))
            r.append((i + a, k, d[i, k]))
        i, k, d = (np.concatenate(x) for x in zip(*r)) if r else (np.zeros(0, int),) * 2 + (np.zeros(0),)
        o = np.lexsort((d, i))
        return i[o], k[o], d[o]

    def project(self, X):
        """Closest points and their distances. The surface may bend back, so all places are tried where the grid shows that it could be closest."""
        i, k, d = self._starts(X)
        first = np.r_[True, i[1:] != i[:-1]] if len(i) else np.zeros(0, bool)
        uv, r = self._descend(X, self.grid[k[first]])
        rest = np.flatnonzero(~first)
        rest = rest[d[rest] - self.reach[k[rest]] < r[i[rest]] - 1e-9 * self.reach.max()]
        if len(rest):
            at, q = self._descend(X[i[rest]], self.grid[k[rest]])
            for a in np.argsort(-q, kind="stable"):             # the closest one is written last
                n = i[rest[a]]
                if q[a] < r[n] * (1 - 1e-9):
                    uv[n], r[n] = at[a], q[a]
        return uv, r

    def _descend(self, X, uv):
        """Newton's method from the starts uv, with steps that do not go away from the points."""
        P = self.patch.P.reshape(-1, 3)
        small = (1e-13 * np.linalg.norm(np.ptp(P, 0)))**2
        R = self.patch.functions(uv)
        r = R[0] @ P - X
        for _ in range(60):
            a, b = R[1] @ P, R[2] @ P
            ga, gb = np.sum(r * a, 1), np.sum(r * b, 1)
            H = np.array([[np.sum(a * a, 1) + np.sum(r * (R[3] @ P), 1), np.sum(a * b, 1) + np.sum(r * (R[5] @ P), 1)], [np.zeros(len(X)), np.sum(b * b, 1) + np.sum(r * (R[4] @ P), 1)]])
            H[1, 0] = H[0, 1]
            G = np.array([[np.sum(a * a, 1), np.sum(a * b, 1)], [np.sum(a * b, 1), np.sum(b * b, 1)]])
            bad = (H[0, 0] * H[1, 1] - H[0, 1]**2 <= 0.1 * (G[0, 0] * G[1, 1] - G[0, 1]**2)) | (H[0, 0] <= 0)
            H = np.where(bad, G, H)
            for k, (g, lo, hi) in enumerate(((ga, self.lo[0], self.hi[0]), (gb, self.lo[1], self.hi[1]))):      # a parameter held by its limit is taken out
                held = ((uv[:, k] <= lo) & (g > 0)) | ((uv[:, k] >= hi) & (g < 0))
                H[0, 1][held] = H[1, 0][held] = 0
                g[held] = 0
            det = H[0, 0] * H[1, 1] - H[0, 1]**2
            step = np.stack([(H[1, 1] * ga - H[0, 1] * gb) / det, (H[0, 0] * gb - H[1, 0] * ga) / det], 1)
            new = np.clip(uv - step, self.lo, self.hi)
            R = self.patch.functions(new)
            s, now = R[0] @ P - X, np.sum(r * r, 1)
            for _ in range(20):
                far = np.flatnonzero(~(np.sum(s * s, 1) <= now * (1 + 1e-12) + small))
                if not len(far):
                    break
                step[far] *= 0.5
                new[far] = np.clip(uv[far] - step[far], self.lo, self.hi)
                s[far] = self.patch.functions(new[far])[0] @ P - X[far]
                R = None
            if R is None:
                R = self.patch.functions(new)
            r = s
            done = np.abs((new - uv) / (self.hi - self.lo)).max(initial=0) < 1e-15
            uv = new
            if done:
                break
        for k, U in enumerate((self.patch.U, self.patch.V)):    # rounding must not move points across a knot line that they lie on
            K = np.unique(U)
            n = K[np.argmin(np.abs(uv[:, k, None] - K), 1)]
            uv[:, k] = np.where(np.abs(uv[:, k] - n) < 1e-11 * (K[-1] - K[0]), n, uv[:, k])
        return uv, np.linalg.norm(self.patch.functions(uv)[0] @ P - X, axis=1)


def _normals(patch, uv):
    R, P = patch.functions(uv), patch.P.reshape(-1, 3)
    n = np.cross(R[1] @ P, R[2] @ P)
    return n / np.linalg.norm(n, axis=1)[:, None]


def _outer(patch, uv, r):
    """Side of the outer normal, +-1 times (r1, -r0), at points of a curve along one edge of an untrimmed patch; None if the curve is not such an edge."""
    if getattr(patch, "outline", None) is not None or not hasattr(patch, "U"):
        return None
    for c, K in enumerate((patch.U, patch.V)):
        for end, sign in ((K[0], -1), (K[-1], 1)):
            if np.all(np.abs(uv[:, c] - end) <= 1e-12 * (K[-1] - K[0])) and np.all(r[:, 1 - c] != 0):
                return sign * (1 - 2 * c) * np.sign(r[:, 1 - c])
    return None


def _project(other, X, arm):
    """Closest points of a surface or a curve that is moved by an arm along the normals: parameters and distances."""
    uv, d = other.project(X)
    for _ in range(30 if arm else 0):                           # the point of the patch itself is closest to X less the arm
        last = uv
        uv, d = other.project(X - arm * _normals(other.patch, uv))
        if np.abs(uv - last).max() < 1e-13:
            break
    return uv, d


def _size(patches):
    P = np.concatenate([p.P.reshape(-1, 3) for p in patches])
    return np.linalg.norm(np.ptp(P, 0))


def _crossings(points, line, project, t, uv, knots, near):
    """Parameters t at which the curve crosses the knot lines of the other patch, by the secant method in brackets."""
    r = []
    for k in (0, 1):
        K, f = knots[k], uv[:, k]
        e = 1e-9 * (K[-1] - K[0])
        lo, hi = np.minimum(f[:-1], f[1:]), np.maximum(f[:-1], f[1:])
        i, j = np.nonzero((K > lo[:, None] + e) & (K < hi[:, None] - e) & (near[:-1] | near[1:])[:, None])
        r.append(t[np.any(np.abs(f[:, None] - K) <= e, 1) & near] if np.ptp(f) > e else t[:0])
        if len(i) == 0:
            continue
        a, b, fa, fb = t[i], t[i + 1], f[i] - K[j], f[i + 1] - K[j]
        for _ in range(60):
            c = np.where(np.abs(fb - fa) > 0, b - fb * (b - a) / np.where(fb == fa, 1, fb - fa), (a + b) / 2)
            fc = project(points(c))[:, k] - K[j]
            same = fc * fb > 0
            a, fa = np.where(same, a, b), np.where(same, fa / 2, fb)
            b, fb = c, fc
            if np.all((np.abs(fc) <= 1e-14 * (K[-1] - K[0])) | (np.abs(b - a) <= 1e-14 * (line.b - line.a))):
                break
        r.append(b)
    return np.concatenate(r)


def find_joint(patches, a, b, tol=None, arms=(0.0, 0.0)):
    r"""Find the common points of a curve on one patch with another patch.

    Parameters
    ----------
    patches : sequence of Patch
        All patches of the structure.
    a : tuple
        Curve ``(patch, where)``, with the number of the patch and either the name of an edge or a parameter line ``("u", value)`` or
        ``("v", value)``, on request with a range of the other parameter: ``("u", 0.5, 0.0, 0.3)``.
    b : int or tuple
        Number of the other patch, or a curve on it as for `a`. The curve is needed only if the patch meets the first curve several times,
        for example if two edges of the same patch are joined.
    tol : float, optional
        Largest distance between the patches. By default 1e-6 of the size of the two patches.
    arms : tuple of float, optional
        Lengths of rigid arms along the normals of the first and of the second patch, zero by default. The curve is moved by its arm and looked for on the other patch, moved by its own.

    Returns
    -------
    Joint
        Gauss points between all places where the curve crosses a knot line of either patch. Where only a part of the curve lies on the other
        patch, the points cover this part.

    Raises
    ------
    ValueError
        If a curve does not exist, or no part of it lies on the other patch.

    See Also
    --------
    find_joints : All joints of a set of patches.

    Notes
    -----
    Points of the curve are projected on the other patch by Newton's method for the closest point. The crossings with its knot lines are found by the
    secant method, and the ends of a common part by bisection. The number of points per interval is the largest degree plus one.
    """
    i, where = a
    j, there = b if isinstance(b, tuple) else (b, None)
    for k in (i, j):
        if not 0 <= k < len(patches):
            raise ValueError(f"patch {k} does not exist: there are {len(patches)}")
    if i == j and there is None:
        raise ValueError(f"both sides are on the patch {i}: name the second curve as well")
    line, q = _Line(patches[i], where), patches[j]
    ea, eb = (float(e) for e in arms)
    points = lambda t: line.points(t)[0] + (ea * _normals(line.patch, line.uv(t)) if ea else 0.0)
    other = _surface(q) if there is None else _Line(q, there)
    L = _size([patches[i], q])
    tol = 1e-6 * L if tol is None else tol
    t = np.unique(np.concatenate([line.knots, np.linspace(line.a, line.b, STATIONS)]))
    uv, dist = _project(other, points(t), eb)
    near = dist <= tol
    ends = np.flatnonzero(near[1:] != near[:-1])
    if len(ends):                                               # bisection for the ends of the common part, with a sharper tolerance than for the gaps
        sharp = min(tol, max(1e-9 * L, 2 * np.median(dist[near]))) if near.any() else tol
        a_, b_ = t[ends + np.where(near[ends], 0, 1)], t[ends + np.where(near[ends], 1, 0)]
        for _ in range(45):
            c = (a_ + b_) / 2
            ok = _project(other, points(c), eb)[1] <= sharp
            a_, b_ = np.where(ok, c, a_), np.where(ok, b_, c)
        ends = a_
    cuts = np.concatenate([line.knots, ends, _crossings(points, line, lambda X: _project(other, X, eb)[0], t, uv, [np.unique(q.U), np.unique(q.V)], near)])
    if there is not None:                                       # the ends of a shorter curve on the other patch
        e, d = line.project(other.points(np.array([other.a, other.b]))[0])
        cuts = np.r_[cuts, e[d <= tol, 1 - line.fixed]]
    cuts = np.sort(cuts)
    cuts = cuts[np.r_[True, np.diff(cuts) > 1e-8 * (line.b - line.a)]]
    x, w = np.polynomial.legendre.leggauss(max(patches[i].p, patches[i].q, q.p, q.q) + 1)
    h = np.diff(cuts)[:, None]
    s, w = (cuts[:-1, None] + h * (x + 1) / 2), h * w / 2
    uvb, dist = _project(other, points(s.ravel()), eb)
    keep = np.all(dist.reshape(s.shape) <= tol, 1)
    if not keep.any():
        raise ValueError(f"no part of the curve {where!r} of patch {i} lies on patch {j}: the smallest distance is {dist.min():.3g}, the tolerance {tol:.3g}")
    m = np.repeat(keep, len(x))
    s, w, uvb = s.ravel()[m], w.ravel()[m], uvb[m]
    ta = np.zeros((len(s), 2))
    ta[:, 1 - line.fixed] = 1.0
    T, R, P = line.points(s, 1)[1], q.functions(uvb), q.P.reshape(-1, 3)
    if ea or eb:                                                # the curves are apart: the tangent on the other patch from the points
        h = 1e-6 * (line.b - line.a)
        lo, hi = np.maximum(s - h, line.a), np.minimum(s + h, line.b)
        T = (q.evaluate(_project(other, points(hi), eb)[0]) - q.evaluate(_project(other, points(lo), eb)[0])) / (hi - lo)[:, None]
    A, B = R[1] @ P, R[2] @ P
    aa, ab, bb, at, bt = (np.sum(x * y, 1) for x, y in ((A, A), (A, B), (B, B), (A, T), (B, T)))
    det = aa * bb - ab * ab
    tb = np.stack([(bb * at - ab * bt) / det, (aa * bt - ab * at) / det], 1)
    if np.linalg.norm(tb[:, :1] * A + tb[:, 1:] * B - T, axis=1).max() > 1e-3 * np.linalg.norm(T, axis=1).max():
        raise ValueError(f"the curve {where!r} of patch {i} touches patch {j} but does not lie on it")
    return Joint((i, j), [line.uv(s), uvb], [ta, tb], w, arms=(ea, eb))


def find_joints(patches, tol=None):
    """Find the joints of a set of patches: common edges, and edges that lie on another patch.

    Parameters
    ----------
    patches : sequence of Patch
        The patches.
    tol : float, optional
        Largest distance between patches that are joined. By default 1e-6 of the size of the two patches.

    Returns
    -------
    list of Joint
        Joints of two patches each. Where three or more edges meet, all are joined to the first one.

    See Also
    --------
    find_joint : One joint.

    Notes
    -----
    An edge that is farther away than `tol` but closer than 1e-4 of the size of the two patches gives a warning, because it is not joined and was probably meant to be.

    Patches that cross each other away from their edges are not found, nor are two edges of the same patch: these need :func:`find_joint` with
    named curves. Patches that only touch in single points are not joined.
    """
    boxes = [(p.P.reshape(-1, 3).min(0), p.P.reshape(-1, 3).max(0)) for p in patches]
    surfaces, group, r, apart = {}, {}, [], {}

    def root(e):
        while group.get(e, e) != e:
            e = group[e]
        return e
    for i, p in enumerate(patches):
        for e in EDGES:
            line = _Line(p, e)
            X = line.points(np.linspace(line.a, line.b, STATIONS))[0]
            if np.linalg.norm(np.diff(X, axis=0), axis=1).sum() < 1e-9 * _size([p]):
                continue                                        # an edge that is a point
            for j, q in enumerate(patches):
                t = 1e-6 * _size([p, q]) if tol is None else tol
                far = max(t, CLOSE * _size([p, q]))
                if i == j or np.any(X.max(0) < boxes[j][0] - far) or np.any(X.min(0) > boxes[j][1] + far):
                    continue
                if j not in surfaces:
                    surfaces[j] = _surface(q)
                uv, d = surfaces[j].project(X)
                near = d <= t
                gap = (d > t) & (d <= far)
                if np.any(gap[1:] & gap[:-1]):
                    k = min(i, j), max(i, j)
                    apart[k] = max(apart.get(k, (0.0,)), (float(d[gap].max()), i, e, j, t))
                if not np.any(near[1:] & near[:-1]):
                    continue
                f = [n for n, k, U in zip(EDGES, (0, 0, 1, 1), (q.U[0], q.U[-1], q.V[0], q.V[-1])) if np.ptp(uv[near, 1 - k]) > 0 and np.all(np.abs(uv[near, k] - U) < 1e-9 * np.ptp(q.U if k == 0 else q.V))]
                if f:
                    k, V = "uv".index(f[0][0]), (q.V, q.U)["uv".index(f[0][0])]
                    whole = near.all() and np.ptp(uv[:, 1 - k]) > (1 - 1e-6) * (V[-1] - V[0])
                    if whole:                                   # equal edges: one joint less than edges
                        a, b = root((i, e)), root((j, f[0]))
                        if a == b:
                            continue
                        group[b] = a
                    elif j < i:
                        continue                                # found from the other side
                r.append(find_joint(patches, (i, e), j, tol))
    if apart:
        g, i, e, j, t = max(apart.values())
        warnings.warn(f"edge {e} of shell {i} is up to {g:.3g} away from shell {j}, more than the tolerance {t:.3g}, and is not joined to it there" + (f"; so are {len(apart) - 1} more pairs of shells" if len(apart) > 1 else "")
                      + ". If they belong together, give a larger tol; joints='none' leaves all shells apart", stacklevel=3)
    return r


ALONG = np.cos(np.radians(0.5))                                 # shells whose normals differ less continue each other


def _tree(normals):
    """Pairs (i, k) that connect all sides of a joint: first the sides that continue each other, then the others to the first one. So the stresses of a skin that a rib divides do not pass through the rib."""
    m, group, r = len(normals), list(range(len(normals))), []
    same = lambda i, k: np.abs(np.sum(normals[i] * normals[k], 1)).min() > ALONG
    for i, k in [(i, k) for i in range(m) for k in range(i + 1, m) if same(i, k)] + [(0, k) for k in range(1, m)]:
        if group[i] != group[k]:
            r.append((i, k))
            group = [group[i] if g == group[k] else g for g in group]
    return r


class _Seat:
    """Surface points of one side of a joint, a support or a loaded curve on its shell."""

    def __init__(self, shells, p, uv, single=False):
        self.p, self.single = p, single
        P = shells[p].patch
        self.uv = np.clip(uv, [P.U[0], P.V[0]], [P.U[-1], P.V[-1]])
        with np.errstate(invalid="ignore", divide="ignore"):    # a pole has no normal: nothing continues the shell there
            self.X, self.n = P.evaluate(self.uv), _normals(P, self.uv)
        self.step = np.linalg.norm(np.diff(self.X, axis=0), axis=1).max() if len(uv) > 1 and not single else 0.0
        self.lo, self.hi = self.X.min(0) - 2 * self.step, self.X.max(0) + 2 * self.step

    def _near(self, X, far):
        """Which of the points X lie on the line through the points of this seat: to a tenth of their distance, and not more than `far` distances beyond its ends."""
        a, d = self.X[:-1], np.diff(self.X, axis=0)
        L = np.maximum(np.sum(d * d, 1), 1e-300)
        t = np.sum((X[:, None] - a) * d, 2) / L
        lo, hi = np.zeros(len(L)), np.ones(len(L))
        lo[0], hi[-1] = -far, 1 + far
        return np.any(np.sum((a + np.clip(t, lo, hi)[:, :, None] * d - X[:, None])**2, 2) < 0.01 * L, 1)

    def meets(self, o):
        """Whether two seats on the same shell share a part of a line. Lines that only cross do not."""
        if np.any(self.lo > o.hi) or np.any(o.lo > self.hi) or (self.single and o.single):
            return False
        if self._same(o):
            return True
        if self.single or o.single:
            a, b = (o, self) if self.single else (self, o)
            return len(a.X) > 1 and bool(np.any(a._near(b.X, 1.5)))
        few = lambda X: X[np.unique(np.linspace(0, len(X) - 1, 24).astype(int))]             # so many points tell whether a quarter of the line is shared
        for a, b in ((self, o), (o, self)):
            if len(a.X) > 1:
                near = a._near(few(b.X), 0.0)
                if near.sum() >= max(2, len(near) / 4):
                    return True
        return False

    def along(self, o):
        """Whether the shell of another seat at the same line continues this one."""
        if self.p == o.p:
            return True
        k = slice(None) if self._same(o) else cKDTree(o.X).query(self.X)[1]
        return bool(np.abs(np.sum(self.n * o.n[k], 1)).min() > ALONG)

    def _same(self, o):
        return self.X.shape == o.X.shape and np.abs(self.X - o.X).max() <= 1e-9 * np.abs(self.X).max()


def _covers(Q, R):
    """Whether the range of the projector Q contains that of R."""
    return np.abs(R - Q @ R).max() < 1e-9


def _held(shell):
    """The displacements of the control points that are held one by one, as :meth:`Shell.fix` does, shape (number, 3)."""
    h = np.zeros(shell.n, bool)
    for C in map(sp.csr_matrix, shell._rows):
        h[C.indices[C.indptr[np.flatnonzero(np.diff(C.indptr) == 1)]]] = True
    return h[:3 * shell.patch.n].reshape(-1, 3)


def _seats(model):
    """The seats of all links; the directions held at exact supports beside them; and the seats of forces along curves or at points."""
    S = [[_Seat(model.shells, l["a"], l["uv"][0], l["single"])] + ([] if l["b"] is None else [_Seat(model.shells, l["b"], l["uv"][1])]) for l in model._links]
    held = {}
    for i, s in enumerate(model.shells):
        h = _held(s)
        if h.any():
            held[i] = h
    for link in S:
        for t in link:
            t.held = np.zeros((3, 3))
            if t.p in held:
                R = abs(model.shells[t.p].patch.functions(t.uv)[0])
                t.held = np.diag((R @ (~held[t.p]).astype(float)).max(0) < 1e-9).astype(float)
    supports = [(s[0], l["Q"]) for s, l in zip(S, model._links) if len(s) == 1 and not l.get("spring")]
    for link in S:                                              # directions held at both ends of the line, by a support that it runs into
        for t in link:
            t.ends = []
            if len(t.uv) < 2 or t.single:
                continue
            P = model.shells[t.p].patch
            for a, b in ((0, 1), (-1, -2)):
                uv = np.clip(2 * t.uv[a] - t.uv[b], [P.U[0], P.V[0]], [P.U[-1], P.V[-1]])[None]
                Q = np.zeros((3, 3))
                if t.p in held:
                    Q += np.diag((abs(P.functions(uv)[0]) @ (~held[t.p]).astype(float)).max(0) < 1e-9).astype(float)
                x = P.evaluate(uv)[0]
                for o, q in supports:
                    if o.p == t.p and np.linalg.norm(o.X - x, axis=1).min() < 2 * max(o.step, 1e-9 * np.abs(x).max()):
                        Q += q
                e, V = np.linalg.eigh(Q)
                t.ends.append((x, t.n[a], V[:, e > 1e-9] @ V[:, e > 1e-9].T))
    F = [(_Seat(model.shells, c.patch, c.uv, kind == "point"), par) for c, _, kind, par in model._all_of("_curves") if kind != "moment"]
    for i, s in enumerate(model.shells):
        for kind, where, par, u, v in s._all_of("_loads"):
            if kind == "point":
                F.append((_Seat(model.shells, i, np.array([[u, v]]), True), par))
            elif where != "surface" and kind in ("edge", "turned edge"):
                x = _Line(s.patch, where)
                F.append((_Seat(model.shells, i, x.uv(np.linspace(x.a, x.b, 4 * len(x.knots)))), par))
    F += [(_Seat(model.shells, i, uv), f) for t in model._carried if hasattr(t, "seats") for i, uv, f in t.seats()]
    return S, F


def _hangs(t, o):
    """Whether the line runs into a support that holds the shell of the seat t along its normal and not that of o."""
    for x, n, Q in t.ends:
        if n @ Q @ n > 0.01 and o.ends:
            R = min(o.ends, key=lambda e: np.sum((e[0] - x)**2))[2]
            q = Q @ n
            if np.linalg.norm(q - R @ q) > 0.01 * np.linalg.norm(q):
                return True
    return False


def _ending(shell, uv, r):
    """Side of the outer normal, +-1 times (r1, -r0), at the points of a curve on a trimmed shell, or None if the shell lies on both sides of it. The points of the surface beside the curve tell."""
    known = _outer(shell.patch, uv, r)
    if known is not None or getattr(shell, "_spline", None) is None or len(uv) < 2:
        return known
    P, (q, w) = shell.patch, shell.points[:2]
    box = P.boxes
    size = box[:, 2:] - box[:, :2]
    at = P.element_at(uv)
    near = np.isin(P.element_at(q), at)
    unit = size[at].mean(0)
    d, k = cKDTree(uv / unit).query(q[near] / unit)
    y = (q[near] - uv[k]) / unit
    t = r[k] / unit
    t = t / np.linalg.norm(t, axis=1)[:, None]
    ok = np.abs(np.sum(y * t, 1)) < 0.6 * np.linalg.norm(np.diff(uv / unit, axis=0), axis=1).max()      # beside the curve, not beyond its ends
    side, w = np.sign(y[ok, 0] * t[ok, 1] - y[ok, 1] * t[ok, 0]), w[near][ok]
    if not len(w) or abs(np.sum(side * w)) < 0.98 * np.sum(w):
        return None
    return np.full(len(uv), -np.sign(np.sum(side * w)))


def _whole(shell, uv):
    """Whether the elements of a shell at places near its edges are whole."""
    if getattr(shell, "_spline", None) is None:
        return True
    P, (q, w) = shell.patch, shell.points[:2]
    box = P.boxes
    e = np.unique(P.element_at(uv))
    area, full = np.bincount(P.element_at(q), w, len(box)), (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    return bool(np.all(np.abs(area[e] - full[e]) < 1e-9 * full[e]))


def _legendre(x, p):
    """Legendre polynomials to the degree p at x, and their derivatives, shape (len(x), p + 1)."""
    V = np.polynomial.legendre
    return V.legvander(x, p), np.stack([V.legval(x, V.legder(np.eye(p + 1)[k])) if k else np.zeros(len(x)) for k in range(p + 1)], 1)


FORCE = 8.0                                                     # factor of the penalty in the surface for elements that are cut, of any degree
STEP = 0.1                                                     # factors that are powers of two change a little beyond round proportions (thickness 0.2 of an element, elements twice as wide as long), where a design is likely to be: there
                                                               # the results jump by about 1e-6, and differences across the jump say nothing about the derivative. It takes 7 % of the reserve of 2


def _support(shell, uv, r, w, el=None):
    """Where a trimmed shell takes its forces at the points of a joint: elements (m, 2), and the factors of the penalty that these need, (m, 2): for forces in the surface and moments, and for the shear force from the moments.

    In an element of which little is left, the forces at the edge are not bounded by the energy. They are then taken from the polynomials of an element beside it, continued to the edge: exact for polynomials, and the bound depends on
    the distance and not on the cut. The element itself is taken if its quotient of edge and area is below a bound for the degree, else the first of its neighbours for which it is, else the best one; the quotient is the largest eigenvalue for the polynomials of the degree of the patch.

    The quotient of the slopes, for the shear force, grows far faster with a cut than that of the values. One factor for both made the joint up to a hundred times too stiff in the surface of a web, and the rounding of that stiffness times a
    large common displacement of both sides was all that was left of small differences between two designs."""
    P, (q, a) = shell.patch, shell.points[:2]
    deg, box, local = (P.p, P.q), P.boxes, type(P).__name__ == "LocalPatch"
    lo, side = box[:, :2], box[:, 2:] - box[:, :2]              # corners and sizes of the elements

    def base(x, e):                                             # polynomials of the elements e, with their slopes
        B = [_legendre(2 * (x[:, c] - lo[e, c]) / side[e, c] - 1, deg[c]) for c in (0, 1)]
        f = [2 / side[e, c] for c in (0, 1)]
        out = lambda x, y: (x[:, :, None] * y[:, None, :]).reshape(len(x), -1)
        return out(B[0][0], B[1][0]), out(B[0][1], B[1][0]) * f[0][:, None], out(B[0][0], B[1][1]) * f[1][:, None]

    def total(key, m, B, w):                                    # sums of B' w B over the points with the same key
        o = np.argsort(key, kind="stable")
        G = np.zeros((m, B.shape[1], B.shape[1]))
        first = np.flatnonzero(np.diff(key[o], prepend=-1))
        G[key[o][first]] = np.add.reduceat(np.einsum("mi,mj,m->mij", B[o], B[o], w[o]), first)
        return G
    F = P.functions(uv)
    A = np.stack([F[1] @ P.P.reshape(-1, 3), F[2] @ P.P.reshape(-1, 3)], 1)
    g = A @ A.transpose(0, 2, 1)
    J, L = np.sqrt(np.linalg.det(g)), np.sqrt(np.einsum("mi,mij,mj->m", r, g, r))
    here = P.element_at(uv) if el is None or local else np.asarray(el) @ [len(np.unique(P.V)) - 1, 1]
    size = side[here]
    h = J / L * np.hypot(r[:, 1] * size[:, 0], r[:, 0] * size[:, 1])
    p = max(deg)
    t, c = (p + 1)**2, sum((2 * k + 1) * k * k * (k + 1)**2 for k in range(1, p + 1))
    own = P.element_at(q)
    joint, k = np.unique(here, return_inverse=True)       # elements at the joint; k: the number of that of every point
    k = k.ravel()
    beside, end = {}, box[:, 2:].max(0)                         # the element beside each one in every direction, at the middle of the side or at the corner; -1: none
    for i, j in ((i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
        x = lo[joint] + side[joint] * (0.5 + 0.501 * np.array([i, j]))
        ok = np.all((x >= lo.min(0)) & (x <= end), 1)
        beside[i, j] = np.where(ok, P.element_at(np.clip(x, lo.min(0), end)), -1)
    mean = lambda x: np.bincount(k, x) / np.bincount(k)
    bound = np.array([FORCE, 2.0**(p + 3)])
    best, which = np.full((len(joint), 2), np.inf), joint.copy()
    inside = np.isin(own, np.concatenate(list(beside.values())))
    q, a, own = q[inside], a[inside], own[inside]
    cells, num = np.unique(own, return_inverse=True)
    M = total(num.ravel(), len(cells), base(q, own)[0], a)
    G = np.linalg.inv(g)
    for i, j in sorted(((i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)), key=lambda x: abs(x[0]) + abs(x[1])):
        e = beside[i, j]
        ok = np.isin(e, cells)
        if not ok.any():
            continue
        B, Bu, Bv = base(uv, np.maximum(e, 0)[k])
        E = total(k, len(joint), B, w * L)
        S = sum(total(k, len(joint), b1 + b2, w * L * G[:, x, y] / 2) - total(k, len(joint), b1 - b2, w * L * G[:, x, y] / 2) for x, y, b1, b2 in ((0, 0, Bu, Bu), (1, 1, Bv, Bv), (0, 1, Bu, Bv), (1, 0, Bv, Bu))) / 2
        N = M[np.searchsorted(cells, e[ok])] * mean(J)[ok][:, None, None]
        s = 1 / np.sqrt(np.einsum("mii->mi", N) + 1e-300)
        N = N * s[:, :, None] * s[:, None, :]
        val, vec = np.linalg.eigh(N)
        T = vec / np.sqrt(np.maximum(val, 1e-14))[:, None, :] * s[:, :, None]
        top = lambda E: np.linalg.eigvalsh(T.transpose(0, 2, 1) @ E[ok] @ T)[:, -1]
        f = np.full((len(joint), 2), np.inf)
        f[ok] = np.stack([top(E) * mean(h)[ok] / t, top(S) * mean(h)[ok]**3 / c], 1)
        now, least = np.max(f / bound, 1), np.max(best / bound, 1)
        new = now < (least if i == j == 0 else np.where(least > 1, least, 0.0))     # a neighbour only if the element itself, or the one before, does not do
        best[new], which[new] = f[new], e[new]
    if not np.all(np.isfinite(best)):
        return None
    factor = np.where(best <= bound, bound, 4.0**np.ceil(np.log2(np.maximum(best, 1.0)) / 2))      # one number for nearly all shapes, so that results do not jump when a design changes a little
    if local:                                                   # the kernel knows the functions of a leaf by its number
        return np.stack([which[k], 0 * k], 1).astype(np.int32), factor[k]
    first = [np.searchsorted(U, lo[which[k], c], "right") - 1 - p for c, (U, p) in enumerate(zip((P.U, P.V), deg))]
    return np.stack(first, 1).astype(np.int32), factor[k]


def _free(model, S, F, by, j, side):
    """Whether nothing else takes or brings forces at the line of the link j on this side: the shell ends there, is in no other joint on it, has no support that the other side lacks and no load along the line. Returns how it is cut: 0 whole, 1 cut, or None."""
    l, t = model._links[j], S[j][side]
    s = model.shells[t.p]
    if l["outer"][side] is None or (len(S[j]) == 2 and np.any(t.held > S[j][1 - side].held)):
        return None                                             # a support holds the rotation with the moment alone, which does not mind what else holds the displacements
    whole = _whole(s, t.uv)
    ground = len(S[j]) == 1
    if ground and not l["plane"]:                               # where the displacement along the normal is free, the normal may tilt along the line, and the penalty must hold that turn too
        e, V = np.linalg.eigh(t.held + l["Q"])
        if np.any(np.linalg.norm(t.n @ V[:, e > 1e-9], axis=1) < 1 - 1e-6):
            return None
    if any(i != j and t.meets(o) and not (ground and len(S[i]) == 1 and not model._links[i]["rotation"]) for i, o in by[t.p]) or (not ground and any(o.p == t.p and t.meets(o) for o, _ in F)):
        return None
    if any(k == "moment" and t.meets(_Seat(model.shells, t.p, _Line(s.patch, w).uv(np.linspace(_Line(s.patch, w).a, _Line(s.patch, w).b, 65)))) for k, w, *_ in s._loads if w != "surface"):
        return None
    on = np.repeat(np.asarray(abs(s.patch.functions(t.uv)[0]).max(0).todense()).ravel() > 1e-12, 3)      # rows of a clamp or a plane of symmetry along the line, not across its end
    rows = [C.indices[C.indptr[i]:C.indptr[i + 1]] for C in map(sp.csr_matrix, s._rows) for i in np.flatnonzero(np.diff(C.indptr) > 1)]
    rows = [i[i < len(on)] for i in rows]                       # those of displacements, not of shear strains
    # control points and not displacements are counted: a coefficient of a clamp across the end that is zero or only rounding must not decide
    if rows and len(np.unique(np.concatenate(rows)[on[np.concatenate(rows)]] // 3)) > 0.7 * on.sum() / 3:
        return None
    return int(not whole)


def _flux(model):
    """For every link None for the penalty alone, or how the forces of a side act on the opening (Nitsche): a dictionary with the side, `smooth`, `other` (see FluxLaw in the kernel), and for cut elements `ext` and `per` of _support.

    Of two sides whose forces are those of the joint, one with whole elements is taken, else the one that is softer in bending: its penalty is the smaller one."""
    links, shells = model._links, model.shells
    if not any(l.get("outer") for l in links):
        return [None] * len(links)
    S, F = _seats(model)
    by = {}
    for j, s in enumerate(S):
        for t in s:
            by.setdefault(t.p, []).append((j, t))
    r, done = [], []
    for j, l in enumerate(links):
        best = None
        for side, t in enumerate(S[j]) if l.get("outer") else ():
            cut = _free(model, S, F, by, j, side)
            if cut is None or _stiff(model, j, side) is None:
                continue
            C = shells[t.p]._stiffness_at(t.uv[len(t.uv) // 2])
            key = (cut, np.trace(C[3:, 3:]), -side, _coarse(shells[t.p], t.uv[len(t.uv) // 2]))
            soft = 2.0 if best is None else key[1] / best[0][1]
            equal = 1 / 1.001 <= soft < 1.001                   # as stiff: the one with the larger elements, whose errors were 4 to 14 % smaller (`verification/joint_sides.py`); of equal ones always the second, whatever the rounding
            if best is None or cut < best[0][0] or (cut == best[0][0] and (key[3] > best[0][3] / 1.1 if equal else soft < 1)):
                more = _support(shells[t.p], t.uv, l["tangents_of"][side], l["weights"], None if l["elements"] is None else l["elements"][side]) if cut else (None, _short(shells[t.p], t.uv, l["tangents_of"][side]))
                if more is not None:
                    best = key, more
        if best is None:
            r.append(None)
            continue
        side, (ext, per) = -best[0][2], best[1]
        if len(S[j]) == 1:
            r.append({"side": 0, "smooth": 0.0, "other": 0, "ext": ext, "per": per})
            continue
        thick = [shells[t.p].theory != "thin" for t in S[j]]
        smooth, other = 0.0, 0
        if any(thick):
            near = [s for s in S if len(s) == 2 and any(a.p == b.p and a.meets(b) for a in s for b in S[j])]
            if all(thick) and all(np.all(np.abs(np.sum(s[0].n * s[1].n, 1)) > 1 - 1e-8) for s in near):
                smooth = float(np.sign(np.sum(S[j][0].n * S[j][1].n)))
            w = S[j][1 - side]
            if smooth == 0 and thick[1 - side] and not any(w.p == o.p and w.meets(o) for o in done):
                other = 2 if l["outer"][1 - side] is not None and _whole(shells[w.p], w.uv) and not np.any(w.held > S[j][side].held) else 1
                done.append(w)
        r.append({"side": side, "smooth": smooth, "other": other, "ext": ext, "per": per})
    return r


def _coarse(shell, uv):
    """Size of the element at a point, the root of its area on the surface."""
    P, uv = shell.patch, np.reshape(uv, (1, 2))
    lo, hi = np.split(P.boxes[P.element_at(uv)[0]], 2)
    F = P.functions(uv)
    A = [(F[k] @ P.P.reshape(-1, 3))[0] for k in (1, 2)]
    return float(np.sqrt(np.linalg.norm(np.cross(*A)) * np.prod(hi - lo)))


def _stiffest(shells, at):
    """Of shells with one point each, {number: (u, v)}, the one that is stiffest in bending there; of equal ones that with the smallest elements, then by its place in space. The order of the shells decides only between shells that lie on each other."""
    def rank(i):
        return [-float(np.trace(shells[i]._stiffness_at(at[i])[3:, 3:])), _coarse(shells[i], at[i]), *shells[i].patch.P.reshape(-1, 3).mean(0)]
    r = {i: rank(i) for i in at}
    close = [1e-3 * max(abs(x[0]) for x in r.values()), 0.1 * max(x[1] for x in r.values()), *[1e-9 * max(np.abs(shells[i].patch.P).max() for i in at)] * 3]
    same = list(at)
    for k, tol in enumerate(close):                             # numbers that differ by rounding decide nothing
        least = min(r[i][k] for i in same)
        same = [i for i in same if r[i][k] <= least + tol]
    return same[0]


def _turned(C, a):
    """Stiffness in axes turned by the angle a."""
    c, s = np.cos(a), np.sin(a)
    T = np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2 * c * s, 2 * c * s, c * c - s * s]])        # strains with the engineering shear
    R = np.kron(np.eye(2), T)
    return R.T @ C @ R


@functools.lru_cache(4096)
def _needed(C, p, q, size, along):
    """Smallest factor of the penalty, in steps of 2^(1/2), for which an element of a laminate with a free edge at u = 1 has no negative energy together with the forces and the opening of a joint, whichever way the edge lies in the laminate."""
    from .patch import Patch
    from .section import Section
    from .shell import Shell
    from .structure import Structure
    C, worst = np.frombuffer(C).reshape(6, 6), 2**-2.5
    line = lambda n: [0.0] * (n + 1) + [1.0] * (n + 1)
    plate = lambda x: Patch([[[x, 0, 0], [x, along, 0]], [[x + size, 0, 0], [x + size, along, 0]]], 1, (line(1), line(1))).refine((p, q), (1, 1))
    for a in np.arange(8) * np.pi / 8:
        D = _turned(C, a)
        law = Section(D[:3, :3], D[:3, 3:], D[3:, 3:], 1.0)
        k = Structure([Shell(plate(x), law) for x in (0.0, size)], coupling="nitsche")
        k._factors = False
        if k.nitsche_joints()[0][3] is None:
            raise RuntimeError("the local problem of a joint has no forces of a side")
        K = [k.calc_K0().toarray()]
        k._core.joint_more(0, 2.0)
        K.append(k.calc_K0().toarray() - K[0])
        d = 1 / np.sqrt(np.diag(K[0]) + np.diag(K[1]))
        K, P = (x * d * d[:, None] for x in K)
        while worst < 1e6 and np.linalg.eigvalsh(K + (worst - 1) * P)[0] < -1e-11 * max(worst, 1.0):
            worst *= 2**0.5
    return worst


def _sizes(shell, uv, r):
    """Sizes of the elements across a curve with the chart tangents r and along it."""
    P = shell.patch
    b = P.boxes[P.element_at(uv)]
    hu, hv = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    A = np.stack([F @ P.P.reshape(-1, 3) for F in P.functions(uv)[1:3]], 1)
    L = np.linalg.norm(np.einsum("ma,mak->mk", r, A), axis=1)
    return np.linalg.norm(np.cross(A[:, 0], A[:, 1]), axis=1) / L * np.hypot(r[:, 1] * hu, r[:, 0] * hv), L / np.maximum(np.abs(r[:, 0]) / hu, np.abs(r[:, 1]) / hv)


def _short(shell, uv, r):
    """Factor of the penalty for the shear force at elements that are short along the line, or None. The force contains the derivative of the twisting moment along the line. In a thin shell this is one of the bending across it, by the
    compatibility of the curvatures; directors with shear strains are free of that. A power of two, so that it has no derivative."""
    if shell.theory == "thin":
        return None
    h, along = _sizes(shell, uv, r)
    x = 2.0**np.ceil(np.log2(np.maximum((h / along)**2 / 2, 1.0)) - STEP)
    return np.stack([np.ones(len(x)), x], 1) if x.max() > 1 else None


def _stiff(model, j, side):
    """Share x of the stiffness along the normal of a side that does not give way there: (1 + r) times that in the surface with x = r / (1 + r). In elements that are not wide against the thickness the shear force from the moments needs more
    than the stiffness in the surface; r is zero or a power of two, so that it has no derivative."""
    l = model._links[j]
    s, uv = model.shells[(l["a"], l["b"])[side]], l["uv"][side]
    C, p = s._stiffness_at(uv[len(uv) // 2]), max(s.patch.p, s.patch.q)
    x = sum((2 * k + 1) * k * k * (k + 1)**2 for k in range(1, p + 1)) / (p + 1)**2 * np.trace(C[3:5, 3:5]) / np.trace(C[:2, :2]) / _sizes(s, uv, l["tangents_of"][side])[0].min()**2
    x = 2.0**np.ceil(np.log2(x) - STEP) if x > 2**(STEP - 2) else 0.0
    return x / (1 + x) if x < 1e6 else None                        # 1 - x is lost in rounding: elements a thousand times narrower than the thickness keep the penalty


def _more(model, j, side):
    """Factor of the penalty of a joint with the forces of one side, the largest of those for the laminates along it."""
    l = model._links[j]
    s, uv = model.shells[(l["a"], l["b"])[side]], l["uv"][side]
    at = np.unique(np.linspace(0, len(uv) - 1, 9).astype(int)) if s._varies else [0]
    return max(_factor(s, uv, s._stiffness_at(uv[k])) for k in at)


def _factor(s, uv, C):
    """The closed constant holds for shells whose membrane and bending do not work together and that are not much stiffer along one direction; it leaves a reserve of 2. Others can need more, a laminate far from
    its reference surface a hundred times as much. Then the factor comes from the eigenvalues of one element, as large as the smallest at the joint, with the same reserve. It is a power of two, so that it has no derivative."""
    A, B, D = C[:3, :3], C[:3, 3:], C[3:, 3:]
    spread = max(max(x[0, 0], x[1, 1], 2 * x[2, 2]) / (x[0, 0] + x[1, 1]) + np.abs(x[:2, 2]).max() / (x[0, 0] + x[1, 1]) for x in (A, D))
    if np.abs(B).max() < 1e-9 * np.sqrt(np.abs(A).max() * np.abs(D).max()) and spread < 0.65:
        return 1.0
    P = s.patch
    box = P.boxes[P.element_at(uv)]
    J = [np.linalg.norm(P.functions(uv)[k] @ P.P.reshape(-1, 3), axis=1) * (box[:, 1 + k] - box[:, k - 1]) for k in (1, 2)]
    across = int(np.ptp(uv[:, 0]) > np.ptp(uv[:, 1]))           # the edge lies along u or v
    scale = np.sqrt(np.trace(D) / np.trace(A))                  # one number for all sizes of a laminate
    step = lambda x: float(2.0**np.floor(np.log2(x / scale)))
    unit = np.diag([1.0, 1, 1] + [1 / scale] * 3)
    C = unit @ C @ unit / np.trace(A)
    C = np.round(C / 1e-6) * 1e-6 + 2e-6 * np.eye(6)
    p, q = (P.p, P.q)[across], (P.p, P.q)[1 - across]
    n = max(_needed(C.tobytes(), p, q, step(J[across].min()), step(x)) for x in {J[1 - across].min(), J[1 - across].max()})
    return float(max(1.0, 2.0**np.ceil(np.log2(2 * n) - 1e-9)))


def _soft(model):
    r"""For every joint and support the sides that may give way along their normals, as pairs of 0 and 1.

    The spring of a side along its normal, h^3 / D, is much softer than a shell in its plane. It keeps coarse meshes from locking, and it must not lie in the way of forces that another shell carries in its plane:
    a skin joined to a flange, which is joined to a web, may not hand the load of the web over by its bending stiffness. So a side is soft only if

    - every shell connected to it, not counting the joint itself, continues it;
    - a support behind it is not needed by shells at the other side that would load it across the shell: they have their own supports;
    - no force across the shell acts there that shells at the other side carry in their planes;
    - the line does not run into a support of the side across its surface that the shells at the other side lack: a blade that ends at the supported edge of a skin hands its reaction over there, in the last elements of the joint.
    """
    links = model._links
    if not links:
        return []
    S, F = _seats(model)
    on = [bool(np.any(l["Q"])) or l.get("shared", False) for l in links]
    by = {}                                                     # links by shell
    for j, s in enumerate(S):
        for p in {t.p for t in s} if on[j] else ():
            by.setdefault(p, []).append(j)
    touch = [set() for _ in links]
    for p, js in by.items():
        for x, i in enumerate(js):
            for j in js[x + 1:]:
                if j not in touch[i] and any(s.meets(t) for s in S[i] for t in S[j] if s.p == t.p == p):
                    touch[i].add(j)
                    touch[j].add(i)
    r = []
    for j, l in enumerate(links):
        if not on[j] or l["single"]:
            r.append((1.0, 1.0))
            continue
        if not touch[j] and len(S[j]) == 1 and not S[j][0].held.any():
            r.append((1.0, 1.0))                                # a support of one shell
            continue
        near, todo = {j}, [j]                                   # all links at this line
        while todo:
            for i in touch[todo.pop()] - near:
                near.add(i)
                todo.append(i)
        joints = [i for i in near if len(S[i]) == 2]
        seat, held = {}, {}                                     # one seat and the held directions of every shell here
        for i in near:
            for t in S[i]:
                seat.setdefault(t.p, t)
                if t.held.any():
                    held[t.p] = held.get(t.p, 0.0) + t.held
            if len(S[i]) == 1:
                held[S[i][0].p] = held.get(S[i][0].p, 0.0) + links[i]["Q"]
        for p, Q in held.items():                               # projector on all directions that are held
            e, V = np.linalg.eigh(Q)
            held[p] = V[:, e > 1e-9] @ V[:, e > 1e-9].T
        alone = lambda t, others, Q: all(p in held and _covers(held[p], Q) for p in others if not t.along(seat[p]))
        if len(S[j]) == 1:
            t = S[j][0]
            r.append((float(alone(t, seat, l["Q"])),) * 2)
            continue
        out = []
        for t, o in (S[j], S[j][::-1]):
            behind, todo = {t.p}, [t.p]
            while todo:
                p = todo.pop()
                for i in joints:
                    if i != j and p in (S[i][0].p, S[i][1].p):
                        for q in {S[i][0].p, S[i][1].p} - behind:
                            behind.add(q)
                            todo.append(q)
            ok = all(t.along(seat[p]) for p in behind)
            if ok:
                rest = [p for p in seat if p not in behind]
                ok = all(alone(t, rest, held[p]) for p in behind if p in held)
                if ok and any(not t.along(seat[p]) for p in rest):
                    ok = not any(f.p in behind and seat[f.p].meets(f) and np.abs(t.n @ x).max() > 0.01 * np.linalg.norm(x) for f, x in F)
                if ok:
                    ok = not any(_hangs(t, seat[p]) for p in rest if not t.along(seat[p]))
            out.append(float(ok))
        r.append(tuple(out))
    return r

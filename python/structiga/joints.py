"""Curves shared by patches: the interface for the points of a joint, and a finder for untrimmed patches."""
import numpy as np

from .patch import EDGES

STATIONS = 33                                                   # points of a curve that are looked for on another patch


class Joint:
    r"""Points of a curve that several patches share, as plain arrays.

    This is the interface between the geometry and the coupling: :func:`find_joint` fills it for untrimmed patches, and any other
    program can fill it as well, for example for intersections or trimmed edges.

    Parameters
    ----------
    patches : sequence of int
        Numbers of the patches, two or more. The first one is the master: each of the others is joined to it.
    uv : array_like
        Parameters of the points on every patch, shape (len(patches), m, 2).
    tangents : array_like
        Derivatives of `uv` with respect to a parameter t of the curve that is common to all patches, the same shape.
    weights : array_like
        Weights of the quadrature in t, shape (m,). The length of the curve is ``sum(weights * |dX/dt|)``.

    Raises
    ------
    ValueError
        If the arrays do not fit together, or a value is not finite.

    See Also
    --------
    Structure.add_joint : Join the patches at these points.

    Notes
    -----
    The points should be Gauss points between the places where the curve crosses a knot line of any of the patches, because the functions are smooth
    only between them, and points of the same elements should follow each other. The parameter t may be any; its scale cancels between tangents and weights.
    """

    def __init__(self, patches, uv, tangents, weights):
        self.patches = tuple(int(p) for p in patches)
        self.uv, self.tangents, self.weights = np.array(uv, float), np.array(tangents, float), np.array(weights, float).ravel()
        shape = (len(self.patches), len(self.weights), 2)
        if len(self.patches) < 2 or self.uv.shape != shape or self.tangents.shape != shape or shape[1] == 0:
            raise ValueError(f"joint of the patches {self.patches}: points {self.uv.shape}, tangents {self.tangents.shape} and {len(self.weights)} weights; "
                             "(patches, points, 2) is needed for the first two, with at least two patches")
        if not all(np.all(np.isfinite(a)) for a in (self.uv, self.tangents, self.weights)) or not np.all(self.weights > 0):
            raise ValueError(f"joint of the patches {self.patches}: values that are not finite, or weights that are not positive")

    def __repr__(self):
        return f"Joint(patches {self.patches}, {len(self.weights)} points)"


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
        s = np.unique(np.concatenate([np.linspace(a, b, 9) for a, b in zip(self.knots[:-1], self.knots[1:])]))
        S = self.points(s)[0]
        t = s[[np.argmin(np.sum((S - x)**2, 1)) for x in X]]
        for _ in range(30):
            x, d, dd = self.points(t, 2)
            r = x - X
            g, h = np.sum(r * d, 1), np.sum(d * d, 1)
            full = h + np.sum(r * dd, 1)
            new = np.clip(t - g / np.where(full > 0.1 * h, full, h), self.a, self.b)
            done = np.abs(new - t).max() < 1e-15 * (self.b - self.a)
            t = new
            if done:
                break
        return self.uv(t), np.linalg.norm(self.points(t)[0] - X, axis=1)


class _Surface:
    """The whole patch as the place where a curve is looked for."""

    def __init__(self, patch):
        self.patch = patch
        self.lo, self.hi = np.array([patch.U[0], patch.V[0]]), np.array([patch.U[-1], patch.V[-1]])
        g = [np.unique(np.concatenate([np.linspace(a, b, 3) for a, b in zip(k[:-1], k[1:])])) for k in (np.unique(patch.U), np.unique(patch.V))]
        g = [x if len(x) < 65 else np.linspace(x[0], x[-1], 65) for x in g]
        self.grid = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 2)
        self.S = patch.evaluate(self.grid)

    def project(self, X):
        P = self.patch.P.reshape(-1, 3)
        uv = self.grid[[np.argmin(np.sum((self.S - x)**2, 1)) for x in X]]
        for _ in range(40):
            R = self.patch.functions(uv)
            r, a, b = R[0] @ P - X, R[1] @ P, R[2] @ P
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
            done = np.abs((new - uv) / (self.hi - self.lo)).max() < 1e-15
            uv = new
            if done:
                break
        for k, U in enumerate((self.patch.U, self.patch.V)):    # rounding must not move points across a knot line that they lie on
            K = np.unique(U)
            n = K[np.argmin(np.abs(uv[:, k, None] - K), 1)]
            uv[:, k] = np.where(np.abs(uv[:, k] - n) < 1e-11 * (K[-1] - K[0]), n, uv[:, k])
        return uv, np.linalg.norm(self.patch.functions(uv)[0] @ P - X, axis=1)


def _size(patches):
    P = np.concatenate([p.P.reshape(-1, 3) for p in patches])
    return np.linalg.norm(np.ptp(P, 0))


def _crossings(line, other, t, uv, knots, near):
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
            fc = other.project(line.points(c)[0])[0][:, k] - K[j]
            same = fc * fb > 0
            a, fa = np.where(same, a, b), np.where(same, fa / 2, fb)
            b, fb = c, fc
            if np.all((np.abs(fc) <= 1e-14 * (K[-1] - K[0])) | (np.abs(b - a) <= 1e-14 * (line.b - line.a))):
                break
        r.append(b)
    return np.concatenate(r)


def find_joint(patches, a, b, tol=None):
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
    other = _Surface(q) if there is None else _Line(q, there)
    L = _size([patches[i], q])
    tol = 1e-6 * L if tol is None else tol
    t = np.unique(np.concatenate([line.knots, np.linspace(line.a, line.b, STATIONS)]))
    uv, dist = other.project(line.points(t)[0])
    near = dist <= tol
    ends = np.flatnonzero(near[1:] != near[:-1])
    if len(ends):                                               # bisection for the ends of the common part, with a sharper tolerance than for the gaps
        sharp = min(tol, max(1e-9 * L, 2 * np.median(dist[near]))) if near.any() else tol
        a_, b_ = t[ends + np.where(near[ends], 0, 1)], t[ends + np.where(near[ends], 1, 0)]
        for _ in range(45):
            c = (a_ + b_) / 2
            ok = other.project(line.points(c)[0])[1] <= sharp
            a_, b_ = np.where(ok, c, a_), np.where(ok, b_, c)
        ends = a_
    cuts = np.concatenate([line.knots, ends, _crossings(line, other, t, uv, [np.unique(q.U), np.unique(q.V)], near)])
    if there is not None:                                       # the ends of a shorter curve on the other patch
        e, d = line.project(other.points(np.array([other.a, other.b]))[0])
        cuts = np.r_[cuts, e[d <= tol, 1 - line.fixed]]
    cuts = np.sort(cuts)
    cuts = cuts[np.r_[True, np.diff(cuts) > 1e-8 * (line.b - line.a)]]
    x, w = np.polynomial.legendre.leggauss(max(patches[i].p, patches[i].q, q.p, q.q) + 1)
    h = np.diff(cuts)[:, None]
    s, w = (cuts[:-1, None] + h * (x + 1) / 2), h * w / 2
    uvb, dist = other.project(line.points(s.ravel())[0])
    keep = np.all(dist.reshape(s.shape) <= tol, 1)
    if not keep.any():
        raise ValueError(f"no part of the curve {where!r} of patch {i} lies on patch {j}: the smallest distance is {dist.min():.3g}, the tolerance {tol:.3g}")
    m = np.repeat(keep, len(x))
    s, w, uvb = s.ravel()[m], w.ravel()[m], uvb[m]
    ta = np.zeros((len(s), 2))
    ta[:, 1 - line.fixed] = 1.0
    T, R, P = line.points(s, 1)[1], q.functions(uvb), q.P.reshape(-1, 3)
    A, B = R[1] @ P, R[2] @ P
    aa, ab, bb, at, bt = (np.sum(x * y, 1) for x, y in ((A, A), (A, B), (B, B), (A, T), (B, T)))
    det = aa * bb - ab * ab
    tb = np.stack([(bb * at - ab * bt) / det, (aa * bt - ab * at) / det], 1)
    if np.linalg.norm(tb[:, :1] * A + tb[:, 1:] * B - T, axis=1).max() > 1e-3 * np.linalg.norm(T, axis=1).max():
        raise ValueError(f"the curve {where!r} of patch {i} touches patch {j} but does not lie on it")
    return Joint((i, j), [line.uv(s), uvb], [ta, tb], w)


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
    Patches that cross each other away from their edges are not found, nor are two edges of the same patch: these need :func:`find_joint` with
    named curves. Patches that only touch in single points are not joined.
    """
    boxes = [(p.P.reshape(-1, 3).min(0), p.P.reshape(-1, 3).max(0)) for p in patches]
    surfaces, group, r = {}, {}, []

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
                if i == j or np.any(X.max(0) < boxes[j][0] - t) or np.any(X.min(0) > boxes[j][1] + t):
                    continue
                if j not in surfaces:
                    surfaces[j] = _Surface(q)
                uv, d = surfaces[j].project(X)
                near = d <= t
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
    return r

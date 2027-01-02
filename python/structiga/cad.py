"""Structures from shapes of structCAD: every face is a patch, trimmed or not, and every common edge is a joint."""
import warnings

import numpy as np

from .hierarchy import LocalPatch
from .joints import Curve, Joint, _ending, _normals, _Surface
from .model import recorded, unrecorded
from .patch import EDGES, Patch
from .placed import force as _any_force
from .section import Section, Value, isotropic
from .shell import Shell
from .supports import WORDS, Along, _together
from .structure import Structure


class _Part(Shell):
    _kinks = True
    _spline = _lines = None                                     # of a trimmed face, for finer rules

    def finer(self, m, n, degree=30):
        """Rule of a degree with the rows of elements along u and v divided into m and n parts: places, weights, numbers of the elements, places and rates of the outline and their elements."""
        g = [np.append(np.concatenate([a + (b - a) * np.arange(k) / k for a, b, k in zip(x[:-1], x[1:], c)]), x[-1]) for x, c in zip(self._lines, (m, n))]
        r = self._spline.trimmed_quadrature(degree, *g)
        own = np.add.outer(np.repeat(np.arange(len(m)), m) * len(n), np.repeat(np.arange(len(n)), n)).ravel()
        inside = lambda uv: np.clip(uv, [x[0] for x in g], [x[-1] for x in g])      # rounding
        return inside(r.points), r.weights, np.repeat(own, np.diff(r.start)), (inside(r.outline_points), r.outline_rates)

    def finer_cut(self, n, degree=30):
        """The same for a locally refined patch: a rule for the cut elements alone, each divided into n x n parts, and the numbers of the quadrature points of the shell in whole elements, which do not move."""
        P, uv, w, own = self.patch, [], [], []
        e = P.element_at(self.points[0])
        cut = self._cut if hasattr(self, "_cut") else _local_rule(self._spline, P, _bends(self.section, P))[2] == 2
        self._cut = cut
        moving = [np.zeros((0, 2))], [np.zeros((0, len(P.names)))]
        for l, level in enumerate(P.levels):
            k = np.flatnonzero((P.leaves[:, 0] == l) & cut)
            if not len(k):
                continue
            L, shape = P.leaves[k], tuple(len(x) - 1 for x in level.breaks)
            lines = []
            for c, x in enumerate(level.breaks):
                i = np.unique(L[:, 1 + c])
                lines.append(np.unique(np.concatenate([[x[0], x[-1]], (x[i][:, None] + np.diff(x)[i][:, None] * np.arange(n) / n).ravel(), x[i + 1]])))
            r = self._spline.trimmed_quadrature(degree, *lines)
            number = np.full(np.prod(shape), -1)
            number[np.ravel_multi_index((L[:, 1], L[:, 2]), shape)] = k
            i, j = (np.searchsorted(g, (x[:-1] + x[1:]) / 2) - 1 for g, x in zip(level.breaks, (r.u, r.v)))
            part = number[np.add.outer(i * shape[1], j).ravel()]
            at = part[np.repeat(np.arange(r.status.size), np.diff(r.start))]
            uv.append(r.points[at >= 0]), w.append(r.weights[at >= 0]), own.append(at[at >= 0])
            o = part[r.outline_element] >= 0
            rates = np.zeros((int(o.sum()), len(P.names)))
            rates[:, :r.outline_rates.shape[1]] = r.outline_rates[o]        # an imperfect shell has the amplitudes as further parameters
            moving[0].append(r.outline_points[o]), moving[1].append(rates)
        inside = lambda x: np.clip(x, [P.U[0], P.V[0]], [P.U[-1], P.V[-1]])
        return inside(np.concatenate(uv)), np.concatenate(w), np.concatenate(own), (inside(np.concatenate(moving[0])), np.concatenate(moving[1])), np.flatnonzero(~cut[e])

    def _divided(self, elements, patch=None):
        p = (patch or self.patch).split(elements)
        while self._spline is not None:                         # until all elements in the holes that matter are known, see LocalPatch
            rule = _local_rule(self._spline, p, _bends(self.section, p))
            q = p._remade(p._marks()[1], p.leaves[rule[2] == 0])
            if len(q.leaves) == len(p.leaves):
                q._rule = rule                                  # the model takes it from here
                return q
            p = q
        return p

    def cells(self):
        """Points that stay in their places when the outline moves, for integrands with kinks as the pressure of a contact: Gauss points of the whole elements, and the middle points of (p + 1) (q + 1) cells of every cut element
        with the area of the cell inside the face as the weight. Places, weights, and the derivatives of the weights with respect to the parameters of the face."""
        return self._cells()[:3]

    def shares(self):
        """The same points with the share of every cell that lies inside the face, 1 for the Gauss points of whole elements, and its derivatives."""
        uv, w, rates, full = self._cells()
        return uv, w / full, rates / full[:, None]

    def _cells(self, density=None):
        """density: factors of the numbers of cells along u and v; then all elements have cells."""
        P, k = self.patch, tuple(n * m for n, m in zip((self.patch.p + 1, self.patch.q + 1), density or (1, 1)))
        lines = [np.append((a[:-1, None] + np.diff(a)[:, None] * np.arange(n) / n).ravel(), a[-1]) for a, n in zip(self._lines, k)]
        r = self._spline.trimmed_quadrature(1, *lines)
        shape = r.status.shape
        part = r.status.reshape(shape[0] // k[0], k[0], shape[1] // k[1], k[1])
        cut = np.any(part != 1, (1, 3)) & np.any(part != 0, (1, 3)) if density is None else np.any(part != 0, (1, 3))
        if isinstance(P, LocalPatch):                           # the rule of a cut element is that of all rectangles between the lines that it contains
            x = [(np.array(a)[:-1] + np.array(a)[1:]) / 2 for a in self._lines]
            e = P.element_at(np.stack(np.meshgrid(*x, indexing="ij"), -1).reshape(-1, 2))
            cut = (np.bincount(e, cut.ravel(), len(P.boxes)) > 0)[e].reshape(cut.shape)
        area = np.bincount(np.repeat(np.arange(r.status.size), np.diff(r.start)), r.weights, r.status.size)
        rates = np.zeros((r.status.size, len(P.names)))
        np.add.at(rates[:, :r.outline_rates.shape[1]], r.outline_element, r.outline_rates)       # an imperfect shell has the amplitudes as further parameters
        i, j = np.nonzero(np.repeat(np.repeat(cut, k[0], 0), k[1], 1) & (area.reshape(shape) > 0))
        n = np.ravel_multi_index((i, j), shape)
        uv, w = self.points
        e = [np.clip(np.searchsorted(a, x, "right") - 1, 0, len(a) - 2) for a, x in zip(self._lines, uv.T)]
        whole = ~cut[e[0], e[1]]
        middle = np.stack([(a[:-1] + a[1:])[m] / 2 for a, m in zip((r.u, r.v), (i, j))], 1)
        return np.concatenate([uv[whole], middle]), np.r_[w[whole], area[n]], np.concatenate([np.zeros((whole.sum(), len(P.names))), rates[n]]), np.r_[w[whole], np.outer(np.diff(r.u), np.diff(r.v))[i, j]]


def _directed(section):
    """Whether the stiffness of a section changes when it is turned about the normal."""
    if section.fields:
        return True
    c, s = np.cos(0.5), np.sin(0.5)
    t = np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2 * c * s, 2 * c * s, c * c - s * s]])
    t = np.block([[t, 0 * t], [0 * t, t]])
    d = np.sqrt(np.diag(section.C))
    return bool(np.abs((t.T @ section.C @ t - section.C) / d / d[:, None]).max() > 1e-6)


def value(model, expr):
    """Number of an expression of structCAD with its derivatives, for the thickness, the angle or the offset of a section.

    Parameters
    ----------
    model : structcad.Model
        Model of the expression, or a model with other values that was made from it: that of a shape after ``rebuild``, ``shape.model``. The number is then that of the new values.
    expr : structcad.Expr or float
        The expression.

    Returns
    -------
    Value
        Its value, and the derivatives with respect to the parameters on which it depends.

    Examples
    --------
    >>> import structcad as sc, structiga as si
    >>> m = sc.Model(t=0.002)
    >>> si.isotropic(70e9, 0.3, si.cad.value(m, 1.5 * m["t"])).names
    ('t',)
    >>> thicker = m.rect(1, 1).rebuild(t=0.004)
    >>> float(si.cad.value(thicker.model, 1.5 * m["t"]))
    0.006
    """
    from structcad._core import expr_gradient
    way, e = [], expr
    while True:                                                 # the model itself, or one from which its parameters were copied
        try:
            v, d = expr_gradient((way[-1] if way else model)._m, [expr])
            break
        except ValueError:
            older = getattr(way[-1] if way else model, "_src", None)
            if older is None or getattr(way[-1] if way else model, "_map", None) is None:
                raise
            way.append(older)
    for m in [model, *way][-2::-1] if way else ():
        e = m._map.get(e)
    if way:
        v, d = expr_gradient(model._m, [e])
    r = Value(float(v[0]), {n: x for n, x in zip(model.names, np.asarray(d).reshape(-1)) if x})
    r._design = {n: float(model.values[n]) for n in r.d}
    return r


def panel_sections(model, panel, E, nu, rho=0.0):
    """Sections for the shell model of ``structcad.structural.stiffened_panel``.

    Parameters
    ----------
    model : structcad.Model
        Model of the panel.
    panel : dict
        What ``stiffened_panel(..., idealization="shell")`` returns: thicknesses and offsets by tag.
    E, nu, rho : float
        Isotropic material, as in :func:`structiga.isotropic`. 0 by default.

    Returns
    -------
    dict
        For every tag a function of the face that makes its section. The offsets of the panel are along z; the function turns them to the normal of the face.

    See Also
    --------
    structiga.Structure.from_shape
    """
    def make(tag):
        t, e = value(model, panel["thickness"][tag]), value(model, panel["offset"][tag])

        def section(face):
            s = 1.0 if not e else float(np.sign(face.normal[2]))
            return isotropic(E, nu, t, rho, offset=Value(s * e, {k: s * x for k, x in e.d.items()}))
        return section
    return {tag: make(tag) for tag in panel["thickness"]}


def _along(shells):
    """Degree of the rule along edges. The product of two functions of the degrees (p, p) along an oblique line has the degree 4p; the rest is for curved edges. The derivatives of the points are those for fixed places on the curve,
    although the ends of the intervals move with the knot lines: gradients are exact only as far as the rule is."""
    return min(4 * max(max(s.patch.p, s.patch.q) for s in shells) + 4, 30)


def _grid(spline, size):
    """Knot lines with elements of at most the given size."""
    k = [np.unique(x) for x in spline.knots]
    r = []
    for i in (0, 1):
        a, b = k[i], k[1 - i]
        s = (a[:-1, None] + np.diff(a)[:, None] * np.array([0.1, 0.5, 0.9])).ravel()
        t = np.linspace(b[0], b[-1], 9)
        uv = np.stack(np.meshgrid(s, t, indexing="ij"), -1).reshape(-1, 2)[:, ::1 if i == 0 else -1]
        L = np.linalg.norm(spline.evaluate(uv)[:, 1 + i], axis=1).reshape(-1, 3 * 9).max(1) * np.diff(a)
        n = np.maximum(np.ceil(L / size - 1e-9), 1).astype(int)
        r.append(np.append(np.concatenate([x + d * np.arange(m) / m for x, d, m in zip(a, np.diff(a), n)]), a[-1]))
    return tuple(r)


def _bends(section, patch):
    """Knot lines along u and v at which a field of the section on the parameters of the patch has a jump in one of its first two derivatives. An outline that moves changes an integral by the exact integral
    over the strip that it sweeps, and the sum over the points follows only if it is as exact: cut elements are therefore divided at these lines. A field with a chart has its lines in space, anywhere in the elements."""
    r = [[], []]
    for f in getattr(section, "fields", {}).values():
        if getattr(f, "chart", 0) is None:
            for k, (U, q, A) in enumerate(zip(f.knots, f.degree, (patch.U, patch.V))):
                x, m = np.unique(U, return_counts=True)
                x = x[1:-1][m[1:-1] >= q - 1]
                r[k].append(A[0] + (A[-1] - A[0]) * x)
    return tuple(np.concatenate(x) if x else np.zeros(0) for x in r)


def _with(lines, more):
    """Lines and those of `more` that are not among them but for rounding."""
    return np.union1d(lines, [x for x in more if np.abs(lines - x).min() > 1e-9 * (lines[-1] - lines[0])])


def _rule(spline, grid, patch, bends=((), ())):
    """Points and weights of a trimmed face, with Gauss points of the degrees in whole elements, and its outline."""
    p, q = patch.p, patch.q
    if isinstance(patch, LocalPatch):
        return patch._rule if hasattr(patch, "_rule") else _local_rule(spline, patch, bends)
    r = spline.trimmed_quadrature(min(4 * max(p, q) - 2, 30), *(_with(*x) for x in zip(grid, bends)))
    i, j = (np.searchsorted(g, (x[:-1] + x[1:]) / 2) - 1 for g, x in zip(grid, (r.u, r.v)))
    shape = tuple(len(g) - 1 for g in grid)
    own = np.add.outer(i * shape[1], j).ravel()                 # the element of each part
    s = _whole(own, r.status.ravel(), np.prod(shape))
    at = np.repeat(own, np.diff(r.start))
    cut = s[at] == 2
    (x, a), (y, b) = (np.polynomial.legendre.leggauss(k + 1) for k in (p, q))
    i, j = np.nonzero(s.reshape(shape) == 1)
    hu, hv = np.diff(grid[0]), np.diff(grid[1])
    u = grid[0][i][:, None, None] + hu[i][:, None, None] * (x[:, None] + 1) / 2 + 0 * y
    v = grid[1][j][:, None, None] + hv[j][:, None, None] * (y + 1) / 2 + 0 * x[:, None]
    w = (hu[i] * hv[j])[:, None, None] * np.outer(a, b) / 4
    at = np.r_[at[cut], np.repeat(i * shape[1] + j, x.size * y.size)]
    o = np.argsort(at, kind="stable")
    if not len(o):
        raise ValueError(f"face {spline.face.index} has no area")
    uv = np.concatenate([r.points[cut], np.stack([u.ravel(), v.ravel()], 1)])[o]
    return (uv, np.r_[r.weights[cut], w.ravel()][o]), (r.outline_points, r.outline_rates), s.reshape(shape)


def _whole(own, status, n):
    """Status of n elements from that of their parts: 0 if all are outside, 1 if all are inside, else 2."""
    parts = [np.bincount(own, status == k, n) for k in (0, 1)]
    all_ = np.bincount(own, minlength=n)
    return np.where(parts[0] == all_, 0, np.where(parts[1] == all_, 1, 2))


def _local_rule(spline, patch, bends=((), ())):
    """The same for a locally refined patch: level by level, with the lines of the level where it has elements, and coarse lines elsewhere."""
    p, q, L, degree = patch.p, patch.q, patch.leaves, min(4 * max(patch.p, patch.q) - 2, 30)
    status, uv, w, at, moving = np.zeros(len(L), int), [], [], [], []
    for l, level in enumerate(patch.levels):
        e = np.flatnonzero(L[:, 0] == l)
        if not len(e):
            continue
        lines = [_with(np.union1d(patch.levels[0].breaks[k], np.concatenate([x[L[e, 1 + k]], x[L[e, 1 + k] + 1]])), bends[k]) for k, x in enumerate(level.breaks)]
        r = spline.trimmed_quadrature(degree, *lines)
        shape = tuple(len(x) - 1 for x in level.breaks)
        number = np.full(np.prod(shape), -1)                    # places of the elements of this level
        number[np.ravel_multi_index((L[e, 1], L[e, 2]), shape)] = e
        i, j = (np.searchsorted(g, (x[:-1] + x[1:]) / 2) - 1 for g, x in zip(level.breaks, (r.u, r.v)))
        own = number[np.add.outer(i * shape[1], j).ravel()]
        k = own >= 0
        status[e] = _whole(own[k], r.status.ravel()[k], len(L))[e]
        o = np.where(k & (status[own] == 2), own, -1)[np.repeat(np.arange(r.status.size), np.diff(r.start))]
        uv.append(r.points[o >= 0]), w.append(r.weights[o >= 0]), at.append(o[o >= 0])
        o = own[r.outline_element] >= 0
        moving.append((r.outline_points[o], r.outline_rates[o]))
    full = np.flatnonzero(status == 1)
    g = patch._gauss(p + 1, q + 1, full)
    at = np.concatenate(at + [np.repeat(full, (p + 1) * (q + 1))])
    o = np.argsort(at, kind="stable")
    if not len(o):
        raise ValueError(f"face {spline.face.index} has no area")
    return (np.concatenate(uv + [np.stack(g[:2], 1)])[o], np.concatenate(w + [g[2]])[o]), (np.concatenate([m[0] for m in moving]), np.concatenate([m[1] for m in moving])), status


def _tangent(spline, uv, d_uv, t, d_t):
    r"""Components r of a vector t of the tangent plane, :math:`t = r^u S_u + r^v S_v`, with total derivatives."""
    X, dX = spline.evaluate(uv, 2, True)
    A, H = X[:, 1:3], X[:, [[3, 4], [4, 5]]]
    dA = dX[:, 1:3] + np.einsum("mabk,mbp->makp", H, d_uv)
    G = np.linalg.inv(np.einsum("mak,mbk->mab", A, A))
    r = np.einsum("mab,mbk,mk->ma", G, A, t)
    T = np.einsum("ma,makp->mkp", r, dA)                                                     # G dr = A (dt - dA' r) + dA (t - A' r), and the last bracket is zero
    return r, np.einsum("mab,mbk,mkp->map", G, A, d_t - T)


class _Side:
    """Points of an edge on one face: arrays for a Joint or a Curve."""

    def __init__(self, n, spline, side, q):
        lo, hi = np.array([(k[0], k[-1]) for k in spline.knots]).T
        self.n, self.spline, self.curve, self.lo, self.hi = n, spline, side.curve, lo, hi
        self.uv, self.d_uv, self.el = np.clip(side.uv, lo, hi), side.d_uv, side.element
        self.r, self.d_r = _tangent(spline, self.uv, self.d_uv, q.tangents, q.d_tangents)


def _turns_back(lines):
    """Whether of some curves, given by points and unit tangents, two meet at an end, go on smoothly and have opposite directions."""
    for i, (X, t) in enumerate(lines):
        for Y, s in lines[:i]:
            for a, b in ((0, 1), (-1, -2)):
                for c, d in ((0, 1), (-1, -2)):
                    step = np.linalg.norm(X[a] - X[b % len(X)]) + np.linalg.norm(Y[c] - Y[d % len(Y)])
                    if np.linalg.norm(X[a] - Y[c]) < step and t[a] @ s[c] < -0.87 and (a == c):       # both start or both end where they meet
                        return True
    return False


def _inside(loops, uv):
    """Whether places are inside an outline given by closed polygons."""
    r = np.zeros(len(uv), bool)
    for P in loops:
        a, b = P, np.roll(P, -1, 0)
        up = (a[:, 1] > uv[:, 1:2]) != (b[:, 1] > uv[:, 1:2])
        with np.errstate(divide="ignore", invalid="ignore"):
            x = a[:, 0] + (uv[:, 1:2] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        r ^= np.sum(up & (uv[:, :1] < x), 1) % 2 == 1
    return r


def _polygons(spline):
    """The outline as closed polygons, one per loop, and its curves with their points."""
    f, loops = np.linspace(0, 1, 201), {}
    for o in spline.outline:
        if not o.slit:
            X = o.point_at(f)[0]
            loops.setdefault(o.loop, []).append((o, X, X[-2::-1] if o.reversed else X[1:]))
    r = []
    for rest in loops.values():
        rest = list(rest)
        l = [rest.pop(0)]
        while rest:                                             # end to start
            i = min(range(len(rest)), key=lambda i: np.linalg.norm((rest[i][1][-1] if rest[i][0].reversed else rest[i][1][0]) - l[-1][2][-1]))
            l.append(rest.pop(i))
        r.append(np.concatenate([q[2] for q in l]))
    return r, [q[:2] for l in loops.values() for q in l]


class _Outline:
    """Tells whether places (u, v) lie in the material of a trimmed face; the polygons are made when they are needed."""

    def __init__(self, spline):
        self.spline, self.loops = spline, None

    def __call__(self, uv):
        if self.loops is None:
            self.loops = _polygons(self.spline)[0]
        size = np.array([np.ptp(k) for k in self.spline.knots])  # an arc bulges out of its polygon by 3e-5 of its radius
        return np.any([_inside(self.loops, uv + 1e-4 * size * np.array(s)) for s in ((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1))], 0)


def _near(polygons, uv, size):
    """Whether places are inside an outline or on it."""
    return np.any([_inside(polygons[0], uv + 1e-6 * size * np.array(s)) for s in ((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))], 0)


def _changes(test, f, now):
    """Fractions at which the result of a test changes, by bisection between samples."""
    r = []
    for i in np.flatnonzero(now[1:] != now[:-1]):
        a, b = f[i], f[i + 1]
        for _ in range(45):
            h = (a + b) / 2
            a, b = (h, b) if test(np.array([h]))[0] == now[i] else (a, h)
        r.append(b)
    return r


def _foot(spline, surface, X, d_X):
    """Closest points of a face and the distances along its normal, with derivatives for points that move."""
    uv = surface.project(X)[0]
    Y, dY = spline.evaluate(uv, 2, True)
    A, H, r, dr = Y[:, 1:3], Y[:, [[3, 4], [4, 5]]], Y[:, 0] - X, dY[:, 0] - d_X
    h = np.einsum("mak,mbk->mab", A, A) + np.einsum("mabk,mk->mab", H, r)
    n = np.cross(A[:, 0], A[:, 1])
    n /= np.linalg.norm(n, axis=1)[:, None]
    return uv, -np.sum(r * n, 1), -np.linalg.solve(h, np.einsum("mkp,mak->map", dr, A) + np.einsum("mk,makp->map", r, dY[:, 1:3])), -np.einsum("mkp,mk->mp", dr, n)


def _creases(spline, patch, grid, n):
    """Joints of a patch with itself along the knot lines where the functions have no continuous slope. They hold the angle and end at the outline, with which the ends move."""
    joints, loops, names = [], None, spline.names
    for k, (U, p) in enumerate(((patch.U, patch.p), (patch.V, patch.q))):
        x, m = np.unique(U[p + 1:-p - 1], return_counts=True)
        for c in x[m >= p]:
            K = grid[1 - k]
            ends = [(a, np.zeros(len(names))) for a in K]
            if not spline.whole:
                loops = loops or _polygons(spline)
                f = np.linspace(0, 1, 201)
                for o, X in loops[1]:
                    g = X[:, k] - c
                    if np.abs(g).max() < 1e-9 * np.ptp(U):
                        continue                            # the outline runs along the line
                    for i in np.flatnonzero((g[:-1] < 0) != (g[1:] < 0)):
                        a, b, ga = f[i], f[i + 1], g[i]
                        for _ in range(60):
                            h = (a + b) / 2
                            gh = o.point_at([h])[0][0, k] - c
                            a, b, ga = (h, b, gh) if (gh < 0) == (ga < 0) else (a, h, ga)
                        X0, T, V = (z[0] for z in o.point_at([(a + b) / 2]))
                        ends.append((X0[1 - k], V[1 - k] - T[1 - k] * V[k] / T[k] if abs(T[k]) > 1e-9 * np.ptp(U) else np.zeros(len(names))))
            ends.sort(key=lambda e: e[0])
            t = np.array([e[0] for e in ends])
            d = np.array([e[1] for e in ends]).reshape(len(t), -1)
            use = np.diff(t) > 1e-9 * np.ptp(K)
            mid = (t[1:] + t[:-1]) / 2
            if not spline.whole:
                e = 1e-4 * np.ptp(U)
                for s in (-e, e):
                    P = np.full((len(mid), 2), c + s)
                    P[:, 1 - k] = mid
                    use &= _inside(loops[0], P)
            i = np.flatnonzero(use)
            if not len(i):
                continue
            y, w = np.polynomial.legendre.leggauss(max(patch.p, patch.q) + 1)
            y, w, z = np.tile((y + 1) / 2, len(i)), np.tile(w / 2, len(i)), np.repeat(i, len(y))
            uv, duv, r, el = np.full((len(y), 2), c), np.zeros((len(y), 2, len(names))), np.zeros((len(y), 2)), np.zeros((2, len(y), 2), int)
            uv[:, 1 - k], r[:, 1 - k] = t[z] + (t[z + 1] - t[z]) * y, 1.0
            duv[:, 1 - k] = d[z] * (1 - y)[:, None] + d[z + 1] * y[:, None]
            el[:, :, 1 - k] = np.clip(np.searchsorted(K, mid[z]) - 1, 0, len(K) - 2)
            el[1, :, k] = np.abs(grid[k] - c).argmin()
            el[0, :, k] = el[1, :, k] - 1
            joints.append(Joint((n, n), [uv, uv], [r, r], w * (t[z + 1] - t[z]), el, None, names, [duv, duv], None, w[:, None] * (d[z + 1] - d[z])))
    return joints


class CadStructure(Structure):
    r"""Structure whose shells are the faces of a structCAD shape. Made by :meth:`structiga.Structure.from_shape`.

    Parameters
    ----------
    shape : structcad.Shape
        Sheets that share their edges, see ``Shape.fragment``, or the faces of a solid.
    sections : Section or dict or callable
        One section for all faces. Laminates need a `direction` in space, since the parameters u of the faces run as the CAD model has them; or ``{tag: section}``, where the first tag of the dict that a face has counts; or a function ``rule(face)`` that returns the section. The values of the dict may be such
        functions as well.
    elements : int or tuple or dict or list, optional
        Number of elements in every span between the knots of a face: one number, or one for u and one for v; or a dict of these by tag; or the knot lines of all faces, as in the attribute
        `elements` of another structure. 8 by default.
    size : float, optional
        Largest side of the elements, instead of `elements`.
    degree : int, optional
        Degree of the functions, 3 by default. A face that is given with a higher degree keeps it.
    theory : str, optional
        ``"thin"`` or ``"shear"``, see :class:`structiga.Shell`.
    penalty : float, optional
        Factor of the joints and supports, see :class:`structiga.Structure`.
    hinges : optional
        Edges at which the faces are joined without holding the angle, given as in :meth:`edges_at`.
    coupling : str, optional
        ``"nitsche"``, the default, or ``"penalty"``, as for :class:`structiga.Structure`.

    Attributes
    ----------
    shape : structcad.Shape
        The shape.
    faces : list
        Its faces; the shell with the same number belongs to each.
    splines : list of structcad.splines.SplineFace
        The faces as spline surfaces.
    elements : list of tuple of numpy.ndarray
        Knot lines (u, v) of all faces.
    status : list
        For every face the elements that are outside (0), inside (1) or cut (2); None for whole faces.

    Raises
    ------
    ValueError
        If a face has no section, an option does not fit, or a face has a tip, as that of a cone, and the theory is ``"shear"``.

    See Also
    --------
    structiga.Structure : Joints, analyses and results.
    structiga.supports.condition : How cut elements are treated.

    Notes
    -----
    The quadrature of the trimmed faces and along the edges, with all derivatives, comes from structCAD. The points of whole elements are those of Gauss for the degree; elements cut by the outline have a rule
    of the total degree 4p - 2 inside the face. All faces at an edge are joined to the first one, so T-joints, crosses and kinks need no attention, and lines in the middle of a patch
    are the same as edges. Where a spline face has a knot of so high multiplicity that the slope may jump, a joint of the face with itself holds the angle.

    The gradients contain the motion of the outlines in the (u, v) plane and of the joints, supports and loads over the faces. They belong to the parameters of the model of the shape.

    A pole, where a side of the patch is one point, has one displacement and, with transverse shear, one director, see :meth:`structiga.Shell.pole`.
    """

    def __init__(self, shape, sections, elements=None, size=None, degree=3, theory="thin", penalty=None, hinges=(), coupling=None):
        from structcad.splines import splines
        self.coupling = coupling
        self.shape, self.faces, self.splines = shape, list(shape.faces), splines(shape)
        if not self.faces:
            raise ValueError("the shape has no faces")
        if elements is not None and size is not None:
            raise ValueError("give the number of elements or their size, not both")
        if size is not None and not size > 0:
            raise ValueError(f"size {size} of the elements: it must be positive")
        for n in elements.values() if isinstance(elements, dict) else () if elements is None or isinstance(elements, list) else [elements]:
            if any(isinstance(k, str) or k != int(k) or k < 1 for k in np.atleast_1d(np.asarray(n, object))):
                raise ValueError(f"elements {n!r}: a whole number of elements in every span is needed, or one for u and one for v; the largest side of the elements is size=")
        if not isinstance(sections, (Section, dict)) and not callable(sections):
            raise TypeError(f"sections {sections!r}: a section, as from isotropic or Laminate, or {{tag: section}} is needed")
        if isinstance(elements, list) and len(elements) != len(self.faces):
            raise ValueError(f"knot lines for {len(elements)} faces, the shape has {len(self.faces)}")
        patches, chosen = [], []
        for i, (f, s) in enumerate(zip(self.faces, self.splines)):
            p, q = (max(int(degree), k) for k in s.degrees)
            if size is not None:
                g = _grid(s, size)
            elif isinstance(elements, list):
                g = tuple(np.asarray(x, float) for x in elements[i])
            else:
                g = s.grid(self._pick(elements, f, "number of elements") if isinstance(elements, dict) else 8 if elements is None else elements)
            new = [x[np.abs(x[:, None] - np.unique(k)).min(1) > 1e-10 * np.ptp(k)] for x, k in zip(g, s.knots)]
            patches.append(Patch.from_spline(s).refine((p, q), knots=new))
            section = self._pick(sections, f, "section") if isinstance(sections, dict) else sections
            chosen.append(section if isinstance(section, Section) else section(f))
            self._same_design(getattr(chosen[-1], "_made", None), f"a number in the section of face {f.index}")
        if shape.solids:
            wall = 2 * abs(float(shape.volume)) / float(shape.area)                     # mean thickness of a plate
            thick = [float(p.h) for s in chosen for p in getattr(s, "plies", ()) if not hasattr(p.h, "_slope")]
            if thick and wall < 5 * max(thick):
                warnings.warn(f"the shape is a solid about {wall:.3g} thick, and its {len(self.faces)} outer faces become shells, as those of a hollow box. For a plate or a bracket take its mid-surface: structcad.structural.midsurface(solid)", stacklevel=3)
        for f, p, s in zip(self.faces, patches, chosen):
            if s.direction is None and _directed(s):
                a = p.functions([np.mean(p.U[[0, -1]]), np.mean(p.V[[0, -1]])])[1] @ p.P.reshape(-1, 3)
                warnings.warn(f"the section of face {f.index} depends on the direction, but has none: its angle 0 follows the parameter u of the face, here ({', '.join(f'{x:.2g}' for x in np.ravel(a) / np.linalg.norm(a) + 0.0)}). "
                              "Give the section a direction in space, as in Laminate(plies, direction=(1, 0, 0))", stacklevel=3)
                break
        with unrecorded():
            self._build(patches, chosen, [theory] * len(patches), penalty, hinges)
        for c in {id(c): c for c in chosen}.values():           # a section that is not symmetric to the surface, on faces that look to different sides
            on = [i for i, x in enumerate(chosen) if x is c]
            C = None if self.shells[on[0]]._varies else np.asarray(c.C)
            if C is not None and np.abs(C[:3, 3:]).max() > 1e-9 * np.sqrt(np.abs(C[:3, :3]).max() * np.abs(C[3:, 3:]).max()):
                self._warn_against(on, "the plies and the offset of their section count along the normal, so they lie on the other side there. Give these faces a section of their own, with the plies in the other order and the other sign of the offset", 5)

    def _build(self, patches, sections, theories, penalty, hinges):
        """Shells, joints and poles on given meshes of the faces."""
        from structcad.splines import edge_quadrature
        self._hinges = hinges
        self.elements, self.status, shells, creases = [], [], [], []
        for i, (f, s, patch) in enumerate(zip(self.faces, self.splines, patches)):
            g = np.unique(patch.U), np.unique(patch.V)
            rule, outline, status = (None, None, None) if s.whole else _rule(s, g, patch, _bends(sections[i], patch))
            if outline is not None and len(patch.names) > len(s.names):         # the amplitudes of an imperfection do not move the outline
                outline = outline[0], np.hstack([outline[1], np.zeros((len(outline[0]), len(patch.names) - len(s.names)))])
            shells.append(_Part(patch, sections[i], rule, theories[i], outline))
            if not s.whole:
                shells[-1]._spline, shells[-1]._lines, shells[-1]._inside = s, g, _Outline(s)
            self.elements.append(g)
            self.status.append(status)
            creases += _creases(s, patch, g, i)
            for e in s.poles:
                try:
                    shells[-1].pole(e)
                except ValueError as x:
                    raise ValueError(f"face {f.index}: {x}. Use the thin theory, or split the face around the pole") from None
        super().__init__(shells, "none", penalty, coupling=self.coupling)
        n = _along(shells)
        number = {f.index: i for i, f in enumerate(self.faces)}
        self._edges = {}
        for q in edge_quadrature(self.splines, n, self.elements):
            sides = []
            for c in q.sides:
                i = number[c.curve.spline.face.index]
                if not any(o.n == i and np.abs(o.uv - c.uv).max() < 1e-9 for o in sides):    # a face on both sides of the edge is one piece
                    sides.append(_Side(i, self.splines[i], c, q))
            self._edges[q.edge.index] = q, sides
        free = {e.index for e in self.edges_at(hinges)} if hinges or callable(hinges) else set()
        for i, (q, sides) in self._edges.items():
            if len(sides) > 1:
                self.add_joint(Joint([s.n for s in sides], [s.uv for s in sides], [s.r for s in sides], q.weights, [s.el for s in sides], None, self.splines[0].names,
                                     [s.d_uv for s in sides], [s.d_r for s in sides], q.d_weights), rotation=i not in free)
        for j in creases:
            self.add_joint(j, displacement=False)

    @staticmethod
    def _pick(table, face, what):
        for t, v in table.items():
            if t in face.tags:
                return v
        raise ValueError(f"face {face.index} with the tags {sorted(face.tags)} has no {what}: the dict has {list(table)}")

    # -- selection
    def shells_at(self, where):
        """Numbers of the shells of some faces.

        Parameters
        ----------
        where : str, callable, structcad.api.Face or list
            Tag, or a function ``rule(face) -> bool``, or a face, or a list of these.

        Returns
        -------
        list of int
            Numbers in increasing order.

        Raises
        ------
        ValueError
            If there is no such face.
        """
        if isinstance(where, (list, set)):
            return sorted({i for w in where for i in self.shells_at(w)})
        r = [i for i, f in enumerate(self.faces) if (where in f.tags if isinstance(where, str) else where(f) if callable(where) else f == where)]
        if not r:
            raise ValueError(f"no face for {where!r}: the faces have the tags {sorted({t for f in self.faces for t in f.tags})}")
        return r

    def _tagged(self, tag):
        return self.shells_at(tag)

    def edges_at(self, where):
        """Edges of the shape.

        Parameters
        ----------
        where : str, tuple, callable, structcad.api.Edge or list
            Tag of edges; or a tuple of tags: the edges at which faces or edges with all of these tags meet; or a function ``rule(edge) -> bool``; or an edge; or a list of these.

        Returns
        -------
        list of structcad.api.Edge
            In the order of their numbers.

        Raises
        ------
        ValueError
            If there is no such edge.
        """
        if isinstance(where, (list, set)):
            r = {e.index: e for w in where for e in self.edges_at(w)}
            return [r[i] for i in sorted(r)]
        r = []
        for q, sides in self._edges.values():
            e = q.edge
            if isinstance(where, tuple):
                ok = all(t in e.tags or any(t in self.faces[s.n].tags for s in sides) for t in where)
            else:
                ok = where in e.tags if isinstance(where, str) else where(e) if callable(where) else e == where
            if ok:
                r.append(e)
        if not r:
            mid = np.array([[float(getattr(c, "value", c)) for c in q.edge.midpoint] for q, _ in self._edges.values()])
            box = " and ".join("(" + ", ".join(f"{c:.4g}" for c in x + 0.0) + ")" for x in (mid.min(0), mid.max(0)))
            raise ValueError(f"no edge for {'the rule' if callable(where) else repr(where)}: the midpoints of the {len(mid)} edges lie between {box}, and the edges have the tags {sorted({t for q, _ in self._edges.values() for t in q.edge.tags})}. Edges have the tags given in structCAD only: choose them by a rule, lambda e: abs(e.midpoint[0]) < 1e-9, or by a tuple of tags of faces, which means their common edges" + ("; the rims of cutouts are refined by the word 'holes'" if where in ("hole", "rim") else ""))
        return r

    def _vertex(self, where):
        """Place of a vertex, or of any other point of a face: a Curve of one point on the first face there."""
        x = np.array([float(getattr(c, "value", c)) for c in (where.point if hasattr(where, "point") else where)])
        best = np.inf
        for i, s in enumerate(self.splines):
            for o in s.outline:
                uv, _, d = o.point_at([0.0, 1.0])
                X = np.linalg.norm(self.shells[i].patch.evaluate(np.clip(uv, *np.array([(k[0], k[-1]) for k in s.knots]).T)) - x, axis=1)
                k = X.argmin()
                if X[k] < 1e-9 * (np.linalg.norm(x) + 1):
                    self._connected(x[None], np.array([i]))
                    return Curve(i, uv[[k]], names=s.names, d_uv=d[[k]])
                best = min(best, X[k])
        try:
            n, uv = self.locate(x)
        except ValueError as e:
            raise ValueError(f"no vertex at {tuple(x.tolist())}, the nearest one is {best:.3g} away, and {e}") from None
        self._connected(x[None], n)
        names, D = self._drift(where, int(n[0]), uv[0])
        return Curve(int(n[0]), uv, names=names, d_uv=D[None])

    def _given(self, place):
        from structcad._core import expr_gradient
        model, r = self.shape.model, super()._given(place)
        e = [k for k, x in enumerate(place) if type(x).__name__ == "Expr"]
        if e:
            d = np.reshape(expr_gradient(model._m, [place[k] for k in e])[1], (len(e), -1))
            for n, v in zip(model.names, d.T):
                if np.any(v):
                    r.setdefault(n, np.zeros(3))[e] += v
        return r

    def _rail(self, i, uv):
        known, key = self.__dict__.setdefault("_rails", {}), (i, *np.asarray(uv, float).tolist())
        if key not in known:                                    # a response in time asks for the same point again and again
            known[key] = self._rail_of(i, uv)
        return known[key]

    def _rail_of(self, i, uv):
        s, P = self.splines[i], self.shells[i].patch
        x, best = P.evaluate(uv[None])[0], (np.inf,)
        lo, hi = np.array([(k[0], k[-1]) for k in s.knots]).T
        far = lambda o, f: np.linalg.norm(P.evaluate(np.clip(o.point_at(f)[0], lo, hi)) - x, axis=1)
        for o in s.outline:
            f = np.linspace(0, 1, 65)
            r = far(o, f)
            for _ in range(8):                                  # ever finer around the closest sample
                k = int(r.argmin())
                if r[k] < best[0]:
                    best = r[k], o, f[k]
                f = np.linspace(f[max(k - 1, 0)], f[min(k + 1, len(f) - 1)], 33)
                r = far(o, f)
        if not best[0] < 1e-7 * np.linalg.norm(np.ptp(P.P.reshape(-1, 3), 0)):
            return None
        _, o, f = best
        _, t, d = o.point_at([f])[:3]
        return None if min(f, 1 - f) < 1e-7 else t[0], dict(zip(s.names, d[0].T))

    @staticmethod
    def _is_vertex(where):
        return type(where).__name__ == "Vertex" or (isinstance(where, tuple) and len(where) == 3 and not any(isinstance(w, str) for w in where))

    def _seat(self, place, shell):
        return self._vertex(place) if shell is None and (hasattr(place, "point") or np.size(place) == 3) else super()._seat(place, shell)

    def _curves_at(self, where, all_sides, force=None):
        """Edges as curves on all shells there; or on one: that which carries the force best in its plane, else the first."""
        for e in self.edges_at(where):
            q, sides = self._edges[e.index]
            if not all_sides and force is not None and len(sides) > 1:
                at = lambda s: np.stack([f.at(self.shells[s.n].patch, s.uv) for f in force], 1) if isinstance(force, list) else np.reshape(force, (1, 3))
                across = [np.round(np.mean(np.sum(_normals(self.shells[s.n].patch, s.uv) * at(s), 1)**2) / max(np.mean(np.sum(at(s)**2, 1)), 1e-300), 6) for s in sides]
                sides = [sides[int(np.argmin(across))]]
            for s in sides if all_sides else sides[:1]:
                yield Curve(s.n, s.uv, s.r, q.weights, s.el, s.spline.names, s.d_uv, s.d_r, q.d_weights)

    def _whole_sides(self, edges):
        """Sides of patches that are covered by the edges and keep their corners for all parameters: (shell, side)."""
        r, use = [], {e.index for e in edges}
        for i, s in enumerate(self.splines):
            for n in EDGES:
                k = 1 - "uv".index(n[0])
                on = [c for c in s.outline if c.side == n and c.edge.index in use]
                if on:
                    at = [c.point_at([0.0, 1.0]) for c in on]
                    L = sum(np.ptp(a[0][:, k]) for a in at)
                    ends = np.concatenate([a[0][:, k] for a in at])
                    d = np.concatenate([a[2][:, k] for a in at])[(ends == ends.min()) | (ends == ends.max())]
                    if L > (1 - 1e-9) * np.ptp(s.knots[k]) and not np.any(np.abs(d) > 1e-12 * np.ptp(s.knots[k])):
                        r.append((i, n))
        return r

    def _chosen(self, method, key, x):
        """Edges or faces in the place of a rule that chooses them."""
        if key not in ("where", "faces") or not (callable(x) or isinstance(x, list) and any(callable(y) for y in x)):
            return x
        faces = lambda: [self.faces[i] for i in self.shells_at(x)]
        if key == "faces" or method in ("add_surface_force", "add_pressure", "add_flow", "add_temperature", "add_foundation"):
            return faces()
        try:
            return self.edges_at(x)
        except ValueError:
            return faces()

    def _sense(self, i):
        """-1 for a face of a solid whose normal, which points out of the solid, is opposite to the normal X,u x X,v of its shell."""
        return 1.0 if getattr(self.faces[i], "_side", 1) > 0 else -1.0

    def _against(self, shells, cad=False):
        """Those of some shells whose normal is opposite to that of the first shell that they continue, and the others: shells that are connected by edges, directly or smoothly over others, or lie in one plane.

        The shared edge has the same tangent on both sides, so the normals fit together if one face lies to its left and the other one to its right. Where only two of the faces meet this decides
        for any angle, as at the edges of a box; of three or more, and over a face that is not one of `shells`, only those that continue each other smoothly are compared. With `cad` the normals are those of the faces, else those of the shells.
        """
        chosen, links = set(shells), {i: [] for i in range(len(self.shells))}
        self._tie_normals(links, chosen, cad, True)
        side = self._sides_of(shells, links)
        if len({g for g, _ in side.values()}) > 1:              # several groups: over other faces, and in one plane
            self._tie_normals(links, set(links), cad, False)
            self._tie_planes(links, shells, cad)
            side = self._sides_of(shells, links)
        return [i for i in shells if not side[i][1]], [i for i in shells if side[i][1]]

    def _tie_planes(self, links, shells, cad):
        """Note which shells in one plane have the same normal. The faces of a solid are left out if their normals point out of it: there both sides are right."""
        solid = {f.index for x in self.shape.solids for f in x.faces} if cad else ()
        found = []
        for i in shells:
            P = self.shells[i].patch
            if self.faces[i].index in solid:
                continue
            n, X = _normals(P, self.shells[i].points[0]), P.P.reshape(-1, 3)
            if np.abs(n - n[0]).max() < 1e-6 and np.abs((X - X[0]) @ n[0]).max() < 1e-6 * np.ptp(X, 0).max():
                found.append((i, n[0], X[0], np.ptp(X, 0).max()))
        if len(found) < 2:
            return
        at, N, X, size = (np.array(x) for x in zip(*found))
        for k in range(1, len(at)):
            c = N[:k] @ N[k]
            beside = np.flatnonzero((np.abs(c) > 1 - 1e-9) & (np.abs((X[:k] - X[k]) @ N[k]) < 1e-6 * np.maximum(size[:k], size[k])))
            if len(beside):                                     # one is enough, the others are linked to it
                i, j = int(at[k]), int(at[beside[0]])
                same = bool(c[beside[0]] > 0) ^ (cad and self._sense(i) != self._sense(j))
                links[i].append((j, same)), links[j].append((i, same))

    def _tie_normals(self, links, chosen, cad, corners):
        """Note for the shells that meet at edges whether their normals fit together. corners: also where two alone meet at an angle."""
        for _, sides in self._edges.values():
            at = [s for s in sides if s.n in chosen]
            if len({s.n for s in at}) < 2:
                continue
            e = [_ending(self.shells[s.n], s.uv, s.r) for s in at]
            n = [_normals(self.shells[s.n].patch, s.uv) for s in at] if len(at) > 2 or not corners else None
            for a in range(len(at)):
                for b in range(a):
                    if e[a] is None or e[b] is None or at[a].n == at[b].n:
                        continue
                    same = bool(np.mean(e[a]) * np.mean(e[b]) < 0)
                    if n is not None and np.mean(np.sum(n[a] * n[b], 1)) * (1 if same else -1) < 0.87:
                        continue
                    if cad:
                        same ^= self._sense(at[a].n) != self._sense(at[b].n)
                    links[at[a].n].append((at[b].n, same)), links[at[b].n].append((at[a].n, same))

    @staticmethod
    def _sides_of(shells, links):
        """For every shell the first one of its group, and whether the normal fits to that of the first."""
        side = {}
        for i in shells:
            if i in side:
                continue
            side[i], wait = (i, True), [i]
            while wait:
                a = wait.pop()
                for b, same in links[a]:
                    if b not in side:
                        side[b] = i, side[a][1] == same
                        wait.append(b)
        return {i: side[i] for i in shells}

    def _warn_against(self, shells, what, level, cad=False):
        turned, rest = self._against(shells, cad) if len(shells) > 1 else ([], shells)
        if turned:
            say = lambda l: ", ".join(str(self.faces[i].index) for i in l[:8]) + (", ..." if len(l) > 8 else "")
            warnings.warn(f"the normals of the faces {say(turned)} are opposite to those of the faces {say(rest)} with which they are connected or lie in one plane (numbers `index` of the faces of the shape): {what}", stacklevel=level)

    def _transferred(self, source, shells):
        if type(source).__name__ == "PressurePoints":
            self._warn_against(shells, "a transferred pressure acts along the normal of the shells, so on them it pushes against that on the others. Give them a call of their own with the other sign, shells=[...]", 5)

    def _toward(self, i, along):
        """+-1: whether the normal of a face points to the side of a vector."""
        v = np.asarray(along, float).ravel()
        if v.shape != (3,) or not np.linalg.norm(v) > 0:
            raise ValueError(f"along={along!r}: a vector (x, y, z) is needed")
        c = _normals(self.shells[i].patch, self.shells[i].points[0]) @ v / np.linalg.norm(v)
        if c.min() * c.max() <= 0:
            raise ValueError(f"along={tuple(map(float, v))}: the face {self.faces[i].index} has points on which its normal lies on one side of this vector and points on which it lies on the other. Leave `along` out there, and choose the sign of the pressure by the normal")
        return 1.0 if c[0] > 0 else -1.0

    def _same_design(self, at, what):
        """Refuse numbers of ``cad.value`` that were taken at other values of the parameters than those of the shape, as after ``Shape.rebuild``."""
        if at:
            now = self.shape.model.values
            for n, v in at.items():
                if n in now and abs(float(now[n]) - v) > 1e-9 * max(abs(v), abs(float(now[n]))):
                    raise ValueError(f"{what} was taken from an expression at {n} = {v:.6g}, but the shape has {n} = {float(now[n]):.6g}: it would stay that of the other design. After shape.rebuild(...) take the expressions "
                                     "in the model of the new shape, si.cad.value(shape.model, expression); a number that shall not change is float(...)")

    # -- supports
    @recorded
    def fix(self, where, directions="xyz", value=0.0, rotation=False, exact=True, penalty=None, hard=None):
        """Fix or prescribe displacements of edges, faces or a vertex.

        Parameters
        ----------
        where : str, tuple, callable, list or entity of structCAD
            Edges as in :meth:`edges_at`; or, if no edge has this tag, faces; or a vertex; or the position (x, y, z) of a vertex or any other point of a face, which stays there when the design changes, see :meth:`~structiga.Shell.locate`.
        directions : str or array_like, optional
            Any of the letters x, y, z; all by default. Or a vector: only the displacement along it. Or a direction of the shell itself: ``"normal"`` to the surface, for edges and flat faces; ``"across"`` the edge in the surface, or ``"along"`` the edge.
            These three need edges that cover a whole side of their face.
        value : float, optional
            Displacement in these directions, reached at the load factor 1. Zero by default. Along ``"normal"`` it is positive along X,u x X,v of the shell, which can point into a solid, along ``"along"`` with growing u or v of the face,
            and ``"across"`` is their product n x t: it points into the face at some edges and out of it at others. Faces that meet with opposite directions are refused.
        rotation : bool or str, optional
            Hold the rotation about the edge as well, False by default; ``"plane"`` for a plane of symmetry, see :meth:`structiga.Structure.add_support`.
        exact : bool, optional
            Hold the control points where the edges cover a whole side of a patch, True by default. Everywhere else, and with False, the edges are held by a penalty.
        penalty : float, optional
            Its factor. By default that of the structure.
        hard : bool, optional
            For ``theory="shear"``: True for a hard support, as in handbooks, False for a soft one, see :meth:`structiga.Shell.fix`. A hard support needs edges that cover a whole side of their face.

        Raises
        ------
        ValueError
            If nothing is found, or an option does not fit.

        See Also
        --------
        clamp, symmetry
        structiga.Structure.add_support : The penalty.
        """
        letters = isinstance(directions, str)
        word = letters and directions in WORDS
        if (word or hard is not None) and self._is_vertex(where):
            raise ValueError(f"a point has no edge: directions={directions!r} and hard={hard} belong to edges")
        if hard and rotation:
            raise ValueError("hard=True with a rotation that is held: a clamp and a plane of symmetry hold the director already")
        if self._is_vertex(where):
            self.add_support(self._vertex(where), directions, rotation, value, penalty)
            return
        try:
            edges = self.edges_at(where)
        except ValueError:
            try:
                faces = self.shells_at(where)
            except (ValueError, TypeError, AttributeError):
                faces = []
            if not faces:
                raise
            if not letters:
                raise ValueError("faces are fixed along x, y, z: use letters") from None
            if word and directions != "normal" or hard is not None:
                raise ValueError(f"a face is held along x, y, z or its 'normal', not with directions={directions!r}, hard={hard}") from None
            if word and value:
                self._one_way([(i, None) for i in faces], directions)
            for i in faces:
                if word:
                    self.shells[i]._along(None, directions, value)
                else:
                    self.shells[i].fix(np.arange(self.shells[i].patch.n), directions, value)
            return
        if word or hard:
            self._sides_only(edges, f"directions={directions!r}" if word else "hard=True", word)
        held = self._whole_sides(edges) if exact and letters and directions else []
        if word and value:
            self._one_way(held, directions)
        for i, n in held:
            self.shells[i].fix(n, directions, value, False if rotation and self.shells[i].theory == "shear" else hard)
        done = {(i, c.edge.index) for i, n in held for c in self.splines[i].outline if c.side == n}
        for e in edges:
            for c in self._curves_at(e, True):
                hold = (c.patch, e.index) not in done and len(directions) > 0
                if hold or rotation:
                    self.add_support(c, directions if hold else "", rotation, value if hold else 0.0, penalty)

    def _sides_only(self, edges, what, word=True):
        """The sides of patches that the edges cover, or a message with the first edge that covers none; word: with directions of the shell, which must be the same for all shells at an edge."""
        held = self._whole_sides(edges)
        done = {(i, c.edge.index) for i, n in held for c in self.splines[i].outline if c.side == n}
        for e in edges:
            sides = self._edges[e.index][1]
            mid = tuple(round(float(getattr(x, "value", x)), 6) for x in e.midpoint)
            if any((s.n, e.index) not in done for s in sides):
                raise ValueError(f"{what}: the edge {e.index} at {mid} is the rim of a cutout or does not cover a whole side of its face. Divide the face there with fragment, or hold the edge along x, y, z or a vector")
            n = [_normals(self.shells[s.n].patch, s.uv) for s in sides]
            if word and any(np.abs(np.abs(np.sum(n[0] * x, 1)) - 1).max() > 1e-6 for x in n[1:]):
                raise ValueError(f"{what}: at the edge {e.index} at {mid} shells of different directions meet, so it has no one normal: give x, y, z or a vector")
        return held

    def _one_way(self, held, word):
        """Refuse a displacement along `word` that would pull shells apart: at sides that meet in a point, or on flat faces of one plane, the directions of two shells are opposite."""
        r = []
        for i, n in held:
            P = self.shells[i].patch
            a = Along(self.shells[i], (n, word))
            r += [(i, x, q, n is None) for x, q in zip((P.evaluate(P.centers() if n is None else P._edge_points(n)))[[0, -1]], a.q[[0, -1]])]
        X, Q = np.array([x[1] for x in r]), np.array([x[2] for x in r])
        size = np.ptp(np.concatenate([s.patch.P.reshape(-1, 3) for s in self.shells]), 0).max()
        for k, (i, x, q, flat) in enumerate(r):
            away = np.abs((X - x) @ q) if flat else np.linalg.norm(X - x, axis=1)
            for j in np.flatnonzero((away < 1e-6 * size) & (Q @ q < -1 + 1e-6)):
                raise ValueError(f"fix(..., {word!r}) with a displacement: the shells {i} and {r[j][0]} meet and have opposite directions there, so they would be pulled apart. Give x, y, z or a vector, or the displacement for each edge with its own sign")

    @recorded
    def straight(self, where, directions):
        """Give all points of some edges the same displacement along some directions, see :meth:`structiga.Shell.straight`.

        Parameters
        ----------
        where : str, tuple, callable, list or structcad.api.Edge
            Edges as in :meth:`edges_at`. All of them together move as one, so that the parts of an edge that is divided by stiffeners stay in line; call this once for every edge that moves on its own.
        directions : str
            Any of the letters x, y, z.

        Raises
        ------
        ValueError
            If a direction does not exist, or an edge does not cover a whole side of its face.
        """
        if not isinstance(directions, str) or not directions or set(directions) - set("xyz"):
            raise ValueError(f"directions {directions!r}: use the letters x, y, z")
        self.constrain(_together(np.concatenate([self._first[i] + self.shells[i].patch.edge(n) for i, n in self._sides_only(self.edges_at(where), "straight", False)]), directions, self.n))

    @recorded
    def clamp(self, where, exact=True, penalty=None):
        """Hold the displacements of edges and the rotation about them.

        Parameters
        ----------
        where : str, tuple, callable, list or structcad.api.Edge
            Edges as in :meth:`edges_at`.
        exact, penalty : optional
            As in :meth:`fix`. The rotation is always held by a penalty.
        """
        self.fix(where, rotation=True, exact=exact, penalty=penalty)

    @recorded
    def symmetry(self, where, normal, penalty=None):
        """Edges on a plane of symmetry.

        Parameters
        ----------
        where : str, tuple, callable, list or structcad.api.Edge
            Edges as in :meth:`edges_at`, at which the surface meets the plane at a right angle.
        normal : str or array_like
            Normal of the plane: ``"x"``, ``"y"``, ``"z"`` or a vector.
        penalty : float, optional
            As in :meth:`fix`.

        Notes
        -----
        The displacement along the normal and the rotation about the edge are held.
        """
        self.fix(where, normal, rotation="plane", penalty=penalty)

    # -- loads
    @recorded
    def add_edge_force(self, where, force, follower=False, total=False):
        """Force along edges, of constant direction or turning with the shell.

        Parameters
        ----------
        where : str, tuple, callable, list or structcad.api.Edge
            Edges as in :meth:`edges_at`.
        force : array_like
            Force per reference length, shape (3,). Each of the three may be a function of the place, see :meth:`structiga.Shell.add_edge_force`.
        follower : bool, optional
            If True, the force turns with the shell, see :meth:`structiga.Shell.add_edge_force`. False by default.
        total : bool, optional
            If True, `force` is the resultant, spread evenly over the length of all these edges together. False by default.
        """
        f = _any_force(force)
        curves = list(self._curves_at(where, False, f))
        if isinstance(f, list) or total:
            self._spread(curves, f, follower, total)
            return
        for c in curves:
            self.add_curve_force(c, force, follower)

    @recorded
    def add_edge_moment(self, where, moment, about=None):
        """Moment about edges that turns with the shell, see ``Shell.add_edge_moment``.

        Parameters
        ----------
        where : str, tuple, callable, list or structcad.api.Edge
            Edges as in :meth:`edges_at`.
        moment : float
            Moment per reference length, right-handed about the direction of the edge in structCAD, or about the side of it that `about` names.
        about : array_like, optional
            Vector (x, y, z): a positive moment is right-handed about the edge in the direction that goes along this vector, however the edges were drawn.

        Raises
        ------
        ValueError
            If an edge turns so far that `about` does not name one direction of it.

        Warns
        -----
        UserWarning
            If edges that continue each other have opposite directions, so that their moments cancel, and `about` is not given.
        """
        curves, lines = list(self._curves_at(where, False)), []
        for c in curves:
            P = self.shells[c.patch].patch
            R, X = P.functions(c.uv), P.P.reshape(-1, 3)
            t = c.tangents[:, :1] * (R[1] @ X) + c.tangents[:, 1:] * (R[2] @ X)
            lines.append((R[0] @ X, t / np.linalg.norm(t, axis=1)[:, None]))
        sign = np.ones(len(curves))
        if about is not None:
            v = np.asarray(about, float).ravel()
            if v.shape != (3,) or not np.linalg.norm(v) > 0:
                raise ValueError(f"about={about!r}: a vector (x, y, z) is needed")
            for i, (_, t) in enumerate(lines):
                k = t @ v / np.linalg.norm(v)
                if k.min() * k.max() <= 0 or abs(k).min() < 1e-6:
                    raise ValueError(f"about={tuple(map(float, v))}: an edge turns against this vector, or lies across it. Leave `about` out there, and choose the sign of the moment by the direction of the edge")
                sign[i] = np.sign(k[0])
        elif _turns_back(lines):
            warnings.warn("edges that continue each other have opposite directions, so the moments on them cancel. Name the direction, add_edge_moment(edges, m, about=(0, 1, 0))", stacklevel=3)
        for c, k in zip(curves, sign):
            self.add_curve_moment(c, moment if k > 0 else -1.0 * moment)

    @recorded
    def add_point_force(self, where, force):
        """Force of constant direction at a vertex or another point.

        Parameters
        ----------
        where : structcad.api.Vertex or tuple
            Vertex, or the position (x, y, z) of a vertex or any other point of a face, which stays there when the design changes, see :meth:`~structiga.Shell.locate`.
        force : array_like
            Force, shape (3,).

        Raises
        ------
        ValueError
            If there is no surface at this place.
        """
        self.add_curve_force(self._vertex(where), force)

    @recorded
    def add_surface_force(self, where, force=None, follower=False):
        """Force on faces, of constant direction or turning with the shell.

        Parameters
        ----------
        where : str, callable, structcad.api.Face or list
            Faces as in :meth:`shells_at`.
        force : array_like
            Force per reference area, shape (3,). Each of the three may be a function of the place, see :meth:`structiga.Shell.add_edge_force`.
        follower : bool, optional
            If True, the force turns with the shell, see :meth:`structiga.Shell.add_edge_force`. False by default.

        Raises
        ------
        ValueError
            If the faces or the force are missing.
        """
        if force is None:
            raise ValueError(f"add_surface_force({where!r}): the faces come first and then the force per area, add_surface_force('skin', (0, 0, -90)). Faces are chosen by a tag or a rule, lambda f: True for all")
        for i in self.shells_at(where):
            self.shells[i].add_surface_force(force, follower)

    @recorded
    def add_pressure(self, where, pressure=None, follower=False, along=None):
        """Pressure on faces, positive along the normal of the face, ``shape.faces[i].normal``: out of a solid.

        Parameters
        ----------
        where : str, callable, structcad.api.Face or list
            Faces as in :meth:`shells_at`.
        pressure : float, Value, Field or callable
            Pressure, also as a function of the place, see :meth:`structiga.Shell.add_pressure`.
        follower : bool, optional
            Whether it acts on the deformed surface. False by default.
        along : array_like, optional
            Vector (x, y, z) that tells to which side a positive pressure pushes, whatever the normals of the faces are: ``(0, 0, -1)`` for snow on a roof. It still acts along the normal of every point.

        Raises
        ------
        ValueError
            If the faces or the pressure are missing, or a face turns so far that `along` does not name one side of it.

        Warns
        -----
        UserWarning
            If faces that are connected, also over smooth ones that are not chosen, or that lie in one plane have opposite normals, so that the pressure on one pushes against that on the other, and `along` is not given.

        See Also
        --------
        structiga.transfer.PressurePoints : Pressures that change over the surface, as of a liquid.
        """
        if pressure is None:
            raise ValueError(f"add_pressure({where!r}): the faces come first and then the pressure, add_pressure('skin', 1e3). Faces are chosen by a tag or a rule, lambda f: True for all; the pressure pushes along the normal of each face")
        shells = self.shells_at(where)
        if along is None:
            self._warn_against(shells, "the pressure on them pushes against that on the others. Give the side, add_pressure(faces, p, along=(0, 0, 1)), or these faces a call of their own with the other sign", 4, True)
        for i in shells:
            sign = self._sense(i) if along is None else self._toward(i, along)
            self.shells[i].add_pressure(pressure if sign > 0 else (lambda x, p=pressure: -p(x)) if callable(pressure) and not hasattr(pressure, "_slope") else -1.0 * pressure, follower)

    @recorded
    def add_flow(self, where, direction, slope, damping=0.0, static=False):
        """Pressure of a supersonic flow along faces, see :meth:`structiga.Shell.add_flow`.

        Parameters
        ----------
        where : str, callable, structcad.api.Face or list
            Faces as in :meth:`shells_at`.
        direction : array_like
            Direction of the flow in space, shape (3,).
        slope : float
            Pressure per slope.
        damping : float, optional
            Pressure per normal velocity, 0 by default.
        static : bool, optional
            Whether the slope of the undeformed surface causes pressure as well. False by default.
        """
        for i in self.shells_at(where):
            self.shells[i].add_flow(direction, slope, damping, static)

    @recorded
    def add_foundation(self, where, normal=None, tangential=0.0):
        """Elastic foundation below faces.

        Parameters
        ----------
        where : str, callable or list
            What chooses the faces, see :meth:`shells_at`.
        normal, tangential : float, Value, Field or callable
            Stiffness per area along the normal of the undeformed face and along the face, as in :meth:`structiga.Shell.add_foundation`. The side of the normal does not matter. 0 by default.

        Raises
        ------
        ValueError
            If no face is chosen, or a stiffness is negative or not finite.

        See Also
        --------
        structiga.Shell.add_foundation : The theory, the limits and an example.

        Examples
        --------
        ``panel.add_foundation("skin", 1e7)``, then ``panel.foundation_results(panel.static().d)``.
        """
        if normal is None:
            raise ValueError(f"add_foundation({where!r}): the faces come first and then the stiffness, add_foundation('skin', 1e7). Faces are chosen by a tag or a rule, lambda f: ...")
        for i in self.shells_at(where):
            self.shells[i].add_foundation(normal, tangential)

    @recorded
    def add_gravity(self, acceleration):
        """Weight of all faces.

        Parameters
        ----------
        acceleration : array_like
            Acceleration, shape (3,).
        """
        for s in self.shells:
            s.add_gravity(acceleration)

    @recorded
    def add_temperature(self, where, change=None, slope=0.0):
        """Change of the temperature of faces.

        Parameters
        ----------
        where : str, callable, structcad.api.Face or list
            Faces as in :meth:`shells_at`.
        change, slope : float or Value
            As in :meth:`structiga.Shell.add_temperature`.

        Raises
        ------
        ValueError
            If the faces or the temperature are missing.
        """
        if change is None:
            raise ValueError(f"add_temperature({where!r}): the faces come first and then the change of the temperature, add_temperature('skin', 50.0). Faces are chosen by a tag or a rule, lambda f: True for all")
        shells = self.shells_at(where)
        if slope != 0:
            self._warn_against(shells, "the slope of the temperature counts along the normal, so they bend to the other side. Give these faces a call of their own with the other sign of the slope", 4)
        for i in shells:
            self.shells[i].add_temperature(change, slope)

    # -- joints at a distance
    @recorded
    def tie(self, where, faces, rotation=True, penalty=None):
        r"""Join edges to faces that they do not touch, by rigid arms along the normals of the faces.

        Parameters
        ----------
        where : str, tuple, callable, list or structcad.api.Edge
            Edges as in :meth:`edges_at`, for example the lower edge of a blade that ends at the face of a skin.
        faces : str, callable, structcad.api.Face or list
            Faces as in :meth:`shells_at`, for example the skin, modelled at its middle.
        rotation : bool, optional
            Keep the angle between the shells, True by default.
        penalty : float, optional
            Factor of this joint. By default that of the structure.

        Raises
        ------
        ValueError
            If a part of an edge has no point of the faces below it, or the distance is not constant.

        Notes
        -----
        The arm belongs to the skin: :math:`x_b = x_a + e\, a_3` with the length e measured in the CAD, with its derivatives. An edge may lie over several faces.
        """
        from structcad.splines import edge_quadrature
        S, Q = {i: _Surface(self.shells[i].patch) for i in self.shells_at(faces)}, {}
        for e in self.edges_at(where):
            b = self._edges[e.index][1][0]
            space = self.shells[b.n].patch
            at = lambda f: b.curve.point_at(f)[0]
            foot = {i: (lambda f, s=s: s.project(space.evaluate(np.clip(at(f), b.lo, b.hi)))[0]) for i, s in S.items()}
            for i in S:
                Q.setdefault(i, _polygons(self.splines[i]))

            def under(i, h):                                    # the foot is inside the outline, and the edge is above it and not beside the patch
                uv, X = foot[i](h), space.evaluate(np.clip(at(h), b.lo, b.hi))
                r = X - self.shells[i].patch.evaluate(uv)
                n = _normals(self.shells[i].patch, uv)
                return _near(Q[i], uv, S[i].hi - S[i].lo) & (np.linalg.norm(r - np.sum(r * n, 1)[:, None] * n, axis=1) < 1e-6 * np.ptp(space.P.reshape(-1, 3), 0).max())
            f, cuts = np.linspace(0, 1, 65), [0.0, 1.0]
            for lines, place in [(self.elements[b.n], at)] + [(self.elements[i], foot[i]) for i in S]:
                uv = place(f)
                for k, g in enumerate(lines):
                    z = 1e-9 * np.ptp(g)
                    for c in g[(g > uv[:, k].min() + z) & (g < uv[:, k].max() - z)]:
                        cuts += _changes(lambda h: place(h)[:, k] > c, f, uv[:, k] > c)
            for i in S:
                cuts += _changes(lambda h: under(i, h), f, under(i, f))
            cuts = np.unique(cuts)
            cuts = cuts[np.r_[True, np.diff(cuts) > 1e-9]]
            mid, owner = (cuts[1:] + cuts[:-1]) / 2, np.full(len(cuts) - 1, -1)
            for i in S:
                owner[(owner < 0) & under(i, mid)] = i
            if owner.min() < 0:
                raise ValueError(f"the edge {e.index} at {tuple(np.round(e.point_at(float(mid[owner.argmin()])), 6).tolist())} has no point of the faces {faces!r} below it")
            uv = at(cuts)                                       # further knot lines at the cuts make structCAD divide the edge there
            k = int(np.ptp(uv[:, 1]) > np.ptp(uv[:, 0]))
            g = list(self.elements[b.n])
            g[k] = np.r_[g[k], uv[1:-1, k]]
            g[k] = np.sort(g[k])[np.r_[True, np.diff(np.sort(g[k])) > 1e-9 * np.ptp(g[k])]]
            q = next(q for q in edge_quadrature([b.spline], _along([self.shells[i] for i in (b.n, *S)]), [g]) if q.edge.index == e.index)
            side = _Side(b.n, b.spline, q.sides[0], q)
            part = owner[np.clip(np.searchsorted(cuts, q.f) - 1, 0, len(owner) - 1)]
            for i in np.unique(part):
                m = part == i
                uv, arm, d_uv, d_arm = _foot(self.splines[i], S[i], q.points[m], q.d_points[m])
                L = np.ptp(q.points, 0).max()
                if np.ptp(arm) > 1e-7 * L or np.any(np.ptp(d_arm, 0) > 1e-6 * (1 + np.abs(d_arm).max(initial=0))):
                    raise ValueError(f"the edge {e.index} is {arm.min():.6g} to {arm.max():.6g} away from the face {self.faces[i].index}, now or for other values of the parameters: an arm has one length")
                r, d_r = _tangent(self.splines[i], uv, d_uv, q.tangents[m], q.d_tangents[m])
                el = [np.zeros((m.sum(), 2), int) for _ in range(2)]
                for j in np.unique(q.interval[m]):              # the points of one interval lie in one element
                    z = q.interval[m] == j
                    for x, n, y in zip(el, (b.n, i), (side.uv[m], uv)):
                        x[z] = [np.clip(np.searchsorted(g, c) - 1, 0, len(g) - 2) for g, c in zip(self.elements[n], y[z].mean(0))]
                self.add_joint(Joint((b.n, i), [side.uv[m], uv], [side.r[m], r], q.weights[m], el, (0.0, arm.mean()), b.spline.names, [side.d_uv[m], d_uv], [side.d_r[m], d_r], q.d_weights[m],
                                     [0 * d_arm[0], d_arm.mean(0)]), rotation=rotation, penalty=penalty)

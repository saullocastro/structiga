r"""How well the watched points of a contact resolve the zone where it touches: an estimate of the error, and the density of points that is enough.

Notes
-----
The forces of a contact act at points. If the zone is narrower than the distance of the points, only one row of them touches: the pressure acts beside its true place by up to half this distance, with a wrong direction on a round body, and the arms of
all forces are wrong. A body can even pass between the points for a while. Besides, the pressure factor k contains the bending of the piece of the shell between the points (:mod:`structiga.contact`). It is meant for wide zones; under a narrow one
the shell gives way too much, in a point contact by as much as the deflection itself. With a density m the pieces are m times smaller, so more points repair both.

**Estimate.** The last step is solved again from the same state before it with more points in the elements next to the contact: four times as many along a direction with less than five points across the zone, twice as many with more, and no more where
the zone reaches from edge to edge. This is repeated until the forces and displacements change by less than a quarter of the limit (2 % in equilibrium, 5 % for the force in a time step). The difference to the last of these states, for the force relative to the force and for the displacements relative to
the largest one, is the error; the larger one counts. Where five points or more lie across all zones, only the displacements count: next to the edge of a shell that lies on another one the pressure depends on k, but nothing else does. If more points give the same forces at the same displacements, nothing is solved. The rest of the mesh stays as it is, so the error of the shell itself is not contained. In time integration
only the last step is repeated, and the estimate belongs to the force in this step.

**Density.** The first of these states that differs from the last one by less than half the limit has the density that is enough. With ``density="auto"`` the whole path is solved again with it, in all elements that come close to the opponent on the
way. The densities change by factors: designs next to each other can get different ones, and results then jump by the error that is left. Give the density that was found, `density` of ``contact_results``, for differences or in an optimisation.
"""
import contextlib
import functools
import warnings

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

__all__ = []

STATIC, MOVING, ENOUGH, FINER = 0.02, 0.05, 5, 4                # errors that are reported, for equilibrium and for the force in a time step, points across a zone, factor of the points for the estimate
WHOLE = 10**6                                                   # points across a zone without ends
MOST = 400000                                                   # points of one contact


def spec(density):
    """Factors along u and v, and whether they are to be found."""
    if isinstance(density, str):
        if density != "auto":
            raise ValueError(f"density {density!r}: 'auto', or one or two positive whole numbers are needed")
        return (1, 1), True
    m = tuple(np.broadcast_to(density, 2).tolist())
    if min(m) < 1 or any(x != int(x) for x in m):
        raise ValueError(f"density {density}: 'auto', or one or two positive whole numbers are needed")
    return tuple(int(x) for x in m), False


def rule(s, m, elements=None):
    """Watched points of a shell, their weights in the (u, v) plane and the derivatives of these with respect to the parameters of the face: Gauss points of the elements, each divided into m[0] by m[1] parts, or cells where the shell is trimmed.
    elements: numbers of those that are divided, by default all."""
    P, (uv, w) = s.patch, s.points
    moves = s.outline is not None and len(s.outline[0]) > 0
    r = s.cells() if moves else (uv, w, np.zeros((len(w), 0)))
    if max(m) == 1 or not refinable(s):
        return r
    if moves:
        fine = s._cells(m)[:3]
        if elements is None:
            return fine
        fine = [x[np.isin(P.element_at(fine[0]), elements)] for x in fine]
    else:
        box = P.boxes if elements is None else P.boxes[list(elements)]
        g = []
        for p, k in zip((P.p, P.q), m):
            x, a = np.polynomial.legendre.leggauss(p + 1)
            g.append((((np.arange(k)[:, None] + (1 + x) / 2) / k).ravel(), np.tile(a / 2 / k, k)))
        x, a = np.stack(np.meshgrid(g[0][0], g[1][0], indexing="ij"), -1).reshape(-1, 2), np.outer(g[0][1], g[1][1]).ravel()
        size = box[:, 2:] - box[:, :2]
        fine = (box[:, None, :2] + size[:, None] * x).reshape(-1, 2), (size.prod(1)[:, None] * a).ravel(), np.zeros((len(box) * len(a), 0))
    if elements is None:
        return fine
    rest = ~np.isin(P.element_at(r[0]), elements)
    return tuple(np.concatenate([a[rest], b]) for a, b in zip(r, fine))


def parts(c, uv):
    """Into how many parts the element of each point is divided."""
    if max(c.density) == 1 or not refinable(c.model.shells[c.a]):
        return np.ones(len(uv))
    m = float(np.prod(c.density))
    return np.full(len(uv), m) if c.elements is None else np.where(np.isin(c.model.shells[c.a].patch.element_at(uv), c.elements), m, 1.0)


def refinable(s):
    """Points of a trimmed shell that were given without its face cannot be divided."""
    return not s.trimmed or (s.outline is not None and len(s.outline[0]) > 0 and getattr(s, "_spline", None) is not None)


class Levels:
    """A contact whose watched points can be exchanged. The classes give `_new(density, elements)`, the same contact with other points."""
    density, elements, auto = (1, 1), None, False

    def use(self, density, elements=None):
        """Take other watched points; those used before are kept, so that results of earlier analyses can be repeated."""
        now, new = self.level, (tuple(density), None if elements is None else tuple(elements))
        if new == now:
            return
        kept = self.__dict__.setdefault("_levels", {})
        mine = {k: x for k, x in self.__dict__.items() if k != "_levels"}
        kept[now] = mine
        if new not in kept:
            other = self._new(density, elements)
            kept[new] = {k: x for k, x in other.__dict__.items() if k != "_levels"}
            if kept[new].get("points") is other:
                kept[new]["points"] = self
            kept[new].update(auto=mine.get("auto", False), density=new[0], elements=new[1])
        self.__dict__ = {**kept[new], "_levels": kept, **{k: x for k, x in mine.items() if k in ("pose", "pose0", "placed", "wrench", "pull")}}
        if "pose" in mine:                                      # a rigid body stays where it is
            self._kept = {}

    @property
    def level(self):
        return tuple(self.density), self.elements

    def title(self):
        other = type(self.body).__name__ if self.body is not None else f"the shell {self.b}" if isinstance(self.b, (int, np.integer)) else f"the shell {self.b[0]}" if len(self.b) == 1 else f"the shells {', '.join(map(str, self.b))}"
        return f"the shell {self.a} and {'itself' if self.b is not None and self.b == [self.a] else other}"


@contextlib.contextmanager
def at(model, levels):
    """Do something with the watched points that an analysis had, in case that another one has changed them since."""
    old = [c.level for c in model._contacts]
    where = [(c, c.pose, c.pose0, c.placed) for c in model._slides() if c.body is not None and c.body.moves]
    if where:
        try:
            with _at(model, levels, old):
                yield
        finally:
            for c, *x in where:
                c._kept = {}
                c.pose, c.pose0, c.placed = x
        return
    with _at(model, levels, old):
        yield


@contextlib.contextmanager
def _at(model, levels, old):
    if len(old) != len(levels) or old == levels:
        yield
        return
    for c, x in zip(model._contacts, levels):
        c.use(*x)
    try:
        yield
    finally:
        for c, x in zip(model._contacts, old):
            c.use(*x)


def own_points(f):
    """For methods of analyses: work with the watched points of the analysis."""
    @functools.wraps(f)
    def call(self, *args, **kwargs):
        model = self.__dict__.get("model", self.__dict__.get("shell"))
        with at(model, self._levels):
            return f(self, *args, **kwargs)
    return call


def coarse(model, d):
    """Whether less than five points lie across a zone that carries something."""
    return any(min(z[0]) < ENOUGH for c in model._contacts for z in across(c, d) if z[1] > 0.02)


def pressed(model, d):
    """A number that is larger the more the contacts press: the energy, or if nothing touches the smallest gap with a minus."""
    r = sum(c.pressed(d) for c in model._contacts)
    return r if r > 0 else -min(float(np.min(c.gaps(d)[1], initial=np.inf)) for c in model._contacts)


def near(c, d, ring=True):
    """Elements in which the opponent may touch between the watched points, on request with their neighbours."""
    (uv, gap), s = c.gaps(d), c.model.shells[c.a]
    P, n = s.patch, len(s.patch.boxes)
    e, box, first = P.element_at(uv), P.boxes, c.model._first[c.a]
    X = P.P.reshape(-1, 3) + d[3 * first:3 * (first + P.n)].reshape(-1, 3)
    lo, hi = box[:, :2], box[:, 2:]
    corners = [P.evaluate(x, X) for x in (lo, np.stack([hi[:, 0], lo[:, 1]], 1), hi, np.stack([lo[:, 0], hi[:, 1]], 1))]
    m = np.ones((n, 2)) * c.density if c.elements is None else np.where(np.isin(np.arange(n), c.elements)[:, None], c.density, 1.0)
    side = [np.maximum(np.linalg.norm(corners[a] - corners[b], axis=1), np.linalg.norm(corners[f] - corners[g], axis=1)) for a, b, f, g in ((1, 0, 2, 3), (3, 0, 2, 1))]
    size = np.hypot(side[0] / (m[:, 0] * (P.p + 1)), side[1] / (m[:, 1] * (P.q + 1)))
    least = np.full(n, np.inf)
    np.minimum.at(least, e, gap)
    on = least < size
    if not ring or not on.any():
        return np.flatnonzero(on)
    tol, touch = 1e-9 * (hi.max(0) - lo.min(0)), np.zeros(n, bool)
    for a, b in zip(lo[on], hi[on]):
        touch |= np.all((lo <= b + tol) & (hi >= a - tol), 1)
    return np.flatnonzero(touch)


def across(c, d):
    """For every zone that touches: numbers of points across it along u and v, its share of the force, and the point with the largest pressure."""
    r = c.results(d)
    on = np.flatnonzero(r["pressure"] > 0)
    if not len(on):
        return []
    P, uv = c.model.shells[c.a].patch, r["uv"][on]
    box = P.boxes[P.element_at(uv)]
    m = np.ones(len(on)) if c.elements is None else np.isin(P.element_at(uv), c.elements)
    k = np.where(np.asarray(m, bool)[:, None], c.density, 1) * (P.p + 1, P.q + 1)
    h = (box[:, 2:] - box[:, :2]) / k
    x = uv / np.maximum(h.max(0), 1e-300)
    label = connected_components(cKDTree(x).sparse_distance_matrix(cKDTree(x), 2.3), directed=False)[1]
    q, f = (r["pressure"] * r["area"])[on], []
    for i in range(label.max() + 1):
        z = np.flatnonzero(label == i)
        n = [np.unique(np.round(uv[z, 1 - j] / (P.V[-1] - P.V[0] if j == 0 else P.U[-1] - P.U[0]), 9), return_counts=True)[1].max() for j in (0, 1)]
        n = [WHOLE if v * h[z[0], j] > 0.98 * size else v for j, (v, size) in enumerate(zip(n, (P.U[-1] - P.U[0], P.V[-1] - P.V[0])))]       # no end that must be found
        f.append((tuple(int(v) for v in n), float(q[z].sum() / q.sum()), int(on[z[q[z].argmax()]])))
    return f


def _count(c, elements, m):
    P = c.model.shells[c.a].patch
    return len(elements) * int(np.prod(m)) * (P.p + 1) * (P.q + 1)


def _finer(c, d, ring):
    """The next density for a state, and the elements for it; None if there is nothing to refine, False if the points would be too many."""
    if not refinable(c.model.shells[c.a]):
        return None
    e = near(c, d, ring)
    if not len(e):
        return None
    zones = [z[0] for z in across(c, d) if z[1] > 0.02]
    least = [min((z[j] for z in zones), default=0) for j in (0, 1)]
    if not zones and not ring:                                  # it may still touch between the finer points, next to the one with the smallest gap
        uv, gap = c.gaps(d)
        e = np.unique(c.model.shells[c.a].patch.element_at(uv[[gap.argmin()]]))
    for more in (FINER, 2):
        m = tuple(x * (1 if k == WHOLE else 2 if k >= ENOUGH else more) for x, k in zip(c.density, least))
        if m == c.density:
            return None
        if _count(c, e, m) <= MOST:
            return m, e
    return False


def _found(model, d):
    r = []
    for c in model._contacts:
        q = c.results(d)
        r.append((q["force"], float(q["pressure"] @ q["area"])))
    return r


def estimate(model, d, solve, limit):
    """Errors of the forces and displacements of a state by the watched points.

    Parameters
    ----------
    model : Shell or Structure
        The model, whose contacts are in the state before the step.
    d : numpy.ndarray
        Displacements at the end of the step.
    solve : callable
        Function that gives the displacements for the finer points now used by the contacts, from others next to them, or None if they are not found.
    limit : float
        Error that is too large.

    Returns
    -------
    list of dict
        For every contact ``error``, ``enough`` (density), ``elements`` near the contact, and the place ``uv`` and ``x``.
    """
    cs, n3 = model._contacts, 3 * model._first[-1]
    before, memory = [c.level for c in cs], [c.memory() for c in cs]
    zones = [[min(z[0]) for z in across(c, d) if z[1] > 0.02] for c in cs]
    wide = [len(z) > 0 and min(z) >= ENOUGH for z in zones]      # enough points: next to an edge the force still depends on k, which the displacements do not feel
    states, levels, first = [(d, _found(model, d))], [[c.density for c in cs]], np.zeros(len(cs))

    def differ(i, j):
        """Errors of the state i, if j is right."""
        (a, p), (b, q) = states[i], states[j]
        total = max(max(x[1] for x in p), max(x[1] for x in q), 1e-300)
        moved = np.abs((a - b)[:n3]).max() / max(np.abs(b[:n3]).max(), 1e-300)
        r = []
        for k, (x, y) in enumerate(zip(p, q)):
            size, f = max(x[1], y[1]), np.linalg.norm(x[0] - y[0])
            r.append(f / total if size < 1e-3 * total else max(0.0 if wide[k] else f / size, moved if first[k] > 0.1 * first.max() else 0.0))        # one that carries next to nothing is measured by the others
        return np.array(r)
    r = [dict(error=0.0, enough=c.density, elements=None, uv=None, x=None) for c in cs]
    try:
        for turn in range(4):
            forces, new = [], False
            for c in cs:
                forces.append(np.zeros(model.n))
                if turn == 0:
                    c.points.add_force(d, forces[-1])
            now = states[-1][0]
            for k, c in enumerate(cs):
                x = _finer(c, now, turn == 0 and max(c.density) == 1)
                if not x:
                    if x is False and turn == 0:
                        first[k] = np.nan
                    continue
                if turn == 0:
                    r[k]["elements"] = x[1]
                c.use(*x)
                c.recall(*memory[k])
                new = True
                if turn == 0:
                    f = np.zeros(model.n)
                    c.points.add_force(d, f)
                    size = max(np.abs(forces[k]).max(), np.abs(f).max())
                    first[k] = np.abs(f - forces[k])[:n3].max() / size if size > 0 else 0.0
            if turn == 0:
                unknown, first = np.isnan(first), np.nan_to_num(first)
            if not new:
                break
            silent = turn == 0 and not any(x[1] > 0 for x in _found(model, d) + states[0][1])        # nothing touches yet, perhaps between finer points
            if turn == 0 and first.max() < limit / 10 and not silent:
                for q, x, u in zip(r, first, unknown):
                    q["error"] = np.nan if u else float(x)
                return r
            x = now if silent else solve(now)
            lost = x is None                                    # no better state: the forces at the last one
            states.append((now if lost else x, _found(model, now if lost else x)))
            levels.append([c.density for c in cs])
            if lost or not silent and differ(-2, -1).max() < limit / 4:
                break
        last = len(states) - 1
        error = differ(0, last)
        for k, (c, q) in enumerate(zip(cs, r)):
            q["error"] = np.nan if unknown[k] else float(error[k])
            q["enough"] = next(levels[i][k] for i in range(last + 1) if differ(i, last)[k] < limit / 2)
            p = c.results(states[-1][0])
            i = int((p["pressure"] * p["area"]).argmax())
            q.update(uv=tuple(p["uv"][i].tolist()), x=p["x"][i])
        return r
    finally:
        for c, b, m in zip(cs, before, memory):
            c.use(*b)
            c.recall(*m)


def worst(lists, limit):
    """The largest error of every contact over several states."""
    r = []
    for q in zip(*lists):
        b = dict(max(q, key=lambda x: np.nan_to_num(x["error"], nan=1e300)))
        m = [x["enough"] for x in q if x["error"] > limit] or [b["enough"]]
        b["enough"] = tuple(max(x[j] for x in m) for j in (0, 1))
        r.append(b)
    return r


def refine(model, errors, states, limit):
    """Take more points where the contacts with an automatic density need them, in all elements that come close to the opponent in the given states. Returns whether something was changed."""
    todo = [k for k, (c, q) in enumerate(zip(model._contacts, errors)) if c.auto and q["error"] > limit and q["elements"] is not None]
    e = {k: errors[k]["elements"] for k in todo}
    for d in states if todo else ():
        for k in todo:
            e[k] = np.union1d(e[k], near(model._contacts[k], d))
    done = False
    for k in todo:
        c, m = model._contacts[k], errors[k]["enough"]
        while _count(c, e[k], m) > 4 * MOST:                    # a long way with a narrow zone: what is possible, and the warning stays
            m = tuple(max(x // 2, 1) for x in m)
        if max(m) > 1 and (m, tuple(e[k])) != c.level:
            c.use(m, e[k])
            done = True
    return done


def tell(model, errors, limit, stacklevel=4):
    """Warn of contacts whose points are too far apart."""
    for c, q in zip(model._contacts, errors):
        if q["error"] <= limit:
            continue
        place = "" if q["uv"] is None else f" near (u, v) = ({q['uv'][0]:.4g}, {q['uv'][1]:.4g}), at {np.round(q['x'], 6).tolist()},"
        if np.isnan(q["error"]):
            warnings.warn(f"the contact between {c.title()}: too many watched points are needed to estimate the error of its forces, at the density {c.density}. Use smaller elements there", RuntimeWarning, stacklevel=stacklevel)
            continue
        warnings.warn(f"the contact between {c.title()}{place} is too narrow for the distance of the watched points: an estimated error of {100 * q['error']:.2g} % of its force or of the displacements. density={q['enough']} in add_contact is enough, or density='auto'", RuntimeWarning, stacklevel=stacklevel)


def state_errors(model, d, load=1.0):
    """The estimate for a static state under the loads of the model times a factor."""
    from .quasistatic import Quasistatic
    for c in model._slides():
        c.accept(d, 0 * c.slip0)
    keep = {}
    try:
        return estimate(model, d, lambda x: Quasistatic._equilibrium(model, x, load, keep), STATIC)
    finally:
        for c in model._slides():
            c.release()

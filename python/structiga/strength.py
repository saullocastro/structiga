r"""Strength of laminates and metals: failure criteria, reserve factors and first ply failure, with gradients.

Every criterion is written as an index that is proportional to the stresses, with failure at 1. So its inverse is the reserve factor, the factor by which the stresses can grow, and an index of 0.5 leaves a factor of 2 for every criterion. The criteria are measures: they
work wherever a measure of :mod:`structiga.measures` does, at points or as a smooth maximum, for laminates that are constant or vary, in both theories.
"""
import numpy as np
from scipy.spatial import cKDTree

from . import gradients as gr
from .checks import look
from .fields import _Place
from .measures import FailureIndex, von_mises

__all__ = ["Criterion", "tsai_wu", "tsai_hill", "hashin", "max_stress", "max_strain", "von_mises", "Strength", "ReserveWithFixed", "FirstFailure"]

KEYS = ("Xt", "Xc", "Yt", "Yc", "S12", "S13", "S23")
STRAINS = ("e1t", "e1c", "e2t", "e2c", "g12", "g13", "g23")
FAILS = ("fibre tension", "fibre compression", "matrix tension", "matrix compression", "shear 12", "shear 13", "shear 23")


class Criterion(FailureIndex):
    """Failure criterion with one or several modes. Made by :func:`tsai_hill`, :func:`hashin`, :func:`max_stress` and :func:`max_strain`.

    Parameters
    ----------
    kind : str
        Name of the criterion.
    strengths : dict or sequence, optional
        As in :class:`structiga.measures.FailureIndex`.
    **options
        Options of the criterion.

    Attributes
    ----------
    modes : tuple of str
        Names of the modes, in the order of the last axis of the values.

    See Also
    --------
    structiga.measures.FailureIndex : The criterion of Tsai and Wu.
    """

    def __init__(self, kind, strengths=None, **options):
        self.name, self.strengths, self.options = kind, strengths, options
        self.modes = {"tsai_hill": ("",), "hashin": FAILS[:4]}.get(kind, FAILS)
        self._keys = STRAINS if kind == "max_strain" else KEYS
        self._need = {"tsai_hill": 5, "hashin": 5}.get(kind, 0)
        if isinstance(strengths, dict):
            self._check(strengths)
        elif strengths is not None:
            for s in strengths:
                self._check(s or {})

    def _check(self, s):
        if "limit" in s:
            if not s["limit"] > 0 or len(s) > 1:
                raise ValueError(f"strengths {s}: a positive limit alone stands for the equivalent stress of von Mises")
            return
        for k, v in s.items():
            if k not in self._keys:
                raise ValueError(f"unknown strength {k!r} for {self.name}: use {self._keys}")
            if not v > 0:
                raise ValueError(f"strength {k} = {v}: it must be positive")
        missing = [k for k in self._keys[:self._need] + (("S23",) if self.name == "hashin" else ()) if k not in s]
        if missing and s:
            raise ValueError(f"{self.name} needs the strengths {missing}, got {sorted(s)}" + (": S23 is the shear strength across the fibres, for the matrix in compression. If it was not measured, S23 = Yc / 2 makes the linear term of that mode vanish, "
                             "which leaves (sigma_2 / Yc)^2 + (tau_12 / S12)^2 = 1; or take tsai_wu() or max_stress(), which do without" if missing == ["S23"] else ""))
        if self.name == "tsai_hill" and s and not max(s["Yt"], s["Yc"]) < 2 * min(s["Xt"], s["Xc"]):
            raise ValueError(f"tsai_hill with the strengths {s}: across the fibres they must be below twice those along the fibres, or the criterion has no closed surface")

    def _prepare(self, s, plies, thin):
        use = self._used(s)
        for k in use:
            self._check(s[k])
        a = {n: np.repeat([s[k].get(n, np.inf) for k in use], 3) for n in self._keys + ("limit",)}
        self._metal = np.isfinite(a["limit"])
        self._s = [np.where(self._metal, 1.0, a[n]) for n in self._keys]       # of metals: any numbers, their indices are replaced
        self._limit = a["limit"]
        if self.name == "max_strain":
            S = []
            for k in use:
                p, c = plies[k], np.zeros((5, 5))
                if p._material:
                    raise ValueError("max_strain: the strains of a ply whose constants are design parameters have no gradients here, use max_stress")
                c[:3, :3] = np.linalg.inv(p._Q())
                c[3, 3], c[4, 4] = 1 / p.G13, 1 / p.G23
                S.append(c)
            self._S = np.repeat(S, 3, 0)
        return use

    def _value(self, x):
        """Indices (m, places, modes) and the way back: factors of them -> factors of the stresses."""
        if self.name == "max_strain":
            v, back = self._each(np.einsum("lij,mlj->mli", self._S, x))
            pull = lambda k: np.einsum("lij,mli->mlj", self._S, back(k))
        else:
            v, pull = {"tsai_hill": self._hill, "hashin": self._hashin}.get(self.name, self._each)(x)
        on = np.flatnonzero(self._metal)
        if not len(on):
            return v, pull
        y, L = x[:, on], self._limit[on]
        F = np.diag([1.0, 1, 3, 3, 3])
        F[0, 1] = F[1, 0] = -0.5
        r = np.sqrt(np.einsum("mli,ij,mlj->ml", y, F, y))
        v[:, on] = 0
        v[:, on, 0] = r / L

        def both(k):
            g = pull(k)
            g[:, on] = (k[:, on, 0] / np.where(r > 0, r * L, np.inf))[..., None] * (y @ F)
            return g
        return v, both

    def _each(self, x):
        Xt, Xc, Yt, Yc, S, S13, S23 = self._s
        a, b, t, p, q = np.moveaxis(x, -1, 0)
        v = np.stack([np.maximum(a, 0) / Xt, np.maximum(-a, 0) / Xc, np.maximum(b, 0) / Yt, np.maximum(-b, 0) / Yc, np.abs(t) / S, np.abs(p) / S13, np.abs(q) / S23], -1)

        def pull(k):
            return np.stack([np.where(a > 0, k[..., 0] / Xt, -k[..., 1] / Xc), np.where(b > 0, k[..., 2] / Yt, -k[..., 3] / Yc)] + [k[..., i] * np.sign(y) / s for i, y, s in ((4, t, S), (5, p, S13), (6, q, S23))], -1)
        return v, pull

    def _hill(self, x):
        Xt, Xc, Yt, Yc, S, S13, S23 = self._s
        a, b = x[..., 0], x[..., 1]
        F = np.zeros(x.shape)
        F[..., 0], F[..., 1], F[..., 2:] = np.where(a >= 0, Xt, Xc)**-2.0, np.where(b >= 0, Yt, Yc)**-2.0, np.stack([S, S13, S23], -1)**-2.0
        r = np.sqrt(np.sum(F * x * x, -1) - F[..., 0] * a * b)

        def pull(k):
            g = F * x
            g[..., 0] -= F[..., 0] * b / 2
            g[..., 1] -= F[..., 0] * a / 2
            return (k[..., 0] / np.where(r > 0, r, np.inf))[..., None] * g
        return r[..., None], pull

    def _hashin(self, x):
        Xt, Xc, Yt, Yc, S, S13, T = self._s
        a, b, t = x[..., 0], x[..., 1], x[..., 2]
        p, q = (x[..., 3], x[..., 4]) if self.options["transverse"] else (0 * t, 0 * t)
        c, on, off = self.options["shear"], a > 0, b > 0
        shear = (t * t + p * p) / S**2
        A = np.sqrt((a / Xt)**2 + c * shear) * on
        B = np.sqrt((b / Yt)**2 + shear + (q / T)**2) * off
        h = ((Yc / 2 / T)**2 - 1) * b / Yc / 2                  # half of the linear term
        R = np.sqrt(h * h + (b / 2 / T)**2 + shear + (q / T)**2)
        v = np.stack([A, np.maximum(-a, 0) / Xc, B, (h + R) * ~off], -1)

        def pull(k):
            i = lambda r: 1 / np.where(r > 0, r, np.inf)
            kA, kB, kR = k[..., 0] * i(A), k[..., 2] * i(B), k[..., 3] * i(R) * ~off
            s, w = (c * kA + kB + kR) / S**2, (kB + kR) / T**2
            dh = ((Yc / 2 / T)**2 - 1) / Yc / 2
            g = np.stack([kA * a / Xt**2 - k[..., 1] / Xc * (a < 0), kB * b / Yt**2 + kR * (h * dh + b / 4 / T**2) + k[..., 3] * ~off * dh, s * t, s * p, w * q], -1)
            if not self.options["transverse"]:
                g[..., 3:] = 0
            return g
        return v, pull


def tsai_wu(strengths=None, interaction=-0.5):
    r"""Criterion of Tsai and Wu.

    Parameters
    ----------
    strengths : dict or sequence, optional
        ``Xt, Xc, Yt, Yc, S12, S13, S23`` for all plies, or one entry per ply, None for plies that are not checked. By default those of the plies; thin shells
        then leave ``S13`` and ``S23`` out, as they have no such stresses.
    interaction : float, optional
        The number c in :math:`F_{12} = c \sqrt{F_{11} F_{22}}`, -0.5 by default.

    Returns
    -------
    structiga.measures.FailureIndex
        The measure, whose Notes contain the formulas.

    Raises
    ------
    ValueError
        If a strength or the interaction is not possible.
    """
    if isinstance(strengths, dict):
        FailureIndex()._form(strengths)
    return FailureIndex(strengths, interaction)


def tsai_hill(strengths=None):
    r"""Criterion of Hill, in the form of Azzi and Tsai for plies.

    Parameters
    ----------
    strengths : dict or sequence, optional
        As in :func:`tsai_wu`; ``Xt, Xc, Yt, Yc, S12`` are needed.

    Returns
    -------
    Criterion
        The measure.

    Raises
    ------
    ValueError
        If a strength is missing or not positive, or those across the fibres are larger than twice those along the fibres.

    Notes
    -----
    .. math::

        I = \sqrt{\frac{\sigma_1^2 - \sigma_1 \sigma_2}{X^2} + \frac{\sigma_2^2}{Y^2} + \frac{\tau_{12}^2}{S_{12}^2}}

    with X, Y in tension or compression by the sign of :math:`\sigma_1` and :math:`\sigma_2`. The value is continuous. Its derivative with respect to :math:`\sigma_1` jumps at :math:`\sigma_1 = 0` if :math:`X_t \ne X_c`, and the state there must not be a minimum on which
    an optimiser rests. With transverse shear and ``S13``, ``S23`` their squares are added.
    """
    return Criterion("tsai_hill", strengths)


def hashin(strengths=None, shear=1.0, transverse=False):
    r"""Criteria of Hashin for plane stress: tension and compression of the fibres and of the matrix.

    Parameters
    ----------
    strengths : dict or sequence, optional
        As in :func:`tsai_wu`; ``Xt, Xc, Yt, Yc, S12, S23`` are needed. ``S23`` is the shear strength across the fibres, also in thin shells.
    shear : float, optional
        Share :math:`\alpha` of the shear stress in the tension of the fibres, 1 by default, as in the source; 0 leaves it out.
    transverse : bool, optional
        Add the shear stresses 13 and 23 as in the three-dimensional form, for ``theory="shear"``. False by default.

    Returns
    -------
    Criterion
        The measure with four modes.

    Raises
    ------
    ValueError
        If a strength is missing or not positive, or the share is not between 0 and 1.

    Notes
    -----
    With the index r as the inverse of the factor of the stresses [1]_:

    .. math::

        \sigma_1 > 0: \; r^2 = \Big(\frac{\sigma_1}{X_t}\Big)^2 + \alpha \Big(\frac{\tau_{12}}{S_{12}}\Big)^2, \qquad
        \sigma_1 < 0: \; r = -\frac{\sigma_1}{X_c}, \qquad
        \sigma_2 > 0: \; r^2 = \Big(\frac{\sigma_2}{Y_t}\Big)^2 + \Big(\frac{\tau_{12}}{S_{12}}\Big)^2,

    .. math::

        \sigma_2 < 0: \; \frac1{r^2} \Big[ \Big(\frac{\sigma_2}{2 S_{23}}\Big)^2 + \Big(\frac{\tau_{12}}{S_{12}}\Big)^2 \Big] + \frac1r \Big[ \Big(\frac{Y_c}{2 S_{23}}\Big)^2 - 1 \Big] \frac{\sigma_2}{Y_c} = 1 .

    The last mode is solved for r. A mode that does not apply has the index 0. At :math:`\sigma_1 = 0` the first mode jumps by :math:`\sqrt\alpha\, |\tau_{12}| / S_{12}`; the largest index does not notice this if the matrix is in tension there, but it can where the matrix
    is pressed. ``shear=0`` is continuous everywhere, which suits optimisers.

    References
    ----------
    .. [1] Z. Hashin, "Failure criteria for unidirectional fiber composites", *Journal of Applied Mechanics* 47 (1980) 329-334. doi:10.1115/1.3153664
    """
    if not 0 <= shear <= 1:
        raise ValueError(f"share {shear} of the shear stress: it must lie between 0 and 1")
    return Criterion("hashin", strengths, shear=float(shear), transverse=bool(transverse))


def max_stress(strengths=None):
    r"""Largest ratio of a stress in the axes of the ply to its strength.

    Parameters
    ----------
    strengths : dict or sequence, optional
        As in :func:`tsai_wu`, any of the keys. Stresses without a strength are ignored.

    Returns
    -------
    Criterion
        The measure with seven modes, one for every strength.

    Raises
    ------
    ValueError
        If a strength is unknown or not positive.
    """
    return Criterion("max_stress", strengths)


def max_strain(limits):
    r"""Largest ratio of a strain in the axes of the ply to its limit.

    Parameters
    ----------
    limits : dict or sequence
        Limits ``e1t, e1c, e2t, e2c, g12, g13, g23`` for all plies, or one entry per ply; any of the keys, all positive, the shear strains as angles.

    Returns
    -------
    Criterion
        The measure with seven modes, one for every limit.

    Raises
    ------
    ValueError
        If a limit is unknown or not positive.

    Notes
    -----
    The strains are those that belong to the stresses, :math:`\varepsilon_1 = (\sigma_1 - \nu_{12} \sigma_2) / E_1` and so on. The free expansion by a temperature is not contained.
    """
    if limits is None:
        raise ValueError("max_strain needs limits of the strains: the plies have strengths")
    return Criterion("max_strain", limits)


# ---- places that are left out, and means ----
class _Zone:
    """Factor of the values near places of a model, and its derivatives."""

    def __init__(self, model, places, distance, width):
        self.model, self.distance, self.width = model, distance, width
        self.fixed = [p for p in places if not isinstance(p, str)]
        self.of = []                                            # (shell, uv, rates of uv (m, 2, names), names)
        for p in places:
            if isinstance(p, str):
                n = len(self.of)
                getattr(self, "_" + p)()
                if len(self.of) == n:
                    raise ValueError(f"the model has no {p} to stay away from")
        self.seat = [_Place(model.shells[i].patch, uv) for i, uv, _, _ in self.of]
        X = [s.X for s in self.seat] + self.fixed
        self.first = np.cumsum([0] + [len(x) for x in X])
        self.X = np.concatenate(X)
        self.tree, self._found = cKDTree(self.X), {}

    def _add(self, i, uv, D=None, names=()):
        self.of.append((i, np.atleast_2d(uv), D, tuple(names)))

    def _joints(self):
        for l in self.model._links:
            if l["b"] is not None:
                self._add(l["a"], l["uv"][0], l["D"][:, :2], l["names"])

    def _supports(self):
        for l in self.model._links:
            if l["b"] is None and not l.get("plane"):
                self._add(l["a"], l["uv"][0], l["D"][:, :2], l["names"])
        for i, s in enumerate(self.model.shells):
            for e in dict.fromkeys(s._held):
                k, P = "uv".index(e[0]), s.patch
                x = np.r_[P.V[0], s._rules[1][0], P.V[-1]] if k == 0 else np.r_[P.U[0], s._rules[0][0], P.U[-1]]
                self._add(i, np.insert(x[:, None], k, (P.U, P.V)[k][-1 if e[1] == "1" else 0], 1))

    def _corners(self):
        for i, s in enumerate(self.model.shells):
            P = s.patch
            if s.outline is None:
                if not s.trimmed:
                    self._add(i, np.array([(u, v) for u in (P.U[0], P.U[-1]) for v in (P.V[0], P.V[-1])]))
                continue
            if getattr(s, "_spline", None) is None:
                raise ValueError(f"the shell {i} is a trimmed patch without its CAD face: give the corners as points in space")
            loops = {}
            for c in s._spline.outline:
                if not c.slit:
                    uv, t, d = c.point_at([1.0, 0.0] if c.reversed else [0.0, 1.0])
                    uv = np.clip(uv, (P.U[0], P.V[0]), (P.U[-1], P.V[-1]))
                    R, Y = P.functions(uv), P.P.reshape(-1, 3)
                    T = (t[:, :1] * (R[1] @ Y) + t[:, 1:] * (R[2] @ Y)) * (-1 if c.reversed else 1)
                    loops.setdefault(c.loop, []).append((uv, T / np.linalg.norm(T, axis=1)[:, None], d, R[0] @ Y))
            for c in loops.values():
                for uv, T, d, X in c:                           # the end of a curve and the start of the one that follows
                    after = min(c, key=lambda o: np.linalg.norm(o[3][0] - X[1]))
                    if T[1] @ after[1][0] < np.cos(np.radians(1)):
                        self._add(i, uv[1:], d[1:], P.names)

    def _forces(self):
        for i, s in enumerate(self.model.shells):
            for kind, where, _, u, v in s._all_of("_loads"):
                if kind == "point":
                    self._add(i, [(u, v)])
        for c, _, kind, _ in self.model._all_of("_curves"):
            if kind == "point":
                self._add(c.patch, c.uv, c.d_uv, c.names)

    def _near(self, X):
        key = X.tobytes()                                       # an iteration asks for the same points again and again
        if key not in self._found:
            if len(self._found) > 16:
                self._found.clear()
            r, k = self.tree.query(X)
            self._found[key] = r, k, np.clip((r - self.distance) / self.width, 0, 1)
        return self._found[key]

    def factor(self, X):
        s = self._near(X)[2]
        return s * s * (3 - 2 * s)

    def gradient(self, i, place, c):
        """Derivative of sum(c * factor) at points of the shell i."""
        m = self.model
        r, k, s = self._near(place.X)
        on = (s > 0) & (s < 1)
        G = np.where(on, c * 6 * s * (1 - s) / self.width / np.where(r > 0, r, 1), 0)[:, None] * (place.X - self.X[k])
        gP, gw = place.to_net(G)
        total = gr._embed(m, i, 0.0, gP, gw)
        H = np.zeros_like(self.X)
        np.add.at(H, k, -G)
        for (j, _, D, names), seat, a, b in zip(self.of, self.seat, self.first[:-1], self.first[1:]):
            if not np.any(H[a:b]):
                continue
            gP, gw = seat.to_net(H[a:b])
            moved = {} if D is None or not len(names) else dict(zip(names, np.einsum("mk,mak,man->n", H[a:b], seat.A, D).tolist()))
            total = total + gr._embed(m, j, 0.0, gP, gw, moved=moved)
        return total


class _Mean:
    """Strains averaged over a disk around every point, from the quadrature points of the shell."""

    def __init__(self, shell, d, uv, linear, a):
        self.shell, self.d, self.linear, self.a = shell, d, linear, a
        self.at, (q, self.w) = _Place(shell.patch, uv), shell.points
        self.q = _Place(shell.patch, q)
        self.e = shell.strains(d, q, linear)[0]
        self.j, self.k, self.psi, self.slope = self._pairs(self.q.X)
        J = np.linalg.norm(np.cross(self.q.A[:, 0], self.q.A[:, 1]), axis=1)
        self.J = J
        f, m = self.w[self.k] * J[self.k] * self.psi, len(self.at.X)
        few = np.bincount(self.j, minlength=m)
        if few.min(initial=99) < 12:
            i = few.argmin()
            raise ValueError(f"mean over the distance {a:.3g}: only {few[i]} quadrature points lie so close to the point {self.at.X[i].round(6).tolist()}. Use smaller elements or a larger distance")
        self.S = np.bincount(self.j, f, m)
        self.value = np.stack([np.bincount(self.j, f * self.e[self.k, c], m) for c in range(self.e.shape[1])], 1) / self.S[:, None]

    def _pairs(self, Y):
        t = cKDTree(Y)
        near = t.query_ball_point(self.at.X, self.a)
        n = np.array([len(x) for x in near])
        j, k = np.repeat(np.arange(len(n)), n), np.concatenate([np.asarray(x, int) for x in near]) if n.sum() else np.zeros(0, int)
        s = 1 - np.sum((Y[k] - self.at.X[j])**2, 1) / self.a**2
        s = np.maximum(s, 0)
        return j, k, s * s, -4 * s / self.a**2                  # and the derivative with respect to half of the squared distance

    def gradient(self, G):
        """Derivative of sum(G * value) for fixed factors G."""
        from .analyses import _area
        s, f, n = self.shell, self.w[self.k] * self.J[self.k], len(self.w)
        H = G / self.S[:, None]
        ke = np.stack([np.bincount(self.k, f * self.psi * H[self.j, c], n) for c in range(G.shape[1])], 1)
        g = gr.d_strains(s, self.d, self.q.uv, ke, self.linear)
        t = np.sum(H[self.j] * (self.e[self.k] - self.value[self.j]), 1)
        _, gP, gw = _area(s, self.q.uv, np.bincount(self.k, self.w[self.k] * self.psi * t, n))
        F = (f * self.slope * t)[:, None] * (self.q.X[self.k] - self.at.X[self.j])
        by = lambda i, v, m: np.stack([np.bincount(i, v[:, c], m) for c in range(3)], 1)
        for place, v in (self.q, by(self.k, F, n)), (self.at, -by(self.j, F, len(self.at.X))):
            x, y = place.to_net(v)
            gP, gw = gP + x, gw + y
        g.P, g.w = g.P + gP.reshape(g.P.shape), g.w + gw.reshape(g.w.shape)
        if s.outline is not None and len(s.outline[0]):         # the disk is cut by the outline, which moves
            uv, rates = s.outline
            o = _Place(s.patch, uv)
            j, k, psi, _ = self._pairs(o.X)
            e, J = s.strains(self.d, uv, self.linear)[0], np.linalg.norm(np.cross(o.A[:, 0], o.A[:, 1]), axis=1)
            v = np.bincount(k, J[k] * psi * np.sum(H[j] * (e[k] - self.value[j]), 1), len(uv))
            g.moved = gr._add(g.moved, dict(zip(s.patch.names, (v @ rates).tolist())))
        return g


# ---- results ----
class _On:
    def __init__(self, shell, strength):
        self.shell, self.strength = shell, strength


class Strength:
    r"""Largest failure index of a state, the reserve factor, the place, and a smooth bound with gradients. Made by ``strength`` of the results.

    Parameters
    ----------
    result : Static or Nonlinear
        Result of an analysis.
    criterion : structiga.measures.Measure
        Failure criterion.
    step : int or None
        Number of the step of a nonlinear path.
    how : str
        ``"pnorm"`` or ``"ks"``.
    parameter : float, optional
        Exponent or factor.
    shell : int or list of int, optional
        Shells that are checked; all by default.

    Attributes
    ----------
    index : float
        Largest index at the points that are watched: the quadrature points, which lie inside the elements (see :meth:`at_edges` for the others); in elements cut by a moving outline the middles of small cells, of which at least a half lies in the shell.
    reserve_factor : float
        ``1 / index``.
    place : dict
        Where the largest index is: ``shell``, ``uv``, ``X``, ``ply``, ``position`` (``"bottom"``, ``"middle"``, ``"top"``) and ``mode``.
    bound : float
        Smooth maximum, never below `index`.
    count : int
        Number n of values in it.
    excess : float
        ``bound / index``, how much too high the bound is for this state.
    most : float
        What `excess` can be at most: :math:`n^{1/p}` for the p-norm. For ``"ks"`` the bound is at most :math:`\ln n / \rho` above the index, and `most` is one plus this over the index. If cells with a share between a quarter and a half have larger values than all others, `excess` can be above this, see the Notes.

    See Also
    --------
    FirstFailure : The load at which a nonlinear path reaches the index 1.

    Notes
    -----
    For a linear state all stresses are proportional to the load, so the reserve factor is the load factor of first ply failure. For a step of a nonlinear path it is the factor by which the *stresses* could grow, which is a measure of the distance but not a load.

    With the indices :math:`I_k \ge 0` at all points, plies, heights and modes,

    .. math::

        \max_k I_k \le \Big( \sum_k g_k I_k^p \Big)^{1/p}, \qquad \max_k I_k \le \frac1\rho \ln \sum_k g_k\, e^{\rho I_k},

    where :math:`g_k = 1` in shells whose outline does not move. Next to an outline that moves, the points are the middles of cells that stay, and :math:`g = 3 t^2 - 2 t^3` with :math:`t = 4 \omega - 1`, between 0 and 1, follows the share :math:`\omega` of the cell that lies in the
    shell: 1 from a half on, 0 up to a quarter. The maxima are over the points with :math:`\omega_k \ge 1/2`. So the bound and its derivative are continuous functions of the design. The middle of a cell with a smaller share lies outside, where the displacements are not held by any material and the stresses mean nothing. The bound holds for the points, not for places between them, where the index can be larger by an error of the order of the elements.

    One adjoint solution gives the gradient, however many points there are. A higher p brings the bound closer to the maximum and makes the function harder for an optimiser. A common way is to multiply the limit of the constraint by the last `excess`, which makes it
    sharp at convergence.

    Next to re-entrant corners, ends of joints and single forces the stresses have no limit as the mesh is refined, and neither has any of these numbers. Use :meth:`structiga.measures.Measure.away_from` or :meth:`structiga.measures.Measure.averaged` there.
    """

    def __init__(self, result, criterion, step=None, how="pnorm", parameter=None, shell=None):
        from .analyses import _measure
        if how not in ("pnorm", "ks"):
            raise ValueError(f"how={how!r}: use 'pnorm' or 'ks'")
        if not hasattr(criterion, "_value"):
            raise TypeError(f"criterion {criterion!r}: one of structiga.strength or measures is needed, with parentheses, as strength.tsai_wu() or measures.von_mises()")
        self.result, self.criterion, self.step, self.how, self.parameter, self._shell = result, criterion, step, "cells" if how == "pnorm" else "ks_cells", parameter, shell
        model, load = result.shell, 1.0 if step is None else float(result.load_factors[step])
        d = result.d if step is None else result.d[step]
        self.bound, r = _measure(model, criterion, d, None, shell, self.how, parameter, step is None, True, load, True)
        self.count = sum(v.size for _, _, _, v in r)
        self.index, self._all = -1.0, []
        for i, uv, share, v in r:
            w = np.where((share >= 0.5).reshape((-1,) + (1,) * (v.ndim - 1)), v, 0)
            k = np.unravel_index(w.argmax(), w.shape)
            self._all.append((i, w))
            if w[k] > self.index:
                self.index, self._at = float(w[k]), (i, uv[k[0]], k[1:])
        self.reserve_factor = 1 / self.index if self.index > 0 else np.inf
        self.excess = self.bound / self.index if self.index > 0 else np.inf
        p = (20.0 if how == "pnorm" else 50.0) if parameter is None else float(parameter)
        look(_On(model, self), "strength", d, step is None, 4)
        self.most = self.count**(1 / p) if how == "pnorm" else 1 + np.log(self.count) / p / self.index if self.index > 0 else np.inf

    @property
    def place(self):
        """Where the largest index is.

        Returns
        -------
        dict
            Number of the shell, parameters and position of the point, ply, height and mode.
        """
        i, uv, k = self._at
        s, r = self.result.shell.shells[i], dict(shell=i, uv=tuple(uv.tolist()), X=self.result.shell.shells[i].patch.evaluate(uv)[0])
        if isinstance(self.criterion, FailureIndex):
            use = self.criterion._used(self.criterion._of(s))
            r.update(ply=use[k[0] // 3], position=("bottom", "middle", "top")[k[0] % 3], mode=self.criterion.modes[k[1]] if len(k) > 1 else self.criterion.modes[0])
        return r

    def at_edges(self):
        """Largest index at the corners of the elements and along cut outlines, where `index` does not look.

        The points that `index` and `bound` watch lie inside the elements, and the stresses are often largest beside them: on a clamped edge, at a joint, at the rim of a hole. The files for ParaView and the pictures show these places. In smooth fields the difference vanishes with smaller elements. ``strength`` warns if this index is more than 10 % above `index`; 4 % is usual on a good mesh.

        Returns
        -------
        dict
            ``index``; ``reserve_factor``; ``shell``, ``uv`` and ``X``, the place. The index is 0 if all such places are left out by ``away_from``, or if the criterion takes means over a distance.

        Examples
        --------
        A clamped strip under pressure has the stress 3 p L^2 / h^2 at the clamp:

        >>> import structiga as si
        >>> strip = si.Shell(si.Patch([[(0, 0, 0), (0, 0.1, 0)], [(1, 0, 0), (1, 0.1, 0)]], degree=1).refine(degree=3, elements=(8, 1)), si.isotropic(70e9, 0.0, 0.01))
        >>> strip.clamp("u0")
        >>> strip.add_pressure(1e3)
        >>> r = strip.static().strength(si.measures.von_mises(3e7))
        >>> print(round(r.index, 3), round(r.at_edges()["index"], 3))
        0.981 0.997
        """
        from .analyses import _seen, _zone
        from .cad import _Outline
        model, c, best = self.result.shell, self.criterion, dict(index=0.0)
        zone, d = _zone(model, c), np.asarray(self.result.d if self.step is None else self.result.d[self.step])
        if getattr(c, "_distance", None):
            return dict(index=0.0, reserve_factor=np.inf)
        with model._warmed(1.0 if self.step is None else float(self.result.load_factors[self.step])) as load, np.errstate(all="ignore"):
            for i in model._which(self._shell):
                s = model.shells[i]
                B = s.patch.boxes
                uv = np.unique(np.concatenate([B[:, [j, k]] for j in (0, 2) for k in (1, 3)]), axis=0)
                lo, hi = uv.min(0), uv.max(0)
                if s.trimmed:
                    uv = uv[_Outline(s._spline)(uv)] if getattr(s, "_spline", None) is not None else uv[:0]
                if s.outline is not None:
                    uv = np.concatenate([uv, s.outline[0]])
                if not len(uv):
                    continue
                at = np.clip(uv, lo + 1e-7 * (hi - lo), hi - 1e-7 * (hi - lo))          # beside a pole, where the strains exist
                v = c._value(c._at(s, d[model._places(i)], at, self.step is None, load)[0])[0].reshape(len(uv), -1).max(1)
                v = np.nan_to_num(v if zone is None else v * _seen(zone, s, uv)[1].ravel(), nan=0.0, posinf=0.0)
                k = int(v.argmax())
                if v[k] > best["index"]:
                    best = dict(index=float(v[k]), shell=i, uv=tuple(uv[k].tolist()), X=s.patch.evaluate(uv[[k]])[0])
        best["reserve_factor"] = 1 / best["index"] if best["index"] > 0 else np.inf
        return best

    def by_ply(self):
        """Largest index of every ply.

        Returns
        -------
        dict
            ``{(shell, ply): index}`` for the plies that are checked.

        Raises
        ------
        ValueError
            If the measure does not belong to plies.
        """
        if not isinstance(self.criterion, FailureIndex):
            raise ValueError("only a failure criterion has values for every ply")
        r = {}
        for i, v in self._all:
            use = self.criterion._used(self.criterion._of(self.result.shell.shells[i]))
            m = v.reshape(v.shape[0], len(use), -1).max((0, 2))
            r.update({(i, k): float(x) for k, x in zip(use, m)})
        return r

    def gradient(self):
        """Derivative of the bound.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivatives with respect to geometry, sections and fields, with `bound` as the value.
        """
        k = {} if self.step is None else dict(i=self.step)
        return self.result.measure_gradient(self.criterion, shell=self._shell, how=self.how, parameter=self.parameter, **k)

    def reserve_gradient(self):
        """Derivative of ``1 / bound``, a reserve factor on the safe side.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivatives, with ``1 / bound`` as the value.
        """
        g = self.gradient() * (-1 / self.bound**2)
        g.value = 1 / self.bound
        return g


class _WithFixed(FailureIndex):
    """Inverse of the factor r of the stresses s1 at which s0 + r s1 fails, for each ply and height."""

    def __init__(self, criterion, fixed):
        self.criterion, self.fixed, self.strengths = criterion, fixed, criterion.strengths
        self._zone, self._distance = criterion._zone, criterion._distance
        self.modes = ("",)

    def _at(self, shell, d, uv, linear, load=1.0):
        i = next(k for k, s in enumerate(self.model.shells) if s is shell)
        f = self.fixed
        q = f.shell.shells[i]
        x0, back0 = self.criterion._at(q, f.d[f.shell._places(i)], uv, True)
        x1, back1 = self.criterion._at(shell, d, uv, linear, load)
        n = x0.shape[-1]

        def back(k):
            self.other.append((i, back0(k[..., :n])))
            return back1(k[..., n:])
        return np.concatenate([x0, x1], -1), back

    def _largest(self, x):
        v, pull = self.criterion._value(x)
        if v.ndim == 2:
            return v, (lambda: pull)
        k = v.argmax(-1)

        def slope():
            one = np.zeros(v.shape)
            np.put_along_axis(one, k[..., None], 1.0, -1)
            return pull(one)
        return np.take_along_axis(v, k[..., None], -1)[..., 0], slope

    def _value(self, x):
        n = x.shape[-1] // 2
        a, b = x[..., :n], x[..., n:]
        I0, I1 = self._largest(a)[0], self._largest(b)[0]
        if I0.max() >= 1:
            raise ValueError(f"the fixed loads alone reach the failure index {I0.max():.4g}")
        h = lambda t: self._largest(t[..., None] * a + b)[0] - t         # with t = 1 / r: an index of the first degree is 1 at s0 + r s1
        hi = 1.5 * I1 / (1 - I0) + 1e-300
        lo, up = np.zeros_like(hi), hi
        found = np.zeros(hi.shape, bool)
        for k in range(24, -1, -1):                             # the largest t, that is the first failure: a criterion with a jump can have several
            t = hi * k / 24
            new = ~found & (h(t) >= 0)
            lo, up = np.where(new, t, lo), np.where(new, hi * min(k + 1, 24) / 24, up)
            found |= new
        for _ in range(60):
            t = (lo + up) / 2
            low = h(t) >= 0
            lo, up = np.where(low, t, lo), np.where(low, up, t)
        t = (lo + up) / 2
        g = self._largest(t[..., None] * a + b)[1]()
        g = g / (1 - np.sum(g * a, -1))[..., None]
        return t, np.concatenate([t[..., None] * g, g], -1)


class ReserveWithFixed:
    r"""Factor of the loads up to first ply failure while other loads stay as they are. Made by ``reserve_factor`` of a static result.

    Parameters
    ----------
    result : Static
        Solution for the loads that grow.
    fixed : Static
        Solution of the same shell for the loads that do not, such as the change of the temperature after curing.
    criterion : structiga.measures.FailureIndex
        Failure criterion.
    how, parameter, shell : optional
        As in :class:`Strength`.

    Attributes
    ----------
    reserve_factor : float
        Smallest factor r over all points, plies and heights.
    bound : float
        Factor from the smooth maximum of 1 / r, never above `reserve_factor` and differentiable.

    Raises
    ------
    ValueError
        If the models do not fit, or the fixed loads alone cause failure.

    Notes
    -----
    At every place the smallest r > 0 with :math:`I(\sigma_0 + r \sigma_1) = 1` is found. The derivative follows from this equation and needs one adjoint solution for each of the two load cases.
    """

    def __init__(self, result, fixed, criterion, how="pnorm", parameter=None, shell=None):
        from .analyses import _measure
        a, b = result.shell, fixed.shell
        if len(a.shells) != len(b.shells) or any(x.patch.P.shape != y.patch.P.shape or np.abs(x.patch.P - y.patch.P).max() > 1e-12 * np.ptp(x.patch.P) for x, y in zip(a.shells, b.shells)):
            raise ValueError("the fixed loads belong to another geometry: both models must be the same but for their loads")
        if not isinstance(criterion, FailureIndex):
            raise ValueError("a failure criterion is needed, with stresses of the plies")
        self.result, self.fixed = result, fixed
        self._measure, self._options = _WithFixed(criterion, fixed), (None, shell, {"pnorm": "cells", "ks": "ks_cells"}[how], parameter, True)
        self._measure.model = a
        v, r = _measure(a, self._measure, result.d, *self._options, True, 1.0, True)
        self.bound = 1 / v
        self.reserve_factor = 1 / max(x[share >= 0.5].max() for _, _, share, x in r)

    def gradient(self):
        """Derivative of `bound`.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivatives with respect to geometry and sections.
        """
        from .analyses import _measure
        m, a = self._measure, self.result.shell
        m.other = []
        g = _measure(a, m, self.result.d, *self._options)
        e = self.result._propagate(g.d) + g
        r, o = self.fixed, None
        for i, y in m.other:
            y = gr._embed(r.shell, i, 0.0, y.P, y.w, y.d, y._own, y.moved, y.fields)
            o = y if o is None else o + y
        e = e + r._propagate(o.d) + o
        e = e * -self.bound**2
        e.value, e.d = self.bound, None
        return e


class FirstFailure:
    r"""Load at which a nonlinear path first reaches the failure index 1, and its gradient. Made by ``first_failure`` of a path.

    Parameters
    ----------
    path : Nonlinear
        Path that reaches the index 1.
    criterion : structiga.measures.Measure
        Failure criterion.
    how, parameter, shell : optional
        How the values are brought together, ``"largest"`` by default: the largest value itself, whose gradient is that of the one place where it is. With ``"pnorm"`` or ``"ks"``, the index 1 is that of the bound of :class:`Strength`, so the load is on the safe side.

    Attributes
    ----------
    load_factor : float
        The load factor.
    d : numpy.ndarray
        Displacements at this load, shape (n,).
    step : int
        Number of the first step of the path beyond the failure.
    iterations : int
        Number of Newton iterations.

    Raises
    ------
    ValueError
        If the path does not reach the index 1, or the state cannot be found; or for ``"largest"`` with trimmed shells.

    Notes
    -----
    Displacements and load factor are found together by Newton's method from

    .. math::

        R(q, \lambda) = 0, \qquad I(q, \lambda) = 1,

    starting between the two steps of the path. For a parameter p of the design

    .. math::

        \frac{d\lambda}{dp} = -\frac{dI/dp\,|_\lambda}{dI/d\lambda},

    where the numerator is the gradient at a fixed load with one adjoint solution. The path is searched at its steps only: an index that passes 1 and comes back inside one step is not seen.
    """

    def __init__(self, path, criterion, how="largest", parameter=None, shell=None):
        import copy

        from .analyses import _lu, _measure
        how = {"pnorm": "cells", "ks": "ks_cells"}.get(how, how)
        model, self._options = path.shell, dict(how=how, parameter=parameter, shell=shell)
        trimmed = [i for i in (range(len(model.shells)) if shell is None else np.atleast_1d(shell)) if model.shells[i].outline is not None]
        if how == "largest" and trimmed:
            raise ValueError(f"how='largest': the shell {trimmed[0]} is trimmed, and the points where its values are taken move with its outline, so the largest one has no derivative. Use how='pnorm' or 'ks', a bound on the safe side")
        value = lambda d, lam: _measure(model, criterion, d, None, shell, how, parameter, False, True, lam)
        measure = lambda d, lam: _measure(model, criterion, d, None, shell, how, parameter, False, False, lam)
        size = []
        for i, (d, lam) in enumerate(zip(path.d, path.load_factors)):
            size.append(value(d, lam))
            if size[-1] >= 1:
                break
        else:
            raise ValueError(f"the path does not reach first failure: the largest index is {max(size):.4g} at the load factor {path.load_factors[int(np.argmax(size))]:.6g}")
        if i == 0 and path.load_factors[0] == 0:
            raise ValueError(f"the constant loads alone already reach the index {size[0]:.4g}: no growing load is needed for the first failure")
        self.step, self.criterion = i, criterion
        Z, d0 = model.reduction
        near = i if i == 0 or abs(size[i] - 1) < abs(size[i - 1] - 1) else i - 1
        q, lam, now = _lu(Z.T @ Z).solve(Z.T @ (path.d[near] - path.load_factors[near] * d0)), float(path.load_factors[near]), size[near]
        one, self.iterations, step = copy.copy(path), 0, 1.0
        side = path.load_factors[0] or path.load_factors[1]     # the sign of the loads; the first state of a path with constant loads has the factor 0
        inside = lambda lam: lam * side > 0 and (i == 0 or min(path.load_factors[i - 1:i + 1]) - 1e-9 <= lam <= max(path.load_factors[i - 1:i + 1]) + 1e-9)
        if i and size[i] != size[i - 1] and min(size[i - 1:i + 1]) <= 1 <= max(size[i - 1:i + 1]):
            # first from the state between the two of the path where the index would be 1 if everything changed in proportion: closer than either of them. What does not end between the two is dropped
            t, (la, lb) = (1 - size[i - 1]) / (size[i] - size[i - 1]), path.load_factors[i - 1:i + 1]
            back = _lu(Z.T @ Z).solve
            a, b = (back(Z.T @ (path.d[k] - path.load_factors[k] * d0)) for k in (i - 1, i))
            r = self._solve(model, measure, value, one, Z, d0, a + t * (b - a), float(la + t * (lb - la)), 1.0, _lu)
            if r is not None and inside(r[1]):
                (q, lam, rate), now = r, 1.0
        while now != 1.0:                                       # from a state of the path towards the index 1, in one step or, if that fails, in shorter ones
            aim = 1.0 if step == 1.0 else now ** (1 - step)
            r = self._solve(model, measure, value, one, Z, d0, q, lam, aim, _lu)
            if r is None:
                step /= 4
                if step < 1e-3:
                    raise ValueError(f"the state of first failure near the load factor {lam:.6g} was not found. If the largest index changes its place from one iteration to the next, use how='pnorm'; else use smaller steps of the path")
                continue
            q, lam, rate = r
            now, step = aim, min(3 * step, 1.0)
        if lam * side <= 0 or not inside(lam) and not self._turns(path, i):
            raise ValueError(f"the state of first failure was found at the load factor {lam:.6g}, not between the steps {i - 1} and {i} of the path: use smaller steps")
        self.load_factor, self.d, self._rate = float(lam), Z @ q + lam * d0, float(rate)
        one.d, one.load_factors, one._kept = self.d[None], np.array([lam]), None
        one._errors = {}
        self.path = one

    @staticmethod
    def _turns(path, i):
        """Whether the load factor has a largest or smallest value next to the step i: then the failure can lie outside the loads of the two states."""
        l = path.load_factors[max(i - 2, 0):i + 2]
        return np.any(np.diff(l)[1:] * np.diff(l)[:-1] < 0)

    def _solve(self, model, measure, value, one, Z, d0, q, lam, aim, _lu):
        """Newton's method for equilibrium and the index `aim`, with the mixed iteration of the paths; None if it does not converge."""
        last, sizes = None, []
        for _ in range(25):
            self.iterations += 1
            d = Z @ q + lam * d0
            try:
                g = measure(d, lam)
                J = model._inner_tangent(d, last)
                if model.follower:
                    J = J - lam * model.calc_KL(d)
                lu = _lu(Z.T @ J @ Z)
            except (RuntimeError, ValueError):
                return None
            f = model.calc_fext(d)
            along, back = lu.solve(Z.T @ (f - J @ d0)), lu.solve(Z.T @ (lam * f - model._inner_force(d)))
            rate = self._explicit(value, d, lam, model) + g.d @ (Z @ along + d0)
            step = (aim - g.value - g.d @ (Z @ back)) / rate
            dq, last = back + step * along, d
            q, lam = q + dq, lam + step
            sizes.append(np.linalg.norm(dq))
            if not np.isfinite(lam) or not np.isfinite(sizes[-1]) or len(sizes) > 8 and min(sizes[-4:]) > min(sizes[:-4]):
                return None
            if sizes[-1] <= 1e-9 * np.linalg.norm(q) and abs(step) <= 1e-9 * abs(lam):
                return q, lam, rate
        return None

    @staticmethod
    def _explicit(value, d, lam, model):
        """Derivative of the index with respect to the load factor at fixed displacements: only a temperature has one."""
        if not any(s._hot for s in model.shells):              # the constant ones do not change
            return 0.0
        h = 1e-4 * max(abs(lam), 1e-2)
        return (value(d, lam + h) - value(d, lam - h)) / (2 * h)

    def gradient(self):
        """Derivative of the load factor.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivatives with respect to geometry, sections and fields.
        """
        g = self.path.measure_gradient(self.criterion, i=0, **self._options) * (-1 / self._rate)
        g.value = self.load_factor
        return g

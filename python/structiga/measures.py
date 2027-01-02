r"""Strains, resultants, stresses and failure indices as numbers with gradients, at points or as a smooth maximum over a shell.

A measure turns the strains of a shell at a point into one or several values. The methods ``measure_gradient`` of the static and the nonlinear results give its value and its
derivatives with respect to control points, weights and design parameters.
"""
import numpy as np

from .model import _linear
from .section import Laminate

__all__ = ["Measure", "FailureIndex", "smooth_maximum", "strain", "resultant", "stress", "von_mises", "interlaminar", "delamination", "fiber_curvature"]

NAMES = ("11", "22", "12", "k11", "k22", "k12", "13", "23")
RESULTANTS = ("N11", "N22", "N12", "M11", "M22", "M12", "Q13", "Q23")
POSITIONS = ("bottom", "middle", "top")


def smooth_maximum(v, how="pnorm", parameter=None):
    r"""Smooth upper bound of the largest of many numbers.

    Parameters
    ----------
    v : array_like
        The numbers, any shape. For ``"pnorm"`` their absolute values are taken.
    how : str, optional
        ``"pnorm"``, the default, or ``"ks"`` for the function of Kreisselmeier and Steinhauser. ``"largest"`` is the largest number itself, whose derivative is that of this one number: it jumps where another one takes
        its place.
    parameter : float, optional
        Exponent p, 20 by default, or the factor :math:`\rho`, 50 by default.

    Returns
    -------
    tuple
        The bound and its derivatives with respect to `v`.

    Raises
    ------
    ValueError
        If `how` is unknown or the parameter is below 1 (p) or not positive (:math:`\rho`).

    Notes
    -----
    For n numbers with the maximum m,

    .. math::

        m \le \Big(\sum_k |v_k|^p\Big)^{1/p} \le n^{1/p}\, m, \qquad m \le \frac1\rho \ln \sum_k e^{\rho v_k} \le m + \frac{\ln n}{\rho} .

    The p-norm scales with the numbers; :math:`\rho` has the inverse unit of the numbers and suits indices of the order of 1.
    """
    v = np.asarray(v, float)
    if how == "largest":
        d = np.zeros_like(v)
        d.flat[np.argmax(v)] = 1.0
        return float(v.max()), d
    if how == "pnorm":
        p = 20.0 if parameter is None else float(parameter)
        if not p >= 1:
            raise ValueError(f"exponent {p} of the p-norm: at least 1 is needed")
        m = np.abs(v).max()
        if m == 0:
            return 0.0, np.zeros_like(v)
        r = np.abs(v) / m
        s = np.sum(r**p)
        return float(m * s**(1 / p)), np.sign(v) * r**(p - 1) * s**(1 / p - 1)
    if how == "ks":
        rho = 50.0 if parameter is None else float(parameter)
        if not rho > 0:
            raise ValueError(f"factor {rho} of the KS function: it must be positive")
        e = np.exp(rho * (v - v.max()))
        return float(v.max() + np.log(e.sum()) / rho), e / e.sum()
    raise ValueError(f"smooth maximum {how!r}: use 'pnorm', 'ks' or 'largest'")


class Measure:
    """One component of the strains, resultants or stresses. Made by :func:`strain`, :func:`resultant` and :func:`stress`.

    Parameters
    ----------
    kind : str
        ``"strain"``, ``"resultant"`` or ``"stress"``.
    row : int
        Number of the component.
    ply, position : int, optional
        For stresses: number of the ply and 0, 1 or 2 for its bottom, middle or top.

    See Also
    --------
    FailureIndex
    """

    def __init__(self, kind, row, ply=None, position=None):
        self.kind, self.row, self.ply, self.position = kind, row, ply, position

    _zone = _distance = None                                    # places that are left out, distance of the mean

    def away_from(self, *places, distance, width=None):
        r"""The same measure without the places next to joints, supports or corners.

        Parameters
        ----------
        *places
            Any of ``"joints"`` (lines where shells meet), ``"supports"`` (held edges and curves), ``"corners"`` (corners of whole patches, and corners of the outline of trimmed faces), ``"forces"`` (points of single forces), or arrays of
            points in space, shape (m, 3), which stay where they are when the shape changes.
        distance : float
            Values closer than this distance, measured in a straight line in the undeformed state, count as zero.
        width : float, optional
            From `distance` to `distance` + `width` the factor of the values grows smoothly from 0 to 1. Half of `distance` by default.

        Returns
        -------
        Measure
            Copy of the measure.

        Raises
        ------
        ValueError
            If a place is unknown, or a distance is not positive; at the use, if the model has no such place or nothing is left.

        See Also
        --------
        averaged : The other way to a number that converges.

        Notes
        -----
        At corners, at the ends of joints and under single forces, the stresses of the theory of plates and shells grow without bound as the mesh gets finer. Their largest value is then a property of the mesh. What is left out here has to be checked in another way: by a
        detailed model, by tests, or by :meth:`averaged`.

        With the distance r to the closest of the places, the factor is :math:`s^2 (3 - 2 s)`, :math:`s = (r - \mathrm{distance}) / \mathrm{width}`. It belongs to the model, not to a list of points, so nothing jumps when the shape changes, and the gradients contain the
        motion of the joints and of the points. Lines are known at their quadrature points, a fraction of an element apart; at half the spacing c between two of them the distance is too large by :math:`c^2 / 8 r`.
        """
        import copy
        if not places or not distance > 0 or not (width is None or width > 0):
            raise ValueError(f"places {places} with the distance {distance} and the width {width}: at least one place and positive distances are needed")
        for p in places:
            if isinstance(p, str) and p not in ("joints", "supports", "corners", "forces"):
                raise ValueError(f"unknown place {p!r}: use 'joints', 'supports', 'corners', 'forces' or points")
        m = copy.copy(self)
        m._zone = [p if isinstance(p, str) else np.array(p, float).reshape(-1, 3) for p in places], float(distance), float(distance / 2 if width is None else width)
        return m

    def averaged(self, distance):
        r"""The same measure for strains that are averaged over a neighbourhood of every point.

        Parameters
        ----------
        distance : float
            Radius of the neighbourhood, in a straight line in the undeformed state.

        Returns
        -------
        Measure
            Copy of the measure.

        Raises
        ------
        ValueError
            If the distance is not positive or the measure is not one of the strains of the point; at the use, if the elements are too large for the distance.

        See Also
        --------
        away_from

        Notes
        -----
        The strains in the material axes are replaced by

        .. math::

            \bar e(X) = \frac{\int \psi(|Y - X|)\, e(Y)\, dA}{\int \psi(|Y - X|)\, dA}, \qquad \psi(r) = (1 - r^2 / a^2)^2 \text{ for } r < a,

        over the part of the same shell within the distance a, and stresses and indices follow from them. Where the laminate is the same everywhere, this is the mean of the stresses. A stress that grows like :math:`r^{-s}`, s < 1, next to a corner has a finite
        mean, which converges with the mesh and falls like :math:`a^{-s}`. So the distance is a property of the material and must come from tests, as in the average stress criterion for notched laminates [1]_, where the mean is taken along a line ahead of
        the notch and is close to 3.8 mm for the laminates tested there. A mean over a disk at the edge of a notch is not the same number: calibrate the distance with the mean that is used.

        References
        ----------
        .. [1] J. M. Whitney and R. J. Nuismer, "Stress fracture criteria for laminated composites containing stress concentrations", *Journal of Composite Materials* 8 (1974) 253-265. doi:10.1177/002199837400800303
        """
        import copy
        if not distance > 0:
            raise ValueError(f"distance {distance} of the mean: it must be positive")
        if type(self)._at not in (Measure._at, FailureIndex._at):
            raise ValueError("only measures of the strains, resultants and stresses at a point can be averaged")
        m = copy.copy(self)
        m._distance = float(distance)
        return m

    def _strains(self, shell, d, uv, linear):
        """Strains at points, or their means, and the way back."""
        if self._distance is None:
            from .gradients import d_strains
            return shell.strains(d, uv, linear)[0], lambda k: d_strains(shell, d, uv, k, linear)
        from .strength import _Mean
        m = _Mean(shell, d, uv, linear, self._distance)
        return m.value, m.gradient

    def _matrix(self, shell):
        """Matrices from the strains to the components that the measure needs, shape (places, components, strains), and their derivatives for the parameters of the section."""
        s, n = shell.section, 6 if shell.theory == "thin" else 8
        if self.kind != "stress" and self.row >= n:
            raise ValueError(f"the {self.kind} {(NAMES if self.kind == 'strain' else RESULTANTS)[self.row]} needs a shell with theory='shear'")
        if self.kind == "strain":
            return np.eye(n)[self.row][None, None], {}
        if self.kind == "resultant":
            r = {}
            for k, a in enumerate(s.names):
                C = np.zeros((8, 8))
                C[:6, :6], C[6:, 6:] = s.dC[k], s.dshear[k]
                r[a] = C[self.row, :n][None, None]
            return shell._stiffness[self.row][None, None], r
        X, d = _plies(shell)
        if self.row > 2 and n == 6:
            raise ValueError(f"the stress {NAMES[self.row + 3]} needs a shell with theory='shear'")
        if not 0 <= self.ply < len(X):
            raise ValueError(f"ply {self.ply} does not exist: there are {len(X)}")
        at = (self.ply, self.position, slice(self.row, self.row + 1))
        return X[at][None], {a: x[at][None] for a, x in d.items()}

    def _value(self, x):
        return x[..., 0], np.ones_like(x)

    def _offset(self, shell):
        """The share of the temperature at the load factor 1, which is taken off, shape (places, components), and its derivatives."""
        if self.kind == "resultant":
            n, dn = shell._heat()
            at = lambda v: np.r_[v, 0.0, 0.0][self.row].reshape(1, 1)
            return at(n), {a: at(v) for a, v in dn.items()}
        return _warm(shell, lambda Y: Y[self.ply, self.position, self.row:self.row + 1][None])

    def _at(self, shell, d, uv, linear, load=1.0):
        """Components at points, shape (m, places, components), and the way back: factors of them -> gradient of their sum at a fixed state."""
        if shell._varies:
            return self._at_varying(shell, d, uv, linear, load)
        X, dX = self._matrix(shell)
        e, pull = self._strains(shell, d, uv, linear)
        x0, dx0 = self._offset(shell) if shell._hot and self.kind != "strain" else (0.0, {})

        def back(k):
            g = pull(np.einsum("mlc,lci->mi", k, X))
            ke = np.tensordot(k, e, (0, 0)) if dX else None      # the sum over the points once for all parameters
            g._own = {n: float(np.sum(ke * x)) for n, x in dX.items()}
            for n, x in dx0.items():
                g._own[n] = g._own.get(n, 0.0) - load * float(np.einsum("mlc,lc->", k, x))
            return g
        return np.einsum("lci,mi->mlc", X, e) - load * x0, back

    def _places(self, n, thin):
        """For laminates that vary: the plies, positions and stresses that the measure needs of n plies, as index arrays."""
        if self.row > 2 and thin:
            raise ValueError(f"the stress {NAMES[self.row + 3]} needs a shell with theory='shear'")
        if not 0 <= self.ply < n:
            raise ValueError(f"ply {self.ply} does not exist: there are {n}")
        return np.array([[self.ply]]), np.array([[self.position]]), np.array([[self.row]])

    def _at_varying(self, shell, d, uv, linear, load):
        """As _at, for a laminate that varies over the shell: every point has its own matrices."""
        from .gradients import _add
        s, (e, pull), thin = shell.section, self._strains(shell, d, uv, linear), shell.theory == "thin"
        T = load * np.array(shell._temperature, float)
        rates = [{n: load * v for n, v in getattr(t, "d", {}).items()} for t in shell._temperature]
        plies = self.kind in ("stress", "index")
        if not plies and self.row >= e.shape[1]:
            raise ValueError(f"the {self.kind} {(NAMES if self.kind == 'strain' else RESULTANTS)[self.row]} needs a shell with theory='shear'")
        c = None if self.kind == "strain" else s.at(shell.patch, uv, not thin)
        if self.kind == "strain":
            x = e[:, self.row]
        elif not plies:
            x = np.einsum("mj,mj->m", c.C[:, self.row], e[:, :6]) - c.heat[:, self.row] @ T if self.row < 6 else np.einsum("mj,mj->m", c.shear[:, self.row - 6], e[:, 6:])
        else:
            at = (slice(None),) + self._places(len(s.plies), thin)
            x = np.nan_to_num(c.stresses(e, T))[at]             # thin shells have no numbers for 13 and 23, and no strength for them

        def back(k):
            sink = None
            if self.kind == "strain":
                ke = np.eye(e.shape[1])[self.row] * k[:, 0]
            elif plies:
                K = np.zeros((len(e), len(s.plies), 3, 5))
                K[at] = k
                ke, sink = c._pull_stresses(K, e, T, rates)
            else:
                ke, k1, i = np.zeros(e.shape), k[:, 0, 0], self.row
                G, S = np.zeros((len(e), 6, 6)), np.zeros((len(e), 2, 2))
                if i < 6:
                    ke[:, :6], G[:, i], E = k1[:, None] * c.C[:, i], k1[:, None] * e[:, :6], np.zeros((len(e), 6, 2))
                    E[:, i] = -k1[:, None] * T
                    sink = c._chain((G + np.swapaxes(G, 1, 2)) / 2, None, None, E)
                    for j, r in enumerate(rates):
                        for n, v in r.items():
                            sink.number(n, -v * (k1 @ c.heat[:, i, j]))
                else:
                    ke[:, 6:], S[:, i - 6] = k1[:, None] * c.shear[:, i - 6], k1[:, None] * e[:, 6:]
                    sink = c._chain(None, (S + np.swapaxes(S, 1, 2)) / 2)
            g = pull(ke)
            if sink is not None:
                g._own, g.fields = _add(g._own, sink.own), _add(g.fields, sink.fields)
                gP, gw = c.place.to_net(sink.X)
                g.P, g.w = g.P + gP.reshape(g.P.shape), g.w + gw.reshape(g.w.shape)
            return g
        return x if plies else x[:, None, None], back

    def values(self, shell, d, uv, linear=None, load_factor=1.0):
        """Values at points of a shell.

        Parameters
        ----------
        shell : Shell
            The shell.
        d : array_like
            Solution, shape (n,).
        uv : array_like
            Parameters of the points, shape (m, 2).
        linear : bool, optional
            As in ``Shell.strains``.
        load_factor : float, optional
            Load factor of the state, which multiplies a temperature; 1 by default.

        Returns
        -------
        numpy.ndarray
            Shape (m, places): one place for a component, all plies with three positions each for a failure index. Criteria with several modes add an axis for them.
        """
        return self._value(self._at(shell, d, uv, _linear(d, linear), load_factor)[0])[0]


def _warm(shell, pick):
    """Stresses of the temperature with held strains, those that `pick` takes from the array (plies, heights, 5), and their derivatives."""
    s, T = shell.section, np.array(shell._temperature, float)
    full = lambda Y, t: pick(np.concatenate([Y @ t, np.zeros(Y.shape[:2] + (2,))], -1))
    r = {n: full(x["Y"], T) for n, x in zip(s.names, s._d)}
    for k, t in enumerate(shell._temperature):
        for n, v in getattr(t, "d", {}).items():
            r[n] = r.get(n, 0.0) + full(s._r["Y"], v * np.eye(2)[k])
    return full(s._r["Y"], T), r


def _plies(shell, matrices=True):
    if not isinstance(shell.section, Laminate):
        raise ValueError("stresses need the plies: use a Laminate or isotropic as the section")
    if not matrices:
        return None
    n = 6 if shell.theory == "thin" else 8
    return shell.section._r["X"][..., :n], {a: x["X"][..., :n] for a, x in zip(shell.section.names, shell.section._d)}


def _cold(shell):
    if shell._hot or any(shell._other.get("_temperature", ())):
        raise ValueError("interlaminar stresses from the equilibrium of the plies are not available with a temperature")


class _Interlaminar(Measure):
    """Transverse shear stresses from the equilibrium of the plies: one of them, or an index of both at all heights."""

    def __init__(self, row=None, ply=None, position=None, strengths=None):
        self.row, self.ply, self.position, self.strengths = row, ply, position, strengths

    def _at(self, shell, d, uv, linear, load=1.0):
        from .interlaminar import recover
        _cold(shell)
        r = recover(shell, d, uv, linear)
        v = r.value
        if self.strengths is None:
            if not 0 <= self.ply < v.shape[1]:
                raise ValueError(f"ply {self.ply} does not exist: there are {v.shape[1]}")

            def back(k):
                a = np.zeros_like(v)
                a[:, self.ply, self.position, self.row] = k[:, 0, 0]
                return r.gradient(a)
            return v[:, self.ply, self.position, self.row][:, None, None], back
        return v.reshape(len(v), -1, 2) / self.strengths, lambda k: r.gradient((k / self.strengths).reshape(v.shape))

    def _value(self, x):
        if self.strengths is None:
            return super()._value(x)
        r = np.sqrt(np.sum(x * x, -1))
        return r, x / np.where(r > 0, r, np.inf)[..., None]


class _FibreCurvature(Measure):
    """Curvature of the paths of a ply in the surface, or the divergence of their directions. It does not depend on the displacements."""

    def __init__(self, ply, kind):
        super().__init__(kind, 0, ply, 0)

    def _at(self, shell, d, uv, linear=False, load=1.0):
        from .fields import _constant, _Place, _Sink
        from .gradients import ShapeGradient
        from .section import Laminate
        from .varying import _named
        s = shell.section
        if not isinstance(s, Laminate):
            raise ValueError("the curvature of the fibres needs the plies: use a Laminate as the section")
        if not 0 <= self.ply < len(s.plies):
            raise ValueError(f"ply {self.ply} does not exist: there are {len(s.plies)}")
        p, place, k = s.plies[self.ply], _Place(shell.patch, uv), np.pi / 180
        f = _constant(_named(p.angle, p._dangle))
        (angle, back_angle), (slope, back_slope) = f._at(place), f._slope(place)
        X = shell.patch.P.reshape(-1, 3)
        B = np.stack([R @ X for R in place.R[1:]], 1)            # derivatives _1, _2, _11, _22, _12 of the position
        c = np.cos((angle + s.angle) * k), np.sin((angle + s.angle) * k)

        def curvature(B, c, slope):
            A1, A2, n = B[:, 0], B[:, 1], np.cross(B[:, 0], B[:, 1])
            dot = lambda a, b: np.sum(a * b, -1)
            J = np.sqrt(dot(n, n))
            n = n / J[:, None]
            m = A1 if s.direction is None else s.direction - n * (n @ s.direction)[:, None]
            size = np.sqrt(dot(m, m))
            f1 = m / size[:, None]
            f2 = np.cross(n, f1)
            turn = []                                           # of the material axes on the surface along u and v: f1,a . f2
            for a, b in ((B[:, 2], B[:, 4]), (B[:, 4], B[:, 3])):                        # A1,a and A2,a
                if s.direction is None:
                    turn.append(dot(a, f2) / size)
                else:
                    turn.append(-dot(np.cross(a, A2) + np.cross(A1, b), f2) / J * (n @ s.direction) / size)
            t = c[0][:, None] * f1 + c[1][:, None] * f2
            if self.kind == "divergence":
                t = np.cross(n, t)
            up = np.stack([dot(np.cross(A2, n), t), dot(np.cross(n, A1), t)], 1) / J[:, None]         # components of the direction along A1 and A2
            return dot(up, slope * k + np.stack(turn, 1))
        v = curvature(B, c, slope)

        def back(w):
            w, e, sink = w[:, 0, 0], 1e-30j, _Sink(place)
            by = lambda *a: w * np.imag(curvature(*a)) / 1e-30
            back_angle(by(B, (c[0] - e * k * c[1], c[1] + e * k * c[0]), slope), sink)
            back_slope(np.stack([by(B, c, slope + e * np.eye(2)[i]) for i in (0, 1)], 1), sink)
            gP, gw = 0.0, 0.0
            for i in range(5):
                G = np.zeros(place.X.shape)
                for j in range(3):
                    D = B.astype(complex)
                    D[:, i, j] += e
                    G[:, j] = by(D, c, slope)
                x, y = place.to_net(G + (sink.A[:, i] if i < 2 else 0), i + 1)
                gP, gw = gP + x, gw + y
            x, y = place.to_net(sink.X)
            return ShapeGradient(shell, float(w @ v), gP + x, gw + y, np.zeros(shell.n), own=sink.own, fields=sink.fields)
        return v[:, None, None], back


class FailureIndex(Measure):
    r"""Quadratic failure index in the plies, proportional to the load.

    Parameters
    ----------
    strengths : dict or sequence, optional
        Strengths of all plies, or one entry per ply, with None for plies that are not checked. A dictionary has any of the keys ``Xt, Xc`` (tension and compression along
        the fibres), ``Yt, Yc`` (across), ``S12``, ``S13``, ``S23`` (shear), all positive. Stresses without a strength are ignored. ``S13, S23`` alone check the shear between and in the plies.
        By default the strengths that the plies bring themselves, see :class:`structiga.Ply`; thin shells, whose theory has no stresses 13 and 23, then leave ``S13`` and ``S23`` out, and refuse them if they are given here.
    interaction : float, optional
        The number c in :math:`F_{12} = c \sqrt{F_{11} F_{22}}`, -0.5 by default, between -1 and 1. It can only be measured under biaxial stress.

    Raises
    ------
    ValueError
        If a strength is unknown or not positive, or only one of a pair is given.

    See Also
    --------
    structiga.strength : Other criteria, reserve factors and first ply failure.
    von_mises : For isotropic plies.

    Notes
    -----
    With the criterion of Tsai and Wu [1]_, :math:`f \cdot \sigma + \sigma^T F \sigma = 1` at failure,

    .. math::

        f_1 = \frac1{X_t} - \frac1{X_c}, \quad F_{11} = \frac1{X_t X_c}, \quad F_{12} = c \sqrt{F_{11} F_{22}}, \quad F_{66} = \frac1{S_{12}^2},

    and the same for 2, 13 and 23. The index is the inverse of the factor by which the stresses can grow,

    .. math::

        I = \tfrac12 f \cdot \sigma + \sqrt{\tfrac14 (f \cdot \sigma)^2 + \sigma^T F \sigma},

    so failure is at 1 and an index of 0.5 leaves a factor of 2, which the left side of the criterion does not tell.

    References
    ----------
    .. [1] S. W. Tsai and E. M. Wu, "A general theory of strength for anisotropic materials", *Journal of Composite Materials* 5 (1971) 58-80.
       doi:10.1177/002199837100500106
    """

    kind, modes = "index", ("",)

    def __repr__(self):
        return f"{type(self).__name__}({self.kind})"

    def __init__(self, strengths=None, interaction=-0.5):
        self.strengths, self.interaction = strengths, float(interaction)
        if not abs(self.interaction) < 1:
            raise ValueError(f"interaction {interaction}: it must lie between -1 and 1, or the criterion has no closed surface")

    def _form(self, s):
        F, f = np.zeros((5, 5)), np.zeros(5)
        s = dict(s or {})
        if "limit" in s:                                        # an isotropic material: the equivalent stress
            if not s["limit"] > 0 or len(s) > 1:
                raise ValueError(f"strengths {s}: a positive limit alone stands for the equivalent stress of von Mises")
            return _VonMises._form(self, s)
        for i, (t, c) in enumerate((("Xt", "Xc"), ("Yt", "Yc"))):
            if (t in s) != (c in s):
                raise ValueError(f"strengths {t} and {c} are needed together, got {s}")
        for k, v in s.items():
            if k not in ("Xt", "Xc", "Yt", "Yc", "S12", "S13", "S23"):
                raise ValueError(f"unknown strength {k!r}")
            if not v > 0:
                raise ValueError(f"strength {k} = {v}: it must be positive")
        for i, (t, c) in enumerate((("Xt", "Xc"), ("Yt", "Yc"))):
            if t in s:
                f[i], F[i, i] = 1 / s[t] - 1 / s[c], 1 / (s[t] * s[c])
        F[0, 1] = F[1, 0] = self.interaction * np.sqrt(F[0, 0] * F[1, 1])
        for i, k in ((2, "S12"), (3, "S13"), (4, "S23")):
            if k in s:
                F[i, i] = 1 / s[k]**2
        return F, f

    def _of(self, shell):
        """Strengths of the plies of a shell."""
        plies = getattr(shell.section, "plies", ())
        s = [p.strengths for p in plies] if self.strengths is None else [self.strengths] * len(plies) if isinstance(self.strengths, dict) else list(self.strengths)
        if len(s) != len(plies):
            raise ValueError(f"{len(s)} entries of strengths for {len(plies)} plies")
        return s

    def _at(self, shell, d, uv, linear, load=1.0):
        _plies(shell, False)
        self._now = self._of(shell), shell.section.plies
        return super()._at(shell, d, uv, linear, load)

    def _places(self, n, thin):
        use = self._prepare(*self._now, thin)
        k = np.repeat(use, 3)[:, None]
        return np.broadcast_to(k, (len(k), 5)), np.broadcast_to(np.tile(np.arange(3), len(use))[:, None], (len(k), 5)), np.broadcast_to(np.arange(5), (len(k), 5))

    def _used(self, s):
        use = [k for k, e in enumerate(s) if e]
        if not use:
            raise ValueError("no ply has a strength")
        return use

    def _prepare(self, s, plies, thin):
        """Matrices of the criterion for the plies that are checked, and their numbers."""
        use = self._used(s)
        if thin and any(k in e for e in s if e for k in ("S13", "S23")):
            if self.strengths is not None:                      # asked for here, not only known of the material
                raise ValueError("strengths S13 and S23 need a shell with theory='shear': thin shells have no such stresses here. Leave them out, or see measures.delamination for the stresses between the plies")
            s = [e and {k: v for k, v in e.items() if k not in ("S13", "S23")} for e in s]
            if any(not s[k] for k in use):
                raise ValueError("a ply has the strengths S13 or S23 only, which need a shell with theory='shear'")
        self._F, self._f = (np.repeat(a, 3, 0) for a in map(np.array, zip(*[self._form(s[k]) for k in use])))
        return use

    def _offset(self, shell):
        use = self._used(self._now[0])
        return _warm(shell, lambda Y: Y[use].reshape(-1, 5))

    def _matrix(self, shell):
        X, d = _plies(shell)
        use = self._prepare(*self._now, shell.theory == "thin")
        flat = lambda x: x[use].reshape((-1,) + x.shape[2:])
        return flat(X), {a: flat(x) for a, x in d.items()}

    def _value(self, x):
        g = np.swapaxes(np.swapaxes(x, 0, 1) @ np.swapaxes(self._F, 1, 2), 0, 1)
        b = np.einsum("li,mli->ml", self._f, x) / 2
        r = np.sqrt(b * b + np.sum(g * x, -1))
        i = 1 / np.where(r > 0, r, np.inf)
        return b + r, self._f / 2 + i[..., None] * (g + b[..., None] * self._f / 2)


class _VonMises(FailureIndex):
    def __init__(self, limit):
        self.strengths = None if limit is None else {"limit": float(limit)}

    interaction = -0.5

    def _of(self, shell):
        s = super()._of(shell)
        if self.strengths is None and not any(e and "limit" in e for e in s):
            raise ValueError("von_mises: no ply has a limit. Give it to the section, isotropic(..., limit=), or to the criterion, von_mises(limit); von_mises(1.0) is the stress itself")
        if any(e and "limit" not in e for e in s):
            raise ValueError("von_mises: a ply has the strengths of a fibre composite, use a criterion of structiga.strength, which takes limits of metals as well")
        return s

    def _form(self, s):
        F = np.diag([1.0, 1, 3, 3, 3]) / s["limit"]**2
        F[0, 1] = F[1, 0] = -0.5 / s["limit"]**2
        return F, np.zeros(5)


def von_mises(limit=None):
    r"""Equivalent stress of von Mises in all plies, divided by a limit.

    Parameters
    ----------
    limit : float, optional
        Allowed stress. By default the limits of the plies, as in ``isotropic(..., limit=)``. With 1 the measure is the stress itself.

    Returns
    -------
    Measure
        :math:`\sqrt{\sigma_1^2 + \sigma_2^2 - \sigma_1 \sigma_2 + 3 (\tau_{12}^2 + \tau_{13}^2 + \tau_{23}^2)}` / `limit`.

    Raises
    ------
    ValueError
        If the limit is not positive, or, when the measure is evaluated, no ply of a shell has one.
    """
    if limit is not None and not limit > 0:
        raise ValueError(f"limit {limit}: it must be positive")
    return _VonMises(limit)


def _row(name, names):
    if name not in names:
        raise ValueError(f"unknown component {name!r}, use one of {names}")
    return names.index(name)


def strain(name):
    """Component of the strains in the material axes.

    Parameters
    ----------
    name : str
        ``"11"``, ``"22"``, ``"12"`` for the reference surface, ``"k11"``, ``"k22"``, ``"k12"`` for the curvatures, ``"13"``, ``"23"`` for transverse shear.

    Returns
    -------
    Measure
        The component.

    Raises
    ------
    ValueError
        If the name is unknown.
    """
    return Measure("strain", _row(name, NAMES))


def resultant(name):
    """Component of the resultants in the material axes.

    Parameters
    ----------
    name : str
        ``"N11"``, ``"N22"``, ``"N12"``, ``"M11"``, ``"M22"``, ``"M12"``, ``"Q13"`` or ``"Q23"``.

    Returns
    -------
    Measure
        The component.

    Raises
    ------
    ValueError
        If the name is unknown.
    """
    return Measure("resultant", _row(name, RESULTANTS))


def stress(name, ply=0, position="top"):
    """Component of the stress in the axes of a ply.

    Parameters
    ----------
    name : str
        ``"11"``, ``"22"``, ``"12"``, ``"13"`` or ``"23"``.
    ply : int, optional
        Number of the ply from the bottom, 0 by default.
    position : str, optional
        ``"bottom"``, ``"middle"`` or ``"top"`` of the ply; the top by default.

    Returns
    -------
    Measure
        The component.

    Raises
    ------
    ValueError
        If a name is unknown.
    """
    return Measure("stress", _row(name, ("11", "22", "12", "13", "23")), int(ply), _row(position, POSITIONS))


def interlaminar(name, ply=0, position="top"):
    """Transverse shear stress from the equilibrium of the plies, as from ``Shell.interlaminar``.

    Parameters
    ----------
    name : str
        ``"13"`` or ``"23"``, in the axes of the ply.
    ply : int, optional
        Number of the ply from the bottom, 0 by default. The interface to the next ply is its top.
    position : str, optional
        ``"bottom"``, ``"middle"`` or ``"top"`` of the ply; the top by default.

    Returns
    -------
    Measure
        The component, for thin shells and shells with transverse shear.

    Raises
    ------
    ValueError
        If a name is unknown.

    See Also
    --------
    stress : The same from the transverse shear forces alone, without the derivatives of the strains.
    """
    return _Interlaminar(_row(name, ("13", "23")), int(ply), _row(position, POSITIONS))


def delamination(S13, S23):
    r"""Index of the transverse shear stresses from the equilibrium of the plies, at the bottom, the middle and the top of all plies.

    Parameters
    ----------
    S13, S23 : float
        Strengths, positive.

    Returns
    -------
    Measure
        :math:`\sqrt{(\tau_{13} / S_{13})^2 + (\tau_{23} / S_{23})^2}`, proportional to the load, with failure at 1. Normal stresses between the plies are not computed and not contained.

    Raises
    ------
    ValueError
        If a strength is not positive.

    Notes
    -----
    For its mean over a trimmed shell take ``how="integral"``. With ``"ks_integral"`` the integrand has a sharp minimum where both stresses vanish, and the integration takes many times longer.
    """
    if not min(S13, S23) > 0:
        raise ValueError(f"strengths S13 = {S13}, S23 = {S23}: they must be positive")
    return _Interlaminar(strengths=np.array([S13, S23], float))


def fiber_curvature(ply=0, kind="curvature"):
    r"""Curvature of the fibre paths of a ply, or how fast they run apart. It belongs to the laminate, not to a load.

    Parameters
    ----------
    ply : int, optional
        Number of the ply. 0 by default.
    kind : str, optional
        ``"curvature"``, the default: the curvature in the surface, one over the radius to which a tow is steered. ``"divergence"``: the relative change of the distance of neighbouring paths per length.

    Returns
    -------
    Measure
        Signed values, one over a length. ``Shell.fiber_curvature`` and ``fiber_curvature_gradient`` use it; it can also take the place of a stress.

    Raises
    ------
    ValueError
        If the kind is unknown.

    See Also
    --------
    structiga.steered_thickness

    Notes
    -----
    A ply with the angle :math:`\theta` from the material direction :math:`f_1` has the fibre direction :math:`t = \cos\theta\, f_1 + \sin\theta\, f_2` and the direction :math:`p = n \times t` across. With the turn
    :math:`\omega_\alpha = f_{1,\alpha} \cdot f_2` of the material axes on the surface, the curvature :math:`\kappa` and the divergence are

    .. math::

        \kappa = t^\alpha (\theta_{,\alpha} + \omega_\alpha), \qquad \operatorname{div} t = p^\alpha (\theta_{,\alpha} + \omega_\alpha) .

    Placement machines have a smallest radius r of the paths, thus :math:`|\kappa| \le 1 / r`. Tows of constant width whose paths run apart leave gaps, or overlap if they start side by side where they are farthest.
    """
    if kind not in ("curvature", "divergence"):
        raise ValueError(f"kind {kind!r}: use 'curvature' or 'divergence'")
    return _FibreCurvature(int(ply), kind)

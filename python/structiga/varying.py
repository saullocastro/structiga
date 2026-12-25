r"""Laminates whose fibre angles, thicknesses or offset change over the shell.

:class:`structiga.Laminate` makes a :class:`VaryingLaminate` by itself if it is given a :class:`structiga.fields.Field`. The shell evaluates it at all quadrature points and hands the numbers to the kernel; the kernel
returns the derivatives of a result with respect to these numbers, and :class:`Laminates` leads them back to the fields.
"""
import numpy as np

from .fields import _constant, _Place, _Sink
from .section import Laminate, Section, _laminate, _turned

__all__ = ["VaryingLaminate", "Laminates"]

UPPER = np.triu_indices(6)


class VaryingLaminate(Laminate):
    r"""Laminate with plies whose angle or thickness is a field. Made by :class:`structiga.Laminate`.

    Parameters
    ----------
    plies : sequence of Ply
        The plies from the bottom to the top. Plies can have fields in common, also with a factor, such as ``theta`` and ``-theta``.
    direction, angle : optional
        Material direction 1, from which the angles of the plies count, as in :class:`structiga.Section`.
    offset : float, Value or Field, optional
        As in :class:`structiga.Laminate`. With ``h * 0.5`` for the total thickness h, the plies lie on the surface everywhere.

    Raises
    ------
    ValueError
        If a member is asked for that is a single number in other sections, such as `C` or `mass`; at the use, if a thickness is not positive at a point.

    See Also
    --------
    Shell.section_at : The laminate at given points.
    Shell.fibre_curvature : Curvature of the steered paths.
    structiga.model.Model.with_fields : The same model with other control values.

    Notes
    -----
    Every quadrature point has its own :math:`A, B, D`, transverse shear stiffness, mass and thermal resultants, by the same formulas as in :class:`structiga.Laminate`. All analyses and their gradients follow from them. The derivatives
    of a result J with respect to the angles :math:`\theta_k` and the heights :math:`z_k` of the interfaces at a point are

    .. math::

        \frac{\partial J}{\partial \theta_k} = \sum_{p=0}^{2} \frac{z_k^{p+1} - z_{k-1}^{p+1}}{p + 1}\; G_p : \frac{d \bar Q}{d\theta}(\theta_k), \qquad
        \frac{\partial J}{\partial z_k} = \sum_{p=0}^{2} z_k^p\; G_p : (\bar Q_k - \bar Q_{k+1}),

    with the derivatives :math:`G_0, G_1, G_2` of J with respect to :math:`A, B, D`. This needs no derivative of a matrix for every control value.

    The formulas of laminate theory take the laminate as constant around each point. The stresses that the change of the stiffness itself brings between the plies are not contained, and :meth:`structiga.Shell.interlaminar` is refused.

    References
    ----------
    .. [1] Z. Gurdal, B. F. Tatting and C. K. Wu, "Variable stiffness composite panels: Effects of stiffness variation on the in-plane and buckling response", *Composites Part A* 39 (2008) 911-922.
       doi:10.1016/j.compositesa.2007.11.015
    """

    def __init__(self, plies, direction=None, angle=0.0, offset=0.0):
        from .section import Ply
        self.plies = list(plies)
        if not self.plies or not all(isinstance(p, Ply) for p in self.plies):
            raise ValueError("a laminate needs a list of Ply")
        self.offset, self.names, self._d = offset, (), []
        self._parts = [_constant(_named(x, r)) for p in self.plies for x, r in ((p.h, p._dh), (p.angle, p._dangle))] + [_constant(offset)]
        self.fields = {}
        for f in self._parts:
            for n, b in f.bases().items():
                if self.fields.setdefault(n, b) is not b:
                    raise ValueError(f"two different fields have the name {n!r}")
        self.spatial = any(f.spatial for f in self._parts)
        # the parts that are the same everywhere: checks of the direction and the matrix that turns the strains
        r = _laminate(self.plies, np.ones((1, len(plies))), np.zeros((1, len(plies))), np.zeros(1))
        self._frame = Section(r["C"][0, :3, :3], None, r["C"][0, 3:, 3:], direction=direction, angle=angle)
        self.direction, self.angle, self.turn, self.turn_shear = (getattr(self._frame, k) for k in ("direction", "angle", "turn", "turn_shear"))

    @property
    def _heavy(self):
        return any(p.rho > 0 for p in self.plies)

    def __getattr__(self, name):
        if name in ("C", "mass", "shear", "heat", "z", "dC", "dmass", "dshear", "dheat", "_r"):
            raise ValueError(f"the laminate varies over the shell, so {name!r} is not one number: use Shell.section_at(uv)")
        raise AttributeError(name)

    def vary(self, *args, **options):
        """Refused: the fields and named numbers of the plies are the parameters.

        Parameters
        ----------
        *args, **options
            Not used.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError("a laminate with fields takes its parameters from the fields and the named numbers of its plies")

    def stresses(self, strains, temperature=(0.0, 0.0)):
        """Refused: the plies differ from point to point.

        Parameters
        ----------
        strains, temperature
            Not used.

        Raises
        ------
        ValueError
            Always; ``Shell.stresses`` knows the points.
        """
        raise ValueError("the laminate varies over the shell: use Shell.stresses, which knows the points")

    def replaced(self, **values):
        """The same laminate with other control values.

        Parameters
        ----------
        **values
            Control values by the names of the fields, or numbers by the names of the arguments of a :class:`structiga.fields.FunctionField`.

        Returns
        -------
        VaryingLaminate
            New section. Names that do not belong to it have no effect.
        """
        return self._replaced(values, {})

    def _replaced(self, values, done):
        import copy
        new, plies = copy.copy(self), []
        new._parts = [f._replaced(values, done) for f in self._parts]
        for k, p in enumerate(self.plies):
            p = copy.copy(p)
            p.h, p.angle = (new._parts[2 * k + i] if hasattr(x, "_slope") else x for i, x in enumerate((p.h, p.angle)))
            plies.append(p)
        new.plies, new.offset = plies, new._parts[-1] if hasattr(self.offset, "_slope") else self.offset
        new.fields = {n: f._replaced(values, done) for n, f in self.fields.items()}
        return new

    def _numbers(self):
        """Names of the scalar parameters."""
        r = set()

        def walk(f):
            r.update(n for n in getattr(f, "rates", {}) if isinstance(n, str))
            for p in f.parts:
                walk(p)
        for f in self._parts:
            walk(f)
            for g in f.bases().values():
                walk(g)
        return r

    def at(self, patch, uv, shear=True):
        """The laminates at points of a patch.

        Parameters
        ----------
        patch : Patch
            The surface.
        uv : array_like
            Parameters of the points, shape (m, 2).
        shear : bool, optional
            With the transverse shear stiffness, which takes most of the time. True by default.

        Returns
        -------
        Laminates
            Thicknesses, angles and stiffnesses.
        """
        return Laminates(self, _Place(patch, uv), shear)


def _named(x, rates):
    """A number with the derivatives for its names."""
    from .section import Value
    return x if hasattr(x, "_slope") else Value(x, rates)


class Laminates:
    """A varying laminate at given points. Made by ``Shell.section_at``.

    Parameters
    ----------
    section : VaryingLaminate
        The laminate.
    place : object
        Points of a patch.
    shear : bool
        With the transverse shear stiffness.

    Attributes
    ----------
    h, angle : numpy.ndarray
        Thicknesses and angles of the plies, shape (m, number of plies).
    offset : numpy.ndarray
        Shape (m,).
    A, B, D : numpy.ndarray
        Stiffness matrices in the material axes, shape (m, 3, 3).
    mass : numpy.ndarray
        Moments of the density over the thickness, shape (m, 3).
    shear : numpy.ndarray or None
        Transverse shear stiffness, shape (m, 2, 2).
    heat : numpy.ndarray
        Resultants of a temperature as in :class:`structiga.Section`, shape (m, 6, 2).
    """

    def __init__(self, section, place, shear=True):
        self.section, self.place, n = section, place, len(section.plies)
        v, self._back = zip(*[f._at(place) for f in section._parts])
        self.h, self.angle, self.offset = np.stack(v[:-1:2], 1), np.stack(v[1:-1:2], 1), v[-1]
        if not self.h.min(initial=1) > 0 or not np.all(np.isfinite(self.h)):
            i, k = np.unravel_index(int(np.argmin(np.where(np.isfinite(self.h), self.h, -np.inf))), self.h.shape)
            raise ValueError(f"ply {k} has the thickness {self.h[i, k]:.6g} at the point (u, v) = {tuple(place.uv[i].tolist())}, {place.X[i].round(6).tolist()}: it must be positive")
        self._with, self._n, self._dH = shear, n, None
        r = _laminate(section.plies, self.h, self.angle, self.offset, False) if not shear or not len(self.h) else self._chunks(self.h, self.angle, self.offset)
        self.C, self.mass, self.heat, self._z, self._Q = r["C"], r["I"], r["E"], r["z"], r["Q"]
        self.A, self.B, self.D = self.C[:, :3, :3], self.C[:, :3, 3:], self.C[:, 3:, 3:]
        self.shear = r.get("H", np.zeros((0, 2, 2)) if shear else None)

    def _chunks(self, h, a, o, keys=("C", "I", "E", "z", "Q", "H")):
        """The laminates with transverse shear, in parts that need little memory."""
        r = [_laminate(self.section.plies, h[i:i + 4096], a[i:i + 4096], o[i:i + 4096]) for i in range(0, len(h), 4096)]
        return {k: np.concatenate([x[k] for x in r]) for k in keys}

    # -- for the kernel
    def _table(self, T):
        """Rows of the table of the kernel, for the temperature T."""
        s, m = self.section, len(self.h)
        t = np.zeros((m, 33))
        t[:, :21] = (s.turn.T @ self.C @ s.turn)[:, UPPER[0], UPPER[1]]
        if self._with:
            H = s.turn_shear.T @ self.shear @ s.turn_shear
            t[:, 21], t[:, 22], t[:, 23] = H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]
        t[:, 24:27] = self.mass
        t[:, 27:] = (self.heat @ np.asarray(T, float)) @ s.turn
        return t

    def _means(self):
        """Mean stiffnesses A, D, H for the factors of the joints, shape (m, 3)."""
        t = self._table((0, 0))
        return np.stack([(t[:, 0] + t[:, 6]) / 2, (t[:, 15] + t[:, 18]) / 2, (t[:, 21] + t[:, 23]) / 2], 1)

    def _from_means(self, g):
        """Rows of derivatives as of the kernel from those with respect to the means."""
        r = np.zeros((len(g), 27))
        for k, at in enumerate(((0, 6), (15, 18), (21, 23))):
            r[:, at] = g[:, k:k + 1] / 2
        return r

    def _pull(self, g, sink=None):
        """Derivatives of a number from those with respect to the first 27 numbers of the table."""
        s, m = self.section, len(self.h)
        G = np.zeros((m, 6, 6))
        G[:, UPPER[0], UPPER[1]] = g[:, :21]
        G = (G + np.swapaxes(G, 1, 2)) / 2                      # sum(G * dC) over all entries
        S = np.zeros((m, 2, 2))
        S[:, 0, 0], S[:, 0, 1], S[:, 1, 0], S[:, 1, 1] = g[:, 21], g[:, 22] / 2, g[:, 22] / 2, g[:, 23]
        return self._chain(s.turn @ G @ s.turn.T, s.turn_shear @ S @ s.turn_shear.T, g[:, 24:27], None, sink)

    def _pull_heat(self, n, T, rates, sink=None):
        """The same for the six resultants of the temperature T, whose named rates are given."""
        n = n @ self.section.turn.T
        sink = self._chain(None, None, None, n[:, :, None] * np.asarray(T, float), sink)
        for k, r in enumerate(rates):
            for name, v in r.items():
                sink.number(name, v * np.sum(n * self.heat[:, :, k]))
        return sink

    # -- derivatives
    def _chain(self, G=None, S=None, I=None, E=None, sink=None, gh=0.0, ga=0.0, go=0.0):
        """Derivatives of sum(G C) + sum(S H) + sum(I mass) + sum(E heat) for symmetric G and S in the material axes, with those already known for the thicknesses, angles and offsets."""
        plies, z, m, n = self.section.plies, self._z, len(self.h), self._n
        gz, ga = np.zeros((m, n + 1)), np.zeros((m, n)) + ga
        powers = [(z[:, 1:]**k - z[:, :-1]**k) / k for k in (1, 2, 3)]

        def interfaces(q):                                      # q: three numbers per ply that multiply the powers
            for k in range(3):
                gz[:, 1:] += q[k] * z[:, 1:]**k
                gz[:, :-1] -= q[k] * z[:, :-1]**k
        if G is not None:
            K = G[:, :3, :3], G[:, :3, 3:] + G[:, 3:, :3], G[:, 3:, 3:]
            interfaces([np.einsum("mij,mkij->mk", x, self._Q) for x in K])
            M = sum(p[:, :, None, None] * x[:, None] for p, x in zip(powers, K))
            T = _turned(self.angle)
            ga = ga + np.einsum("mkij,mkij->mk", _turned(self.angle, True) @ (M + np.swapaxes(M, 2, 3)), np.array([p._Q() for p in plies]) @ T)
        if I is not None:
            rho = np.array([p.rho for p in plies])
            interfaces([I[:, k:k + 1] * rho for k in range(3)])
        if E is not None:
            free = np.array([p._Q() @ (p.alpha1, p.alpha2, 0) for p in plies])
            K = E[:, :3, 0], E[:, 3:, 0] + E[:, :3, 1], E[:, 3:, 1]
            t, dt = (np.einsum("mkji,kj->mki", x, free) for x in (_turned(self.angle), _turned(self.angle, True)))
            interfaces([np.einsum("mi,mki->mk", x, t) for x in K])
            ga = ga + sum(p * np.einsum("mi,mki->mk", x, dt) for p, x in zip(powers, K))
        gh, go = gh + self._heights(gz), go + gz.sum(1)
        if S is not None and np.any(S):
            if self._dH is None:                                # by complex steps, kept: (2 n + 1, m, 2, 2)
                self._dH = [self._varied(j, ("H",))["H"] for j in range(2 * n + 1)]
            d = np.stack([np.sum(S * x, (1, 2)) for x in self._dH], 1)
            gh, ga, go = gh + d[:, :n], ga + d[:, n:2 * n], go + d[:, -1]
        return self._to_fields(gh, ga, go, sink)

    @staticmethod
    def _heights(gz):
        """Derivatives with respect to the thicknesses from those with respect to the heights of the interfaces: z_i = sum_(k < i) h_k - sum h / 2 + offset."""
        above = np.cumsum(gz[:, ::-1], 1)[:, ::-1]
        return above[:, 1:] - gz.sum(1)[:, None] / 2

    def _varied(self, j, keys):
        """Derivatives with respect to the variable j: thicknesses, angles, offset."""
        n = self._n
        h, a, o = (x.astype(complex) for x in (self.h, self.angle, self.offset))
        if j < n:
            h[:, j] += 1e-30j
        elif j < 2 * n:
            a[:, j - n] += 1e-30j
        else:
            o += 1e-30j
        return {k: np.imag(v) / 1e-30 for k, v in self._chunks(h, a, o, keys).items()}

    def _to_fields(self, gh, ga, go, sink=None):
        sink = _Sink(self.place) if sink is None else sink
        for k in range(self._n):
            self._back[2 * k](np.broadcast_to(gh, self.h.shape)[:, k], sink)
            self._back[2 * k + 1](np.broadcast_to(ga, self.h.shape)[:, k], sink)
        self._back[-1](np.broadcast_to(go, self.offset.shape), sink)
        return sink

    # -- stresses
    def stresses(self, strains, temperature=(0.0, 0.0)):
        """Stresses in the axes of the plies at the same points.

        Parameters
        ----------
        strains : array_like
            Strains and curvatures at the points, shape (m, 6), or with the transverse shear strains (m, 8), as from ``Shell.strains``.
        temperature : tuple of float, optional
            As in ``Laminate.stresses``.

        Returns
        -------
        numpy.ndarray
            Shape (m, number of plies, 3, 5), as from ``Laminate.stresses``.
        """
        e, T = np.asarray(strains, float), np.asarray(temperature, float)
        r = np.zeros((len(e), self._n, 3, 5))
        r[..., :3] = self._plane(self._qturn(), e, T)
        if e.shape[1] == 6:
            r[..., 3:] = np.nan
        else:
            for i in range(0, len(e), 4096):
                k = slice(i, i + 4096)
                r[k, ..., 3:] = np.einsum("mktij,mj->mkti", _laminate(self.section.plies, self.h[k], self.angle[k], self.offset[k])["X"][..., 3:, 6:], e[k, 6:])
        return r

    def _levels(self):
        z = self._z
        return np.stack([z[:, :-1], (z[:, :-1] + z[:, 1:]) / 2, z[:, 1:]], 2)          # (m, plies, 3)

    def _qturn(self, d=False):
        return np.array([p._Q() for p in self.section.plies]) @ _turned(self.angle, d)

    def _plane(self, S, e, T):
        a, b = np.einsum("mkij,mj->mki", S, e[:, :3]), np.einsum("mkij,mj->mki", S, e[:, 3:6])
        free = np.array([p._Q() @ (p.alpha1, p.alpha2, 0) for p in self.section.plies])
        y = self._levels()[..., None]
        return a[:, :, None] + y * b[:, :, None] - free[:, None] * (T[0] + y * T[1])

    def _pull_stresses(self, K, e, T, rates=()):
        """For the factors K of all stresses: the factors of the strains, and the derivatives of the sum by the fields at fixed strains."""
        n, k3 = self._n, K[..., :3]
        S, y = self._qturn(), self._levels()
        ke = np.zeros(e.shape)
        k0, k1 = k3.sum(2), np.einsum("mkti,mkt->mki", k3, y)
        ke[:, :3], ke[:, 3:6] = np.einsum("mki,mkij->mj", k0, S), np.einsum("mki,mkij->mj", k1, S)
        dS = self._qturn(True)
        ga = np.einsum("mki,mkij,mj->mk", k0, dS, e[:, :3]) + np.einsum("mki,mkij,mj->mk", k1, dS, e[:, 3:6])
        free = np.array([p._Q() @ (p.alpha1, p.alpha2, 0) for p in self.section.plies])
        by = np.einsum("mkti,mki->mkt", k3, np.einsum("mkij,mj->mki", S, e[:, 3:6]) - free * T[1])      # derivative with respect to the heights
        gz = np.zeros((len(e), n + 1))
        gz[:, :-1] += by[..., 0] + by[..., 1] / 2
        gz[:, 1:] += by[..., 2] + by[..., 1] / 2
        gh, go = self._heights(gz), gz.sum(1)
        if e.shape[1] == 8 and np.any(K[..., 3:]):
            q = e[:, 6:]
            d = np.zeros((len(e), 2 * n + 1))
            for i in range(0, len(e), 4096):
                k = slice(i, i + 4096)
                args = [x[k] for x in (self.h, self.angle, self.offset)]
                X = _laminate(self.section.plies, *args)["X"][..., 3:, 6:]
                ke[k, 6:] = np.einsum("mkti,mktij->mj", K[k, ..., 3:], X)
                for j in range(2 * n + 1):
                    v = [x.astype(complex) for x in args]
                    if j < 2 * n:
                        v[j // n][:, j % n] += 1e-30j
                    else:
                        v[2] += 1e-30j
                    d[k, j] = np.einsum("mkti,mktij,mj->m", K[k, ..., 3:], np.imag(_laminate(self.section.plies, *v)["X"][..., 3:, 6:]) / 1e-30, q[k])
            gh, ga, go = gh + d[:, :n], ga + d[:, n:2 * n], go + d[:, -1]
        sink = self._to_fields(gh, ga, go)
        for i, r in enumerate(rates):                           # the temperature may depend on parameters
            w = float(np.einsum("mkti,ki,mkt->", k3, free, y if i else np.ones_like(y)))
            for name, v in r.items():
                sink.number(name, -v * w)
        return ke, sink

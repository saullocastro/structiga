r"""Contact without friction in the nonlinear analysis: of shells with rigid bodies, and between shells that slide little.

The distance between a shell and its opponent is measured from the faces, not from the reference surfaces. Where it is negative by :math:`\delta`, a pressure :math:`k \delta` acts per reference area. The factor k is
no parameter: the theories of thin shells have no strain across the thickness, and k is this missing spring, in series with a second one for what the elements cannot resolve,

.. math::

    \frac1k = \sum_{shells} \Big( \frac{h^2}{A} + \frac{a^2}{f D} \Big),

with the thickness h of an equivalent homogeneous shell, the stiffness A in the plane and D in bending, the area a of the element and a number f that belongs to the degree. The second term is the deflection of one element under a unit pressure times a
small number. It vanishes with the mesh. Without it the many points of one element would hold its few functions more than they can follow a curved opponent. With a density m of the points (:mod:`structiga.resolution`) the area is that of the
piece between the points.

A rigid body stands still, moves on a given way (``body.moving``), or flies freely with a mass and an inertia (``body.free``, in ``transient`` alone). Both kinds touch with the forces of :mod:`structiga.sliding`. The body itself does not deform: the
flattening of a ball after Hertz is not contained, so the force of a very short impact on a thick plate is too large.
"""
import copy
import warnings

import numpy as np
import scipy.sparse as sp

from . import gradients as gr
from .resolution import Levels, parts, rule, spec
from .section import _rates
from .supports import _by_weights

__all__ = ["Plane", "Sphere", "Cylinder"]

_dot = lambda a, b: np.einsum("...i,...i->...", a, b)


def _cross(a, b):
    """Cross product of vectors in the last axis, without the checks of numpy.cross, which count for short arrays."""
    r = np.empty(np.broadcast_shapes(a.shape, b.shape), np.result_type(a, b))
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        r[..., i] = a[..., j] * b[..., k] - a[..., k] * b[..., j]
    return r


_unit = lambda v: v / np.sqrt(_dot(v, v))[..., None]


def rotation(r):
    """Matrix of a turn.

    Parameters
    ----------
    r : numpy.ndarray
        Axis times the angle in radians, shape (3,). It may be complex, and zero.

    Returns
    -------
    numpy.ndarray
        Shape (3, 3).
    """
    a = r @ r
    small = abs(a) < 1e-6
    s, c = (1 - a / 6 + a * a / 120, 0.5 - a / 24 + a * a / 720) if small else (np.sin(np.sqrt(a)) / np.sqrt(a), (1 - np.cos(np.sqrt(a))) / a)
    K = np.array([[0 * a, -r[2], r[1]], [r[2], 0 * a, -r[0]], [-r[1], r[0], 0 * a]])
    return np.eye(3) + s * K + c * (K @ K)


STILL = np.r_[np.zeros(3), np.eye(3).ravel()]                   # displacement and turn of a body that does not move


class Free:
    """What ``free`` of a rigid body keeps: the numbers of its motion and their rates.

    Parameters
    ----------
    body : structiga.contact.Plane, structiga.contact.Sphere or structiga.contact.Cylinder
        The body.
    mass, inertia, velocity, spin, force : float or array_like
        As for ``free``.
    """

    def __init__(self, body, mass, inertia, velocity, spin, force):
        num = lambda v: np.array([float(x) for x in v])
        by = lambda v: {n: np.array([_rates(x).get(n, 0.0) for x in v]) for n in dict.fromkeys(n for x in v for n in _rates(x))}
        self.mass, self.velocity, self.spin, self.force = float(mass), num(velocity), num(spin), num(force)
        if not (self.mass > 0 and np.isfinite(self.mass)) or any(len(x) != 3 or not np.all(np.isfinite(x)) for x in (self.velocity, self.spin, self.force)):
            raise ValueError(f"free body: a positive mass is needed, not {mass}, and three numbers for the velocity, the spin and the force")
        self.rates = dict(mass=_rates(mass), velocity=by(velocity), spin=by(spin), force=by(force), inertia={})
        if inertia is None and isinstance(body, Sphere):        # a full ball
            R = body.par[3]
            self.inertia = 0.4 * self.mass * R**2 * np.eye(3)
            for n in dict.fromkeys([*self.rates["mass"], *body.rates]):
                self.rates["inertia"][n] = 0.4 * (self.rates["mass"].get(n, 0.0) * R**2 + 2 * self.mass * R * body.rates.get(n, np.zeros(4))[3]) * np.eye(3)
        elif inertia is None:
            self.inertia = None
            if np.any(self.spin):
                raise ValueError("a body without inertia does not turn: give its inertia with the spin")
        else:
            J = np.array(inertia, object)
            full = lambda f: (lambda x: np.diag(np.broadcast_to(x, 3)) if x.ndim < 2 else x)(np.array([f(x) for x in J.ravel()], float).reshape(J.shape))
            self.inertia = full(float)
            self.rates["inertia"] = {n: full(lambda x: _rates(x).get(n, 0.0)) for n in dict.fromkeys(n for x in J.ravel() for n in _rates(x))}
            if self.inertia.shape != (3, 3) or np.abs(self.inertia - self.inertia.T).max() > 1e-12 * np.abs(self.inertia).max() or np.linalg.eigvalsh(self.inertia).min() <= 0:
                raise ValueError(f"inertia {inertia}: one or three positive numbers, or a symmetric positive definite matrix, are needed")

    @property
    def names(self):
        """Names of the parameters in these numbers.

        Returns
        -------
        tuple of str
            Without repetition.
        """
        return tuple(dict.fromkeys(n for r in self.rates.values() for n in r))


class _Body:
    """Rigid body: numbers `par` with their rates, `gap(x, par)` and `slope(x, par)`, its derivative, for points x (m, 3); both take complex numbers."""

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{x:.6g}' for x in self.par)}{', moving' if self.path is not None else ', free' if self.loose is not None else ''})"

    def _keep(self, *numbers):
        flat = [x for v in numbers for x in (v if np.ndim(v) else (v,))]
        self.par = np.array([float(x) for x in flat])
        if not np.all(np.isfinite(self.par)):
            raise ValueError(f"numbers {self.par} of a rigid body: they must be finite")
        self.path = self.loose = self.about = None              # prescribed motion, data of a free body, centre of the turn
        rates = [_rates(x) for x in flat]
        self.rates = {n: np.array([r.get(n, 0.0) for r in rates]) for n in dict.fromkeys(n for r in rates for n in r)}


    def moving(self, shift=None, turn=None, about=None):
        """The same body on a given way.

        Parameters
        ----------
        shift : callable, optional
            Function of the time, or of the load factor in ``nonlinear``, that returns the displacement, shape (3,).
        turn : callable, optional
            The same for the turn: the axis times the angle in radians, shape (3,), measured from the start.
        about : array_like, optional
            Point of the body about which it turns, shape (3,). By default the first point of the body: that of the plane, the centre of the sphere, the point on the axis of the cylinder.

        Returns
        -------
        structiga.contact.Plane, structiga.contact.Sphere or structiga.contact.Cylinder
            New body for ``add_contact``. A point X of it is at the time t at ``about + R(t) (X - about) + shift(t)``.

        Raises
        ------
        ValueError
            If neither a displacement nor a turn is given.
        """
        if not callable(shift) and not callable(turn):
            raise ValueError("a moving body needs a function of the time for its displacement or its turn")
        new = copy.copy(self)
        new.path, new.about = (shift, turn), None if about is None else np.reshape(np.array(about, float), 3)
        return new

    def free(self, mass, inertia=None, velocity=(0.0, 0.0, 0.0), spin=(0.0, 0.0, 0.0), force=(0.0, 0.0, 0.0), about=None):
        """The same body, free to fly in ``transient``: an impactor.

        Parameters
        ----------
        mass : float or structiga.Value
            Mass.
        inertia : array_like, optional
            Moments of inertia about the centre of mass: one or three numbers in the axes of the start, or a matrix, shape (3, 3). By default that of a full ball for a sphere; other bodies then do not turn.
        velocity, spin : sequence of float or structiga.Value, optional
            Velocity of the centre of mass and angular velocity at the start.
        force : sequence of float or structiga.Value, optional
            Constant force at the centre of mass, such as the weight.
        about : array_like, optional
            Centre of mass at the start, shape (3,). By default the first point of the body. Given here it is a fixed point, without derivatives.

        Returns
        -------
        structiga.contact.Plane, structiga.contact.Sphere or structiga.contact.Cylinder
            New body for ``add_contact``.

        Raises
        ------
        ValueError
            If the mass or the inertia is not positive.
        """
        new = copy.copy(self)
        new.loose, new.about = Free(self, mass, inertia, velocity, spin, force), None if about is None else np.reshape(np.array(about, float), 3)
        return new

    @property
    def moves(self):
        """Whether the body has a prescribed motion or is free."""
        return self.path is not None or self.loose is not None

    def _centre(self, p):
        return p[:3] if self.about is None else self.about

    def _pose(self, t):
        """Displacement and matrix of the turn of a prescribed motion, in one row."""
        if self.path is None:
            return STILL
        a, b = (np.zeros(3) if f is None else np.reshape(np.array(f(t), float), 3) for f in self.path)
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise ValueError(f"the motion of a rigid body is not finite at {t:.6g}")
        return np.r_[a, rotation(b).ravel()]


def _sizes(what, **given):
    for name, (x, n) in given.items():
        if np.size(x) != n or np.ndim(x) != (n > 1):
            raise ValueError(f"{what}: the {name} {x!r} must be {'one number' if n == 1 else 'three numbers'}")


class Plane(_Body):
    """Rigid half space.

    Parameters
    ----------
    origin, normal : sequence of float or structiga.Value
        A point on the surface and the direction out of the body, towards the shell. The plane z = 0 with the shell above it by default. Numbers with derivatives, as from ``structiga.cad.value``, give the gradients with respect to their parameters.

    Raises
    ------
    ValueError
        If the normal is zero.
    """

    def __init__(self, origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0)):
        _sizes("plane", origin=(origin, 3), normal=(normal, 3))
        self._keep(origin, normal)
        if len(self.par) != 6 or not np.any(self.par[3:]):
            raise ValueError(f"plane with the origin {origin} and the normal {normal}: a normal not zero is needed")

    def gap(self, x, p):
        """Distances of points from the surface of the body.

        Parameters
        ----------
        x : array_like
            Points, shape (m, 3).
        p : array_like
            Numbers of the body, as in its attribute `par`.

        Returns
        -------
        numpy.ndarray
            Shape (m,), negative inside the body.
        """
        return _dot(x - p[:3], _unit(p[3:]))

    def slope(self, x, p):
        """Unit normals of the body at the places next to points: the derivatives of the distances.

        Parameters
        ----------
        x : array_like
            Points, shape (m, 3).
        p : array_like
            Numbers of the body, as in its attribute `par`.

        Returns
        -------
        numpy.ndarray
            Shape (m, 3).
        """
        return np.broadcast_to(_unit(p[3:]), x.shape)


class Sphere(_Body):
    """Rigid sphere, or with `inside` the space around a spherical hole.

    Parameters
    ----------
    radius : float or structiga.Value
        Radius.
    center : sequence of float or structiga.Value, optional
        Center, (0, 0, 0) by default.
    inside : bool, optional
        True if the shell lies inside the sphere.

    Raises
    ------
    ValueError
        If the radius is not positive.
    """

    def __init__(self, radius, center=(0.0, 0.0, 0.0), inside=False):
        _sizes("sphere", radius=(radius, 1), center=(center, 3))
        self._keep(center, radius)
        self.sign = -1.0 if inside else 1.0
        if len(self.par) != 4 or not self.par[3] > 0:
            raise ValueError(f"sphere with the radius {radius}: it must be positive")

    def gap(self, x, p):
        """Distances of points from the surface of the body.

        Parameters
        ----------
        x : array_like
            Points, shape (m, 3).
        p : array_like
            Numbers of the body, as in its attribute `par`.

        Returns
        -------
        numpy.ndarray
            Shape (m,), negative inside the body.
        """
        return self.sign * (np.sqrt(_dot(x - p[:3], x - p[:3])) - p[3])

    def slope(self, x, p):
        """Unit normals of the body at the places next to points: the derivatives of the distances.

        Parameters
        ----------
        x : array_like
            Points, shape (m, 3).
        p : array_like
            Numbers of the body, as in its attribute `par`.

        Returns
        -------
        numpy.ndarray
            Shape (m, 3).
        """
        return self.sign * _unit(x - p[:3])


class Cylinder(_Body):
    """Rigid cylinder without ends, or with `inside` the space around a bore.

    Parameters
    ----------
    radius : float or structiga.Value
        Radius.
    origin, axis : sequence of float or structiga.Value, optional
        A point of the axis and its direction. The axis z by default.
    inside : bool, optional
        True if the shell lies inside.

    Raises
    ------
    ValueError
        If the radius is not positive or the axis is zero.
    """

    def __init__(self, radius, origin=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), inside=False):
        _sizes("cylinder", radius=(radius, 1), origin=(origin, 3), axis=(axis, 3))
        self._keep(origin, axis, radius)
        self.sign = -1.0 if inside else 1.0
        if len(self.par) != 7 or not self.par[6] > 0 or not np.any(self.par[3:6]):
            raise ValueError(f"cylinder with the radius {radius} and the axis {axis}: a positive radius and an axis that is not zero are needed")

    def _across(self, x, p):
        a, r = _unit(p[3:6]), x - p[:3]
        return r - _dot(r, a)[..., None] * a

    def gap(self, x, p):
        """Distances of points from the surface of the body.

        Parameters
        ----------
        x : array_like
            Points, shape (m, 3).
        p : array_like
            Numbers of the body, as in its attribute `par`.

        Returns
        -------
        numpy.ndarray
            Shape (m,), negative inside the body.
        """
        r = self._across(x, p)
        return self.sign * (np.sqrt(_dot(r, r)) - p[6])

    def slope(self, x, p):
        """Unit normals of the body at the places next to points: the derivatives of the distances.

        Parameters
        ----------
        x : array_like
            Points, shape (m, 3).
        p : array_like
            Numbers of the body, as in its attribute `par`.

        Returns
        -------
        numpy.ndarray
            Shape (m, 3).
        """
        return self.sign * _unit(self._across(x, p))


class _Pair:
    """Opponent on a shell: the arguments are the point of a, the point of b and the base vectors of b. The normal is that of the deformed b, so rigid motions of both cost no energy."""
    par, rates = np.zeros(0), {}

    def __init__(self, sign):
        self.sign = sign

    def gap(self, z, p):
        r, n = z[:, 0:3] - z[:, 3:6], _unit(np.cross(z[:, 6:9], z[:, 9:12]))
        return self.sign * _dot(r, n)

    def slope(self, z, p):
        r, N = z[:, 0:3] - z[:, 3:6], np.cross(z[:, 6:9], z[:, 9:12])
        J = np.sqrt(_dot(N, N))[:, None]
        n = N / J
        q = (r - _dot(r, n)[:, None] * n) / J
        return self.sign[:, None] * np.concatenate([n, -n, np.cross(z[:, 9:12], q), np.cross(q, z[:, 6:9])], 1)


SOFT = 384.0                                                    # deflection q a^4 / 384 D of a clamped strip as long as an element


class _Side:
    """Points on one shell: functions, areas and the spring of the shell, with their derivatives."""

    def __init__(self, shell, uv, parts=1.0):
        self.shell, P = shell, shell.patch
        self.uv, self.X = P._places(uv), P.P.reshape(-1, 3)
        self.R = P.functions(self.uv)
        A = self.A = [self.R[k] @ self.X for k in (1, 2)]
        N = np.cross(*A)
        self.J = np.linalg.norm(N, axis=1)
        self.normal = N / self.J[:, None]
        # stiffness in the axes of the kernel, as for the joints: one, or one at every point
        self.laws = shell.section.at(P, self.uv, False) if shell._varies else None
        C = shell._material()[0].reshape(6, 6) if self.laws is None else shell.section.turn.T @ self.laws.C @ shell.section.turn
        a, b, d = ((C[..., i, j] + C[..., i + 1, j + 1]) / 2 for i, j in ((0, 0), (0, 3), (3, 3)))
        box = P.boxes[P.element_at(self.uv)]
        self.spans = box[:, 2:] - box[:, :2]
        self.size = self.spans.prod(1) / parts                  # of the element, or of its part that has the points of a density
        self.stiff, self.fd = (a, b, d), SOFT * d
        self.spring = 12 * (d / a**2 - b**2 / a**3) + (self.J * self.size)**2 / self.fd       # 1 / k
        self.by_J = 2 * self.J * self.size**2 / self.fd
        self.by_C = 12 * (3 * b**2 / a**4 - 2 * d / a**3), -24 * b / a**3, 12 / a**2 - (self.J * self.size)**2 / self.fd / d        # by a, b, d
        z = self._heights()
        self.h = np.ptp(z, -1).min()

    def _heights(self):
        s = self.shell.section
        if self.laws is not None:
            return self.laws._z
        if not hasattr(s, "z"):
            raise ValueError("contact needs the faces of the shell: use a Laminate or isotropic as the section")
        return s.z

    def face(self, up):
        """Distances of the faces on the side of the normal (up) or the other one."""
        z, self.up = self._heights(), up
        return np.where(up, z[..., -1], -z[..., 0])

    def add_section(self, on, spring, face, total, i):
        """Derivatives with respect to the section from those with respect to the spring and to the distance of the face at the points `on`; the shell has the number i."""
        by = self._by_stiffness(on, spring)
        if self.laws is not None:
            sink = self._pull(on, by, face)
            for k, G in enumerate((sink.X, sink.A[:, 0], sink.A[:, 1])):
                gP, gw = self.laws.place.to_net(G, k)
                first = total["first"][i]
                total["P"][first:first + len(gP)] += gP
                total["w"][first:first + len(gw)] += gw
            total["own"][i], total["fields"][i] = gr._add(total["own"][i], sink.own), gr._add(total["fields"][i], sink.fields)
            return
        C, by = total["C"][i], [x.sum() for x in by]
        for k, m, v in (0, 0, by[0] / 2), (0, 3, by[1] / 4), (3, 0, by[1] / 4), (3, 3, by[2] / 2):
            C[k, m] += v
            C[k + 1, m + 1] += v
        s, o = self.shell.section, total["own"][i]
        for n, r in zip(s.names, s._d):
            o[n] = o.get(n, 0.0) + float(np.sum(face * np.where(self.up[on], r["z"][-1], -r["z"][0])))

    def _by_stiffness(self, on, spring):
        return [spring * np.broadcast_to(x, self.J.shape)[on] for x in self.by_C]

    def _pull(self, on, by, face, laws=None):
        """The same led back to the fields of a laminate that varies."""
        laws, m = laws or self.laws, len(self.uv)
        g, gz = np.zeros((m, 27)), np.zeros(self.laws._z.shape)
        for x, at in zip(by, ((0, 6), (3, 9), (15, 18))):       # places of A11, A22; B11, B22; D11, D22 in the table
            g[np.ix_(on, at)] = x[:, None] / 2
        gz[on, -1], gz[on, 0] = np.where(self.up[on], face, 0), np.where(self.up[on], 0, -face)
        return laws._to_fields(laws._heights(gz), 0.0, gz.sum(1), laws._pull(g))

    def slope(self, on, spring, face):
        """Derivatives by points that slide over the patch, along u and v: the slopes of the fields."""
        if self.laws is None:
            return np.zeros((len(on), 2))
        return gr._by_slopes(self.laws, lambda laws: self._pull(on, self._by_stiffness(on, spring), face, laws))[on]


class _Points:
    """Points of shell a with their opponents: forces, stiffness and derivatives. The weights are those of the (u, v) plane."""

    def __init__(self, model, contact, uv, w, partner=None):
        self.model, self.c, self.w = model, contact, w
        self.sides = [_Side(model.shells[contact.a], uv, parts(contact, uv))] + ([] if partner is None else [_Side(model.shells[contact.b], partner, parts(contact, uv))])
        a = self.sides[0]
        rows = [(contact.a, a.R[0])]
        if partner is None:
            self.body, up = contact.body, _dot(contact.body.slope(a.R[0] @ a.X, contact.body.par), a.normal) < 0
            faces = [a.face(up)]
        else:
            b = self.sides[1]
            rows += [(contact.b, b.R[k]) for k in range(3)]
            s = np.where(_dot(a.R[0] @ a.X - b.R[0] @ b.X, b.normal) < 0, -1.0, 1.0)
            self.body = _Pair(s)
            faces = [a.face(s * _dot(a.normal, b.normal) < 0), b.face(s > 0)]
        self.offset = sum(faces)
        self.k = 1 / sum(s.spring for s in self.sides)
        first, m = model._first, len(w)
        one = lambda i, R: sp.csr_matrix((R.data, R.indices + first[i], R.indptr), shape=(m, first[-1]))
        M = sp.vstack([sp.kron(one(i, R), sp.identity(3)) for i, R in rows]).tocsr()
        k = np.arange(len(rows))
        # the components of a point follow each other
        self.M = M[(3 * m * k[None, :, None] + 3 * np.arange(m)[:, None, None] + np.arange(3)).reshape(-1)]
        self.X = np.concatenate([s.patch.P.reshape(-1, 3) for s in model.shells]).ravel()
        self.nz = 3 * len(rows)
        self._mine = slice(first[contact.a], first[contact.a + 1])

    def at(self, d):
        return (self.M @ (self.X + d[:len(self.X)])).reshape(-1, self.nz)

    def depth(self, z, par=None):
        return self.offset - self.body.gap(z, self.body.par if par is None else par)

    def hessian(self, z, on):
        """Derivative of the slope times the pressure factor: H = k (g' g'^T - depth g'')."""
        s = _pick(self.body, on)
        g, p, H = s.slope(z[on], s.par), self.depth(z)[on], np.zeros((on.sum(), self.nz, self.nz))
        for i in range(self.nz):
            y = z[on].astype(complex)
            y[:, i] += 1e-30j
            H[:, i] = -p[:, None] * np.imag(s.slope(y, s.par)) / 1e-30
        return self.k[on][:, None, None] * (g[:, :, None] * g[:, None] + H)

    def force(self, d):
        z = self.at(d)
        p = np.maximum(self.depth(z), 0)
        return z, p, -(self.w * self.sides[0].J * self.k * p)[:, None] * self.body.slope(z, self.body.par)

    def _close(self, d):
        """Numbers of the points that may touch, and the rows of M for them; all points of a pair. The gap to a rigid body changes by no more than a point moves, and a point by no more than the control points, since the functions are positive with
        the sum one. So the points that were further away than that at an earlier state need not be looked at."""
        if len(self.sides) == 2 or len(self.w) < 2000:
            return None, self.M
        y = d[:len(self.X)].reshape(-1, 3)[self._mine]
        par = self.body.par
        kept = self.__dict__.get("_kept")
        way = np.inf if kept is None or not np.array_equal(kept[4], par) else np.sqrt(((y - kept[0])**2).sum(1).max())
        if not way <= kept[1] if kept is not None else True:
            deep = self.depth(self.at(d))
            reach = 2 * way if np.isfinite(way) else 0.0        # the next states often are as far away as this one from the last
            i = np.flatnonzero(deep > -1.0001 * reach - 1e-9 * np.abs(self.offset))
            kept = self._kept = y.copy(), reach, i, self.M[(self.nz * i[:, None] + np.arange(self.nz)).ravel()], par.copy()
        return kept[2], kept[3]

    def add_force(self, d, f):
        i, M = self._close(d)
        if i is None:
            f[:len(self.X)] += M.T @ self.force(d)[2].ravel()
        elif len(i):
            z, b = (M @ (self.X + d[:len(self.X)])).reshape(-1, self.nz), self.body
            p = np.maximum(self.offset[i] - b.gap(z, b.par), 0)
            f[:len(self.X)] += M.T @ (-(self.w[i] * self.sides[0].J[i] * self.k[i] * p)[:, None] * b.slope(z, b.par)).ravel()

    def stiffness(self, d, n):
        i = self._close(d)[0]
        if i is not None and not len(i):
            return sp.csr_matrix((n, n))
        z = self.at(d)
        on = self.depth(z) > 0
        if not on.any():
            return sp.csr_matrix((n, n))
        H = self.hessian(z, on) * (self.w * self.sides[0].J)[on][:, None, None]
        M = self.M[(self.nz * np.flatnonzero(on)[:, None] + np.arange(self.nz)).ravel()]
        m = on.sum()
        K = M.T @ sp.bsr_matrix((H, np.arange(m), np.arange(m + 1)), shape=(m * self.nz,) * 2) @ M
        K = K.tocoo()
        return sp.csr_matrix((K.data, (K.row, K.col)), shape=(n, n))

    def work(self, d, v):
        """Virtual work of the contact forces per area of the (u, v) plane of a, for a displacement v."""
        z, p, c = self.force(d)
        return _dot(c, (self.M @ v[:len(self.X)]).reshape(-1, self.nz)) / self.w

    def gradient(self, d, v, total):
        """Add the derivative of v . force(d) to `total`: arrays P, w (all control points), C (per shell), own (per shell) and moved."""
        z = self.at(d)
        on = np.flatnonzero(self.depth(z) > 0)
        if not len(on):
            return
        body = _pick(self.body, on)
        zeta = (self.M @ v[:len(self.X)]).reshape(-1, self.nz)[on]
        z, k, wJ = z[on], self.k[on], (self.w * self.sides[0].J)[on]
        g, p = body.slope(z, body.par), self.depth(self.at(d))[on]
        work = -k * p * _dot(g, zeta)                           # per area
        cz = wJ[:, None] * np.einsum("mij,mj->mi", self.hessian(self.at(d), self.depth(self.at(d)) > 0), zeta)
        cv = -(wJ * k * p)[:, None] * g
        first, shells = self.model._first, (self.c.a, self.c.b)
        V, Y = v[:len(self.X)].reshape(-1, 3), (self.X + d[:len(self.X)]).reshape(-1, 3)
        fields = [(0, 0, 0)] + [(1, j, 3 * j + 3) for j in range(3)][:3 * (len(self.sides) - 1)]        # side, derivative, place in z

        def put(side, j, c, f, points=True):                    # sum(c D_j f); f = control points + something fixed
            s, i = self.sides[side], shells[side]
            R = [r[on] for r in s.R[:3]]
            part = slice(first[i], first[i + 1])
            if points:
                total["P"][part] += R[j].T @ c
            total["w"][part] += _by_weights(s.shell.patch, R, j, c, f[part])
        for side, j, a in fields:
            put(side, j, cz[:, a:a + 3], Y)
            put(side, j, cv[:, a:a + 3], V, False)
        X = self.X.reshape(-1, 3)
        by_J = [-wJ * work * k * s.by_J[on] for s in self.sides]
        by_J[0] = by_J[0] + wJ * work / self.sides[0].J[on]
        by_face = -wJ * k * _dot(g, zeta)
        for i, (s, c) in enumerate(zip(self.sides, by_J)):      # area ratios
            n, A = s.normal[on] * c[:, None], [x[on] for x in s.A]
            put(i, 1, np.cross(A[1], n), X)
            put(i, 2, np.cross(n, A[0]), X)
            s.add_section(on, -wJ * work * k, by_face, total, shells[i])
        for n, r in body.rates.items():                         # parameters of the rigid body
            q = body.par + 1e-30j * r
            f = -k * (self.offset[on] - body.gap(z + 0j, q)) * _dot(body.slope(z + 0j, q), zeta)
            total["moved"][n] = total["moved"].get(n, 0.0) + float(np.sum(wJ * np.imag(f)) / 1e-30)
        if len(self.sides) == 2:                                # the opponents slide over b: (X_a - X_b) . B_i = 0
            b = self.sides[1]
            R, part = [r[on] for r in b.R], slice(first[self.c.b], first[self.c.b + 1])
            D = lambda f: [[R[q] @ f[part] for q in row] for row in ((1, 3, 5), (2, 5, 4))]
            dY, dV, dX = D(Y), D(V), D(X)
            A, n = [x[on] for x in b.A], b.normal[on]
            mu = np.stack([sum(_dot(cz[:, 3 * j + 3:3 * j + 6], dY[i][j]) + _dot(cv[:, 3 * j + 3:3 * j + 6], dV[i][j]) for j in range(3))
                           + by_J[1] * _dot(n, np.cross(dX[i][1], A[1]) + np.cross(A[0], dX[i][2])) for i in (0, 1)], 1) + b.slope(on, -wJ * work * k, by_face)
            r = (self.sides[0].R[0] @ self.sides[0].X)[on] - (b.R[0] @ b.X)[on]
            F = np.stack([np.stack([_dot(r, dX[j][1 + i]) - _dot(A[i], A[j]) for j in (0, 1)], 1) for i in (0, 1)], 1)
            lam = -np.linalg.solve(np.swapaxes(F, 1, 2), mu[..., None])[..., 0]
            q = lam[:, :1] * A[0] + lam[:, 1:] * A[1]
            put(0, 0, q, X)
            put(1, 0, -q, X)
            for i in (0, 1):
                put(1, 1 + i, lam[:, i:i + 1] * r, X)


def _pick(body, on):
    return _Pair(body.sign[on]) if isinstance(body, _Pair) else body


class Contact(Levels):
    """Contact of one shell of a model with a rigid body or another shell. Made by ``add_contact``.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    a : int
        Number of the shell whose quadrature points are watched.
    other : Plane, Sphere, Cylinder or int
        Rigid body, or the number of the other shell.
    density : str, int or tuple of int
        Factor of the number of watched points along u and v, or ``"auto"``, see :mod:`structiga.resolution`.
    elements : array_like of int, optional
        Elements in which there are more points, all by default.
    """

    def __init__(self, model, a, other, density="auto", elements=None):
        self.model, self.a = model, a
        self.density, self.auto = spec(density)
        self.elements = None if elements is None else tuple(elements)
        s = model.shells[a]
        self.b, self.body = (other, None) if isinstance(other, (int, np.integer)) else (None, other)
        if self.body is not None and not isinstance(self.body, _Body):
            raise ValueError(f"contact with {other!r}: a Plane, Sphere, Cylinder or another shell is needed")
        if s.outline is not None and len(s.outline[0]) and getattr(s, "_spline", None) is None:
            raise ValueError(f"contact of the shell {a}, a trimmed patch without its CAD face: use Structure.from_shape")
        uv, w, rates = rule(s, self.density, elements)          # cells in a trimmed shell: the pressure has kinks: the points of the stiffness, which move with the outline, would not give the derivative of the sum
        self.open = np.zeros(0, int)                            # points whose element reaches over the edge of b
        partner = None
        if self.b is not None:
            partner, there = _partners(s, model.shells[self.b], uv)
            if not there.any():
                raise ValueError(f"no point of the shell {a} lies opposite to the shell {self.b}")
            e = s.patch.element_at(uv)
            uv, w, rates, partner = uv[there], w[there], rates[there], partner[there]
            self.open = np.flatnonzero(np.isin(e[there], np.unique(e[~there])))
        self.points = _Points(model, self, uv, w, partner)
        p = self.points
        deep = p.depth(p.at(np.zeros(model.n)))
        h = min(x.h for x in p.sides)
        if deep.max() > 1e-6 * h:
            i = deep.argmax()
            raise ValueError(f"the faces overlap by {deep[i]:.3g} before any load, at the point (u, v) = {tuple(uv[i].tolist())} of the shell {a}: leave the thicknesses between the reference surfaces")
        self.rates = rates

    def _new(self, density, elements):
        return Contact(self.model, self.a, self.b if self.body is None else self.body, density, elements)

    def memory(self):
        """What it knows of the last state: nothing.

        Returns
        -------
        tuple
            Empty.
        """
        return ()

    def recall(self):
        """Take what :meth:`memory` gave: nothing."""

    def gaps(self, d):
        """Places and gaps of the watched points.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).

        Returns
        -------
        tuple of numpy.ndarray
            Places (u, v), shape (m, 2), and distances between the faces, shape (m,).
        """
        p = self.points
        return p.sides[0].uv, -p.depth(p.at(d))

    def gradient(self, d, v, total):
        """Add the derivative of v . (forces of the contact) for fixed v.

        Parameters
        ----------
        d, v : numpy.ndarray
            Displacements and the fixed vector, shape (n,).
        total : dict
            The sums, changed in place: see :func:`d_contact`.

        Raises
        ------
        ValueError
            If the shell presses on the edge of the other one, where the derivative does not exist.
        """
        p = self.points
        if len(self.open) and np.any(p.depth(p.at(d))[self.open] > 0):
            raise ValueError(f"the shell {self.a} presses on the edge of the shell {self.b}: the part of the elements over the edge changes with the geometry, which the derivative does not contain. "
                             f"Exchange the shells in add_contact, or extend the shell {self.b}")
        p.gradient(d, v, total)
        if self.rates.shape[1]:                                 # the weights change with the outline
            for n, x in zip(self.model.shells[self.a].patch.names, p.work(d, v) @ self.rates):
                total["moved"][n] = total["moved"].get(n, 0.0) + float(x)

    def results(self, d):
        """Pressures and gaps at the points of the shell a.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).

        Returns
        -------
        dict
            As from ``contact_results`` of the models.
        """
        p = self.points
        z = p.at(d)
        depth, x = p.depth(z), z[:, :3]
        r = dict(shell=self.a, other=self.b if self.body is None else self.body, density=self.density, uv=p.sides[0].uv, x=x, gap=-depth, pressure=p.k * np.maximum(depth, 0), area=p.w * p.sides[0].J)
        n = p.body.slope(z, p.body.par)[:, :3]
        r["force"] = (r["pressure"] * r["area"]) @ n
        if self.b is not None:
            q = x - z[:, 3:6]
            r["slip"] = np.linalg.norm(q - _dot(q, n)[:, None] * n, axis=1)
        return r

    def pressed(self, d):
        """Energy stored by the pressures.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).

        Returns
        -------
        float
            The energy.
        """
        r = self.results(d)
        return float(np.sum(r["pressure"] * np.maximum(-r["gap"], 0) * r["area"])) / 2

    def check(self, d):
        """Warn where the small sliding or the measure of the distance no longer holds.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).
        """
        p, r = self.points, self.results(d)
        on = r["pressure"] > 0
        if not on.any():
            return
        y = d[self.model._places(self.a)][:len(p.sides[0].X) * 3].reshape(-1, 3) + p.sides[0].X
        n = _unit(np.cross(p.sides[0].R[1][on] @ y, p.sides[0].R[2][on] @ y))
        c = np.abs(_dot(n, p.body.slope(p.at(d), p.body.par)[on][:, :3]))
        if c.min() < 0.9:
            warnings.warn(f"the shell {self.a} touches its opponent at an angle of {np.degrees(np.arccos(c.min())):.0f} degrees, where the distance of its face is not half its thickness", RuntimeWarning, stacklevel=4)
        if self.b is not None:
            b = p.sides[1]
            t, A = p.at(d)[on], np.stack([x[on] for x in b.A], 1)
            q = np.linalg.solve(A @ np.swapaxes(A, 1, 2), np.einsum("mij,mj->mi", t[:, 6:].reshape(-1, 2, 3), t[:, :3] - t[:, 3:6])[..., None])[..., 0]       # along the parameters
            if np.any(np.abs(q) > b.spans[on]):
                warnings.warn(f"the shell {self.a} slides by {r['slip'][on].max():.3g} over the shell {self.b}, more than an element: the opponents are those of the start", RuntimeWarning, stacklevel=4)


def _faces_from(c, d, pose=None):
    """Points of the faces of a contact with a rigid body in a state, as the body sees them. pose: its place, by default the present one."""
    if not hasattr(c, "group"):
        return c.points.at(d)[:, :3]
    x, b, pose = c._middle(d)[0], c.body, c.pose if pose is None else pose
    if b.moves:
        p = b._centre(b.par)
        x = (x - pose[:3] - p) @ pose[3:].reshape(3, 3) + p
    return x


def _passed(c, x, y):
    """Whether points went through a rigid body from x to y, the points of `_faces_from` in two states that follow each other: they are on the other side and the straight way between goes through the body, or they lie deep inside.

    The solver only sees the two states. If it finds none of the points inside, it takes the far side for free space."""
    b = c.body
    if isinstance(b, Plane) or b.sign < 0:
        return None
    R = b.par[-1]
    a, e = (b._across(x, b.par), b._across(y, b.par)) if isinstance(b, Cylinder) else (x - b.par[:3], y - b.par[:3])
    t = np.clip(-_dot(a, e - a) / np.maximum(_dot(e - a, e - a), 1e-300), 0, 1)[:, None]
    through = (_dot(a, e) < 0) & (np.linalg.norm(a + t * (e - a), axis=1) < R) | (_dot(e, e) < R * R / 4)        # or it stopped near the middle, from where the force may push to any side
    return f"the shell {c.a} passes into or through the {type(b).__name__.lower()} of the radius {R:.4g} within a step" if through.any() else None


def _partners(a, b, uv):
    """Closest points of the shell b in the reference, and whether they exist: inside the patch and inside its outline."""
    c, off = _closest(b.patch, a.patch.evaluate(uv))
    there = off < 1e-9 * np.linalg.norm(np.ptp(b.patch.P.reshape(-1, 3), 0))
    if b.trimmed:
        there &= _within(b, c)
    return c, there


def _closest(P, X, B=None, start=None):
    """Closest points of a patch to points in space, and how far the lines to them are from a right angle, as a length: not zero beyond an edge. B: other control points, start: places next to the closest ones; then the second result is the point with its base vectors."""
    given = start is not None
    B = P.P.reshape(-1, 3) if B is None else B
    rough = 1e-15 if start is None else 1e-11                  # the forces of sliding contact take one more step
    if start is None:
        start = P._closest(X)[0]
    c = start.copy()
    lo, hi = np.array([P.U[0], P.V[0]]), np.array([P.U[-1], P.V[-1]])
    for _ in range(50):
        R = P._net_at(c, B)
        r = X - R[0]
        f = np.stack([_dot(r, R[1]), _dot(r, R[2])], 1)
        H = np.stack([np.stack([_dot(R[1], R[1]) - _dot(r, R[3]), _dot(R[1], R[2]) - _dot(r, R[5])], 1), np.stack([_dot(R[1], R[2]) - _dot(r, R[5]), _dot(R[2], R[2]) - _dot(r, R[4])], 1)], 1)
        G = np.stack([np.stack([_dot(R[1], R[1]), _dot(R[1], R[2])], 1), np.stack([_dot(R[1], R[2]), _dot(R[2], R[2])], 1)], 1)
        det = lambda M: M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
        H = np.where((det(H) > 0.01 * det(G))[:, None, None], H, G)       # not beyond the centre of curvature
        for k in (0, 1):                                        # at an edge that holds the point back, the search goes on along it
            stop = ((c[:, k] <= lo[k]) & (f[:, k] < 0)) | ((c[:, k] >= hi[k]) & (f[:, k] > 0))
            H[stop, k], H[stop, :, k], H[stop, k, k], f[stop, k] = 0, 0, 1, 0
        new = np.clip(c + np.stack([H[:, 1, 1] * f[:, 0] - H[:, 0, 1] * f[:, 1], H[:, 0, 0] * f[:, 1] - H[:, 1, 0] * f[:, 0]], 1) / det(H)[:, None], lo, hi)
        step = np.abs(new - c).max()
        c = new
        if step < rough * np.abs(hi - lo).max():
            break
    R = P._net_at(c, B, 3)
    r = X - R[0]
    if given:
        return c, R
    return c, np.max([np.abs(_dot(r, R[k])) / np.linalg.norm(R[k], axis=1) for k in (1, 2)], 0)


def _within(shell, uv, n=400):
    """Points inside the outline of a trimmed face, by the crossings of a ray with a polygon of n lines per curve."""
    s = getattr(shell, "_spline", None)
    if s is None:
        raise ValueError("contact on a trimmed patch without its CAD face: use Structure.from_shape, or exchange the shells")
    inside = np.zeros(len(uv), bool)
    for c in s.outline:
        q = c.point_at(np.linspace(0, 1, n + 1))[0]
        # only lines that cross the height of a point count; sorting them by blocks keeps the memory small
        for a, b in zip(np.array_split(q[:-1], 8), np.array_split(q[1:], 8)):
            near = np.flatnonzero((uv[:, 1] >= min(a[:, 1].min(), b[:, 1].min())) & (uv[:, 1] <= max(a[:, 1].max(), b[:, 1].max())))
            v = uv[near, 1][:, None]
            cross = (a[:, 1] > v) != (b[:, 1] > v)
            with np.errstate(divide="ignore", invalid="ignore"):
                u = a[:, 0] + (v - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
            inside[near] ^= np.sum(cross & (uv[near, 0][:, None] < u), 1) % 2 == 1
    return inside


def d_contact(model, d, v):
    """Derivative of v . (forces of the contacts) for fixed v, like :func:`structiga.gradients.d_fint`.

    Parameters
    ----------
    model : Shell or Structure
        The model with its contacts.
    d, v : numpy.ndarray
        Displacements and the fixed vector, shape (n,).

    Returns
    -------
    structiga.gradients.ShapeGradient or structiga.gradients.StructureGradient
        Derivatives of the geometry, the sections, the fields and the bodies; `d` is the one with respect to the displacements.
    """
    n = int(model._first[-1])
    total = dict(P=np.zeros((n, 3)), w=np.zeros(n), C=[np.zeros((6, 6)) for _ in model.shells], own=[{} for _ in model.shells], fields=[{} for _ in model.shells], moved={}, first=model._first)
    value, K = 0.0, sp.csr_matrix((model.n,) * 2)
    for c in model._contacts:
        f = np.zeros(model.n)
        c.points.add_force(d, f)
        value += f @ v
        K = K + c.points.stiffness(d, model.n)
        back = c.gradient(d, v, total, c.bar) if hasattr(c, "bar") else c.gradient(d, v, total)
        if back is not None:
            c.back = back
    first = model._first
    parts = [gr.ShapeGradient(s, 0.0, total["P"][first[i]:first[i + 1]], total["w"][first[i]:first[i + 1]], C=total["C"][i], own=total["own"][i], fields=total["fields"][i]) for i, s in enumerate(model.shells)]
    if model.shells[0] is model:
        g = parts[0]
        g.value, g.d, g.moved = float(value), K @ v, total["moved"]
        return g
    return gr.StructureGradient(model, value, parts, K @ v, total["moved"])

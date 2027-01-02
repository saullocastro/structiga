r"""Equilibrium states along a history of loads and displacements, for contact with friction, where the state depends on the way. Used through ``quasistatic`` of the models."""
import numpy as np

from . import condensed
from . import gradients as gr
from .analyses import _lu, _supported
from .dynamics import Point, Transient, _Large, _Step
from .linearized import CaseSum, Pairs, cases_of, constraints_gradient, plus
from .resolution import STATIC, own_points

__all__ = ["ContactForce", "Quasistatic"]


class ContactForce:
    """Component of the force of a contact on the shell that is watched, with its friction, as a result of an analysis with steps.

    Parameters
    ----------
    direction : array_like
        Direction, shape (3,).
    contact : int, optional
        Number of the contact in the order of ``contact_results``, the first by default.
    """

    def __init__(self, direction, contact=0):
        self.direction, self.contact = np.reshape(np.array(direction, float), 3), int(contact)


class _Still(_Large):
    """Equations of equilibrium, as those of motion without mass."""

    def __init__(self, model, cases):
        self.model, self.cases, self.a, self.b, self.Z = model, cases, 0.0, 0.0, model.reduction[0]
        self.start()

    def start(self):
        self.g, self.inertia, self.dead = None, Pairs(), [CaseSum(c) for c in self.cases]

    def resist(self, d, v=None):
        return self.model.calc_fint(d)

    def stiffness(self, f, d, previous=()):
        m = self.model
        K = m._with_contacts(m._tangent(d, previous), d)
        for c, x in zip(self.cases, f):
            if c.follower:
                K = K - x * c.model.calc_KL(d, None)
        return K

    def collect(self, f, d, x):
        g = gr.d_fint(self.model, d, x)
        for c, s, k in zip(self.cases, self.dead, f):
            if c.follower:
                g = g - k * gr.d_fext(c.model, x, d)
            else:
                s.add(x, k)
        self.g = plus(self.g, -1.0 * g)

    def gradient(self):
        g = self.g
        for s in self.dead:
            g = plus(g, s.gradient())
        return g


class Quasistatic(Transient):
    r"""Equilibrium states along a history of loads and prescribed displacements, with gradients through all steps.

    Parameters
    ----------
    model : Shell or Structure
        The model, with supports against all rigid motions.
    times : array_like, optional
        Increasing numbers at which states are wanted; they only order the steps. The first belongs to the unloaded shell. (0, 1) by default.
    loads : list, optional
        Pairs of a model with loads and its factor, a number or a function of the time, as for :class:`structiga.dynamics.Transient`. By default the loads of the model times the time.
    moves : list, optional
        The same for prescribed displacements: pairs of a model with the same supports but other values, and its factor. By default those of the model times the time.
    step : float or array_like, optional
        Largest step, or the times of all steps, such as `steps` of another result. By default a twentieth of the whole time.
    tolerance : float, optional
        Largest unbalanced force relative to the largest force at a control point. 1e-09 by default.
    memory : float, optional
        As for :class:`structiga.dynamics.Transient`.

    Attributes
    ----------
    times, steps, d, iterations, refused : numpy.ndarray or int
        As for :class:`structiga.dynamics.Transient`.
    nearest : float
        After a gradient: how close a point of a contact with sliding came, at the end of a step, to a change between open and closed (relative to the deepest point) or stick and slip (relative to the limit of the traction).

    Raises
    ------
    ValueError
        If an argument is outside its range, or a case has other supports.
    RuntimeError
        If a step is not solved even after it was divided many times: the structure may snap or slide away, use ``transient`` then.

    See Also
    --------
    structiga.sliding : The forces of the contact.
    structiga.dynamics.Transient : The same with inertia.

    Notes
    -----
    Each step solves :math:`f(d_n, d_{n-1}, g_{n-1}) = F(t_n, d_n)` by Newton's method, with a line search where the unbalanced force along a step grows. If that fails, the step is divided; if the steps are given, its loads are
    raised in eight parts instead, with the same last state. The forces of friction depend on the last state :math:`d_{n-1}` and on the elastic slip :math:`g_{n-1}` left from it.

    With the multipliers :math:`\psi_n` of the equilibrium and :math:`\mu_n` of the elastic slip :math:`g_n = U(d_n, d_{n-1}, g_{n-1})`, the derivative of a result J goes back through the steps,

    .. math::

        \left(\frac{\partial r_n}{\partial d_n}\right)^T \psi_n = \frac{\partial J}{\partial d_n} + \left(\frac{\partial U_n}{\partial d_n}\right)^T \mu_n
        + \left(\frac{\partial U_{n+1}}{\partial d_n}\right)^T \mu_{n+1} - \left(\frac{\partial r_{n+1}}{\partial d_n}\right)^T \psi_{n+1}, \qquad
        \mu_n = \left(\frac{\partial U_{n+1}}{\partial g_n}\right)^T \mu_{n+1} - \left(\frac{\partial r_{n+1}}{\partial g_n}\right)^T \psi_{n+1} .

    It is the derivative of the discrete solution with its steps. The results are smooth between the changes of points from open to closed or from stick to slip, and have a kink where a point changes exactly at the end of a step. There the derivative
    does not exist and is refused. Differences across such a change differ from the derivative; the attribute `nearest` tells how close one is.
    """

    _limit = STATIC
    _last_zone = None                                           # factors that the solutions of one estimate share

    def __init__(self, model, times=(0.0, 1.0), loads=None, moves=None, step=None, tolerance=1e-9, memory=256.0):
        t = self.times = np.array(times, float).ravel()
        if len(t) < 2 or not np.all(np.diff(t) > 0) or not np.all(np.isfinite(t)):
            raise ValueError("times: at least two increasing numbers are needed, the first is the unloaded state")
        if not tolerance > 0:
            raise ValueError(f"tolerance {tolerance}: it must be positive")
        _supported(model)
        self.model, self.memory, self.tolerance, self._slides = model, float(memory), float(tolerance), model._slides()
        self._keeps, self.linear, self._trial, self._loose = False, False, None, False
        if any(c.body is not None and c.body.loose is not None for c in self._slides):
            raise ValueError("a free rigid body needs its inertia: use transient()")
        self._path, self._moves = None, 3 * model._first[-1]
        ramp = lambda t: t
        cases = cases_of(model, [(model, ramp)] if loads is None else loads)
        self._eq = _Still(model, cases)
        self._held, Z = [], self._eq.Z
        self._least = _lu(Z.T @ Z)
        C = model._constraints()[0]
        for other, f in [(model, ramp)] if moves is None else moves:
            D = other._constraints()[0]
            if len(C) != len(D) or any(a.shape != b.shape or abs(a - b).max() > 1e-12 * abs(a).max() for a, b in zip(C, D)):
                raise ValueError("moves: a model with the same supports, but other values of the displacements, is needed")
            self._held.append((other.reduction[1], f))
        self._first_try = np.ndim(step) == 0                     # steps that may be divided are not tried that hard
        self._resolve(np.ptp(t) / 20 if step is None else step)
        self._first_try = False

    @classmethod
    def _equilibrium(cls, model, d, load, keep=None):
        """Balanced displacements next to d for the loads of the model times a factor, or None."""
        q = cls.__new__(cls)
        q.model, q.tolerance, q.iterations, q._slides, q._eq = model, 1e-6, 0, model._slides(), _Still(model, cases_of(model, [(model, 1.0)], True))
        q._last_zone = keep
        try:
            return q._solve(d, [float(load)])
        except (_Step, RuntimeError, ValueError):
            return None

    def _place(self, t):
        """Prescribed part of the displacements."""
        return sum(((f(t) if callable(f) else f) * d for d, f in self._held), np.zeros(self.model.n))

    def _factors(self, t, h):
        return [*(c.at(t + h) for c in self._eq.cases), *self._way(t, h), self._place(t + h), [c.at(t) if t > self.times[0] else 0 * c.at(t) for c in self._eq.cases]]

    def _first(self):
        slip = np.zeros(sum(c.slip0.size for c in self._slides))
        self._carry(self._way(self.times[0], 0.0))
        return np.zeros(self.model.n), slip, np.zeros(self.model.n), np.zeros(self.model.n)

    def _start(self, y, h, f):
        return y

    def _accept(self, y, f=None):
        super()._accept(y[:2], f)

    def _advance(self, y, h, f):
        self._accept(y, f)
        *f, held, before = f
        move = held - y[2]
        try:                                                    # first from the last state, moved on as in the step before
            d = self._solve(y[0] + move + self._free(h * y[3]), f)
        except _Step:
            try:
                d = self._solve(y[0] + move, f)
            except _Step:                                       # the loads grow within the step, from the same last state: these states only lead to the one that is wanted
                if self._first_try:
                    raise
                d = y[0]
                for s in np.linspace(0, 1, 9)[1:]:
                    self._carry(f, s)
                    d = self._solve(d + move / 8, [a + s * (b - a) for a, b in zip(before, f)] + f[len(before):])
        self._outside(y[0], d)
        return d, self._slip(d) if self._slides else y[1], held, (d - y[0]) / h

    def _free(self, d):
        """Part of displacements that the supports leave."""
        Z = self._eq.Z
        return Z @ self._least.solve(Z.T @ d)

    def _solve(self, d, f):
        eq, Z = self._eq, self._eq.Z

        def out(d):
            a, b = eq.resist(d), eq.loads(f, d, None)
            if not np.all(np.isfinite(a)):
                raise _Step("the forces are not finite")
            return Z.T @ (a - b), max(np.abs(a).max(), np.abs(b).max(), 1e-300)
        if self.model._contacts and Z.shape[1] > condensed.MANY:
            def ratio(d):
                r, size = out(d)
                return -r, np.abs(r).max() / (size * self.tolerance)

            def tangent(d, before):
                with self.model._without_contacts():
                    return eq.stiffness(f, d, () if before is None else before)
            try:
                d, _, n = condensed.balance(self.model, Z, d, ratio, tangent, None, self._last_zone)
                self.iterations += n
                return d
            except (condensed.Lost, _Step, ValueError):         # what it cannot find is left to the common way, from the same start
                pass
        (r, size), last, previous = out(d), np.inf, ()
        for k in range(60):
            lu = _lu(Z.T @ eq.stiffness(f, d, previous) @ Z)
            x = -lu.solve(r)
            if not np.all(np.isfinite(x)):
                raise _Step("the tangent stiffness is singular")
            step, slope, a = Z @ x, x @ r, 1.0
            new, size = out(d + step)
            now = x @ new
            if self.model._contacts and abs(now) > (10 if k < 6 else 0.5) * abs(slope):        # a point of a contact opened, closed or began to slide; smaller growth is left alone, since thin shells need full steps, but not for long, or points change between stick and slip without end: find where the force along the step vanishes
                lo, hi, s0, s1 = 0.0, 1.0, slope, now
                for _ in range(6):
                    a = np.clip(lo - s0 * (hi - lo) / (s1 - s0) if s0 * s1 < 0 else 0.5 * hi, lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo))
                    new, size = out(d + a * step)
                    now = x @ new
                    if abs(now) < 0.5 * abs(slope):
                        break
                    if s0 * s1 < 0 and now * s0 > 0:
                        lo, s0 = a, now
                    else:
                        hi, s1 = a, now
            previous, d, r = d, d + a * step, new
            self.iterations += 1
            e = np.abs(r).max() / size
            if e < self.tolerance or (e < 1e-6 and k > 4 and e > 0.5 * last and a == 1):         # the rounding of the membrane forces of thin shells
                return d
            if k > 30 and e > 0.5 * last and e > 1e-2:
                break
            last = e
        raise _Step(f"Newton's method does not converge: the unbalanced force is {e:.2g} of the largest")

    def _again(self, n, y, start):
        exact, self.tolerance = self.tolerance, max(self.tolerance, 1e-6)
        try:
            return self._solve(start, self._f[n - 1][:-2])
        except (_Step, RuntimeError, ValueError):
            return None
        finally:
            self.tolerance = exact

    def _store(self, kept):
        self.d = np.array([y[0] for y in kept])

    @own_points
    def energies(self):
        """Energies at the given times.

        Returns
        -------
        dict
            ``strain`` of the shells, joints and supports, ``contact`` for that stored in the contacts, and ``friction``, what was lost by slip since the start.
        """
        return self._without_kinetic()

    def momentum(self):
        """Refused, since the states have no velocities.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError("a quasi-static path has no momentum")

    # -- results
    def _take(self, q):
        if isinstance(q, ContactForce):
            if not 0 <= q.contact < len(self.model._contacts):
                raise ValueError(f"contact {q.contact} does not exist: there are {len(self.model._contacts)}")
            return q
        if isinstance(q, Point) and q.of:
            raise ValueError("a quasi-static path has only displacements")
        return super()._take(q)

    def _values(self, q, first, last):
        if not isinstance(q, ContactForce):
            return super()._values(q, first, last)
        r = [float(q.direction @ self._contacts_at(n)[q.contact]["force"]) if n else 0.0 for n in range(first, last + 1)]
        return np.array(r)

    def _linear_part(self, q):
        return (None, 0) if isinstance(q, ContactForce) else super()._linear_part(q)

    def _measured(self, q, n, d, only):
        if isinstance(q, ContactForce):                         # it is added in the step that leads to the state
            return gr._embed(self.model, 0, 0.0, np.zeros((self.model.shells[0].patch.n, 3)), np.zeros(self.model.shells[0].patch.n), np.zeros(self.model.shells[0].patch.n * 3 + 2 * self.model.shells[0].patch.n * (self.model.shells[0].theory == "shear")))
        return super()._measured(q, n, d, only)

    def _adjoint(self, q, factors):
        self._forces = {}
        if isinstance(q, ContactForce):
            v, c = np.zeros(self.model.n), self.model._contacts[q.contact]
            a, b = self.model._first[c.a], self.model._first[c.a + 1]
            v[3 * a:3 * b] = np.tile(q.direction, b - a)
            self._forces = {k: (c, -x * v) for k, x in factors.items() if x}
        return super()._adjoint(q, factors)

    def _back(self, k, y, z, bar):
        eq, d, f = self._eq, z[0], self._f[k][:-2]
        self._accept(y, f)
        if self._slides:
            self._bars(bar[1])
        G, first, slip, extra = bar[0], np.zeros(self.model.n), np.zeros_like(bar[1]), None
        if self._slides:
            G = G + self._pull_slip(d)
        if k + 1 in self._forces:                               # the force of a contact at the end of this step
            c, v = self._forces[k + 1]
            extra = self._contact_part(c, d, v)
            G = G + extra[1]
            first += extra[2]
            i = sum(x.slip0.size for x in self._slides[:self._slides.index(c)]) if c in self._slides else 0
            if extra[3] is not None:
                slip[i:i + extra[3].size] += extra[3].ravel()
        J = eq.stiffness(f, d)
        x = self._solve_back(J, G)
        self._supports(eq.resist(d) - eq.loads(f, d, None), x, G - J.T @ x, d)
        eq.collect(f, d, x)
        if extra is not None:
            eq.g = plus(eq.g, extra[0])
        for i, (c, w) in enumerate(zip(eq.cases, f)):
            self._pulled[i][k] = c.model._transfers[0].pull(c.model, x) if np.ndim(w) else x @ c.force(1.0, d, None)
        for c in self._slides:
            first -= c.back[1]
            self.nearest = min(self.nearest, c.nearest)
        if self._slides:
            slip -= np.concatenate([c.back[2].ravel() for c in self._slides])
        return [first, slip, bar[2], bar[3]]

    def _contact_part(self, c, d, v):
        """Derivatives of v . (forces of one contact): of the model, of the displacements now, of the last ones and of the last elastic slip."""
        from .contact import d_contact
        every, bars = self.model._contacts, [getattr(x, "bar", None) for x in self._slides]
        try:
            self.model._contacts = [c]
            for x in self._slides:
                x.bar = None
            g = d_contact(self.model, d, v)
        finally:
            self.model._contacts = every
            for x, b in zip(self._slides, bars):
                x.bar = b
        now, g.d = g.d, None
        if c not in self._slides:
            return g, now, np.zeros(self.model.n), None
        return g, c.back[0], c.back[1], c.back[2]

    def _back_start(self, g, y, bar, at_state):
        return plus(plus(g, self._eq.gradient()), constraints_gradient(self.model, self._sup))

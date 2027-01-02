r"""Response in time, with large displacements and rotations, and gradients of the results. Used through ``transient`` of the models.

Notes
-----
The equations of motion :math:`M a + D(d, v) + f(d) = F(t, d, v)` are solved step by step by one of two implicit schemes. Both are of the second order in the size of the steps.
"""
import warnings

import numpy as np
import scipy.sparse as sp

from .view import Shown
from . import condensed
from . import gradients as gr
from . import resolution
from .analyses import Nonlinear, Static, _Factor, _lu, _measure
from .bodies import Bodied, RigidMotion
from .contact import _faces_from, _passed
from .linearized import CaseSum, Linear, Pairs, cases_of, constraints_gradient, mass_gradient, mass_matrix, massive, plus, rate_gradient
from .measures import smooth_maximum
from .model import _marked
from .patch import _axis, _place, _plain
from .resolution import MOVING, STATIC, coarse, own_points, pressed, refine, tell, worst
from .sparse import reduced
from .view import Shown

__all__ = ["Bound", "Point", "Transient"]


class Point:
    """Displacement, velocity or acceleration of a point as a result of an analysis in time or frequency.

    Parameters
    ----------
    uv : tuple of float
        Parameters (u, v) of the point, or its position (x, y, z) in space.
    direction : array_like
        Direction, shape (3,), or ``"x"``, ``"y"``, ``"z"``.
    shell : int or str, optional
        Number of the shell of a structure, or the tag of its face. By default the first for parameters (u, v), and for a position the one that is there.
    of : str, optional
        ``"displacement"``, ``"velocity"`` or ``"acceleration"``.

    Raises
    ------
    ValueError
        If `of` is something else, or the place is not one point.
    """

    def __repr__(self):
        return f"Point({self.uv}, direction {self.direction.tolist()}, {'' if self.shell is None else f'shell {self.shell}, '}{list(_STATE)[self.of]})"

    def __init__(self, uv, direction, shell=None, of="displacement"):
        if of not in _STATE:
            raise ValueError(f"of={of!r}: {', '.join(_STATE)} are possible")
        a, self.place = _place(uv), uv
        if len(a) != 1:
            raise ValueError(f"one point is needed, not {len(a)}")
        self.uv, self.direction, self.shell, self.of = tuple(a[0].tolist()), _axis(direction), 0 if shell is None and a.shape[1] == 2 else shell, _STATE.index(of)

    def _load(self, model):
        uv, i = model._spot(self.uv, self.shell, sided=False)
        model.shells[i].patch.functions(uv)
        return [(i, "point", "point", self.direction, *uv[0].tolist())]

    def _vector(self, model):
        return np.array(model._k.load(self._load(model), []))

    def _moved(self, model, x):
        """Derivative of the value for the fixed vector x: the functions at the point depend on the weights."""
        g = gr._get(model, model._k.load_adjoint(self._load(model), [], x, []))
        uv, i = model._spot(self.uv, self.shell, sided=False)
        moved = model._slide(self.place, i, uv[0], self.direction, x)
        if moved:
            g = g + gr._like(gr._embed(model, i, 0.0, np.zeros_like(model.shells[i].patch.P), np.zeros_like(model.shells[i].patch.w), moved=moved), g, model)
        g.d = None
        return g


_STATE = "displacement", "velocity", "acceleration"


class Bound:
    """A measure of strains or stresses at a point, or its smooth maximum over the shells, as a result of an analysis in time.

    Parameters
    ----------
    measure : structiga.measures.Measure
        What is measured.
    uv, shell, how, parameter : optional
        As in :meth:`structiga.analyses.Static.measure_gradient`.
    """

    def __init__(self, measure, uv=None, shell=None, how="pnorm", parameter=None):
        self.measure, self.options = measure, (uv, shell, how, parameter)


class _Way:
    """Start and length of a step, for rigid bodies with a prescribed motion."""

    def __init__(self, t, h):
        self.t, self.h = t, h


class _Step(Exception):
    """A time step that was not solved."""


class _Large:
    """Equations of motion with large displacements."""

    def __init__(self, model, cases, damping, lumped):
        self.model, self.cases, (self.a, self.b), self.lumped = model, cases, damping, lumped
        self.M = mass_matrix(model, False, lumped)
        self.Z = model.reduction[0]
        self.start()

    def start(self):
        """Empty sums for the derivatives."""
        self.g, self.inertia, self.dead = None, Pairs(), [CaseSum(c) for c in self.cases]

    def loads(self, f, d, v):
        return sum((c.force(x, d, v) for c, x in zip(self.cases, f)), np.zeros(self.model.n))

    def resist(self, d, v):
        r = self.model.calc_fint(d) + self.a * (self.M @ v)
        return r + self.b * np.array(self.model._k.rate_fint(d, v)) if self.b else r

    def stiffness(self, f, d, v, rate, previous=()):
        """Derivative of the forces with respect to the displacements, where the velocities change with the factor `rate`. previous: displacements of the last iterate, from which the stresses are extrapolated."""
        m = self.model
        K = m._with_contacts(m._tangent(d, previous), d) + rate * self.a * self.M
        if self.b:
            K = K + self.b * (rate * m._csr(m._k.rate_tangent(d, v, False)) + m._csr(m._k.rate_tangent(d, v, True)))
        for c, x in zip(self.cases, f):
            if c.follower:
                K = K - x * (c.model.calc_KL(d, v) + (rate * c.model.calc_CL(d) if c.flow else 0 * K))
        return K

    def pull_rate(self, f, d, v, x):
        """Derivative of x . (forces) with respect to the velocities."""
        r = self.a * (self.M @ x)
        if self.b:
            r = r + self.b * (self.model._csr(self.model._k.rate_tangent(d, v, False)) @ x)
        for c, k in zip(self.cases, f):
            if c.flow:
                r = r - k * (c.model.calc_CL(d) @ x)
        return r

    def pull(self, f, d, v, x):
        """Derivative of x . (forces) with respect to the displacements."""
        return self.stiffness(f, d, v, 0.0).T @ x

    def collect(self, f, d, v, a, x):
        """Subtract the derivative of x . (residual) for fixed vectors."""
        self.inertia.add(-x, a + self.a * v)
        g = gr.d_fint(self.model, d, x)
        if self.b:
            g = g + self.b * rate_gradient(self.model, d, x, v)
        for c, s, k in zip(self.cases, self.dead, f):
            if c.follower:
                g = g - k * gr.d_fext(c.model, x, d, v)
            else:
                s.add(x, k)
        self.g = plus(self.g, -1.0 * g)

    def gradient(self):
        g = self.g
        for x, y in self.inertia.products():
            g = plus(g, mass_gradient(self.model, x, y, False, self.lumped))
        for s in self.dead:
            g = plus(g, s.gradient())
        return g

    # -- the scheme that keeps energy and momentum: mean forces of a step from d to e in the time h
    def _mean(self, h):
        return 0.5 - self.b / h, 0.5 + self.b / h

    def mean_loads(self, f, d, e, h):
        m, v, r = (d + e) / 2, (e - d) / h, np.zeros(self.model.n)
        for c, x in zip(self.cases, f):
            if c.follower:
                t = c.model.calc_fext(m, v)
                if c.model._heated():
                    t = t - np.array(c.model._k.fint(m, True)) + np.array(c.model._k.mean_fint(d, e, 0.5, 0.5, True))
                r += x * t
            else:
                r += c.force(x)
        return r

    def mean_resist(self, d, e, h):
        r = np.array(self.model._k.mean_fint(d, e, *self._mean(h), False)) + self.a / h * (self.M @ (e - d))
        return r + self.model._soil() @ ((d + e) / 2) if self.model._bedded else r             # a foundation is linear and does not damp

    def mean_stiffness(self, f, d, e, h, fast=False):
        m, v, k = (d + e) / 2, (e - d) / h, self.model
        K = k._csr(k._k.mean_tangent(d, e, *self._mean(h), False, fast)) + self.a / h * self.M
        if k._bedded:
            K = K + 0.5 * k._soil()
        for c, x in zip(self.cases, f):
            if c.follower:
                k = c.model
                K = K - x * (0.5 * k.calc_KL(m, v) + k.calc_CL(m) / h)
                if k._heated():
                    K = K + x * (0.5 * k._csr(k._k.tangent(m, [], True)) - k._csr(k._k.mean_tangent(d, e, 0.5, 0.5, True, fast)))
        return K

    def mean_collect(self, f, d, e, h, a, x):
        """As :meth:`collect`. Returns the derivative of x . (forces) with respect to the first displacements."""
        m, v, s = (d + e) / 2, (e - d) / h, self.model
        self.inertia.add(-x, a + self.a * v)
        run = lambda k, w, heat: (None, 0.0) if k is None else k.mean_adjoint(d, e, x, *w, heat)
        (t, first), (o, _) = (run(k, self._mean(h), False) for k in (s._k, s._ko))
        g, l = gr._get(s, t, o, gr._joints(s)), np.array(first) - self.a / h * (self.M @ x)
        if s._bedded:
            g, l = gr._soil(s, g, m, x), l + 0.5 * (s._soil() @ x)
        for c, q, k in zip(self.cases, self.dead, f):
            if not c.follower:
                q.add(x, k)
                continue
            t = gr.d_fext(c.model, x, m, v)
            l = l - k * (0.5 * (c.model.calc_KL(m, v).T @ x) - c.model.calc_CL(m) @ x / h)
            if c.model._heated():
                (y, first), (o, _) = (run(n, (0.5, 0.5), True) for n in (c.model._k, c.model._ko))
                t = t - gr._temperature(c.model, 0, m, x, []) + gr._heat(c.model, list(y), None if o is None else list(o))
                l = l + k * (0.5 * (c.model._csr(c.model._k.tangent(m, [], True)) @ x) - np.array(first))
            g = g - k * t
        self.g = plus(self.g, -1.0 * g)
        return l


class _Small:
    """Equations of motion for small displacements about a state."""

    def __init__(self, model, cases, damping, lumped, rotary, state):
        self.model, self.cases, (self.a, self.b) = model, cases, damping
        self.lin = Linear(model, state, rotary, lumped)
        self.M, self.Z, at = self.lin.M, self.lin.Z, self.lin.at
        self.F = [np.array(c.model.calc_fext(at)) if c.follower else c.dead() for c in cases]
        self.flows = {i: (c.model.calc_KL(at), c.model.calc_CL(at)) for i, c in enumerate(cases) if c.flow}
        self.kept = {}
        self.start()

    def start(self):
        self.pairs = {k: Pairs() for k in ("stiffness", "mass", "material")}
        self.flow = {(i, rate): Pairs() for i in self.flows for rate in (False, True)}
        self.sums = [CaseSum(c, self.lin.at if c.follower else None) for c in self.cases]

    def loads(self, f, d, v):
        r = np.zeros(self.model.n)
        for i, (c, x) in enumerate(zip(self.cases, f)):
            r += c.force(x) if np.ndim(x) else x * self.F[i]
            if i in self.flows:
                r += x * (self.flows[i][0] @ d + self.flows[i][1] @ v)
        return r

    def resist(self, d, v):
        r = self.lin.K @ d + self.a * (self.M @ v)
        return r + self.b * (self.lin.S @ v) if self.b else r

    def stiffness(self, f, d, v, rate, previous=()):
        K = self.lin.K + rate * self.a * self.M
        if self.b:
            K = K + rate * self.b * self.lin.S
        for i, (A, B) in self.flows.items():
            K = K - f[i] * (A + rate * B)
        return K

    def pull_rate(self, f, d, v, x):
        r = self.a * (self.M @ x)
        if self.b:
            r = r + self.b * (self.lin.S @ x)
        for i, (_, B) in self.flows.items():
            r = r - f[i] * (B @ x)
        return r

    def pull(self, f, d, v, x):
        return self.stiffness(f, d, v, 0.0).T @ x

    def collect(self, f, d, v, a, x):
        self.pairs["stiffness"].add(-x, d)
        self.pairs["mass"].add(-x, a + self.a * v)
        self.pairs["material"].add(-x, v, self.b)
        for (i, rate), p in self.flow.items():
            p.add(x, v if rate else d, f[i])
        for s, k in zip(self.sums, f):
            s.add(x, k)

    def gradient(self):
        return self.lin.gradient(flow=[(self.cases[i], x, y, rate) for (i, rate), p in self.flow.items() for x, y in p.products()], loads=self.sums, **{k: p.products() for k, p in self.pairs.items()})


class Transient(Shown):
    r"""Response in time. Made by ``transient`` of the models.

    Parameters
    ----------
    model : Shell or Structure
        Model with a mass. It may be free to move, and it may have contacts.
    times : array_like
        Increasing times at which the state is kept, from the start on.
    loads : list of tuple, optional
        Pairs of a load case and its factor. A case is the model itself, or one from ``model.without_loads()`` with other loads. The factor is a number or a function of the time, which returns a number or, for a case with
        one transferred load (:mod:`structiga.transfer`), the pressures or forces at this time. By default the loads of the model, constant from the start on.
    step : float or array_like, optional
        Largest size of the steps, or the times of all steps, as ``other.steps`` of an earlier result. By default the size is chosen such that the estimated error is below `tolerance`.
    tolerance : float, optional
        Estimated error of the displacements in one step, relative to the largest displacement so far. 0.001 by default.
    scheme : str, optional
        ``"generalized-alpha"`` or ``"energy-momentum"``.
    dissipation : float, optional
        Ratio :math:`\rho` between 0 and 1 by which a step of the generalized-alpha scheme multiplies vibrations much faster than the steps. 1 keeps them, 0 removes them at once. 0.8 by default.
    damping : tuple of float, optional
        Factors (a, b) of the damping forces: a times the mass, and b times the stiffness of the material. For large rotations the second acts on the rates of the strains, so that a rigid motion is not damped. (0, 0) by default.
    start : Static, Nonlinear, tuple or array_like, optional
        Displacements at the start: a loaded state of the same model, as ``(path, i)`` the step i, or a vector, shape (n,). By default zero.
    velocity : tuple or array_like, optional
        Velocities at the start: a rigid motion (velocity of the origin, angular velocity), or a vector, shape (n,).
    impulse : list of tuple, optional
        Pairs of a load case and a factor: loads times a short duration, which act at the start and give the shell a velocity.
    lumped : bool, optional
        Mass matrix with the row sums on its diagonal, in the place of the consistent one.
    linear : bool, Static, Nonlinear or tuple, optional
        Small displacements: True about the unloaded shell, or a loaded state about which it vibrates. The displacements are then measured from this state, and the loads are those in addition to its own.
    rotary : bool, optional
        Rotary inertia for small displacements, as in ``Shell.frequencies``. With large displacements it is neglected.
    memory : float, optional
        Memory for the states of all steps in megabytes. If it does not suffice, some are kept and those between them are computed again for the gradients. 256 by default.

    Attributes
    ----------
    times : numpy.ndarray
        The given times.
    d, v, a : numpy.ndarray
        Displacements, velocities and accelerations at these times, shape (times, n). The other scheme has no accelerations: `a` is None.
    bodies : list of dict
        For every free rigid body its ``displacement``, ``velocity``, ``acceleration`` and ``spin`` in space, shape (times, 3), and the matrices ``turn``, shape (times, 3, 3).
    steps : numpy.ndarray
        Times of all steps.
    iterations : int
        Number of Newton iterations.
    refused : int
        Number of steps that were tried and divided, because they did not converge or had a large error.

    Raises
    ------
    ValueError
        If an argument is outside its range, a section has no mass, a state belongs to another model, the initial velocity does not fit the supports, displacements are prescribed without a start from a loaded state, or
        the energy-momentum scheme is asked for contact or small displacements.
    RuntimeError
        If the equations of a step are not solved even with a very small step.

    See Also
    --------
    structiga.vibration.Harmonic : Steady vibrations.

    Notes
    -----
    *Generalised-alpha* [1]_, in the form with an auxiliary acceleration :math:`\hat a` [2]_. Equilibrium holds at the end of every step,

    .. math::

        M a_1 + D(d_1, v_1) + f(d_1) = F(t_1, d_1, v_1), \qquad (1 - \alpha_m) \hat a_1 + \alpha_m \hat a_0 = (1 - \alpha_f) a_1 + \alpha_f a_0 ,

    .. math::

        d_1 = d_0 + h v_0 + h^2 ((\tfrac12 - \beta) \hat a_0 + \beta \hat a_1), \qquad v_1 = v_0 + h ((1 - \gamma) \hat a_0 + \gamma \hat a_1),

    with :math:`\alpha_m = (2 \rho - 1)/(\rho + 1)`, :math:`\alpha_f = \rho/(\rho + 1)`, :math:`\gamma = \frac12 + \alpha_f - \alpha_m`, :math:`\beta = (\frac12 + \gamma)^2/4`. In a linear system the scheme is
    stable for any step, and the energy of fast vibrations falls. With large rotations this is not proven, and a stiff thin shell can gain energy.

    *Energy-momentum.* The motion is that of the midpoint rule, :math:`v_1 - v_0 = h\, \dot v`, :math:`d_1 - d_0 = h (v_0 + v_1)/2`, but with a mean force that does exactly the work of the change of the strain energy,

    .. math::

        f_m \cdot (d_1 - d_0) = W(d_1) - W(d_0) ,

    for the stresses :math:`\frac12 (\sigma_0 + \sigma_1)` as in [3]_. That idea is exact for strains that are quadratic in the displacements. The curvatures of a thin shell are not, as they contain the unit normal. Here the change of the normal over the
    step is written by the changes of the base vectors, :math:`t = a_1 \times a_2/|a_1 \times a_2|`: from :math:`t \cdot a_\alpha = 0` at both ends follows :math:`\Delta t \cdot \bar a_\alpha = - \bar t \cdot \Delta a_\alpha` and from the unit length
    :math:`\Delta t \cdot \bar t = 0`, with the means :math:`\bar a_\alpha, \bar t` of the two ends. This is a linear relation, whose transpose gives the force. The mean forces have no resultant and no moment
    on the mean configuration, so a free shell keeps its momentum, its angular momentum and its energy up to the tolerance of the iteration, for steps of any size. With a damping by the stiffness the energy only falls. Joints and
    supports by penalty are treated in the same way. Loads are taken at the middle of the step.

    *Damping.* The force of the factor b is :math:`b\, B^T C\, \dot e` with the rates :math:`\dot e = B v` of the strains.

    *Contact.* If the shell touches with friction at the start, the acceleration there is that at the end of a trial of the first step: it contains the friction, which needs a slip to act. The gradients go back through this trial. Free rigid bodies
    are integrated together with the shell, see :mod:`structiga.bodies`; bodies on a given way are where they are at the end of the step. The estimate of the error of a step contains their displacements, so the steps shrink at an impact.

    *Steps.* The estimated error is :math:`h^2 |\beta - \frac16| \max |\hat a_1 - \hat a_0|`, or :math:`h^2/12` times the change of the mean accelerations. It is the leading term of the error for smooth accelerations. A step that does not converge is divided.

    *Gradients* are those of the discrete solution with the steps as they are: the size of the steps is not differentiated. To compare with differences, or in an optimisation, the steps of one result can be given to the next. The adjoint
    equations of the steps are solved from the end to the start, each with the transposed matrix of the step. For a residual :math:`r_n(y_n, y_{n-1}, p) = 0` of the state :math:`y`

    .. math::

        \left(\frac{\partial r_n}{\partial y_n}\right)^T \psi_n = \frac{\partial J}{\partial y_n} - \left(\frac{\partial r_{n+1}}{\partial y_n}\right)^T \psi_{n+1}, \qquad \frac{dJ}{dp} = \frac{\partial J}{\partial p} - \sum_n \psi_n^T \frac{\partial r_n}{\partial p} .

    The states that are not in memory are computed again from the last one that is, to the last bit.

    References
    ----------
    .. [1] J. Chung and G. M. Hulbert, "A time integration algorithm for structural dynamics with improved numerical dissipation: the generalized-alpha method", *Journal of Applied Mechanics* 60 (1993) 371-375. doi:10.1115/1.2900803
    .. [2] M. Arnold and O. Bruels, "Convergence of the generalized-alpha scheme for constrained mechanical systems", *Multibody System Dynamics* 18 (2007) 185-202. doi:10.1007/s11044-007-9084-0
    .. [3] J. C. Simo and N. Tarnow, "A new energy and momentum conserving algorithm for the non-linear dynamics of shells", *International Journal for Numerical Methods in Engineering* 37 (1994) 2527-2549. doi:10.1002/nme.1620371503

    Examples
    --------
    ``run = panel.transient([0, 0.01, 0.02], loads=[(blast, lambda t: np.exp(-t / 0.002))])``, then ``run.gradient(Point((0.5, 0.5), (0, 0, 1)), how="pnorm")``.
    """

    def __repr__(self):
        return f"{type(self).__name__}({len(self.steps)} steps from {self.times[0]:.6g} to {self.times[-1]:.6g})"

    def __init__(self, model, times, loads=None, step=None, tolerance=1e-3, scheme="generalized-alpha", dissipation=0.8, damping=(0.0, 0.0), start=None, velocity=None, impulse=(), lumped=False, linear=False, rotary=None, memory=256.0):
        t = self.times = np.array(times, float).ravel()
        if len(t) < 2 or not np.all(np.diff(t) > 0) or not np.all(np.isfinite(t)):
            raise ValueError("times: at least two increasing numbers are needed, the first is the start")
        if scheme not in ("generalized-alpha", "energy-momentum"):
            raise ValueError(f"scheme {scheme!r}: 'generalized-alpha' or 'energy-momentum' are possible")
        if not 0 <= dissipation <= 1:
            raise ValueError(f"dissipation {dissipation}: a ratio between 0 and 1 is needed")
        damping = tuple(float(x) for x in _plain(damping, "the damping"))
        if len(damping) != 2 or not (min(damping) >= 0 and np.isfinite(sum(damping))):
            raise ValueError(f"damping {damping}: two factors of the mass and of the stiffness are needed, not negative")
        if not tolerance > 0:
            raise ValueError(f"tolerance {tolerance}: it must be positive")
        massive(model)
        self._slides = model._slides()
        if self._slides and not (linear is False):
            raise ValueError("contact is only possible with large displacements")
        self.model, self.scheme, self.memory, self.tolerance = model, scheme, float(memory), float(tolerance)
        self._keeps = scheme == "energy-momentum"
        self.linear = not (linear is False)
        if self.linear and self._keeps:
            raise ValueError("small displacements: the generalized-alpha scheme with dissipation=1 keeps the energy")
        if model._contacts and self._keeps:
            raise ValueError("contact is only possible with the generalized-alpha scheme: the contact forces of the other one would not keep the energy")
        if model._contacts and damping[1]:
            raise ValueError("a damping by the stiffness together with contact is not possible: use the factor of the mass")
        if rotary and not self.linear:
            raise ValueError("rotary inertia is only possible with small displacements")
        self._begin(start, linear)
        if loads is None:
            loads = [] if self.linear and linear is not True else [(model, 1.0 if not isinstance(self._path, Nonlinear) else float(self._path.load_factors[self._at]))]
            if model._holds and start is not None and loads:    # they hold the state from which it starts
                loads.append((model.constant_loads(), 1.0))
        cases = cases_of(model, loads, self.linear and linear is not True)
        self._eq = _Small(model, cases, damping, lumped, rotary, None if linear is True else linear) if self.linear else _Large(model, cases, damping, lumped)
        self._loose = any(c.body is not None and c.body.loose is not None for c in self._slides)
        if self._loose:
            self._eq = Bodied(self._eq, self._slides)
        r = float(dissipation)
        am, af = (2 * r - 1) / (r + 1), r / (r + 1)
        gamma = 0.5 + af - am
        self._scheme = am, af, (0.5 + gamma)**2 / 4, gamma
        self._length = max(np.ptp(s.patch.P.reshape(-1, 3), 0).max() for s in model.shells)
        self._moves = 3 * model._first[-1]
        self._speed(velocity, impulse)
        self._resolve(step)

    # -- the start
    def _begin(self, start, linear):
        s = self.model
        self._path, self._at = None, -1
        d = np.zeros(s.n)
        if isinstance(start, tuple) and len(start) == 2 and isinstance(start[0], Nonlinear):
            start, self._at = start
        if isinstance(start, (Static, Nonlinear)):
            if start.shell is not s:
                raise ValueError("start: a result of static() or nonlinear() of the same model is needed")
            self._path, d = start, start.d if isinstance(start, Static) else start.d[self._at]
        elif start is not None:
            d = np.array(start, float).ravel()
            if len(d) != s.n or not np.all(np.isfinite(d)):
                raise ValueError(f"start: a loaded state or {s.n} numbers are needed")
            self._check(d, "start: the displacements do not fit the supports")
        elif np.any(s.reduction[1]) and linear in (False, True):
            raise ValueError("displacements are prescribed: they are constant in time, so the motion must start from a loaded state that has them")
        self._d0 = np.array(d)

    def _check(self, x, what):
        rows = self.model._constraints()[0]
        if rows:
            C = sp.vstack(rows)
            if np.abs(C @ x).max() > 1e-6 * (abs(C) @ np.abs(x)).max():
                raise ValueError(what)

    def _speed(self, velocity, impulse):
        s, m = self.model, self._moves
        v, self._turn = np.zeros(s.n), None
        if isinstance(velocity, tuple) and len(velocity) == 2:
            u, w = (np.reshape(np.array(x, float), 3) for x in velocity)
            X = np.concatenate([x.patch.P.reshape(-1, 3) for x in s.shells]) + self._d0[:m].reshape(-1, 3)
            v[:m], self._turn = (u + np.cross(w, X)).ravel(), w
        elif velocity is not None:
            v = np.array(velocity, float).ravel()
            if len(v) != s.n or not np.all(np.isfinite(v)):
                raise ValueError(f"velocity: a pair (velocity, angular velocity) or {s.n} numbers are needed")
        self._check(v, "velocity: the initial velocities do not fit the supports")
        eq = self._eq
        self._d0, v = self._pad(self._d0), self._pad(v) if not self._loose else np.r_[v, eq.velocity()]
        self._inverse = _Factor(eq.Z.T @ eq.M @ eq.Z)
        self._kick = cases_of(s, impulse, True)
        self._kicks = [c.at(self.times[0]) for c in self._kick]
        self._jump = np.zeros(len(v))
        if self._kick:
            self._jump = self._by_mass(self._pad(sum(c.force(f, self._d0[:s.n]) for c, f in zip(self._kick, self._kicks))))
        self._v0 = v + self._jump

    def _pad(self, x):
        """A vector of the shells with zeros for the free bodies."""
        return np.r_[x, np.zeros(self._eq.N - len(x))] if self._loose else x

    def _by_mass(self, f):
        """Accelerations M^-1 f of the free unknowns; those without mass have none."""
        Z = self._eq.Z
        return Z @ self._inverse.solve(Z.T @ f)[0]

    # -- one step: a function of its arguments alone, so that it can be repeated to the last bit
    def _advance(self, y, h, f):
        self._accept(y, f)
        z = (self._advance_mean if self._keeps else self._advance_end)(y, h, f)
        if self._loose:
            self._eq.put(z[0])
            z = (*z, self._eq.turns(z[0]))
        self._outside(y[0], z[0])
        return (*z, self._slip(z[0])) if self._slides else z

    def _outside(self, d0, d):
        """Refuse a step from d0 to d within which the shell went through a rigid body: a shorter one finds the contact."""
        for c in self.model._contacts:
            if c.body is not None:
                message = _passed(c, _faces_from(c, d0[:self.model.n], getattr(c, "pose0", None)), _faces_from(c, d[:self.model.n]))
                if message:
                    raise _Step(message)

    # -- contacts with friction: the elastic slip of all points is the last part of a state
    def _accept(self, y, f=None):
        """Take a state as the one from which the next step starts. f: factors of this step, with the way of the bodies."""
        i = 0
        self._carry(f)
        if self._loose:
            self._eq.base = y[0], y[4]
            self._eq.put(y[0])
        for c in self._slides:
            m = c.slip0.size
            c.accept(y[0], y[-1][i:i + m].reshape(-1, 3))
            i += m

    def _carry(self, f, s=1.0):
        """Move the bodies with a prescribed motion to the end of a step, or to a part s of it."""
        for w in f or ():
            if isinstance(w, _Way):
                for c in self._slides:
                    if c.body is not None and c.body.path is not None:
                        c.place(c.body._pose(w.t + s * w.h), c.body._pose(w.t))

    def _way(self, t, h):
        return [_Way(t, h)] if any(c.body is not None and c.body.path is not None for c in self._slides) else []

    def _slip(self, d):
        if not all(c.follows(d) for c in self._slides):
            raise _Step("a shell in contact with itself moves too far in the step to see what it passes")
        return np.concatenate([c.advance(d).ravel() for c in self._slides])

    def _bars(self, bar):
        """Give the contacts the factors of the new elastic slip."""
        i = 0
        for c in self._slides:
            m = c.slip0.size
            c.bar = None if bar is None else -bar[i:i + m].reshape(-1, 3)       # the forces are collected with the other sign
            i += m

    def _pull_slip(self, d):
        """Derivative of (factors . new elastic slip) with respect to the displacements."""
        if self._loose:
            self._eq.put(d)
        r = self._pad(-sum((c.gradient(d, np.zeros(self.model.n), None, c.bar)[0] for c in self._slides if np.any(c.bar)), np.zeros(self.model.n)))
        return r - self._eq.pull_slip(d) if self._loose else r

    def _release(self):
        for c in self._slides:
            c.release()
            c.bar = c.back = None

    def _end(self, y, h, d):
        """Rates at the end of a step of the generalized-alpha scheme that leads to the displacements d."""
        (d0, v, c, a), (am, af, beta, gamma) = y[:4], self._scheme
        c1 = (d - d0 - h * v) / (beta * h * h) - (0.5 - beta) / beta * c
        return v + h * ((1 - gamma) * c + gamma * c1), c1, ((1 - am) * c1 + am * c - af * a) / (1 - af)

    def _advance_end(self, y, h, f, start=None):
        eq, (am, af, beta, gamma) = self._eq, self._scheme
        rate, mass = gamma / (beta * h), (1 - am) / ((1 - af) * beta * h * h)

        def equations(d, previous):
            v, _, a = self._end(y, h, d)
            r = eq.M @ a + eq.resist(d, v) - eq.loads(f, d, v)
            return r, lambda: eq.stiffness(f, d, v, rate, previous) + mass * eq.M
        d = self._newton(y[0], y[0] + h * y[1] + h * h / 2 * y[2] if start is None else start, equations, (h, *(f[i] for i in eq.flows)) if self.linear else None)
        return (d, *self._end(y, h, d))

    def _advance_mean(self, y, h, f):
        eq, (d0, v0, _) = self._eq, y

        def equations(d, previous):
            r = eq.M @ (2 / h**2 * (d - d0) - 2 / h * v0) + eq.mean_resist(d0, d, h) - eq.mean_loads(f, d0, d, h)
            return r, lambda: eq.mean_stiffness(f, d0, d, h, fast=True) + 2 / h**2 * eq.M
        d = self._newton(d0, d0 + h * v0, equations)
        v = 2 / h * (d - d0) - v0
        return d, v, (v - v0) / h

    def _size(self, x):
        """Largest displacement of a control point or a body."""
        r = np.abs(x[:self._moves]).max()
        return max(r, np.abs(x[self.model.n:].reshape(-1, 6)[:, :3]).max()) if self._loose else r

    def _newton(self, d0, d, equations, key=None):
        Z, floor = self._eq.Z, (1e-12 if self._slides else 1e-13) * self._length
        size = self._size
        lu, previous, last = None, (), np.inf
        zone = bool(self.model._contacts) and key is None and not self._loose and not self._keeps and Z.shape[1] > condensed.MANY
        first = equations(d, previous)
        if key is None:                                         # the predicted state can stretch a thin shell so much that the last one is the better start
            other = equations(d0, previous)
            if not np.abs(Z.T @ first[0]).max() < np.abs(Z.T @ other[0]).max():
                d, first = d0, other
        for k in range(25):
            r, matrix = equations(d, previous) if k else first
            if not np.all(np.isfinite(r)):
                raise _Step("the forces are not finite")
            if key is not None:                                 # a linear system: its factors depend on the size of the step and the factor of a flow alone
                if key not in self._eq.kept:
                    self._eq.kept = {**dict(list(self._eq.kept.items())[-3:]), key: _lu(reduced(Z, matrix()))}
                lu = self._eq.kept[key]
            elif lu is None or last > 1e-3:                     # close to the solution the last factors are good enough
                lu = None
                if zone:
                    with self.model._without_contacts():
                        K = matrix()
                    try:
                        lu = condensed.Condensed(reduced(Z, K), Z, self.model._contacts)
                    except condensed.Lost:
                        zone = False
                if lu is None:
                    lu = _lu(reduced(Z, matrix()))
            previous, x = d, None
            if zone:
                try:
                    x = Z @ lu.step(d, -(Z.T @ r))
                except (condensed.Lost, ValueError):            # the common way goes on from here
                    zone, lu = False, _lu(reduced(Z, matrix()))
            if x is None:
                x = -(Z @ lu.solve(Z.T @ r))
            d = d + x
            self.iterations += 1
            change = size(x) / max(size(d - d0), 1e-300)
            if change < self._enough or size(x) < floor or (key is not None and k > 0) or (k > 4 and change < 1e-6 and change > 0.3 * last):
                return d
            if not change < 1e3 or (k > 7 and change > 0.9 * last):
                break
            last = change
        raise _Step(f"Newton's method does not converge: the last change is {change:.2g} of the step")

    # -- all steps
    def _factors(self, t, h):
        return [*(c.at(t + (h / 2 if self._keeps else h)) for c in self._eq.cases), *self._way(t, h)]

    def _error(self, y, z, h):
        beta = self._scheme[2]
        return h * h * (1 / 12 if self._keeps else abs(beta - 1 / 6)) * self._size(z[2] - y[2])

    def _first(self):
        """State at the start."""
        eq, d, v = self._eq, self._d0, self._v0
        slip = (np.zeros(sum(c.slip0.size for c in self._slides)),) if self._slides else ()
        if self._loose:
            slip = np.tile(np.eye(3).ravel(), len(eq.bodies)), *slip
        if self._slides:
            self._accept((d, v, v, v, *slip), self._way(self.times[0], 0.0))
        if self._keeps:
            return d, v, np.zeros(len(d))
        f = self._begins = [c.at(self.times[0]) for c in eq.cases]
        a = self._by_mass(eq.loads(f, d, v) - eq.resist(d, v))
        return d, v, a, a, *slip

    def _start(self, y, h, f):
        """State at the start with friction: acceleration and elastic slip are those at the end of a trial of the first step, an error of the order of the step that acts only once. The slip at the start itself is zero, and
        an acceleration without friction would push the shell on during the whole first step."""
        self._trial = None
        if self._keeps or not any(c.mu and np.any(c.results(y[0])["pressure"] > 0) for c in self._slides):
            return y
        try:
            z = self._advance(y, h, f)
        except (_Step, RuntimeError, ValueError):               # the step will be divided as well
            return self._start(y, h / 2, f) if h > 1e-9 * np.ptp(self.times) else y
        self._trial = y, z, h, f
        return y[0], y[1], z[3], z[3], *y[4:-1], z[-1]

    # -- the watched points of the contacts
    _limit, _enough = MOVING, 1e-9

    def _resolve(self, step):
        """All steps, and again with more points where a contact with an automatic density needs them."""
        s, errors = self.model, None
        self._levels = [c.level for c in s._contacts]
        self._run(step)
        for _ in range(4):
            errors = self._judge()
            if not errors or not refine(s, errors, self._states(), self._limit):
                break
            before = dict(self.__dict__)
            try:
                self._levels = [c.level for c in s._contacts]
                self._run(step)
            except RuntimeError:                                # with more points the steps are not solved: the first result stays, with its warning
                self.__dict__ = before
                for c, x in zip(s._contacts, self._levels):
                    c.use(*x)
                break
        tell(s, errors or (), self._limit, 6)

    def _judge(self):
        """Errors of the contacts by their points, the largest over some states: that with the largest pressures, or if nothing touches with the smallest gap, and in quasi-static paths of those at the given times the ones with few points across a zone."""
        self._errors, s = {}, self.model
        if not s._contacts:
            return None
        last = [int(np.argmax(self._pressed[1:])) + 1]
        for n in [self._index(t) for t in self.times[:0:-1]] if self._limit == STATIC and len(self.times) < 12 else ():
            if n not in last:
                (_, z), (_, y) = self._backwards(n, n - 1)
                if self._slides:
                    self._put(n, y, z)
                if coarse(s, z[0]):
                    last.append(n)
        return worst([self._error_at(n) for n in last], self._limit)

    def _put(self, n, y, z):
        """The contacts in the step n from the state y to z."""
        self._accept(y, self._f[n - 1] if n else self._way(self.steps[0], 0.0))
        if self._loose:
            self._eq.put(z[0])

    def _states(self):
        """Displacements at all steps from the last one, with the bodies in their places."""
        after = None
        for n, y in self._backwards(len(self.steps) - 1):
            if after is not None:
                if self._slides:
                    self._put(n + 1, y, after)
                yield after[0]
            after = y

    def _error_at(self, n):
        if n not in self._errors:
            z, y = [y for _, y in self._backwards(n, n - 1)]
            if self._slides:
                self._put(n, y, z)
            count = self.iterations
            self._errors[n] = resolution.estimate(self.model, z[0], lambda x: self._again(n, y, x), self._limit)
            self.iterations = count
            self._release()
        return self._errors[n]

    def _again(self, n, y, start):
        """Displacements at the end of a step for the watched points that are now used."""
        try:
            self._enough = 1e-4
            return self._advance_end(y, self.steps[n] - self.steps[n - 1], self._f[n - 1], start)[0]
        except (_Step, RuntimeError, ValueError):
            return None
        finally:
            self._enough = 1e-9

    def _run(self, step):
        self.iterations = self.refused = 0
        self._stored, self._lost, self._pressed, self.nearest = [0.0], [0.0], [0.0], np.inf
        T, y = self.times, self._first()
        given = None if step is None or np.ndim(step) == 0 else np.array(step, float).ravel()
        if given is not None:
            if len(given) < 2 or not np.all(np.diff(given) > 0) or given[0] != T[0] or not np.all(np.isin(T, given)):
                raise ValueError("step: the times of the steps must increase, start with the first time, and contain all others")
            given = given[given <= T[-1]]
        elif step is not None and not step > 0:
            raise ValueError(f"step {step}: it must be positive")
        h, n = 1e-3 * (T[1] - T[0]) if step is None else np.inf if given is not None else float(step), 0
        first = given[1] - given[0] if given is not None else (T[1] - T[0]) / max(np.ceil((T[1] - T[0]) / h - 1e-9), 1)
        y = self._start(y, first, self._factors(T[0], first))
        if self._slides:
            self._accept(y, self._way(T[0], 0.0))
            self._stored[0] = sum(c.energies(y[0])[0] for c in self._slides)
        self._marks, self._stride, self._f, ts = {0: y}, 1, [], [T[0]]
        kept, shortest, seen = [y], 1e-7 * (T[-1] - T[0]), 0.0
        for goal in T[1:]:
            while ts[-1] < goal:
                t, left = ts[-1], goal - ts[-1]
                if given is not None:
                    end = given[n + 1]
                elif left <= h * (1 + 1e-9):
                    end = goal
                else:                                           # equal steps up to the next time
                    end = t + left / np.ceil(left / h - 1e-9) if step is not None else t + min(h, left / 2)
                now = end - t
                f = self._factors(t, now)
                try:
                    z = self._advance(y, now, f)
                except (_Step, RuntimeError, ValueError) as e:  # the kernel refuses strains that are too large
                    if given is not None or now / 2 < shortest:
                        raise RuntimeError(f"the step from the time {t:.6g} to {end:.6g} was not solved: {e}") from e
                    h, self.refused = now / 2, self.refused + 1
                    continue
                if step is None:
                    seen = max(seen, self._size(z[0] - self._d0))
                    x = self._error(y, z, now) / max(self.tolerance * seen, 1e-300)
                    grow = float(np.clip(0.9 * max(x, 1e-12)**(-1 / 3), 0.2, 2.0))
                    if x > 1.5 and now * grow > 1e-5 * (T[-1] - T[0]):
                        h, self.refused = now * grow, self.refused + 1
                        continue
                    h = max(now * grow, h if end == goal and grow > 1 else 0.0)
                elif given is None:
                    h = min(float(step), 2 * now)               # after a division back to the full size
                if self._slides:
                    e = [c.energies(z[0]) for c in self._slides]
                    self._stored.append(sum(x[0] for x in e)), self._lost.append(self._lost[-1] + sum(x[1] for x in e))
                if self.model._contacts:
                    self._pressed.append(pressed(self.model, z[0]))
                y, n = z, n + 1
                ts.append(end), self._f.append(f), self._keep(n, y)
            kept.append(y)
        self.steps = np.array(ts)
        self._release()
        self._store(kept)

    def _store(self, kept):
        n, self.bodies = self.model.n, []
        self.d, self.v = (np.array([y[k][:n] for y in kept]) for k in (0, 1))
        if self.linear:
            self.d = _marked(self.d, self._eq.lin.state)
        self.a = None if self._keeps else np.array([y[3][:n] for y in kept])
        for k in range(len(self._eq.bodies) if self._loose else 0):
            i, Q = n + 6 * k, np.array([y[4][9 * k:9 * k + 9].reshape(3, 3) for y in kept])
            u, v, a = (np.array([y[j][i:i + 3] for y in kept]) for j in (0, 1, 3))
            self.bodies.append(dict(displacement=u, velocity=v, acceleration=a, turn=Q, spin=np.array([q @ y[1][i + 3:i + 6] for q, y in zip(Q, kept)])))

    def _keep(self, n, y):
        if n % self._stride:
            return
        self._marks[n] = y
        if len(self._marks) * sum(x.nbytes for x in y) > 1e6 * self.memory and len(self._marks) > 8:
            self._stride *= 2
            self._marks = {k: x for k, x in self._marks.items() if k % self._stride == 0}

    def _backwards(self, last, first=0):
        """Pairs (n, state) from the step `last` down to `first`."""
        end = last
        while end >= first:
            start = end - end % self._stride
            part = [self._marks[start]]
            before = self.iterations
            for n in range(start, end):
                part.append(self._advance(part[-1], self.steps[n + 1] - self.steps[n], self._f[n]))
            self.iterations = before
            for n in range(end, max(start, first) - 1, -1):
                yield n, part.pop()
            end = start - 1
        self._release()

    # -- results
    @own_points
    def energies(self):
        """Energies at the given times.

        Returns
        -------
        dict
            ``kinetic``, ``strain`` (with the joints, supports and contacts; those with sliding are apart: ``contact`` for the energy stored in them, and ``friction`` for what was lost by slip since the start) and the sum ``total``, arrays with one number per time. For small displacements about a loaded state ``strain`` is the energy of the additional displacements with the stresses of
            the state. The work of the loads and of the damping is not contained.
        """
        M, s = self._eq.inner.M if self._loose else self._eq.M, self.model
        kinetic = 0.5 * np.array([v @ (M @ v) for v in self.v])
        for (b, _), r in zip(self._eq.bodies if self._loose else (), self.bodies):
            kinetic += 0.5 * b.loose.mass * np.sum(r["velocity"]**2, 1)
            if b.loose.inertia is not None:
                w = np.einsum("tji,tj->ti", r["turn"], r["spin"])
                kinetic += 0.5 * np.einsum("ti,ij,tj->t", w, b.loose.inertia, w)
        if self._slides:
            r = self._without_kinetic()
            return dict(kinetic=kinetic, **r, total=kinetic + r["strain"] + r["contact"])
        strain = 0.5 * np.array([d @ (self._eq.lin.K @ d) for d in self.d]) if self.linear else np.array([s.energy(d) for d in self.d])
        return dict(kinetic=kinetic, strain=strain, total=kinetic + strain)

    def _without_kinetic(self):
        s, at, contacts = self.model, np.searchsorted(self.steps, self.times - 1e-12 * np.ptp(self.times)), self.model._contacts
        fixed = sum((np.array([sum(np.sum(r["pressure"] * np.maximum(-r["gap"], 0) * r["area"]) / 2 for r in [c.results(d)]) for d in self.d]) for c in contacts if c not in self._slides), np.zeros(len(self.d)))
        s._contacts = []
        try:
            strain = np.array([s.energy(d) for d in self.d])
        finally:
            s._contacts = contacts
        return dict(strain=strain, contact=np.array(self._stored)[at] + fixed, friction=np.array(self._lost)[at])

    @own_points
    def contact_results(self, time=None, estimate=True):
        """Pressures and tractions of the contacts at the end of a step.

        Parameters
        ----------
        time : float, optional
            A time at which a step ends, the last by default.
        estimate : bool, optional
            With the estimated ``error``, for which the step is solved again with more points. True by default.

        Returns
        -------
        list of dict
            As from ``contact_results`` of the models. Contacts with sliding have in addition the ``normal`` of the opponent, the ``traction`` on the shell by friction, whether the point ``slides``, its ``slip`` in this step, and the number of the
            ``opponent`` with the ``place`` (u, v) of the closest point. ``force`` contains the friction. ``error`` is the estimated error by the distance of the watched points, relative to the force or to the largest displacement, see
            :mod:`structiga.resolution`.
        """
        n = len(self.steps) - 1 if time is None else self._index(time)
        r = self._contacts_at(n)
        if not estimate:
            return r
        for x, e in zip(r, self._error_at(n) if n else [dict(error=0.0) for _ in r]):
            x["error"] = e["error"]
        return r

    def _contacts_at(self, n):
        d = [y for _, y in self._backwards(n, max(n - 1, 0))][::-1]
        if self._slides:
            self._put(n, d[0], d[-1])
        r = [c.results(d[-1][0]) for c in self.model._contacts]
        self._release()
        return r

    def momentum(self):
        """Momentum and angular momentum about the origin at the given times.

        Returns
        -------
        tuple of numpy.ndarray
            Two arrays of the shape (times, 3).
        """
        m = self._moves
        X = np.concatenate([s.patch.P.reshape(-1, 3) for s in self.model.shells])
        M = self._eq.inner.M if self._loose else self._eq.M
        p = np.array([(M @ v)[:m].reshape(-1, 3) for v in self.v])
        P, L = p.sum(1), np.array([np.cross(X + d[:m].reshape(-1, 3), q).sum(0) for d, q in zip(self.d, p)])
        for (b, _), r in zip(self._eq.bodies if self._loose else (), self.bodies):
            q = b.loose.mass * r["velocity"]
            P, L = P + q, L + np.cross(b._centre(b.par) + r["displacement"], q)
            if b.loose.inertia is not None:
                L = L + np.einsum("tij,jk,tlk,tl->ti", r["turn"], b.loose.inertia, r["turn"], r["spin"])
        return P, L

    def _heat(self, n):
        """Model with the temperature that acts at a step, and its factor."""
        s, base = self.model, 0.0
        if self.linear and self._eq.lin.state is not None and s._heated():
            lin = self._eq.lin
            base = 1.0 if isinstance(lin.state, Static) else float(lin.state.load_factors[lin.step])
        hot = [c for c in self._eq.cases if c.model._heated()]
        if not hot:
            return s, base
        if len(hot) > 1 or base and hot[0].model is not s:
            raise ValueError("stresses are only possible with one load case that has a temperature")
        return hot[0].model, base + float(hot[0].at(self.steps[n]))

    def _take(self, q):
        """Quantity as an object: a vector stands for a linear function of the displacements."""
        if isinstance(q, RigidMotion):
            if not 0 <= q.body < (len(self._eq.bodies) if self._loose else 0):
                raise ValueError(f"free body {q.body} does not exist: there are {len(self._eq.bodies) if self._loose else 0}")
            return q
        if isinstance(q, (Point, Bound)):
            if isinstance(q, Point) and q.of == 2 and self._keeps:
                raise ValueError("the energy-momentum scheme has no accelerations at given times")
            return q
        l = np.array(q, float).ravel()
        if len(l) != self.model.n:
            raise ValueError(f"a result must be a Point, a Bound or a vector of {self.model.n} numbers")
        return l

    def _linear_part(self, q):
        """Vector and number of the state for results that are linear."""
        if isinstance(q, RigidMotion):
            l, i = np.zeros(self._eq.N), self.model.n + 6 * q.body
            l[i:i + 3] = q.direction
            return l, (0, 1, 3)[q.of]
        return (self._pad(q), 0) if isinstance(q, np.ndarray) else (self._pad(q._vector(self.model)), (0, 1, 3)[q.of]) if isinstance(q, Point) else (None, 0)

    def _strained(self, d):
        """The whole displacements of a state, with those of the state about which it vibrates, and whether the strains are linear."""
        lin = self._eq.lin if self.linear else None
        return d if lin is None else lin.state.d + d if isinstance(lin.state, Static) else lin.at + d, lin is not None and lin.moved is None

    def _measured(self, q, n, d, only):
        model, load = self._heat(n)
        uv, shell, how, parameter = q.options
        d, linear = self._strained(d)
        return _measure(model, q.measure, d, uv, shell, how, parameter, linear, only, load)

    def _stressed(self, i):
        model, load = self._heat(self._index(self.times[i]))
        return *self._strained(self.d[i]), load, model

    def _index(self, time):
        n = int(np.abs(self.steps - time).argmin())
        if abs(self.steps[n] - time) > 1e-9 * (self.steps[-1] - self.steps[0]):
            raise ValueError(f"no step ends at the time {time:.6g}: give it with the times of the analysis")
        return n

    def _values(self, q, first, last):
        l, k = self._linear_part(q)
        r = [float(l @ y[k]) if l is not None else self._measured(q, n, y[0][:self.model.n], True) for n, y in self._backwards(last, first)]
        return np.array(r[::-1])

    @own_points
    def history(self, result):
        """Values of a result at all steps.

        Parameters
        ----------
        result : Point, Bound or array_like
            The result; a vector, shape (n,), stands for its product with the displacements.

        Returns
        -------
        numpy.ndarray
            One number for each of the `steps`.
        """
        return self._values(self._take(result), 0, len(self.steps) - 1)

    def _sum(self, q, how, parameter, window):
        """Value of a result over the time, and the factors of the values at the steps."""
        t0, t1 = (self.steps[0], self.steps[-1]) if window is None else window
        a, b = self._index(t0), self._index(t1)
        if not a < b:
            raise ValueError(f"window {window}: two increasing times are needed")
        t = self.steps[a:b + 1]
        w, v = np.zeros(len(t)), self._values(q, a, b)
        w[:-1] += np.diff(t) / 2
        w[1:] += np.diff(t) / 2
        T = t[-1] - t[0]
        if how == "integral":
            value, c = w @ v, w
        elif how == "mean":
            value, c = w @ v / T, w / T
        elif how == "rms":
            value = np.sqrt(w @ v**2 / T)
            if value == 0:
                raise ValueError("the result is zero at all times: its root mean square has no derivative")
            c = w * v / (T * value)
        elif how in ("pnorm", "ks", "largest"):
            value, c = smooth_maximum(v, how, parameter)
        else:
            raise ValueError(f"how={how!r}: 'integral', 'mean', 'rms', 'pnorm', 'ks' or 'largest' are possible")
        return float(value), dict(zip(range(a, b + 1), c))

    @own_points
    def value(self, result, time=None, how="pnorm", parameter=None, window=None):
        """Result at a time, or over the time.

        Parameters
        ----------
        result : Point, Bound or array_like
            As in :meth:`history`.
        time : float, optional
            A time at which a step ends, such as one of `times`. By default all times.
        how : str, optional
            Over the time: ``"integral"``, ``"mean"`` or ``"rms"`` by the trapezoidal rule, or a bound of the values at the steps: ``"pnorm"``, ``"ks"``, or ``"largest"``, the maximum itself.
        parameter : float, optional
            Exponent or factor of the bounds, see :func:`structiga.measures.smooth_maximum`.
        window : tuple of float, optional
            Part of the time, from one end of a step to another. By default all.

        Returns
        -------
        float
            The value.

        Raises
        ------
        ValueError
            If no step ends at the time, or an argument is unknown.
        """
        q = self._take(result)
        if time is not None:
            n = self._index(time)
            return float(self._values(q, n, n)[0])
        return self._sum(q, how, parameter, window)[0]

    @own_points
    def gradient(self, result, time=None, how="pnorm", parameter=None, window=None):
        r"""Derivative of a result at a time, or over the time.

        Parameters
        ----------
        result, time, how, parameter, window : optional
            As in :meth:`value`.

        Returns
        -------
        structiga.gradients.ShapeGradient or structiga.gradients.StructureGradient
            Derivatives with respect to geometry, sections and fields, for the steps as they are, with the value. Its member `loads` has, for every load case, the derivatives with respect to the factors of all steps, shape (steps,), or to the values of a
            transferred load, shape (steps, ...). They belong to the times `load_times`: the ends of the steps, or their middles for the energy-momentum scheme. An initial velocity by a vector is constant, one by a rigid motion moves with the geometry.

        Raises
        ------
        ValueError
            As in :meth:`value`.
        """
        q = self._take(result)
        if time is not None:
            n = self._index(time)
            value, c = float(self._values(q, n, n)[0]), {n: 1.0}
        else:
            value, c = self._sum(q, how, parameter, window)
        g = self._adjoint(q, c)
        g.value, g.d = value, None
        return g

    @property
    def load_times(self):
        """Times to which the derivatives with respect to the loads belong.

        Returns
        -------
        numpy.ndarray
            One for every step.
        """
        return (self.steps[1:] + self.steps[:-1]) / 2 if self._keeps else self.steps[1:]

    def _adjoint(self, q, factors):
        s, eq = self.model, self._eq
        eq.start()
        n = s.n
        l, kind = self._linear_part(q)
        self._sup, self._pulled, g, at_state = Pairs(), [[None] * (len(self.steps) - 1) for _ in eq.cases], None, np.zeros(n)
        top = max(abs(x) for x in factors.values())
        x = np.zeros(self._eq.N if self._loose else n)          # sum of the vectors of which a linear result takes the point
        bar = None                                              # derivatives with respect to the state at the end of the step
        after = None
        for k, y in self._backwards(max(factors)):
            if bar is None:
                bar = [np.zeros(len(b)) for b in y]
            if after is not None:                               # the step from y to the state after it
                bar = self._back(k, y, after, bar)
            c = factors.get(k, 0.0)
            if abs(c) > 1e-14 * top:
                if l is not None:
                    bar[kind] = bar[kind] + c * l
                    x += c * y[kind]
                else:
                    m = self._measured(q, k, y[0][:n], False)
                    bar[0] = bar[0] + c * self._pad(m.d)
                    at_state += c * m.d
                    m.d = None
                    g = plus(g, c * m)
            after = y
        if isinstance(q, Point):
            g = q._moved(s, x[:n])
        g = self._back_start(g, after, bar, at_state)
        for name, r in (eq.by if self._loose else {}).items():
            g.moved[name] = g.moved.get(name, 0.0) + r
        for c in self._slides:                                  # one that never touched has derivatives as well
            for r in (*c.rates.values(), {} if c.body is None else c.body.rates):
                for name in r:
                    g.moved.setdefault(name, 0.0)
        self._release()
        g.loads = [np.array([np.zeros(np.shape(f[i])) if p is None else p for p, f in zip(r, self._f)]) for i, r in enumerate(self._pulled)]
        return g

    def _solve_back(self, J, G):
        Z = self._eq.Z
        x = Z @ _lu(Z.T @ J @ Z).solve(Z.T @ G, "T")
        return x

    def _load_parts(self, k, x, d=None, v=None):
        if self._loose:
            x, d, v = (y[:self.model.n] for y in (x, d, v))
        for i, (c, f) in enumerate(zip(self._eq.cases, self._f[k])):
            if np.ndim(f):
                self._pulled[i][k] = c.model._transfers[0].pull(c.model, x)
            elif self.linear:
                self._pulled[i][k] = x @ self._eq.loads([float(j == i) for j in range(len(self._eq.cases))], d, v)
            else:
                self._pulled[i][k] = x @ c.force(1.0, d, v)

    def _supports(self, r, x, l, d):
        """Terms of supports that depend on the geometry: the reactions -r work on the change of x, and l on that of d."""
        r, x, l, d = (y[:self.model.n] for y in (r, x, l, d))
        if self.model._extensions() or any(t._tilts for t in self.model.shells):
            self._sup.add(r, x)
            self._sup.add(-l, d)

    def _back(self, k, y, z, bar, h=None, f=None):
        if not self._slides:
            return (self._back_mean if self._keeps else self._back_end)(k, y, z, bar)
        self._accept(y, self._f[k] if k is not None else f)
        self._bars(bar[-1])
        first = 0.0
        if self._loose:
            first, B = self._eq.back_turns(z[0], bar[4])
        bar = self._back_end(k, y, z, [bar[0] + first + self._pull_slip(z[0]), *bar[1:4]], h, f)
        self.nearest = min(self.nearest, *(c.nearest for c in self._slides))
        bar[0] = bar[0] - self._pad(sum(c.back[1] for c in self._slides))
        if self._loose:
            D, Q = self._eq.back_start(z[0])
            bar = [bar[0] - first - D, *bar[1:], B - Q]
        return [*bar, -np.concatenate([c.back[2].ravel() for c in self._slides])]

    def _back_end(self, k, y, z, bar, h=None, f=None):
        eq, (am, af, beta, gamma) = self._eq, self._scheme
        if k is not None:                                       # else the trial step at the start
            h, f = self.steps[k + 1] - self.steps[k], self._f[k]
        (d, v, _, a), (D, V, C, A) = z[:4], bar
        rate, mass = gamma / (beta * h), (1 - am) / ((1 - af) * beta * h * h)
        J, G = eq.stiffness(f, d, v, rate) + mass * eq.M, D + rate * V + C / (beta * h * h) + mass * A
        x = self._solve_back(J, G)
        self._supports(eq.M @ a + eq.resist(d, v) - eq.loads(f, d, v), x, G - J.T @ x, d - (self._d0 if self._path is None else 0))
        eq.collect(f, d, v, a, x)
        if k is not None:
            self._load_parts(k, x, d, v)
        V, A = V - eq.pull_rate(f, d, v, x), A - eq.M @ x
        S = C + h * gamma * V + (1 - am) / (1 - af) * A
        return [-S / (beta * h * h), V - S / (beta * h), h * (1 - gamma) * V + am / (1 - af) * A - (0.5 - beta) / beta * S, -af / (1 - af) * A]

    def _back_mean(self, k, y, z, bar):
        eq, h, f = self._eq, self.steps[k + 1] - self.steps[k], self._f[k]
        d0, (d, _, a), (D, V, _) = y[0], z, bar
        J, G = eq.mean_stiffness(f, d0, d, h) + 2 / h**2 * eq.M, D + 2 / h * V
        x = self._solve_back(J, G)
        r = eq.M @ a + eq.mean_resist(d0, d, h) - eq.mean_loads(f, d0, d, h)
        self._supports(r, x, G - J.T @ x, d - (self._d0 if self._path is None else 0))
        first = eq.mean_collect(f, d0, d, h, a, x)
        for i, (c, q) in enumerate(zip(eq.cases, f)):
            only = [1.0 if i == j else 0.0 for j in range(len(f))]
            self._pulled[i][k] = c.model._transfers[0].pull(c.model, x) if np.ndim(q) else x @ (eq.mean_loads(only, d0, d, h) if c.follower else c.dead())
        Mx = eq.M @ x
        return [-2 / h * V + 2 / h**2 * Mx - first, 2 / h * Mx - V, np.zeros(len(x))]

    def _back_start(self, g, y, bar, at_state):
        s, eq, d = self.model, self._eq, y[0]
        D, V = bar[0], bar[1]
        if getattr(self, "_trial", None) is not None:           # the trial step that gave the first acceleration and elastic slip
            y, z, h, f = self._trial
            bar = self._back(None, y, z, [0 * D, 0 * D, 0 * D, bar[2] + bar[3], *(0 * x for x in bar[4:-1]), bar[-1]], h, f)
            D, V = D + bar[0], V + bar[1]
        if not self._keeps:                                     # the initial acceleration
            f, v, a, A = self._begins, y[1], y[3], bar[2] + bar[3]
            if self._slides:
                self._accept((*y[:-1], 0 * y[-1]), self._way(self.times[0], 0.0))
                self._bars(0 * y[-1])
            if np.any(A):
                x = self._by_mass(A)
                self._supports(eq.M @ a + eq.resist(d, v) - eq.loads(f, d, v), x, A - eq.M @ x, a)
                eq.collect(f, d, v, a, x)
                D, V = D - eq.pull(f, d, v, x), V - eq.pull_rate(f, d, v, x)
                if self._slides:
                    D = D - self._pad(sum(c.back[1] for c in self._slides))
        for _, q, _, at in eq._parts() if self._loose else ():
            for i, kind in enumerate(("velocity", "spin")):
                for name, r in q.rates[kind].items():
                    eq.add(name, V[at][3 * i:3 * i + 3] @ r)
        g = plus(g, eq.gradient())
        if self._kick and np.any(V):
            x, n = self._by_mass(V), s.n
            self._supports(eq.M @ self._jump - self._pad(sum(c.force(f, self._d0[:n]) for c, f in zip(self._kick, self._kicks))), x, V - eq.M @ x, self._jump)
            x = x[:n]
            g = plus(g, -1.0 * (mass_gradient(s, x, self._jump[:n], eq.lin.rotary, eq.lin.lumped, eq.lin.moved) if self.linear else mass_gradient(s, x, self._jump[:n], False, eq.lumped)))
            for c, f in zip(self._kick, self._kicks):
                if np.ndim(f):
                    with c._with(f):
                        t = gr.d_fext(c.model, x)
                else:
                    t = f * gr.d_fext(c.model, x, self._d0[:n])
                    D = D + (self._pad(t.d) if c.follower else 0)
                g = plus(g, t)
        if self._turn is not None:                              # a rigid motion of the points where they are
            t = np.cross(V[:self._moves].reshape(-1, 3), self._turn)
            D = D + np.r_[t.ravel(), np.zeros(len(D) - self._moves)]
            for i, x in enumerate(s.shells):
                g = plus(g, gr._embed(s, i, 0.0, t[s._first[i]:s._first[i + 1]], np.zeros(x.patch.n)))
        D = D[:s.n]
        if self._path is not None and np.any(D):
            g = plus(g, self._path._propagate(D) if isinstance(self._path, Static) else self._path.gradient(D, self._at))
        if self.linear and eq.lin.state is not None and np.any(at_state):
            lin = eq.lin
            g = plus(g, lin.state._propagate(at_state) if isinstance(lin.state, Static) else lin.state.gradient(at_state, lin.step))
        return plus(g, constraints_gradient(s, self._sup))

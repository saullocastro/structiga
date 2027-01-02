r"""Steady vibrations under harmonic loads and stationary random vibrations, about a loaded state, with gradients. Used through ``harmonic`` and ``random`` of the models.

Notes
-----
Small vibrations :math:`u\, e^{i \omega t}` about a state obey :math:`H(\omega)\, u = F`, with

.. math::

    H = K + i \eta S + i \omega (a M + b S) - \omega^2 M - \lambda (K_L + i \omega C_L) .

:math:`K` is the tangent stiffness of the state with its stresses, :math:`S` that of the material alone, as stresses do not dissipate energy, :math:`\eta` the loss factor of the structural damping, :math:`a, b` the factors of the viscous damping, and
the last term belongs to a flow.
"""
import numpy as np
import scipy.sparse as sp

from .analyses import Frequencies, Static, _lu, _measure
from .dynamics import Bound, Point
from .linearized import CaseSum, Linear, cases_of, constraints_gradient, Pairs, plus
from .measures import FailureIndex, Measure, smooth_maximum
from .model import _marked
from .patch import _plain

__all__ = ["Harmonic", "Random"]


def _basis(X):
    """Real columns B and complex factors c with X = B c, for complex columns X."""
    Q, s, V = np.linalg.svd(np.hstack([X.real, X.imag]), full_matrices=False)
    k = s > 1e-14 * max(s[0], 1e-300)
    V, n = s[k, None] * V[k], X.shape[1]
    return Q[:, k], V[:, :n] + 1j * V[:, n:]


class _Together(Measure):
    """Square root of the sum of the squares of a measure for several displacement vectors (columns of Q), small changes of a state. Takes the place of a measure; the derivatives with respect to the vectors are collected in `D`, those with respect to the
    state in `state`."""

    def __init__(self, base, model, Q, at=None):
        if isinstance(base, FailureIndex):
            form = [base._form(s)[1] for x in model.shells if (hasattr(x.section, "plies")) for s in base._of(x) if s]
            if any(np.any(f) for f in form) or getattr(base, "modes", ("",)) != ("",):
                raise ValueError("vibrations have both signs: a criterion with different strengths in tension and compression has no amplitude; use components or von_mises")
        elif type(base)._value is not Measure._value:
            raise ValueError("vibrations: components of strains, resultants and stresses, and von_mises are possible")
        self.base, self.model, self.Q, self.at = base, model, Q, at
        self._zone = base._zone
        self.D, self.state = np.zeros_like(Q), np.zeros(model.n)
        if at is not None:                                      # derivatives of the exact strains by central differences: the error is the square of the slopes
            size = max(np.ptp(s.patch.P.reshape(-1, 3), 0).max() for s in model.shells)
            m = 3 * model._first[-1]
            self.step = [1e-5 * size / max(np.abs(q[:m]).max(), 1e-300) for q in Q.T]

    def _at(self, shell, d, uv, linear, load=1.0):
        a = self.model._places(next(i for i, s in enumerate(self.model.shells) if s is shell))
        parts = []
        for j, q in enumerate(self.Q[a].T):
            if self.at is None:
                parts.append((self.base._at(shell, q, uv, True, 0.0),))
            else:
                h, d = self.step[j], self.at[a]
                parts.append((self.base._at(shell, d + h * q, uv, False, 0.0), self.base._at(shell, d - h * q, uv, False, 0.0)))
        x = [p[0][0] if len(p) == 1 else (p[0][0] - p[1][0]) / (2 * h) for p, h in zip(parts, self.step if self.at is not None else parts)]

        def back(k):
            total = None
            for j, (p, y) in enumerate(zip(parts, k)):
                if len(p) == 1:
                    g = p[0][1](y)
                    self.D[a, j] += g.d
                else:
                    f, b = (t[1](y / (2 * self.step[j])) for t in p)
                    self.D[a, j] += self.step[j] * (f.d + b.d)
                    self.state[a] += f.d - b.d
                    g = f - b
                g.d = np.zeros(len(a))
                total = g if total is None else total + g
            return total
        return x, back

    def _value(self, x):
        v, dv = zip(*(self.base._value(y) for y in x))
        r = np.sqrt(sum(y * y for y in v))
        with np.errstate(divide="ignore"):
            i = np.where(r > 0, 1 / r, 0.0)
        return r, lambda k: [(k * y * i)[..., None] * z for y, z in zip(v, dv)]


def _cases(model, loads, state):
    if model._holds and state is None:
        raise ValueError("some loads are constant since hold_loads(): the shell vibrates about the state under them. Give this state: state=(path, 0) with a path of nonlinear(), or that with all loads, state=model.static()")
    return cases_of(model, loads, True)


class _System:
    """The equations at several frequencies, solved directly or by modes with a static correction."""

    def __init__(self, model, w, state, damping, structural, modes, rotary, lumped, flow):
        self.model, self.w = model, w
        (self.a, self.b), self.eta = damping, structural
        self.lin = lin = Linear(model, state, rotary, lumped)
        self.flow = None if flow is None else cases_of(model, [(flow, 1.0)], True)[0]
        if flow is not None and not self.flow.flow:
            raise ValueError("flow: the model given has no flow, see add_flow")
        self.L = None if flow is None else (self.flow.model.calc_KL(lin.at), self.flow.model.calc_CL(lin.at))
        Z = self.Z = lin.Z
        use = [lin.K, lin.S, lin.M] + (list(self.L) if flow is not None else [])
        self.parts = [sp.csr_matrix(Z.T @ A @ Z) for A in use]
        self.modes = modes
        if modes is not None:
            if lumped:
                raise ValueError("modes: only possible with the consistent mass matrix")
            f = Frequencies(model, modes, rotary, None if state is None else (lin.state, lin.step))
            if f._all[0] <= f._zero:
                raise ValueError("modes with a static correction: the model can move as a rigid body; use modes=None")
            self.values, self.V = f._all, f._modes
            self.small = [self.V.T @ (A @ self.V) for A in use]
            self.lu = _lu(self.parts[0])

    def factors(self):
        """Factors of the matrices K, S, M, K_L, C_L at the frequencies."""
        w, one = self.w, np.ones(len(self.w), complex)
        r = [one, 1j * (self.eta + w * self.b), 1j * w * self.a - w * w]
        return r + [-one, -1j * w] if self.L is not None else r

    def solve(self, F, f, back=False):
        """Solutions of H u = F f, as factors c of real columns B; f has the shape (frequencies, columns of F, right-hand sides). back: with the transposed matrix."""
        turn = (lambda A: A.T) if back else (lambda A: A)
        h = self.factors()
        if self.modes is None:
            U = []
            for i in range(len(self.w)):
                A = sum(x[i] * turn(p) for x, p in zip(h, self.parts))
                U.append(self.Z @ _lu(A.astype(complex)).solve(np.asarray(self.Z.T @ (F @ f[i]), complex)))
            B, c = _basis(np.hstack(U))
            return B, c.reshape(len(B.T), len(self.w), -1).transpose(1, 0, 2)
        H = sum(x[:, None, None] * turn(p) for x, p in zip(h, self.small))
        y = self.V.T @ F
        dynamic = np.linalg.solve(H, y @ f) - y @ f / (self.values**2)[:, None]
        static = self.Z @ np.stack([self.lu.solve(x) for x in (self.Z.T @ F).T], 1)
        return np.hstack([static, self.V]), np.concatenate([f, dynamic], 1)

    def gradient(self, B, c, A, z, cases, forces, l=None):
        """Derivative Re sum psi . (F' - H' u) for u = B c and psi = A z. forces: real pairs (vector, factor) of every case. l: derivative with respect to the state."""
        s, lin, sup = self.model, self.lin, Pairs()
        sums = [CaseSum(k, lin.at if k.follower else None) for k in cases]
        for q, p in zip(sums, forces):
            for x, f in p:
                q.add(x, f)
        pairs = []
        for h in self.factors():
            T = np.real(np.einsum("f,fpr,fqr->pq", h, z, c, optimize=True))
            u, t, v = np.linalg.svd(T)
            k = t > 1e-14 * max(t[0], 1e-300)
            pairs.append(list(zip((A @ (-u[:, :len(t)][:, k] * t[k])).T, (B @ v[:len(t)][k].T).T)))
        flow = [(self.flow, x, y, rate) for rate in (False, True) for x, y in pairs[3 + rate]] if self.L is not None else []
        g = lin.gradient(pairs[0], pairs[2], pairs[1], flow, sums)
        if l is not None and np.any(l):
            g = plus(g, lin.state._propagate(l) if isinstance(lin.state, Static) else lin.state.gradient(l, lin.step))
        return plus(g, constraints_gradient(s, sup)) if self._reactions(sup, B, c, A, z, cases, forces) else g

    def _reactions(self, sup, B, c, A, z, cases, forces):
        """Terms of supports that depend on the geometry, with the forces out of balance H u - F on psi and the same of the adjoint equations on u."""
        s = self.model
        if not (s._extensions() or any(x._tilts for x in s.shells)):
            return False
        lin, h = self.lin, self.factors()
        mats = [lin.K, lin.S, lin.M] + ([] if self.L is None else list(self.L))
        for k, M in zip(h, mats):                               # sum over the frequencies of Re (k (M u) psi') and of (psi, u)
            T = np.real(np.einsum("f,fpr,fqr->pq", k, z, c, optimize=True))
            MB, MA = M @ B, M.T @ A
            for q in range(B.shape[1]):
                sup.add(MB[:, q], A @ T[:, q])
                sup.add(MA @ T[:, q], B[:, q])
        for k, p in zip(cases, forces):
            for x, f in p:
                sup.add(-(k.force(f, lin.at) if np.ndim(f) == 0 else k.force(f)), x)
        for x, y in self.right:                                 # right-hand sides of the adjoint equations on the solutions
            sup.add(-x, y)
        return True


def _checked(damping, structural):
    _plain(structural, "the damping")
    damping = tuple(float(x) for x in _plain(damping, "the damping"))
    if len(damping) != 2 or not (min(damping) >= 0 and np.isfinite(sum(damping))):
        raise ValueError(f"damping {damping}: two factors of the mass and of the stiffness are needed, not negative")
    if not 0 <= structural < np.inf:
        raise ValueError(f"loss factor {structural} of the structural damping: it must not be negative")
    return damping, float(structural)


def _wanted(q, model):
    """Vector for a linear result, the power of the frequency that belongs to it, and the result."""
    if isinstance(q, Point):
        return q._vector(model), q.of
    if isinstance(q, Bound):
        return None, 0
    l = np.array(q, float).ravel()
    if len(l) != model.n:
        raise ValueError(f"a result must be a Point, a Bound or a vector of {model.n} numbers")
    return l, 0


class Harmonic:
    r"""Steady vibration under harmonic loads. Made by ``harmonic`` of the models.

    Parameters
    ----------
    model : Shell or Structure
        Model with a mass.
    frequencies : array_like
        Angular frequencies, positive.
    loads : list of tuple, optional
        Pairs of a load case and its complex amplitude: a number, or a function of the angular frequency that returns a number or, for a case with one transferred load, the complex amplitudes of its values. By default the loads of the model with the amplitude 1.
    state : Static, Nonlinear or tuple, optional
        Loaded state about which the shell vibrates, as in ``Shell.frequencies``.
    damping : tuple of float, optional
        Factors (a, b) of the viscous damping: of the mass, and of the stiffness of the material. (0, 0) by default.
    structural : float, optional
        Loss factor of the structural damping, the same at all frequencies. 0 by default.
    modes : int, optional
        Number of natural modes for a solution by modes, with a static correction. By default the equations are solved directly at every frequency.
    rotary, lumped : optional
        Inertia, as in ``Shell.transient``.
    flow : Shell or Structure, optional
        Load case with a supersonic flow (``add_flow``), whose stiffness and damping belong to the system.

    Attributes
    ----------
    frequencies : numpy.ndarray
        The angular frequencies.
    d : numpy.ndarray
        Complex amplitudes of the displacements, shape (frequencies, n). The displacement at the time t is the real part of ``d * exp(1j * w * t)``.

    Raises
    ------
    ValueError
        If an argument is outside its range, a section has no mass, the model has contacts, or modes are wanted for a model that can move as a rigid body or whose loaded state is not symmetric.

    See Also
    --------
    structiga.vibration : The equations.
    Random : Random loads.

    Notes
    -----
    *By modes*, with the modes :math:`\Phi` and the static solution :math:`K^{-1} F`,

    .. math::

        u = K^{-1} F + \Phi (H_\Phi^{-1} - \Lambda^{-1}) \Phi^T F, \qquad H_\Phi = \Phi^T H \Phi ,

    so the modes that are left out answer like springs. The error falls with the square of the ratio of the frequency to the first of these. Dampings that couple the modes are kept.

    *Gradients* need one solution with the transposed matrix for each frequency that takes part. By modes, it has the same correction.
    """

    def __init__(self, model, frequencies, loads=None, state=None, damping=(0.0, 0.0), structural=0.0, modes=None, rotary=None, lumped=False, flow=None):
        w = self.frequencies = np.array(frequencies, float).ravel()
        if not len(w) or not (np.all(w > 0) and np.all(np.isfinite(w))):
            raise ValueError("frequencies: positive numbers are needed")
        self.model = model
        self._system = q = _System(model, w, state, *_checked(damping, structural), modes, rotary, lumped, flow)
        self._cases = _cases(model, loads, state)
        self._f = [[self._amplitude(c, x) for x in w] for c in self._cases]
        F = np.zeros((model.n, len(w)), complex)
        for c, f in zip(self._cases, self._f):
            for i, x in enumerate(f):
                F[:, i] += c.force(np.real(x), q.lin.at) + 1j * c.force(np.imag(x), q.lin.at)
        if not np.any(F):
            raise ValueError("the loads are zero")
        self._F = _basis(F)
        self._B, self._c = q.solve(self._F[0], self._F[1].T[:, :, None])
        self.d = _marked(self._c[:, :, 0] @ self._B.T, q.lin.state)

    @staticmethod
    def _amplitude(case, w):
        if not callable(case.factor):
            return case.at(w) if np.isrealobj(case.factor) else complex(case.factor)
        f = case.factor(w)
        if np.ndim(f) == 0:
            if not np.isfinite(f):
                raise ValueError(f"the amplitude of a load at the frequency {w:.6g} is {f}")
            return f
        from .linearized import Case
        a, b = (Case(case.model, case.model, lambda _, x=x: x).at(w) for x in (np.real(f), np.imag(f)))
        return a + 1j * b

    def _amplitudes(self, q, only=None):
        """Amplitudes at the frequencies, and for `only` those with their measures."""
        l, power = _wanted(q, self.model)
        if l is not None:
            return self.d @ l * (1j * self.frequencies)**power
        return np.array([_measure(self.model, self._together(q, i), np.zeros(self.model.n), *q.options, True, True) for i in range(len(self.d))])

    def _together(self, q, i):
        return _Together(q.measure, self.model, np.stack([self.d[i].real, self.d[i].imag], 1), self._system.lin.moved)

    def amplitude(self, result):
        """Amplitude of a result at every frequency.

        Parameters
        ----------
        result : structiga.dynamics.Point, structiga.dynamics.Bound or array_like
            The result; a vector, shape (n,), stands for its product with the displacements.

        Returns
        -------
        numpy.ndarray
            Shape (frequencies,). For a point or a vector complex, with the phase. For a bound the smooth maximum over the points of the amplitudes; of ``von_mises`` it is the root of the sum of the squares of the values for the real and the imaginary
            part, which is an upper bound of the values during the vibration.
        """
        return self._amplitudes(result)

    def _index(self, frequency):
        i = int(np.abs(self.frequencies - frequency).argmin())
        if abs(self.frequencies[i] - frequency) > 1e-9 * frequency:
            raise ValueError(f"the frequency {frequency:.6g} is not one of those of the analysis")
        return i

    def value(self, result, frequency=None, how="pnorm", parameter=None):
        """Absolute amplitude of a result at a frequency, or its smooth maximum over the frequencies.

        Parameters
        ----------
        result : structiga.dynamics.Point, structiga.dynamics.Bound or array_like
            As in :meth:`amplitude`.
        frequency : float, optional
            One of the frequencies. By default all.
        how, parameter : optional
            As in :func:`structiga.measures.smooth_maximum`, over the frequencies.

        Returns
        -------
        float
            The value.

        Raises
        ------
        ValueError
            If the frequency is not one of the analysis.
        """
        v = np.abs(self._amplitudes(result))
        return float(v[self._index(frequency)]) if frequency is not None else smooth_maximum(v, how, parameter)[0]

    def gradient(self, result, frequency=None, how="pnorm", parameter=None):
        r"""Derivative of :meth:`value`.

        Parameters
        ----------
        result, frequency, how, parameter : optional
            As in :meth:`value`.

        Returns
        -------
        structiga.gradients.ShapeGradient or structiga.gradients.StructureGradient
            Derivatives with respect to geometry, sections and fields, at fixed frequencies. Its member `loads` has for every load case complex numbers L, shape (frequencies, ...), for the derivatives with respect to its amplitudes A: the value changes by the
            real part of ``L * dA``.

        Raises
        ------
        ValueError
            As in :meth:`value`, or if the amplitude is zero.
        """
        s, q, w, amp = self.model, self._system, self.frequencies, self._amplitudes(result)
        v = np.abs(amp)
        if frequency is not None:
            i = self._index(frequency)
            value, c = float(v[i]), np.eye(len(v))[i]
        else:
            value, c = smooth_maximum(v, how, parameter)
        if not value > 0:
            raise ValueError("the amplitude is zero: it has no derivative")
        l, power = _wanted(result, s)
        G, g, state = np.zeros((s.n, len(w)), complex), None, np.zeros(s.n)
        for i in np.flatnonzero(np.abs(c) > 1e-14 * np.abs(c).max()):
            if l is not None:
                k = c[i] * np.conj(amp[i]) / v[i] * (1j * w[i])**power
                G[:, i] = k * l
                if isinstance(result, Point):
                    g = plus(g, result._moved(s, np.real(k * self.d[i])))
            else:
                m = self._together(result, i)
                t = _measure(s, m, np.zeros(s.n), *result.options, True)
                t.d = None
                g, state = plus(g, c[i] * t), state + c[i] * m.state
                G[:, i] = c[i] * (m.D[:, 0] - 1j * m.D[:, 1])
        X, f = _basis(G)
        A, z = q.solve(X, f.T[:, :, None], True)
        psi = z[:, :, 0] @ A.T
        # the real part of psi . F as real pairs
        forces = [[p for x, y in zip(psi, a) for p in ((x.real, np.real(y)), (-x.imag, np.imag(y))) if np.any(p[1])] for a in self._f]
        q.right = [p for x, u in zip(G.T, self.d) for p in ((x.real, u.real), (-x.imag, u.imag))]
        g = plus(q.gradient(self._B, self._c, A, z, self._cases, forces, state), g)
        g.value, g.d = value, None
        g.loads = [np.array([k.model._transfers[0].pull(k.model, x.real) + 1j * k.model._transfers[0].pull(k.model, x.imag) if np.ndim(y) else x @ k.force(1.0, q.lin.at) for x, y in zip(psi, a)]) for k, a in zip(self._cases, self._f)]
        return g


class Random:
    r"""Stationary random vibration. Made by ``random`` of the models.

    Parameters
    ----------
    model : Shell or Structure
        Model with a mass.
    spectrum : callable or float
        One-sided spectral density of the factor of the load as a function of the angular frequency: its integral over :math:`\omega` from 0 on is the mean square. For m load cases a Hermitian matrix, shape (m, m), where the entry (j, k) belongs to the mean of
        :math:`F_j \bar F_k`.
    loads : list, optional
        Load cases, by default the model with its loads.
    band : tuple of float or array_like
        Lowest and highest angular frequency of the integrals. Or more than two increasing frequencies, between which the trapezoidal rule is used.
    state, damping, structural : optional
        As for :class:`Harmonic`. A damping is needed.
    modes : int, optional
        Number of natural modes, 20 by default. None: direct solutions at every frequency.
    rotary, flow : optional
        As for :class:`Harmonic`.

    Attributes
    ----------
    frequencies, weights : numpy.ndarray
        Points of the integrals.

    Raises
    ------
    ValueError
        If an argument is outside its range, the spectrum is not Hermitian or negative, or there is no damping.

    See Also
    --------
    Harmonic : The solutions at one frequency.

    Notes
    -----
    With the solutions :math:`U(\omega)` for the unit loads, the displacements have the covariance

    .. math::

        R = \mathrm{Re} \int S_{jk}(\omega)\, U_j \bar U_k^T\, d\omega ,

    and a linear result :math:`l \cdot u` has the mean square :math:`l^T R\, l`. :math:`R` is kept as a product :math:`Q Q^T` with few columns. For ``von_mises`` the root of the mean of its square is :math:`(\sum_k \sigma_v^2(Q_k))^{1/2}`, as the
    equivalent stress is a quadratic form [1]_. Means of the loads and of the state are not contained.

    The rule for the integrals has intervals that shrink towards every natural frequency down to the width of its peak, with six Gauss points each. It is not differentiated.

    References
    ----------
    .. [1] D. J. Segalman, C. W. G. Fulcher, G. M. Reese and R. V. Field, "An efficient method for calculating RMS von Mises stress in a random vibration environment", *Journal of Sound and Vibration* 230 (2000) 393-410. doi:10.1006/jsvi.1999.2606
    """

    def __init__(self, model, spectrum, loads=None, band=None, state=None, damping=(0.0, 0.0), structural=0.0, modes=20, rotary=None, flow=None):
        self.model = model
        damping, structural = _checked(damping, structural)
        if not any(damping) and not structural and flow is None:
            raise ValueError("random vibrations need a damping: without it the mean squares are infinite")
        band = np.array([] if band is None else band, float).ravel()
        if len(band) < 2 or not np.all(np.diff(band) > 0) or not band[0] >= 0 or not np.all(np.isfinite(band)):
            raise ValueError(f"band {tuple(band.tolist()) or None}: the lowest and the highest angular frequency are needed, or more, increasing, as band=(0, 2000). The highest should lie well above the frequencies that matter, "
                             "for a displacement three times the first of them, model.frequencies(1).values[0]")
        loads = [model] if loads is None else list(loads)
        q = self._system = _System(model, np.ones(1), state, damping, structural, modes, rotary, False, flow)
        self._cases = _cases(model, [(m, 1.0) for m in loads], state)
        if len(band) > 2:
            d = np.diff(band)
            self.frequencies, self.weights = band, (np.r_[d, 0] + np.r_[0, d]) / 2
        else:
            self.frequencies, self.weights = self._rule(*band, modes, rotary)
        w, m = self.frequencies, len(loads)
        q.w = w
        S = np.array([np.reshape(np.asarray(spectrum(x) if callable(spectrum) else spectrum, complex), (m, m)) for x in w])
        if not np.all(np.isfinite(S)) or np.abs(S - S.conj().transpose(0, 2, 1)).max() > 1e-9 * np.abs(S).max() or np.linalg.eigvalsh(S).min() < -1e-9 * np.abs(S).max():
            raise ValueError("spectrum: a density that is not negative is needed, for several loads a Hermitian matrix that is not negative")
        self._S = S * self.weights[:, None, None]
        self._F = np.stack([c.force(1.0, q.lin.at) for c in self._cases], 1)
        self._B, self._c = q.solve(self._F, np.broadcast_to(np.eye(m), (len(w), m, m)).astype(complex))

    def _rule(self, lo, hi, modes, rotary):
        q = self._system
        if q.modes is None:
            f = Frequencies(self.model, 20, rotary, None if q.lin.state is None else (q.lin.state, q.lin.step))
            values, V = f._all, f._modes
        else:
            values, V = q.values, q.V
        S = np.sum(V * (q.lin.S @ V), 0)
        width = (q.a + q.b * S + q.eta * S / np.maximum(values, 1e-300)) / 2
        near = np.linspace(lo, hi, 9)
        ends = [near]
        for i, (w, d) in enumerate(zip(values, width)):
            if not lo < w < 1.2 * hi:
                continue
            d = max(d, 1e-8 * w)
            x = d * 3.0**np.arange(0, 40)
            x = x[x < 0.7 * max(w - (values[i - 1] if i else 0), (values[i + 1] if i + 1 < len(values) else 2 * w) - w)]
            ends.append(np.r_[w, w - x, w + x])
        e = np.unique(np.clip(np.concatenate(ends), lo, hi))
        x, g = np.polynomial.legendre.leggauss(6)
        h = np.diff(e) / 2
        return ((e[1:] + e[:-1]) / 2 + np.outer(x, h)).T.ravel(), np.outer(h, g).ravel()

    def _covariance(self, power):
        """Eigenvalues and vectors of the covariance in the columns B, for the displacements times a power of the frequency."""
        R = np.einsum("f,fpj,fjk,fqk->pq", self.frequencies**(2 * power), self._c, self._S, self._c.conj(), optimize=True).real
        n = np.linalg.norm(self._B, axis=0)                     # the columns have different sizes
        n[n == 0] = 1
        t, V = np.linalg.eigh(n[:, None] * (R + R.T) / 2 * n)
        k = t > 1e-15 * max(t[-1], 1e-300)
        return t[k], V[:, k] / n[:, None], V[:, k] * n[:, None]         # Q = B V t^1/2, and for u = B c: u = Q t^-1/2 W' c with W = V n^2

    def _parts(self):
        """States without correlation whose squares add up to the covariance of the displacements, shape (m, n)."""
        t, V, _ = self._covariance(0)
        return (self._B @ V * np.sqrt(t)).T

    def value(self, result):
        """Root of the mean square of a result.

        Parameters
        ----------
        result : structiga.dynamics.Point, structiga.dynamics.Bound or array_like
            The result; a vector, shape (n,), stands for its product with the displacements. A bound is the smooth maximum over the points of the root mean squares.

        Returns
        -------
        float
            The value.
        """
        return self._evaluate(result, True)[0]

    def _evaluate(self, result, only):
        s = self.model
        l, power = _wanted(result, s)
        t, V, W = self._covariance(power)
        if not len(t):
            raise ValueError("the response is zero")
        Q = self._B @ V * np.sqrt(t)
        if l is not None:
            x = l @ Q
            v = float(np.sqrt(x @ x))
            if only:
                return v, None, None, None, None
            g = result._moved(s, Q @ x / v) if isinstance(result, Point) else None
            return v, g, np.outer(l, x / v), None, (t, W, power)
        m = _Together(result.measure, s, Q, self._system.lin.moved)
        r = _measure(s, m, np.zeros(s.n), *result.options, True, only)
        if only:
            return r, None, None, None, None
        r.d = None
        return r.value, r, m.D, m.state, (t, W, power)

    def gradient(self, result):
        """Derivative of the root of the mean square of a result.

        Parameters
        ----------
        result : structiga.dynamics.Point, structiga.dynamics.Bound or array_like
            As in :meth:`value`.

        Returns
        -------
        structiga.gradients.ShapeGradient or structiga.gradients.StructureGradient
            Derivatives with respect to geometry, sections and fields, for the points of the integrals as they are, with the value.

        Raises
        ------
        ValueError
            If the value is zero.
        """
        q = self._system
        v, g, D, state, (t, W, power) = self._evaluate(result, False)
        if not v > 0:
            raise ValueError("the root mean square is zero: it has no derivative")
        # value' = D : Q' = Re sum tr(S u* G u') 2 with G Q = D / 2 and u = Q t^-1/2 W' c
        e = (W / np.sqrt(t)).T @ self._c.conj()
        f = np.einsum("f,fpk,fjk->fpj", self.frequencies**(2 * power), e, self._S, optimize=True)
        A, z = q.solve(D, f, True)
        forces = [[(A @ np.sum(z[:, :, j].real, 0), 1.0)] for j in range(len(self._cases))]
        q.right = []
        if self.model._extensions() or any(x._tilts for x in self.model.shells):
            T = np.einsum("fpj,fqj->pq", f, self._c, optimize=True).real
            q.right = [(D @ T[:, k], self._B[:, k]) for k in range(self._B.shape[1])]
        g = plus(q.gradient(self._B, self._c, A, z, self._cases, forces, state), g)
        g.value, g.d = v, None
        return g

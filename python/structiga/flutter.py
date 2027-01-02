r"""Stability under forces that turn with the shell and in a supersonic flow: vibrations that grow, called flutter, and divergence, with gradients of the critical load. Used through ``flutter`` and ``panel_flutter`` of the models."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import gradients as gr
from .analyses import Frequencies, _d_prestressed, _Free, _lu, _prestressed, _tilts
from .linearized import Linear, Pairs, cases_of, constraints_gradient, plus
from .model import _marked
from .patch import _plain

__all__ = ["Flutter", "PanelFlutter", "piston_theory"]


class Flutter:
    r"""Smallest load factor at which small vibrations about the loaded shell do not decay. Made by ``flutter`` of the models.

    Parameters
    ----------
    shell : Shell or Structure
        Model with loads and a mass.
    damping : tuple of float, optional
        Factors (a, b) of the damping matrix :math:`C = a M + b K`, (0, 0) by default. K is that of the material: springs and joints do not damp, as in ``transient`` and ``harmonic``.
    most : float, optional
        Largest load factor that is searched. By default 200 times the one at which the loads could change the stiffness by its own size.
    modes : int, optional
        Number of natural modes in the search, 20 by default.
    rotary : bool, optional
        As in ``Shell.frequencies``.

    Attributes
    ----------
    load_factor : float
        The critical load factor.
    frequency : float
        Angular frequency of the critical vibration, 0 for divergence.
    kind : str
        ``"flutter"`` or ``"divergence"``.
    mode : numpy.ndarray
        Critical mode, shape (n,): complex with damping, as the points do not move in phase, else real.
    prebuckling : Static
        Linear solution for the loads.

    Raises
    ------
    ValueError
        If a section has no mass, displacements are prescribed, a damping factor is negative, the shell is stable up to `most`, or the instability was not found.

    See Also
    --------
    structiga.analyses.Buckling : Loads with a potential: divergence only, and no mass is needed.

    Notes
    -----
    Small vibrations about the state under the loads :math:`\lambda f` obey

    .. math::

        M \ddot u + C \dot u + (K + \lambda S) u = 0, \qquad S = K_G(d) - K_L ,

    with the linear solution :math:`d`, as in linear buckling. The load stiffness :math:`K_L` of loads that turn with the shell is not symmetric. Then two frequencies can meet and become complex: a vibration grows without the stiffness being singular [1]_. A static
    analysis finds no or a wrong critical load.

    *Without damping* the critical point is a double eigenvalue :math:`\mu = \omega^2` of :math:`(K + \lambda S) \phi = \mu M \phi`, where the left mode :math:`w` and the mode :math:`v` satisfy :math:`w^T M v = 0`. Or :math:`\mu = 0`: divergence. From the modes of the search
    the point is refined with the matrices of the whole model by Newton's method for :math:`g = 0, \partial g / \partial \mu = 0`, where

    .. math::

        \begin{bmatrix} K + \lambda S - \mu M & e_i \\ e_j^T & 0 \end{bmatrix} \begin{bmatrix} x \\ g \end{bmatrix} = \begin{bmatrix} 0 \\ 1 \end{bmatrix} .

    *With damping* it is a pair of eigenvalues :math:`\pm i \omega` that crosses the imaginary axis, and the unknowns are the load factor and :math:`\omega` in the complex equation :math:`g = 0`. **A small damping can lower the critical load by a finite amount**: with :math:`C = b K` and
    :math:`b \to 0` the load of Beck's column does not tend to that without damping, 20.05, but to 10.94 [1]_ [2]_. A part :math:`a M` works against this. So the load without damping is not on the safe side, and the ratio of the two kinds of damping matters more than their
    size.

    *Derivative.* With the left and right modes at the critical point

    .. math::

        \lambda' = - \frac{w^T (K' + \lambda S' - \mu M') v}{w^T S v},

    where :math:`S'` contains the change of the prestress by one adjoint solution. With damping the change of :math:`\omega` is eliminated with the imaginary part of the same equation.

    The search follows the eigenvalues in the space of the natural modes on a fine sequence of loads, 1 % apart. An instability that comes and goes between two of them is not seen. The result is confirmed with the lowest 8 eigenvalues of the whole model a little below the
    critical load.

    References
    ----------
    .. [1] O. N. Kirillov and F. Verhulst, "Paradoxes of dissipation-induced destabilization or who opened Whitney's umbrella?", *Zeitschrift fuer Angewandte Mathematik und Mechanik* 90 (2010) 462-488. doi:10.1002/zamm.200900315
    .. [2] M. Tommasini, O. N. Kirillov, D. Misseroni and D. Bigoni, "The destabilizing effect of external damping: Singular flutter boundary for the Pflueger column with vanishing external dissipation", *Journal of the Mechanics and Physics of Solids* 91 (2016)
       204-215. doi:10.1016/j.jmps.2016.03.011
    """

    def __repr__(self):
        return f"{type(self).__name__}({self.kind} at the load factor {self.load_factor:.6g}, {self.frequency:.6g} rad per time)"

    def __init__(self, shell, damping=(0.0, 0.0), most=None, modes=20, rotary=None):
        a, b = self.damping = tuple(float(x) for x in _plain(damping, "the damping"))
        if not (a >= 0 and b >= 0 and np.isfinite(a + b)):
            raise ValueError(f"damping {damping}: two factors of the mass and of the stiffness are needed, not negative")
        if most is not None and not most > 0:
            raise ValueError(f"largest load factor {most}: it must be positive")
        self.shell, self.rotary = shell, rotary
        self.prebuckling = shell.static()
        Z, d0 = shell.reduction
        if np.any(d0) or any(np.any(l["value"]) for l in shell._links):
            raise ValueError("flutter: displacements are prescribed; the loads must be forces")
        self._steady, self._grow = self.prebuckling._split()
        if self._steady is not None and not np.any(self._grow.d):
            raise ValueError("all loads are constant since hold_loads(), so no load factor can grow: add the loads that grow after it")
        self._S = shell.calc_KG(self._grow.d, False) - (shell.calc_KL() if shell.follower else 0 * self.prebuckling.K)
        free = Frequencies(shell, modes, rotary) if self._steady is None else _Free(shell, _prestressed(shell, self.prebuckling.K, self._steady), modes, rotary)
        self._full = free._K, self._S, free._M
        self._K, self._Sr, self._M = (sp.csr_matrix(Z.T @ x @ Z) for x in self._full)
        self._lin = Linear(shell, None, rotary)
        self._C, self._D, self._rate = a * self._M + b * sp.csr_matrix(Z.T @ self._lin.S @ Z), None, 0.0      # springs do not damp, as in time
        self._solve(free, most, Z)

    def _solve(self, free, most, Z):
        lam, unstable = self._search(free, most)
        V = _lu(Z.T @ Z).solve(Z.T @ free._modes)
        self._refine(lam, unstable, V)
        self._confirm()

    _about = None                                               # the loaded state of a panel in a flow

    def _damping(self, lam):
        """Damping matrix at a load factor, and its derivative: the part of a flow grows with the power `_rate` of the factor."""
        if self._D is None:
            return self._C, 0 * self._C
        return self._C + lam**self._rate * self._D, self._rate * self._D * (lam**(self._rate - 1) if self._rate else 0.0)

    # -- where to look: the eigenvalues in the space of the natural modes
    def _reduced(self, lam):
        """Exponents s of exp(s t) with their vectors at load factors, shape (m, k)."""
        n = len(self._w2)
        A = np.zeros((len(lam), 2 * n, 2 * n))
        A[:, :n, n:] = np.eye(n)
        A[:, n:, :n] = -np.diag(self._w2) - lam[:, None, None] * self._R
        A[:, n:, n:] = -self._small[0] - lam[:, None, None]**self._rate * self._small[1]
        return A

    def _growth(self, lam):
        """Whether vibrations grow, at several load factors."""
        lam = np.atleast_1d(lam)
        if self._damps:
            s = np.linalg.eigvals(self._reduced(lam))
            return s.real.max(1) > 1e-11 * np.abs(s).max(1)
        mu = np.linalg.eigvals(np.diag(self._w2) + lam[:, None, None] * self._R)
        return np.any((np.abs(mu.imag) > 1e-7 * np.abs(mu)) | (mu.real < 0), 1)

    def _search(self, free, most):
        self._w2, V = free._eig, free._modes
        self._R = V.T @ (self._S @ V)
        T = _lu(self.shell.reduction[0].T @ self.shell.reduction[0]).solve(self.shell.reduction[0].T @ V)
        self._small = [T.T @ (C @ T) if C is not None else np.zeros(self._R.shape) for C in (self._C, self._D)]
        i = 1 / np.sqrt(self._w2)
        size = np.linalg.norm(i[:, None] * self._R * i, 2)
        if not size > 0:
            raise ValueError("the loads do not change the stiffness, so no load factor is critical")
        top = 200 / size if most is None else float(most)
        x = np.append(np.geomspace(min(1e-3 / size, top / 2), top, int(np.log(max(1e3 * top * size, 2)) / 0.01) + 2), top)
        for part in np.array_split(x, max(len(x) // 100, 1)):
            bad = self._growth(part)
            if bad.any():
                hi = part[bad.argmax()]
                lo = max(hi / 1.03, 0)
                while hi - lo > 1e-9 * hi:
                    m = (lo + hi) / 2
                    lo, hi = (lo, m) if self._growth(m)[0] else (m, hi)
                return lo, hi
        raise ValueError(f"the shell is stable up to the load factor {top:.6g}: no flutter and no divergence among the lowest {len(self._w2)} modes")

    # -- the critical point of the whole model
    def _border(self, A, i, j):
        n = A.shape[0]
        e = lambda k: sp.csc_matrix((np.ones(1), ([k], [0])), shape=(n, 1))
        return _lu(sp.bmat([[A, e(i)], [e(j).T, None]]))

    def _refine(self, lam, unstable, V):
        K, S, M = self._K, self._Sr, self._M
        n = len(self._w2)
        if self._damps:
            s, right = np.linalg.eig(self._reduced(np.array([unstable]))[0])
            grow = s.real.argmax()
            w = abs(s[grow].imag)
            static = w < 1e-3 * np.sqrt(self._w2[0]) and w <= abs(s[grow].real)
        else:                                                   # by the squares of the frequencies as in _growth: so close to the limit the exponents of all modes only differ by rounding
            mu, right = np.linalg.eig(np.diag(self._w2) + unstable * self._R)
            turn = np.abs(mu.imag) / np.abs(mu)
            turn[turn <= 1e-7] = 0.0
            grow = np.where((mu.real < 0) & (turn == 0), 2.0, turn).argmax()
            static, w = turn[grow] == 0, np.sqrt(abs(mu[grow].real))
        self.kind = "divergence" if static else "flutter"
        if self.kind == "divergence":
            w = 0.0
        # an entry of the right and of the left mode that is not small
        t, left = np.linalg.eig(np.diag(self._w2) + 1j * w * (self._small[0] + unstable**self._rate * self._small[1]).T + unstable * self._R.T)
        j = np.abs(V @ right[:n, grow]).argmax()
        i = np.abs(M @ (V @ left[:, np.abs(t - w * w).argmin()])).argmax()
        flutter, damped = self.kind == "flutter", self._damps and self.kind == "flutter"
        x = np.array([w if damped else w * w, lam])            # omega or mu, and the load factor
        for k in range(30):
            if damped:
                C, dC = self._damping(x[1])
                A, dA, Sl = K + x[1] * S + 1j * x[0] * C - x[0]**2 * M, 1j * C - 2 * x[0] * M, S + 1j * x[0] * dC
            else:
                A, dA, Sl = K + x[1] * S - x[0] * M, -M, S
            lu = self._border(sp.csc_matrix(A), i, j)
            solve = lambda r, g=0.0: np.split(lu.solve(np.append(r, g).astype(A.dtype)), [len(r)])
            v, g = solve(np.zeros(A.shape[0]), 1.0)
            y = lu.solve(np.append(np.zeros(A.shape[0]), 1.0).astype(A.dtype), "T")[:-1]
            ga, gl = -(y @ (dA @ v)), -(y @ (Sl @ v))
            if damped:
                step = np.linalg.solve([[ga.real, gl.real], [ga.imag, gl.imag]], [-g[0].real, -g[0].imag])
            elif flutter:                                       # g and its derivative by mu vanish: the frequencies meet
                va, vl = solve(-(dA @ v))[0], solve(-(S @ v))[0]
                gaa, gal = -2 * (y @ (dA @ va)), -(y @ (dA @ vl) + y @ (S @ va))
                step = np.linalg.solve([[ga, gl], [gaa, gal]], [-g[0], -ga])
            else:
                step = np.array([0.0, -g[0] / gl])
            x = x + step
            size = np.abs(step) / np.maximum(np.abs(x), [1e-300 if flutter else 1.0, 1e-300])
            if size.max() < 1e-10 or k > 5 and size.max() < 1e-7:
                break
        else:
            raise ValueError(f"the critical point near the load factor {lam:.6g} was not found with the whole model: use more modes")
        if not (0.8 < x[1] / lam < 1.25 and (not flutter or x[0] > 0)):
            raise ValueError(f"near the load factor {lam:.6g} of the search the whole model has the critical point {x[1]:.6g}: use more modes than {len(self._w2) - 3}")
        Z = self.shell.reduction[0]
        self.load_factor, self.frequency = float(x[1]), float(x[0] if damped else np.sqrt(x[0])) if flutter else 0.0
        self.iterations, self._damped = k + 1, damped
        v, y = Z @ v, Z @ y
        v = v / v[np.abs(v).argmax()]
        self.mode, self._left = _marked(v, self._about), y / np.linalg.norm(y)

    @property
    def _damps(self):
        return any(self.damping) or self._D is not None

    def _confirm(self):
        """The whole model must be stable just below the critical load."""
        lam = 0.999 * self.load_factor
        s = self.exponents(lam, 8)
        if s.real.max() > 1e-6 * np.abs(s).max():
            raise ValueError(f"the search found the critical load factor {self.load_factor:.6g}, but the whole model is unstable at {lam:.6g} already: use more modes than {len(self._w2) - 3}")

    def exponents(self, load_factor, k=8):
        r"""Vibrations of the whole model at a load.

        Parameters
        ----------
        load_factor : float
            Load factor.
        k : int, optional
            Number of exponents, 8 by default.

        Returns
        -------
        numpy.ndarray
            Exponents :math:`s` of :math:`e^{s t}` with the smallest absolute values, complex; one of every pair of conjugate ones, and about k of them: with a strong damping by the stiffness fewer, as the many overdamped vibrations have nearly the same
            exponent -1 / b, which cannot be separated. The imaginary part is an angular frequency, and a positive real part means that the vibration grows.
        """
        n, damped = self._K.shape[0], self._damps
        lu, M = _lu(self._K + load_factor * self._Sr), self._M
        C, size = self._damping(load_factor)[0], 2 * n if damped else n
        # 1 / s of the first order system, or -1 / s^2
        back = (lambda x: np.r_[-lu.solve(C @ x[:n] + M @ x[n:]), x[:n]]) if damped else (lambda x: lu.solve(M @ x))
        try:
            t = spla.eigs(spla.LinearOperator((size, size), lambda x: back(x.ravel()), dtype=float), min(2 * k if damped else k, size - 2), which="LM", v0=np.random.default_rng(0).standard_normal(size), maxiter=200, return_eigenvectors=False)
        except spla.ArpackNoConvergence as e:                   # the many overdamped vibrations have nearly the same exponent -1 / b
            t = e.eigenvalues
        s = 1 / t if damped else np.sqrt(-1 / t.astype(complex))
        if not damped:
            s = np.concatenate([s, -s])                         # both of a pair are exponents
        s = s[s.imag >= 0]
        return s[np.argsort(np.abs(s))]

    def gradient(self):
        """Derivative of the critical load factor.

        Returns
        -------
        structiga.gradients.ShapeGradient or StructureGradient
            Derivatives with respect to geometry, sections and fields, with the load factor as the value. The factors of the damping are constants.

        Raises
        ------
        ValueError
            If the critical point is not a single one: three or more frequencies meet, or two modes flutter at the same load.
        """
        s, lam, w, (a, b), v, y = self.shell, self.load_factor, self.frequency, self.damping, self.mode, self._left
        K, S, M = self._full
        if self._damped:                                        # the change of the frequency is eliminated with the factor conj(q)
            R = self._lin.S
            q = y @ (1j * (a * (M @ v) + b * (R @ v)) - 2 * w * (M @ v))
            W = y * np.conj(q)
            bottom, size = np.imag(W @ (S @ v)), abs(q) * np.linalg.norm(y) * np.linalg.norm(S @ v)
            r, i, p, m = W.real, W.imag, v.real, v.imag
            pairs = [(r, m, 1.0, lam, -w * w), (i, p, 1.0, lam, -w * w), (r, p, 0.0, 0.0, w * a), (i, m, 0.0, 0.0, -w * a)]            # factors of K, S and M
            damps = [(w * b * r, p), (-w * b * i, m)] if b else []
        else:
            bottom, size = y @ (S @ v), np.linalg.norm(y) * np.linalg.norm(S @ v)
            pairs, damps = [(y, v, 1.0, lam, -w * w)], []
        if not abs(bottom) > 1e-10 * size:
            raise ValueError(f"the critical load factor {lam:.6g} has no derivative: its mode is not the only one there")
        g, l, tilt = None, 0.0, []
        for x, z, ck, cs, cm in pairs:
            t = cm * gr.d_M(s, x, z, self.rotary)
            if ck:
                t = t + ck * _d_prestressed(s, self._steady, x, z)
            if cs:
                G = gr.d_KG(s, self._grow.d, x, z, False)
                l = l + cs * G.d
                t = t + cs * G
                if s.follower:
                    t = t - cs * gr.d_KL(s, None, x, z)
            g = t if g is None else g + t
            J = ck * K + cs * S + cm * M
            tilt += [(-(J.T @ x), z), (-(J @ z), x)]
        if damps:
            g = g + self._lin.gradient(material=damps)
            tilt += [t for x, z in damps for t in ((-(R @ x), z), (-(R @ z), x))]
        g = g + self._grow._propagate(l)
        t = _tilts(s, tilt)
        g = (g if t is None else g + t) * (-1 / bottom)
        g.value, g.d = lam, None
        return g


def piston_theory(pressure, mach, speed=None):
    r"""Factors of the pressure of a supersonic flow for ``add_flow``.

    Parameters
    ----------
    pressure : float
        Dynamic pressure :math:`q = \rho U^2 / 2`.
    mach : float
        Mach number :math:`M`, larger than 1.
    speed : float, optional
        Speed :math:`U` of the flow, for the damping.

    Returns
    -------
    tuple of float
        Pressure per slope :math:`\Lambda` and pressure per velocity :math:`g`, 0 without a speed.

    Raises
    ------
    ValueError
        If the Mach number is not above 1, the speed is not positive, or the factor of the damping would be negative.

    Notes
    -----
    From the linear theory of a plane supersonic flow for slow vibrations [1]_

    .. math::

        \Lambda = \frac{2 q}{\sqrt{M^2 - 1}}, \qquad g = \frac{\Lambda}{U}\, \frac{M^2 - 2}{M^2 - 1} .

    For large Mach numbers these tend to :math:`2 q / M` and :math:`\Lambda / U` of piston theory. Below :math:`M = \sqrt 2` the damping would be negative; the theory is no longer valid there.

    References
    ----------
    .. [1] C. Pany, "Panel flutter numerical study of thin isotropic flat plates and curved plates with various edge boundary conditions", *Politeknik Dergisi* 26 (2023) 1467-1473. doi:10.2339/politeknik.1139958
    """
    if not (pressure >= 0 and mach > 1 and (speed is None or speed > 0)):
        raise ValueError(f"dynamic pressure {pressure}, Mach number {mach}, speed {speed}: a supersonic flow is needed")
    if speed is not None and mach < np.sqrt(2):
        raise ValueError(f"Mach number {mach}: below 1.414 the factor of the damping is negative and the theory not valid")
    slope = 2 * pressure / np.sqrt(mach**2 - 1)
    return slope, 0.0 if speed is None else slope / speed * (mach**2 - 2) / (mach**2 - 1)


class PanelFlutter(Flutter):
    r"""Smallest factor of a supersonic flow at which small vibrations of the shell grow, about a loaded state that does not change with the flow. Made by ``panel_flutter`` of the models.

    Parameters
    ----------
    shell : Shell or Structure
        Model with a mass. Its loads act only through the `state`.
    flow : Shell or Structure
        Load case whose only loads are flows, from ``without_loads`` and ``add_flow``.
    state : Static, Nonlinear or tuple, optional
        Loaded state, as in ``Shell.frequencies``: stresses by loads in the plane or a temperature, or a curved or buckled shape under pressure.
    damping : tuple of float, optional
        Factors (a, b) of the damping of the structure: of the mass, and of the stiffness of the material. (0, 0) by default.
    vary : str, optional
        ``"density"``: the slope and the damping of the flow are both multiplied by the factor, as for a flow of a given speed and Mach number. ``"slope"``: the damping of the flow is kept.
    most, modes, rotary : optional
        As for :class:`Flutter`.

    Attributes
    ----------
    load_factor : float
        The critical factor of the flow. The critical dynamic pressure is this factor times the one from which the flow was made.
    frequency, kind, mode : optional
        As for :class:`Flutter`.

    Raises
    ------
    ValueError
        As for :class:`Flutter`, or if the case has no flow or other loads, or the state is not stable without the flow.

    See Also
    --------
    piston_theory : The factors of the pressure.
    structiga.dynamics.Transient : Vibrations beyond the critical pressure, which stretching limits to a cycle.

    Notes
    -----
    Small vibrations obey

    .. math::

        M \ddot u + (a M + b S - \lambda C_L) \dot u + (K - \lambda K_L)\, u = 0

    with the tangent stiffness :math:`K` of the state. The pressure per slope gives a matrix :math:`K_L` without symmetry, and two frequencies meet as under forces that turn with the shell. The solution is that of :class:`Flutter`. The damping by the flow
    raises the critical factor of flat panels only a little, but that of structures may lower it.

    The steady pressure of the flow on a curved or deflected shell is not contained: if it matters, it belongs to the loads of the state. In the *gradients* the change of the state is.
    """

    def __init__(self, shell, flow, state=None, damping=(0.0, 0.0), vary="density", most=None, modes=20, rotary=None):
        a, b = self.damping = tuple(float(x) for x in _plain(damping, "the damping"))
        if not (a >= 0 and b >= 0 and np.isfinite(a + b)):
            raise ValueError(f"damping {damping}: two factors of the mass and of the stiffness are needed, not negative")
        if most is not None and not most > 0:
            raise ValueError(f"largest factor {most}: it must be positive")
        if vary not in ("density", "slope"):
            raise ValueError(f"vary={vary!r}: 'density' or 'slope' are possible")
        self.shell, self.rotary, self._rate = shell, rotary, 1.0 if vary == "density" else 0.0
        lin = self._lin = Linear(shell, state, rotary)
        case, = self._case = cases_of(shell, [(flow, 1.0)], True)
        if not case.flow or any(l[1] != "piston" for l in flow._load_list()) or flow._heated() or np.any(flow._nodal()):
            raise ValueError("flow: a load case with flows alone is needed, model.without_loads() and then add_flow")
        self._S, D = -flow.calc_KL(lin.at), -flow.calc_CL(lin.at)
        free = Frequencies(shell, modes, rotary, None if state is None else (lin.state, lin.step))
        self._full, Z, self._about = (lin.K, self._S, lin.M), lin.Z, lin.state
        self._K, self._Sr, self._M, S, D = (sp.csr_matrix(Z.T @ x @ Z) for x in (*self._full, lin.S, D))
        self._C, self._D = a * self._M + b * S, D if D.nnz and abs(D).max() > 0 else None
        self._solve(free, most, Z)

    def gradient(self):
        """Derivative of the critical factor of the flow.

        Returns
        -------
        structiga.gradients.ShapeGradient or StructureGradient
            Derivatives with respect to geometry, sections and fields, with the change of the loaded state and the factor as the value.

        Raises
        ------
        ValueError
            As for :meth:`Flutter.gradient`.
        """
        lin, lam, w, (a, b), v, y, case = self._lin, self.load_factor, self.frequency, self.damping, self.mode, self._left, self._case[0]
        K, S, M = self._full
        L, power = -case.model.calc_CL(lin.at), lam**self._rate
        C = a * M + b * lin.S + power * L
        Sv = S @ v
        if self._damped:                                        # the change of the frequency is eliminated with the factor conj(q)
            Sv = Sv + 1j * w * self._rate * (L @ v) * lam**(self._rate - 1)
            q = y @ (1j * (C @ v) - 2 * w * (M @ v))
            W = y * np.conj(q)
            bottom, size = np.imag(W @ Sv), abs(q) * np.linalg.norm(y) * np.linalg.norm(Sv)
            real, imag = ((W.real, v.imag), (W.imag, v.real)), ((W.real, v.real), (-W.imag, v.imag))
        else:
            bottom, size = y @ Sv, np.linalg.norm(y) * np.linalg.norm(Sv)
            real, imag = ((y, v),), ()
        if not abs(bottom) > 1e-10 * size:
            raise ValueError(f"the critical factor {lam:.6g} has no derivative: its mode is not the only one there")
        g = lin.gradient(real, [(-w * w * x, z) for x, z in real] + [(w * a * x, z) for x, z in imag], [(w * b * x, z) for x, z in imag if b],
                         [(case, -lam * x, z, False) for x, z in real] + [(case, -w * power * x, z, True) for x, z in imag if self._D is not None])
        sup, J = Pairs(), K + lam * S - w * w * M
        for A, p in ((J, real), (w * C, imag)):
            for x, z in p:
                sup.add(-(A.T @ x), z), sup.add(-(A @ z), x)
        g = plus(g, constraints_gradient(self.shell, sup)) * (-1 / bottom)
        g.value, g.d = lam, None
        return g

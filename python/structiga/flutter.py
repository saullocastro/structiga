r"""Stability under loads that have no potential: vibrations that grow, called flutter, and divergence, with gradients of the critical load. Used through ``Model.flutter``."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import gradients as gr
from .analyses import Frequencies, _lu, _tilts

__all__ = ["Flutter"]


class Flutter:
    r"""Smallest load factor at which small vibrations about the loaded shell do not decay. Made by ``flutter`` of the models.

    Parameters
    ----------
    shell : Shell or Structure
        Model with loads and a mass.
    damping : tuple of float, optional
        Factors (a, b) of the damping matrix :math:`C = a M + b K`, (0, 0) by default.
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

    def __init__(self, shell, damping=(0.0, 0.0), most=None, modes=20, rotary=None):
        a, b = self.damping = tuple(float(x) for x in damping)
        if not (a >= 0 and b >= 0 and np.isfinite(a + b)):
            raise ValueError(f"damping {damping}: two factors of the mass and of the stiffness are needed, not negative")
        if most is not None and not most > 0:
            raise ValueError(f"largest load factor {most}: it must be positive")
        self.shell, self.rotary = shell, rotary
        self.prebuckling = shell.static()
        Z, d0 = shell.reduction
        if np.any(d0) or any(np.any(l["value"]) for l in shell._links):
            raise ValueError("flutter: displacements are prescribed; the loads must be forces")
        self._S = shell.calc_KG(self.prebuckling.d, False) - (shell.calc_KL() if shell.follower else 0 * self.prebuckling.K)
        free = Frequencies(shell, modes, rotary)
        self._full = free._K, self._S, free._M
        self._K, self._Sr, self._M = (sp.csr_matrix(Z.T @ x @ Z) for x in self._full)
        lam, unstable = self._search(free, most)
        V = _lu(Z.T @ Z).solve(Z.T @ free._modes)
        self._refine(lam, unstable, V)
        self._confirm()

    # -- where to look: the eigenvalues in the space of the natural modes
    def _reduced(self, lam):
        """Exponents s of exp(s t) with their vectors at load factors, shape (m, k)."""
        n, (a, b) = len(self._w2), self.damping
        A = np.zeros((len(lam), 2 * n, 2 * n))
        A[:, :n, n:] = np.eye(n)
        A[:, n:, :n] = -np.diag(self._w2) - lam[:, None, None] * self._R
        A[:, n:, n:] = -np.diag(a + b * self._w2)
        return A

    def _growth(self, lam):
        """Whether vibrations grow, at several load factors."""
        lam = np.atleast_1d(lam)
        if any(self.damping):
            s = np.linalg.eigvals(self._reduced(lam))
            return s.real.max(1) > 1e-11 * np.abs(s).max(1)
        mu = np.linalg.eigvals(np.diag(self._w2) + lam[:, None, None] * self._R)
        return np.any((np.abs(mu.imag) > 1e-7 * np.abs(mu)) | (mu.real < 0), 1)

    def _search(self, free, most):
        self._w2, V = free._eig, free._modes
        self._R = V.T @ (self._S @ V)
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
        return _lu(sp.bmat([[A, e(i)], [e(j).T, None]]), True)

    def _refine(self, lam, unstable, V):
        (a, b), K, S, M = self.damping, self._K, self._Sr, self._M
        s, right = np.linalg.eig(self._reduced(np.array([unstable]))[0])
        grow = s.real.argmax()
        n = len(self._w2)
        w = abs(s[grow].imag)
        self.kind = "divergence" if w < 1e-3 * np.sqrt(self._w2[0]) and abs(s[grow].imag) <= abs(s[grow].real) else "flutter"
        if self.kind == "divergence":
            w = 0.0
        # an entry of the right and of the left mode that is not small
        t, left = np.linalg.eig(np.diag(self._w2 + 1j * w * (a + b * self._w2)) + unstable * self._R.T)
        j = np.abs(V @ right[:n, grow]).argmax()
        i = np.abs(M @ (V @ left[:, np.abs(t - w * w).argmin()])).argmax()
        flutter, damped = self.kind == "flutter", any(self.damping) and self.kind == "flutter"
        x = np.array([w if damped else w * w, lam])            # omega or mu, and the load factor
        for k in range(30):
            if damped:
                A, dA = K + x[1] * S + 1j * x[0] * (a * M + b * K) - x[0]**2 * M, 1j * (a * M + b * K) - 2 * x[0] * M
            else:
                A, dA = K + x[1] * S - x[0] * M, -M
            lu = self._border(sp.csc_matrix(A), i, j)
            solve = lambda r, g=0.0: np.split(lu.solve(np.append(r, g).astype(A.dtype)), [len(r)])
            v, g = solve(np.zeros(A.shape[0]), 1.0)
            y = lu.solve(np.append(np.zeros(A.shape[0]), 1.0).astype(A.dtype), "T")[:-1]
            ga, gl = -(y @ (dA @ v)), -(y @ (S @ v))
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
        self.mode, self._left = v, y / np.linalg.norm(y)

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
        n, (a, b) = self._K.shape[0], self.damping
        damped = any(self.damping)
        lu, M = _lu(self._K + load_factor * self._Sr, True), self._M
        C, size = a * M + b * self._K, 2 * n if damped else n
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
            q = y @ (1j * (a * (M @ v) + b * (K @ v)) - 2 * w * (M @ v))
            W = y * np.conj(q)
            bottom, size = np.imag(W @ (S @ v)), abs(q) * np.linalg.norm(y) * np.linalg.norm(S @ v)
            r, i, p, m = W.real, W.imag, v.real, v.imag
            pairs = [(r, m, 1.0, lam, -w * w), (i, p, 1.0, lam, -w * w), (r, p, w * b, 0.0, w * a), (i, m, -w * b, 0.0, -w * a)]            # factors of K, S and M
        else:
            bottom, size = y @ (S @ v), np.linalg.norm(y) * np.linalg.norm(S @ v)
            pairs = [(y, v, 1.0, lam, -w * w)]
        if not abs(bottom) > 1e-10 * size:
            raise ValueError(f"the critical load factor {lam:.6g} has no derivative: its mode is not the only one there")
        g, l, tilt = None, 0.0, []
        for x, z, ck, cs, cm in pairs:
            t = ck * gr.d_KT(s, None, x, z) + cm * gr.d_M(s, x, z, self.rotary)
            if cs:
                G = gr.d_KG(s, self.prebuckling.d, x, z, False)
                l = l + cs * G.d
                t = t + cs * G
                if s.follower:
                    t = t - cs * gr.d_KL(s, None, x, z)
            g = t if g is None else g + t
            J = ck * K + cs * S + cm * M
            tilt += [(-(J.T @ x), z), (-(J @ z), x)]
        g = g + self.prebuckling._propagate(l)
        t = _tilts(s, tilt)
        g = (g if t is None else g + t) * (-1 / bottom)
        g.value, g.d = lam, None
        return g

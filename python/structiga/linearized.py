"""Matrices of small vibrations about a state, load cases, and derivatives of sums of products with them. Shared by the analyses in time and frequency."""
import contextlib
import warnings

import numpy as np
import scipy.sparse as sp

from . import gradients as gr
from .analyses import Frequencies, Nonlinear, Static, _about, _tilts
from .checks import AccuracyWarning, _outside, _wanted
from .patch import _plain
from .transfer import _Forces


def plus(g, t):
    """Sum of two gradients, of which each may be None.

    Parameters
    ----------
    g, t : structiga.gradients.ShapeGradient, structiga.gradients.StructureGradient or None
        The terms.

    Returns
    -------
    structiga.gradients.ShapeGradient, structiga.gradients.StructureGradient or None
        The sum.
    """
    return t if g is None else g if t is None else g + t


def massive(model):
    """Refuse a model without mass.

    Parameters
    ----------
    model : Shell or Structure
        The model.

    Raises
    ------
    ValueError
        If a section has no mass per area.
    """
    if not all(s.section._heavy for s in model.shells):
        raise ValueError("a section has no mass per area")


class Pairs:
    """Sum of the outer products x y' of many pairs of vectors, kept as a few products.

    Parameters
    ----------
    limit : float, optional
        Parts smaller than this share of the largest are left out. 1e-13 by default.
    """

    def __init__(self, limit=1e-13):
        self.limit, self.x, self.y = limit, [], []

    def add(self, x, y, f=1.0):
        """Add f x y'.

        Parameters
        ----------
        x, y : numpy.ndarray
            Vectors.
        f : float, optional
            Factor. 1 by default.
        """
        if f and np.any(x) and np.any(y):
            self.x.append(f * x), self.y.append(y)
            if len(self.x) >= 256:
                self._reduce()

    def _reduce(self):
        if not self.x:
            return
        (Q, R), (P, S) = np.linalg.qr(np.stack(self.x, 1)), np.linalg.qr(np.stack(self.y, 1))
        u, s, v = np.linalg.svd(R @ S.T)
        k = s > self.limit * s[0]
        self.x, self.y = list((Q @ (u[:, :len(s)][:, k] * s[k])).T), list((P @ v[:len(s)][k].T).T)

    def products(self):
        """The pairs that are left.

        Returns
        -------
        list of tuple
            Vectors (x, y), whose products have the same sum.
        """
        self._reduce()
        return list(zip(self.x, self.y))


def rate_gradient(model, d, a, v):
    """Derivative of a . (force of the strain rates), the work of the stresses C e'(d) v on the strains e'(d) a.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    d, a, v : numpy.ndarray
        Displacements, fixed vector and velocities.

    Returns
    -------
    structiga.gradients.ShapeGradient or structiga.gradients.StructureGradient
        Its member `d` is the derivative with respect to the displacements.
    """
    return gr._get(model, model._k.rate_adjoint(d, a, v), model._ko.rate_adjoint(d, a, v) if model._ko else None)


def mass_matrix(model, rotary, lumped, d=None):
    """Mass matrix, consistent or lumped.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    rotary : bool or None
        As in ``Shell.calc_M``.
    lumped : bool
        Row sums on the diagonal in the place of the consistent matrix.
    d : numpy.ndarray, optional
        State for the rotary inertia.

    Returns
    -------
    scipy.sparse.csr_matrix
        Symmetric matrix.

    Raises
    ------
    ValueError
        If rotary inertia is wanted with a lumped mass.
    """
    if not lumped:
        return sp.csr_matrix(model.calc_M(rotary, d))
    if rotary:
        raise ValueError("a lumped mass has no rotary inertia")
    one = np.zeros(model.n)
    one[:3 * model._first[-1]] = 1
    return sp.diags(model.calc_M(False) @ one, format="csr")


def mass_gradient(model, x, y, rotary, lumped, d=None):
    """Derivative of x . M y for the matrix of :func:`mass_matrix`.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    x, y : numpy.ndarray
        Fixed vectors.
    rotary, lumped, d : optional
        As in :func:`mass_matrix`.

    Returns
    -------
    structiga.gradients.ShapeGradient or structiga.gradients.StructureGradient
        The derivative.
    """
    if not lumped:
        return gr.d_M(model, x, y, rotary, d)
    n = 3 * model._first[-1]                                    # sum_i x_i y_i int rho R_i = int rho (sum_i R_i x_i y_i) 1
    c, one = np.zeros(model.n), np.zeros(model.n)
    c[:n:3], one[:n:3] = np.sum((x[:n] * y[:n]).reshape(-1, 3), 1), 1
    return gr.d_M(model, c, one, False)


class Case:
    """Loads of a model times a function of the time or of the frequency.

    Parameters
    ----------
    model : Shell or Structure
        Model that is analysed.
    case : Shell or Structure
        Model with the loads: the same one, or one with the same unknowns, as from ``without_loads``.
    factor : float, callable
        Factor of all loads, or a function that returns it, or that returns the values of the single transferred load of the case.

    Raises
    ------
    ValueError
        If the case has other unknowns.
    """

    def __init__(self, model, case, factor):
        if getattr(case, "n", None) != model.n or getattr(case, "shells", None) is None or [s.patch.n for s in case.shells] != [s.patch.n for s in model.shells]:
            raise ValueError("a load case must be the model itself or one with the same patches, as from model.without_loads()")
        self.model, self.factor = case, factor
        self.follower, self._dead = case.follower, None
        self.flow = any(l[1] == "piston" for l in case._load_list())

    def at(self, t):
        """Factor at a time or frequency.

        Parameters
        ----------
        t : float
            Time or frequency.

        Returns
        -------
        float, complex or numpy.ndarray
            The factor, or the values of the transferred load.

        Raises
        ------
        ValueError
            If the function returns something that does not fit.
        """
        f = self.factor(t) if callable(self.factor) else self.factor
        _plain(f, "the factor of a load case", ", and the Value to the load itself")
        if np.ndim(f) == 0:
            if not np.isfinite(f):
                raise ValueError(f"the factor of a load at {t:.6g} is {f}")
            return f
        c = self.model
        others = [l for l in c._load_list() if not l[1].startswith("field")] or c._heated() or np.any(c._vector) or any(np.any(s._vector) for s in c.shells)
        if len(c._transfers) != 1 or others or self.follower:
            raise ValueError("a function that returns several values needs a load case with one transferred load, not follower, and nothing else")
        return c._transfers[0].source._check(f)

    def dead(self):
        """The load vector at rest.

        Returns
        -------
        numpy.ndarray
            For the factor 1.
        """
        if self._dead is None:
            self._dead = np.array(self.model.calc_fext())
        return self._dead

    def force(self, f, d=None, v=None):
        """Load for a factor from :meth:`at`.

        Parameters
        ----------
        f : float or numpy.ndarray
            Factor or values.
        d, v : numpy.ndarray, optional
            Displacements and velocities.

        Returns
        -------
        numpy.ndarray
            The load vector.
        """
        if np.ndim(f):
            with self._with(f):
                return np.array(self.model.calc_fext())
        if self.follower and d is not None:
            return f * self.model.calc_fext(d, v)
        return f * self.dead()

    @contextlib.contextmanager
    def _with(self, values):
        """Other values of the transferred load inside this block."""
        t = self.model._transfers[0]
        keep, t.values = t.values, values
        if isinstance(t, _Forces):
            force, t.f = t.f, (t.source._matrix @ values.ravel()).reshape(-1, 3)
        try:
            yield
        finally:
            t.values = keep
            if isinstance(t, _Forces):
                t.f = force


class CaseSum:
    """Collects sum over the times of x(t) . F(t) for the derivatives of loads that do not change with the displacements.

    Parameters
    ----------
    case : Case
        The loads.
    at : numpy.ndarray, optional
        Displacements at which loads that follow the shell are taken.
    """

    def __init__(self, case, at=None):
        self.case, self.at, self.x, self.pairs, self.shape = case, at, 0.0, Pairs(), None

    def add(self, x, f):
        """Add x . (load with the factor f).

        Parameters
        ----------
        x : numpy.ndarray
            Vector.
        f : float or numpy.ndarray
            Factor or values.
        """
        if np.ndim(f):
            self.shape = np.shape(f)
            self.pairs.add(x, np.ravel(f))
        else:
            self.x = self.x + f * x

    def gradient(self):
        """Derivative of the sum.

        Returns
        -------
        structiga.gradients.ShapeGradient, structiga.gradients.StructureGradient or None
            None for no contribution.
        """
        g = gr.d_fext(self.case.model, self.x, self.at) if np.any(self.x) else None
        for x, y in self.pairs.products():
            with self.case._with(y.reshape(self.shape)):
                g = plus(g, gr.d_fext(self.case.model, x))
        return g


TOGETHER = "some loads are constant since hold_loads(), and an analysis in time takes them as a load case: loads=[(model.constant_loads(), 1.0), (model, factor of the others)]"


def cases_of(model, loads, about=False):
    """Load cases from pairs, by default the loads of the model itself.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    loads : list or None
        Pairs of a model and a factor or function.
    about : bool, optional
        Small vibrations about a state, which has the constant loads already.

    Returns
    -------
    list of Case
        The cases.

    Raises
    ------
    ValueError
        If the list does not consist of pairs.
    """
    if loads is None:
        if model._holds and not about:
            raise ValueError(TOGETHER)
        return [Case(model, model, 1.0)]
    loads = list(loads)
    if not all(isinstance(x, (tuple, list)) and len(x) == 2 for x in loads):
        raise ValueError("loads: a list of pairs (model with the loads, factor or function) is needed")
    if model._holds and not about and not any(getattr(x[0], "_from_held", False) for x in loads):
        raise ValueError(TOGETHER)
    return [Case(model, *x) for x in loads]


class Linear:
    """Small vibrations about a state: M u'' + (a M + b S) u' + K u, where K is the tangent stiffness of the state and S that of the material alone.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    state : Static, Nonlinear or tuple, optional
        As in ``Shell.frequencies``.
    rotary, lumped : optional
        Inertia, see :func:`mass_matrix`.

    Raises
    ------
    ValueError
        If the state does not belong to the model.
    """

    def __init__(self, model, state=None, rotary=None, lumped=False):
        massive(model)
        gr._no_contact(model, "linear vibrations")
        self.model, self.rotary, self.lumped, self.step = model, rotary, lumped, -1
        if isinstance(state, tuple):
            state, self.step = state
        if state is not None and not (isinstance(state, (Static, Nonlinear)) and state.shell is model):
            raise ValueError("state: a result of static() or nonlinear() of the same model is needed")
        self.state = state
        self.at = state.d[self.step] if isinstance(state, Nonlinear) else np.zeros(model.n)
        self.moved = self.at if isinstance(state, Nonlinear) else None
        self.Z, d0 = model.reduction
        if state is None and np.any(d0):
            raise ValueError("prescribed displacements have no meaning for vibrations without a loaded state")
        if state is None:
            self.K = model.calc_K0()
        elif isinstance(state, Static):
            self.K = _about(model, state)
            if _wanted():
                try:
                    Frequencies(model, 7, rotary, state)        # warns if the shell bends too much for a linear state; six modes may be rigid
                except ValueError as e:
                    warnings.warn(f"vibrations about the state of static(): {e}", AccuracyWarning, stacklevel=_outside())
        else:
            self.K = state._jacobian(self.step)
        self.K = sp.csr_matrix(self.K)
        self.symmetric = not (state is not None and model._turns and abs(self.K - self.K.T).max() > 1e-9 * abs(self.K).max())
        self.M = mass_matrix(model, rotary, lumped, self.moved)
        self._S = None

    @property
    def S(self):
        """Stiffness of the material: the force of the strain rates per velocity.

        Returns
        -------
        scipy.sparse.csr_matrix
            Symmetric matrix.
        """
        if self._S is None:
            self._S = self.model._csr(self.model._k.rate_tangent(self.at, [], False))
        return self._S

    def gradient(self, stiffness=(), mass=(), material=(), flow=(), loads=()):
        """Derivative of sums of products x . A y at fixed x and y, with that of the state.

        Parameters
        ----------
        stiffness, mass, material : iterable of tuple, optional
            Pairs (x, y) for K, M and S.
        flow : iterable of tuple, optional
            Tuples (case, x, y, rate): for the load stiffness of the flow of a case at the state or, if `rate` is true, its load damping.
        loads : iterable of CaseSum, optional
            Loads at the state.

        Returns
        -------
        structiga.gradients.ShapeGradient or structiga.gradients.StructureGradient or None
            None if there are no products. Its member `d` is None.
        """
        s, path, g, l = self.model, self.state, None, 0.0
        for x, y in stiffness:
            t = (gr.d_KT if path is None else gr.d_inner_tangent)(s, self.moved, x, y)
            if isinstance(path, Static):
                G = gr.d_KG(s, path.d, x, y)
                l = l + G.d
                t = t + G
                if s.follower:
                    t = t - gr.d_KL(s, None, x, y)
            elif path is not None:
                if s.follower:
                    t = t - float(path.load_factors[self.step]) * gr.d_KL(s, self.at, x, y)
                l = l + t.d
            g = plus(g, t)
        rest = [mass_gradient(s, x, y, self.rotary, self.lumped, self.moved) for x, y in mass] + [rate_gradient(s, self.at, x, y) for x, y in material]
        for case, x, y, rate in flow:
            c = case.model
            rest.append(gr.d_fext(c, x, self.at, y) - gr.d_fext(c, x, self.at) if rate else gr.d_KL(c, self.at, x, y))
        for t in rest + [c.gradient() for c in loads]:
            if t is not None:
                if self.moved is not None and t.d is not None and len(t.d):
                    l = l + t.d
                g = plus(g, t)
        if np.any(l):
            g = plus(g, path._propagate(l) if isinstance(path, Static) else path.gradient(l, self.step))
        if g is not None:
            g.d = None
        return g


def constraints_gradient(model, pairs):
    """Terms of supports whose coefficients depend on the geometry: see ``analyses._tilts``.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    pairs : Pairs
        Forces out of balance and the vectors on which they work.

    Returns
    -------
    structiga.gradients.ShapeGradient or structiga.gradients.StructureGradient or None
        None if there are no such supports.
    """
    if not model._extensions() and not any(s._tilts for s in model.shells):
        return None
    t = _tilts(model, pairs.products())
    if t is not None:
        t.d = None
    return t

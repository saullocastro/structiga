"""What a single shell and a structure of several have in common: matrices, constraints and analyses."""
import difflib
import contextlib
import functools
import inspect
import sys
import warnings

import numpy as np
import scipy.sparse as sp

from . import _core
from ._fixed import Fixed
from .checks import crimped, look, motion
from .joints import _size
from .patch import _place, _plain
from .section import _rates
from .supports import Extension, condition, reduce

LINEAR = 1e-4                                                   # displacement, as a part of the size, for which the joints of a linear solution are evaluated


class LinearState(np.ndarray):
    """Displacements of a linear analysis, or a mode: an array that remembers where it comes from.

    The strains of such displacements are linear, and ``strains``, ``resultants``, ``stresses``, ``shear_forces`` and ``interlaminar`` leave out the terms of second order by themselves. Those terms belong to large
    displacements; in a linear solution they are an error: a panel that bends by its slope w' would show the membrane strain w'^2 / 2.
    Parts, copies, multiples and sums of linear states stay linear states, also ``sum([d1, d2])`` and ``modes @ q``. Everything else, for example a sum with a state of a nonlinear path, is a plain array.
    """

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        plain = [np.asarray(x) if isinstance(x, LinearState) else x for x in inputs]
        linear = [isinstance(x, LinearState) for x in inputs]
        if ufunc in (np.add, np.subtract) and method == "__call__":             # a sum may start from zero. Looked at before the sum is made, which can be in the place of the zeros
            keeps = all(k or not np.any(x) for k, x in zip(linear, plain))
        elif ufunc in (np.multiply, np.matmul) and method == "__call__":
            keeps = sum(linear) == 1
        else:
            keeps = linear[0] and (method == "__call__" and (ufunc is np.negative or ufunc is np.true_divide and not linear[1]) or method == "reduce" and ufunc is np.add)
        if out is not None:
            kwargs["out"] = tuple(np.asarray(x) if isinstance(x, LinearState) else x for x in out)
        r = getattr(ufunc, method)(*plain, **kwargs)
        if out is not None and len(out) == 1:                   # d += x: the name gets a plain array if x is another kind of state
            r = np.asarray(out[0])
        return r.view(_kind(inputs)) if keeps and isinstance(r, np.ndarray) else r

    def __array_function__(self, func, types, args, kwargs):
        inside = []

        def plain(x):
            if isinstance(x, np.ndarray):
                inside.append(x)
            return np.asarray(x) if isinstance(x, LinearState) else type(x)(map(plain, x)) if type(x) in (list, tuple) else x
        r = func(*map(plain, args), **{k: plain(x) for k, x in kwargs.items()})
        keeps = func in _LINEAR and isinstance(r, np.ndarray) and all(isinstance(x, LinearState) or not np.any(x) for x in inside)
        return r.view(_kind(inside)) if keeps else r


class SmallState(LinearState):
    """Small displacements about a state of a nonlinear path, or a mode there. Their strains depend on that state, which the array does not contain, so they are not computed without being told how."""


_LINEAR = {np.sum, np.mean, np.copy, np.stack, np.vstack, np.hstack, np.column_stack, np.concatenate, np.reshape, np.ravel, np.transpose, np.real, np.imag}


def _kind(arrays):
    return SmallState if any(isinstance(x, SmallState) for x in arrays) else LinearState


def _marked(d, state=None):
    """Small displacements about a state (None: the unloaded shell; a linear solution; or a nonlinear path) with the mark that belongs to it."""
    return np.asarray(d).view(SmallState if hasattr(state, "load_factors") else LinearState)


def _linear(d, linear=None):
    """Whether the strains of `d` are the linear ones: as asked, or by default those of the analysis that `d` comes from."""
    if linear is None and isinstance(d, SmallState):
        raise ValueError("these are small displacements x about a state d of a nonlinear path, for example a mode there, and their strains and forces depend on that state: take the difference for a small number e, "
                         "(shell.resultants(d + e * x, uv)[0] - shell.resultants(d, uv)[0]) / e. linear=True gives those of x about the unloaded shape")
    return isinstance(d, LinearState) if linear is None else bool(linear)


def _flat(d):
    if hasattr(d, "d"):
        raise TypeError(f"displacements: give the attribute d of the result, not the {type(d).__name__} itself")
    if np.iscomplexobj(d):
        raise ValueError("displacements: these are complex amplitudes. Give the real and the imaginary part, d.real and d.imag, one after the other: the motion is d.real cos(w t) - d.imag sin(w t)")
    return [] if d is None else np.asarray(d, float).ravel()


def _exact(model, d):
    """Say that the energy of the exact strains is not that of a linear state, where it is not."""
    if not isinstance(d, LinearState) or not np.any(d):
        return
    from .checks import AccuracyWarning, _outside
    x = np.array(d)
    e = 1e-6 * max(np.ptp(s.patch.P.reshape(-1, 3), 0).max() for s in model.shells) / np.abs(x[:3 * model._first[-1]]).max(initial=1e-300)
    small, whole = 0.5 * (model.energy(e * x) + model.energy(-e * x)) / e**2, model.energy(x)
    if abs(whole - small) > 0.03 * small:
        warnings.warn(f"energy: these are displacements of a linear analysis, and at their size the terms of second order make the energy {whole / small:.3g} times that of the linear theory, d @ (model.calc_K0() @ d) / 2, which is half the work of the loads. "
                      "energy() always takes the exact strains", AccuracyWarning, stacklevel=_outside())


def _own(model, d):
    """The numbers of a vector of displacements that belongs to the model."""
    d = np.asarray(_flat(d), float)
    if len(d) != model.n:
        raise ValueError(f"displacements: {len(d)} values, the model has {model.n} unknowns. They belong to another mesh or structure; model.transfer(d, other) gives those of a divided or refined one")
    return d


_WORDS = {"solve": "static, buckling, frequencies, nonlinear", "run": "static, buckling, frequencies, nonlinear", "modal": "frequencies", "eigenfrequencies": "frequencies", "vibration": "frequencies, harmonic, random, transient",
          "add_load": "add_point_force, add_edge_force, add_surface_force, add_pressure, add_gravity", "add_force": "add_point_force, add_edge_force, add_surface_force", "simply_supported": "fix(where, 'xyz')", "pin": "fix(where, 'xyz')", "hinge": "fix(where, 'xyz')",
          "stress": "stresses, resultants", "moments": "resultants", "strength": "static().strength(criterion)", "linear_buckling": "buckling", "dynamic": "transient", "plot": "the results: static().scene('von_mises_top').render(), .show(), .save('name.vtu')", "eigenvalues": "buckling, frequencies", "eig": "buckling, frequencies", "modes": "buckling, frequencies", "reactions": "static().reactions", "support": "fix, clamp, symmetry", "add_moment": "add_edge_moment"}
TURNING = "moment", "turned", "turned edge"                     # loads that turn with the shell
FOLLOWING = "follower", "field follower", "piston", *TURNING                                # loads that depend on the displacements


def _force(f):
    """Three numbers of a force that turns with the shell."""
    if not np.any(f):
        raise ValueError("a force that turns with the shell must not be zero: it has no direction")
    for n, r in getattr(f, "rates", {}).items():
        if np.linalg.norm(np.cross(f, r)) > 1e-12 * np.linalg.norm(f) * np.linalg.norm(r):
            raise ValueError(f"a force that turns with the shell can change its size with {n!r}, but not its direction")
    return f


_building = [False]                                             # inside a recorded method, or while a model is built: calls belong to that and are not recorded


def _kept(x):
    """Copy of arrays and lists, which the user may change after the call."""
    if isinstance(x, np.ndarray):
        return x.copy()
    return type(x)(_kept(y) for y in x) if type(x) in (list, tuple, set) else x


def recorded(f):
    """Note calls that define supports, loads and joints, so that :meth:`Model.refined` can repeat them on another mesh.

    Parameters
    ----------
    f : callable
        Method of a model.

    Returns
    -------
    callable
        The method that also notes its call, with copies of the arrays and with the edges and faces in the place of the rules that choose them: a rule may give something else when it is asked again.
    """
    names = list(inspect.signature(f).parameters)[1:]

    @functools.wraps(f)
    def call(self, *args, **kwargs):
        if _building[0]:
            return f(self, *args, **kwargs)
        for x in (*args, *kwargs.values()):
            for y in (x if isinstance(x, (tuple, list)) else (x,)):
                self._same_design(getattr(y, "_design", None), f"{f.__name__}: a number")
        with unrecorded():
            r = f(self, *args, **kwargs)
        entry = f.__name__, tuple(self._chosen(f.__name__, k, _kept(x)) for k, x in zip(names, args)), {k: self._chosen(f.__name__, k, _kept(x)) for k, x in kwargs.items()}
        whole = self.__dict__.get("_whole")                     # the structure of this shell, if its loads were held: from then on the order of the calls matters
        if whole is None:
            self._log.append(entry)
        else:
            whole._log.append(("_on_shell", (self._member, *entry), {}))
        return r
    return call


@contextlib.contextmanager
def unrecorded():
    """Do not note the calls inside this block."""
    before, _building[0] = _building[0], True
    try:
        yield
    finally:
        _building[0] = before


def _reaches(link, x):
    """Whether the curve of a joint, given by its quadrature points, comes to the places x, shape (m, 3): the ends are closer to the first and last point than the points to each other."""
    X = link["X"].reshape(-1, 3)
    size = np.linalg.norm(np.diff(X, axis=0), axis=1).max(initial=0.0) if len(X) > 1 else np.inf
    return np.array([np.linalg.norm(X - y, axis=1).min() for y in x]) <= 1.01 * size


def _asked(shell):
    """Whether the user has called this shell itself, or a result of it. Structures and measures have checked their places, or take points of their own: thousands, of which some lie beyond the outline on purpose."""
    f, first = sys._getframe(1), None
    while f is not None and f.f_globals.get("__name__", "").startswith("structiga"):
        f, first = f.f_back, f
    owner = first.f_locals.get("self")
    return any(x is shell for x in (owner, getattr(owner, "shell", None), getattr(owner, "model", None)))


class Model(Fixed):
    """Equations of one or more patches. Not used directly: see :class:`Shell` and :class:`Structure`.

    Derived classes set `shells` (the shells, one or more), `_first` (the number of the first control point of each), `n` and the kernel `_k`.
    """

    def _transferred(self, source, shells):
        """Look at the normals of the shells that take a pressure; only a structure from CAD does."""

    def _same_design(self, at, what):
        """Whether numbers belong to the design of the model; only a structure from CAD knows, see there."""

    def __getattr__(self, name):                                # only for names that do not exist
        if not name.startswith("_"):
            names = [n for n in dir(type(self)) if not n.startswith("_")]
            near = _WORDS.get(name.lower()) or ", ".join(difflib.get_close_matches(name, names, 3, 0.7))
            raise AttributeError(f"{type(self).__name__} has no {name!r}" + (f": see {near}" if near else ""))
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _start(self, shells):
        self.shells, self._log = shells, []
        self._first = np.cumsum([0] + [s.patch.n for s in shells])
        self.n = m = 3 * int(self._first[-1])                   # the displacements of all shells, then the shear variables of those that have them
        self._shear = []
        for s in shells:
            self._shear.append(m if s.theory == "shear" else None)
            self.n += 2 * s.patch.n * (s.theory == "shear")
            m = self.n
        self._rows, self._values, self._vector, self._red, self._supports = [], [], np.zeros(self.n), None, []
        self._warm = {}                                         # temperatures that the tables of varying sections contain
        self._curves, self._links, self._contacts, self._K0, self._ext, self._transfers = [], [], [], None, None, []      # loads along curves; joints and supports by penalty, in the order of the kernel
        self._masses, self._beds = [], []                       # masses at points, elastic foundations
        self._other, self._swapped, self._fixed_force = {}, False, None                         # loads that stay constant, see hold_loads
        self._names = tuple(dict.fromkeys(n for s in shells for n in s.patch.names))

    def _chosen(self, method, key, x):
        return x

    # -- places
    def locate(self, X, shell=None):
        """Shells and parameters (u, v) of points in space.

        Parameters
        ----------
        X : array_like
            Points (x, y, z) on the undeformed reference surface, shape (m, 3) or (3,).
        shell : int, str or list, optional
            Number of the shell, several, or in a structure from CAD a tag of its faces, where the points are looked for. By default all shells.

        Returns
        -------
        tuple of numpy.ndarray
            Numbers of the shells, shape (m,), and parameters, shape (m, 2). At a point on a joint the first of the shells there.

        Raises
        ------
        ValueError
            If a point is farther from the surface than 1e-6 of the size of the model, or lies in a cutout. The message gives the closest point.

        Notes
        -----
        All functions that take a place (u, v) take a point (x, y, z) as well and call this one. In the derivatives by the design parameters of a patch or CAD shape a point (x, y, z) stays where it is in space while the surface moves, as in a
        model that is built again with the same numbers. If it is to move, its coordinates are a :class:`structiga.Value` or expressions of structCAD, as ``(0.8 * m["w"], 0.5, 0)``. On an edge it goes with the edge, and a corner is a corner.
        Parameters (u, v) stay, so that the point moves with the surface. Derivatives by control points always belong to fixed (u, v).

        Examples
        --------
        >>> import structiga as si
        >>> plate = si.Patch([[(0, 0, 0), (0, 1, 0)], [(2, 0, 0), (2, 1, 0)]], degree=1).refine(degree=3, elements=4)
        >>> shell = si.Shell(plate, si.isotropic(70e9, 0.3, 0.01))
        >>> print(shell.locate((0.5, 0.5, 0))[1].round(6))
        [[0.25 0.5 ]]
        """
        X, use = _place(X, 3), self._which(shell)
        size = max(float(np.linalg.norm(np.ptp(np.concatenate([s.patch.P.reshape(-1, 3) for s in self.shells]), 0))), 1e-300)
        n, uv = np.full(len(X), -1), np.zeros((len(X), 2))
        for i in use:
            P = self.shells[i].patch.P.reshape(-1, 3)           # the surface lies in the box of its control points
            k = np.flatnonzero((n < 0) & np.all((X >= P.min(0) - 1e-6 * size) & (X <= P.max(0) + 1e-6 * size), axis=1))
            if len(k):
                at, r = self.shells[i].patch._closest(X[k])
                on = (r <= 1e-6 * size) & self._material_at(i, at)
                n[k[on]], uv[k[on]] = i, at[on]
        if np.any(n < 0):
            x = X[[np.argmin(n)]]
            r, i, at = min((float(r[0]), i, at) for i in use for at, r in (self.shells[i].patch._closest(x),))
            y = ", ".join(f"{c:.6g}" for c in self.shells[i].patch.evaluate(at)[0])
            raise ValueError(f"no surface at {tuple(x[0].tolist())}: " + (f"the point lies in a cutout or beyond an edge of the shell {i}" if r <= 1e-6 * size else f"the closest point is ({y}) of the shell {i}, {r:.3g} away"))
        return n, uv

    def _material_at(self, i, uv):
        """Whether places (u, v) of a shell lie inside its outline."""
        inside = self.shells[i].__dict__.get("_inside")          # of a trimmed face of a CAD shape
        return np.ones(len(uv), bool) if inside is None else inside(uv)

    def _given(self, place):
        """Derivatives of the coordinates of a point in space, {name: (3,)}: those of a Value."""
        r = {}
        for k, x in enumerate(place):
            for n, v in _rates(x).items():
                r.setdefault(n, np.zeros(3))[k] += v
        return r

    def _rail(self, i, uv):
        """The line to which a place on the edge of a shell belongs: its tangent and the derivatives {name: (2,)} of its points in (u, v), or (None, derivatives) for a corner; None for a place inside."""
        P = self.shells[i].patch
        on = [min(x - U[0], U[-1] - x) < 1e-9 * (U[-1] - U[0]) for x, U in zip(uv, (P.U, P.V))]
        return None if not any(on) else (None if all(on) else np.array([0.0, 1.0] if on[0] else [1.0, 0.0]), {})

    def _drift(self, place, i, uv):
        """How the parameters (u, v), shape (2,), of a point change with the design: names, and derivatives of the shape (2, number). Parameters that are given stay. A point (x, y, z) stays where it is in space, as numbers are constants for the
        gradients, or moves as its coordinates say. On an edge it goes with the edge and keeps its place along it, and a corner is a corner."""
        P = self.shells[i].patch
        if not hasattr(place, "point") and np.size(place) != 3:
            return (), np.zeros((2, 0))
        given = {} if hasattr(place, "point") else self._given(np.ravel(np.asarray(place, object)))
        names = tuple(n for n in dict.fromkeys((*P.names, *given)) if n not in getattr(self, "_amplitudes", ()))         # an imperfection takes the points with it
        D = np.zeros((2, len(names)))
        if not names:
            return names, D
        R, X, rail = P.functions(np.reshape(uv, (1, 2))), P.P.reshape(-1, 3), self._rail(i, uv)
        r, x, A = R[0].toarray()[0], (R[0] @ X)[0], np.stack([(R[k] @ X)[0] for k in (1, 2)])
        for k, n in enumerate(names):
            v = np.array(given.get(n, np.zeros(3)))             # velocity of the point less that of the material
            if n in P.names:
                j = P.names.index(n)
                v -= r @ P.dP[j].reshape(-1, 3) + (r / P.w.ravel() * P.dw[j].ravel()) @ (X - x)
            if rail is None:
                D[:, k] = np.linalg.solve(A @ A.T, A @ v)
            else:
                c = rail[1].get(n, np.zeros(2))
                T = None if rail[0] is None else rail[0] @ A
                D[:, k] = c if T is None else c + rail[0] * (T @ (v - c @ A)) / (T @ T)
        D[np.abs(D) < 1e-13 * max(1.0, np.abs(D).max())] = 0
        return names, D

    def _slide(self, place, i, uv, e, d):
        """Derivatives of e . u at a point for fixed displacements d of the control points, since the point moves over the shell."""
        names, D = self._drift(place, i, uv)
        if not np.any(D):
            return {}
        R, u = self.shells[i].patch.functions(np.reshape(uv, (1, 2))), np.asarray(d)[self._places(i)][:3 * self.shells[i].patch.n].reshape(-1, 3)
        return dict(zip(names, (np.array([(R[k] @ u)[0] @ e for k in (1, 2)]) @ D).tolist()))

    def _others(self, X, n, shell=None):
        """Which of the points X, found on the shells n, lie on other shells as well: {shell: array of bool}."""
        r = {}
        for i in self._which(shell) if len(self._which(shell)) > 1 else ():
            P = self.shells[i].patch.P.reshape(-1, 3)
            tol = 1e-6 * np.linalg.norm(np.ptp(P, 0))
            on = (n != i) & np.all((X >= P.min(0) - tol) & (X <= P.max(0) + tol), axis=1)
            if np.any(on):
                k = np.flatnonzero(on)
                at, d = self.shells[i].patch._closest(X[k])
                on[k] = (d <= tol) & self._material_at(i, at)
                r[i] = on
        return r

    def _connected(self, X, n, shell=None):
        """Refuse points X, found on the shells n, at which other shells lie that are not joined there: they have other displacements."""
        for i, on in self._others(X, n, shell).items():
            for l in self._links:                               # most points: a joint of just these two
                if l["b"] is not None and i in (l["a"], l["b"]):
                    k = np.flatnonzero(on & (n == l["a"] + l["b"] - i))
                    if len(k):
                        on[k[_reaches(l, X[k])]] = False
            for k in np.flatnonzero(on):
                here = {int(n[k])}
                while True:                                     # through the joints at this place
                    more = {b for l in self._links if l["b"] is not None and here & {l["a"], l["b"]} and _reaches(l, X[[k]])[0] for b in (l["a"], l["b"])} - here
                    if not more:
                        break
                    here |= more
                if i not in here:
                    raise ValueError(f"the point {tuple(X[k].tolist())} belongs to the shells {sorted((int(n[k]), i))}, which are not joined there, so that each moves on its own: choose one with shell=, or join them, in structCAD with fragment")

    def _which(self, shell):
        """Numbers of the shells given by a number, a tag or a list of them; None for all."""
        if shell is None:
            return list(range(len(self.shells)))
        if isinstance(shell, (list, tuple, set, np.ndarray)):
            return list(dict.fromkeys(i for k in shell for i in self._which(k)))
        if isinstance(shell, str) or callable(shell):
            return self._tagged(shell)
        if int(shell) != shell or not 0 <= shell < len(self.shells):
            raise ValueError(f"shell {shell} does not exist: the numbers go from 0 to {len(self.shells) - 1}")
        return [int(shell)]

    def _tagged(self, tag):
        raise ValueError(f"shell {tag!r}: give its number, tags exist in structures from CAD shapes only")

    def _spot(self, place, shell=None, sided=True):
        """Parameters (m, 2) and the number of the shell of a place, given as parameters (u, v) or as points (x, y, z). sided: the result depends on the shell, so that a point on a joint needs its number."""
        a = _place(place)
        if a.shape[1] == 2:
            i = self._which(0 if shell is None else shell)
            if len(i) != 1:
                raise ValueError(f"{shell!r} means the shells {i}, and parameters (u, v) belong to one: give its number, or a point (x, y, z) in space")
            there = self._material_at(i[0], a) if self.shells[0] is not self or "_inside" in self.__dict__ and _asked(self) else True
            if not np.all(there):
                some = "" if len(a) == 1 else f" ({np.sum(~np.asarray(there))} of {len(a)} places)"
                warnings.warn(f"(u, v) = {tuple(a[np.argmin(there)].tolist())} lies in a cutout or beyond the outline of the shell {i[0]}{some}: values there have no meaning", stacklevel=3)
            return a, i[0]
        n, uv = self.locate(a, shell)
        if np.ptp(n) > 0:
            raise ValueError(f"the points lie on the shells {sorted(set(n.tolist()))}: ask for those of one shell at a time")
        if not sided:
            self._connected(a, n, shell)
        elif len(self._which(shell)) > 1:
            same = [i for i, on in self._others(a, n, shell).items() if on[0]] + [int(n[0])]
            if len(same) > 1:
                raise ValueError(f"the point {tuple(a[0].tolist())} belongs to the shells {sorted(same)}, whose values differ there: choose one with shell=")
        return uv, int(n[0])

    def _alone(self, use):
        i = self.__dict__.get("_member")
        if i is not None:
            raise ValueError(f"this is shell {i} of a structure, which would not see this: use its method " + use.format(i))

    def _start_outline(self):
        """Kernel with the points of the moving outlines, for the terms of the gradients that belong to them."""
        self._ko = None
        if any(s.outline is not None and len(s.outline[0]) for s in self.shells):
            self._ko = _core.Model()
            self._ko.keep = True
            for i, s in enumerate(self.shells):
                s._into(self._ko, True)
                s._fill(self._ko, i, True)

    def _places(self, i):
        """Places of the unknowns of the shell i in the vectors of the model."""
        a = np.arange(3 * self._first[i], 3 * self._first[i + 1])
        return a if self._shear[i] is None else np.r_[a, self._shear[i] + np.arange(2 * self.shells[i].patch.n)]

    def _load_list(self, outline=False):
        """Loads for the kernel, on request for that of the outlines."""
        r = [l for t in self._carried for l in t.loads(self, outline)]
        for i, s in enumerate(self.shells):
            for kind, where, par, u, v in s._loads:
                r.append(((i, "weight", where, par, u, v) if s._varies else (i, "surface", where, s.section.mass[0] * par, u, v)) if kind == "gravity" else (i, kind, where, par, u, v))
        return r + [(c.patch, kind, "curve", par, float(n), 0.0) for c, n, kind, par in self._curves]

    @property
    def _carried(self):
        """Loads that are transferred or given by functions of the place; a structure adds those of its shells."""
        return self._transfers

    def _nodal(self):
        """Forces given at the control points, and those transferred from other points."""
        return sum((t.force(self) for t in (*self._carried, *self._masses)), self._vector)

    def _state(self):
        """Numbers that change when a joint, a support, a load or a temperature is added: the joints depend on them."""
        both = lambda m, name: len(getattr(m, name)) + len(m._other.get(name, ()))              # the same whether the constant or the growing loads are in their places
        heat = lambda s: sorted((tuple(map(float, s._temperature)), tuple(map(float, s._other.get("_temperature", (0.0, 0.0)))))) if not s._varies else s._temperature
        return len(self._links), both(self, "_curves"), len(self._rows), both(self, "_transfers"), *(n for s in self.shells for n in (len(s._rows), both(s, "_loads"), len(s._transfers) + len(s._other.get("_transfers", ())), len(s._beds), str(heat(s))))

    def _constraints(self):
        """Rows and values of all constraints, first those of the model, then those of its shells and then the extensions of trimmed shells."""
        rows, values = list(self._rows), list(self._values)
        for i, s in enumerate(self.shells):
            if s is not self:
                a = self._places(i)
                for C, c in zip(s._rows, s._values):
                    rows.append(sp.csr_matrix((C.data, a[C.indices], C.indptr), shape=(C.shape[0], self.n)))
                    values.append(c)
        for i, e in self._extensions(rows):
            a, C = self._places(i), e.matrix
            rows.append(sp.csr_matrix((C.data, a[C.indices], C.indptr), shape=(C.shape[0], self.n)))
            values.append(np.zeros(C.shape[0]))
        return rows, values

    def _extensions(self, rows=None):
        """Extensions of the inner functions of trimmed shells: pairs (shell, Extension)."""
        if not any(s.trimmed for s in self.shells):
            return []
        key = len(self._links), len(self._rows) + sum(len(s._rows) for s in self.shells if s is not self)
        if self._ext is None or self._ext[0] != key:
            if rows is None:                                    # the constraints without the extensions are collected there
                self._constraints()
                return self._ext[1]
            held, reached = np.zeros(self.n, bool), self.calc_K0().diagonal() > 0
            for C in rows:
                held[C.indices] = True
            r = [(i, Extension(s, reached[self._places(i)], held[self._places(i)])) for i, s in enumerate(self.shells) if s.trimmed]
            self._ext = key, [(i, e) for i, e in r if e.matrix.shape[0]]
        return self._ext[1]

    @property
    def geometric_supports(self):
        """Supports whose coefficients depend on the geometry, so that gradients are refused.

        Returns
        -------
        list of str
            Names of the supports.
        """
        return self._supports

    # -- matrices
    def _csr(self, t):
        return sp.csr_matrix(t, shape=(self.n, self.n))

    def calc_fint(self, d):
        """Internal force, the gradient of the strain energy.

        Parameters
        ----------
        d : array_like
            Unknowns of the model, shape (n,): the displacements of the control points and, with transverse shear, the shear variables.

        Returns
        -------
        numpy.ndarray
            Shape (n,).
        """
        f = self._k.fint(_flat(d))
        if self._bedded:
            f = f + self._soil() @ np.asarray(_flat(d))
        if self._contacts:
            f = np.array(f)
            for c in self._contacts:
                c.points.add_force(_flat(d), f)
        return f

    @contextlib.contextmanager
    def _without_contacts(self):
        """Tangents without the springs of the contacts, for :mod:`structiga.condensed`; the forces stay complete."""
        self._bare = True
        try:
            yield
        finally:
            self._bare = False

    def _with_contacts(self, K, d):
        for c in () if self.__dict__.get("_bare") else self._contacts:
            K = K + c.points.stiffness(_flat(d), self.n)
        return K

    def calc_KT(self, d):
        """Tangent stiffness, the complete second derivative of the strain energy.

        Parameters
        ----------
        d : array_like
            Displacements, shape (n,).

        Returns
        -------
        scipy.sparse.csr_matrix
            Symmetric matrix, shape (n, n), without supports.
        """
        return self._with_contacts(self._tangent(_flat(d)), d)

    def _tangent(self, d, before=()):
        """Tangent stiffness of the strains and the foundations, without contacts. before: displacements from which the stresses are extrapolated, see the mixed iteration."""
        K = self._csr(self._k.tangent(d, [] if before is None else before))
        return K + self._soil() if self._bedded else K

    # -- elastic foundation
    def _all_beds(self):
        return [(i, b) for i, s in enumerate(self.shells) for b in s._beds]

    @property
    def _bedded(self):
        return any(s._beds for s in self.shells)

    def _soil(self):
        """Stiffness of all foundations."""
        beds = self._all_beds()
        key = [id(b) for _, b in beds]
        if self.__dict__.get("_ground", (None,))[0] != key:
            self._ground = key, sum((b.matrix(self, i) for i, b in beds), sp.csr_matrix((self.n, self.n))), beds
        return self._ground[1]

    def foundation_results(self, d):
        """Forces of the elastic foundations.

        Parameters
        ----------
        d : array_like
            Solution, or a mode, shape (n,).

        Returns
        -------
        list of dict
            One for every call of :meth:`structiga.Shell.add_foundation` and shell: the number of the ``shell``; at its quadrature points the places ``uv`` and ``x``, the ``normal`` of the undeformed surface, the ``pressure`` on the shell along
            the normal, the ``shear`` along the surface, their sum ``traction`` (force per area, shape (m, 3)) and the ``area`` that belongs to the point; and the resultants ``force``, ``moment`` about the origin (on the undeformed
            places), and the ``energy``.

        See Also
        --------
        structiga.Shell.add_foundation : An example.
        """
        d = _own(self, d)
        return [b.results(self, i, d) for i, b in self._all_beds()]

    def calc_K0(self):
        """Linear stiffness, the tangent of the undeformed model.

        Returns
        -------
        scipy.sparse.csr_matrix
            Symmetric matrix, shape (n, n), without supports.
        """
        if not any(s.trimmed for s in self.shells):
            return self._tangent([])
        self._k                                                 # a structure brings its joints up to date here
        if self._K0 is None or self._K0[0] != self._state():            # the scales of the unknowns need it as well
            self._K0 = self._state(), self._tangent([])
        return self._K0[1].copy()

    def calc_KG(self, d, displacements=True):
        r"""Geometric stiffness for the linear prebuckling displacements `d`.

        Parameters
        ----------
        d : array_like
            Displacements of the linear solution, shape (n,).
        displacements : bool, optional
            Include the effect of the displacements themselves, True by default. False: only that of the stresses.

        Returns
        -------
        scipy.sparse.csr_matrix
            Symmetric matrix, linear in `d`.

        Notes
        -----
        :math:`K_G(d) = \frac{d}{dt} K_T(t d)` at :math:`t = 0`. It contains the effect of the stresses, :math:`\sum \sigma(d)\, e''`, and that of the prebuckling displacements,
        :math:`\sum E(d)' C e' + e'^T C E(d)` with the change :math:`E` of the first derivatives :math:`e'` of the strains. The second
        is only the linear part of an effect whose quadratic part is as large where the shell bends before it buckles, see :class:`structiga.analyses.Buckling`. For plates loaded in their plane it is of the order of the
        prebuckling strain.
        """
        return self._csr(self._k.geometric(_flat(d), not displacements))

    def calc_M(self, rotary=None, d=None):
        r"""Consistent mass matrix.

        Parameters
        ----------
        rotary : bool, optional
            Include the first and second moments of the density over the thickness. By default only in shells with transverse shear.
        d : array_like, optional
            Displacements of the state about which the shell vibrates, shape (n,). By default the undeformed shell. They matter for rotary inertia only.

        Returns
        -------
        scipy.sparse.csr_matrix
            Symmetric matrix, shape (n, n).

        Notes
        -----
        A point at the distance :math:`z` from the mid-surface has the velocity :math:`\dot x + z\, \dot a_3`, so the kinetic energy per area is
        :math:`(I_0\, \dot x^2 + 2 I_1\, \dot x \cdot \dot a_3 + I_2\, \dot a_3^2)/2`, here for small vibrations. With
        transverse shear the director, with its strains, takes the place of :math:`a_3`. Without rotary inertia the shear variables have no mass, so that there are fewer frequencies than
        unknowns.
        """
        return sum((m.matrix(self) for m in self._masses), self._csr(self._k.mass(self._inertia(rotary), _flat(d))))

    def _inertia(self, rotary):
        return np.concatenate([f if s._varies else s.section.mass * f for s, f in zip(self.shells, self._moments(rotary))])

    def _moments(self, rotary):
        return [np.array([1.0, 1, 1]) if (s.theory == "shear" if rotary is None else rotary) else np.array([1.0, 0, 0]) for s in self.shells]

    def mass(self):
        """Mass of the model.

        Returns
        -------
        float
            Mass per area of the sections times the areas, and the masses at points.
        """
        return float(sum(m.m for m in self._masses)) + float(np.sum(self._k.load([(i, "weight", "surface", [1.0, 0.0, 0.0], 0.0, 0.0) if s._varies else (i, "surface", "surface", [s.section.mass[0], 0.0, 0.0], 0.0, 0.0) for i, s in enumerate(self.shells)], [])))

    def fiber_curvature_gradient(self, ply=0, uv=None, shell=None, how="pnorm", parameter=None, kind="curvature"):
        """Largest curvature of the fibre paths of a ply, as a smooth maximum, and its derivatives.

        Parameters
        ----------
        ply : int, optional
            Number of the ply. 0 by default.
        uv : array_like, optional
            Points, shape (m, 2). By default all quadrature points.
        shell : int, optional
            Number of the shell of a structure. By default all shells.
        how, parameter : optional
            As in :meth:`structiga.analyses.Static.measure_gradient`.
        kind : str, optional
            ``"curvature"`` or ``"divergence"``, see :func:`structiga.measures.fiber_curvature`.

        Returns
        -------
        structiga.gradients.ShapeGradient or StructureGradient
            With the smooth maximum in ``value`` and the derivatives with respect to the control values in ``fields``. For one point the value is the signed curvature itself.

        Raises
        ------
        ValueError
            As in :meth:`structiga.analyses.Static.measure_gradient`.

        See Also
        --------
        structiga.measures.fiber_curvature : The formulas.
        """
        from .analyses import _measure
        from .measures import fiber_curvature
        g = _measure(self, fiber_curvature(ply, kind), np.zeros(self.n), uv, shell, how, parameter, True)
        g.d = None
        return g

    # -- external forces
    @property
    def follower(self):
        """Whether loads depend on the displacements.

        Returns
        -------
        bool
            True with a follower pressure, a flow, forces or moments that turn with the shell, or a temperature.
        """
        return self._heated() or any(l[1] in FOLLOWING for l in self._load_list())

    def _heated(self):
        """Whether there is a temperature; its resultants are handed to the kernel."""
        hot = any(s._hot for s in self.shells)
        if hot:
            for i, s in enumerate(self.shells):
                for n, k in enumerate((self._k, self._ko) if self._ko else (self._k,)):
                    if not s._varies:
                        k.heat(i, s.section.turn.T @ s._heat()[0])
                    elif self._warm.get((n, i)) != tuple(map(float, s._temperature)):
                        s._fill(k, i, bool(n))
                        self._warm[n, i] = tuple(map(float, s._temperature))
        return hot

    def calc_fext(self, d=None, v=None):
        """External force of all loads.

        Parameters
        ----------
        d : array_like, optional
            Displacements, for loads that follow the shell. Zero by default.
        v : array_like, optional
            Velocities, for the pressure of a flow, see :meth:`structiga.Shell.add_flow`. Zero by default.

        Returns
        -------
        numpy.ndarray
            Shape (n,).
        """
        f = self._nodal() + self._k.load(self._load_list(), _flat(d), _flat(v))
        if self._heated():
            f = f + self._k.fint(np.zeros(self.n) if d is None else _flat(d), True)
        return f + self._k.prescribed() if not self._swapped and any(np.any(l["value"]) for l in self._links) else f

    def calc_KL(self, d=None, v=None):
        """Load stiffness, the derivative of :meth:`calc_fext` with respect to the displacements.

        Parameters
        ----------
        d : array_like, optional
            Displacements. Zero by default.
        v : array_like, optional
            Velocities, for the pressure of a flow. Zero by default.

        Returns
        -------
        scipy.sparse.csr_matrix
            Shape (n, n), not symmetric in general; to be subtracted from the tangent stiffness.
        """
        follow = [l for l in self._load_list() if l[1] in FOLLOWING]
        K = self._csr(self._k.load_tangent(follow, _flat(d), _flat(v))) if follow else sp.csr_matrix((self.n, self.n))
        return K + self._csr(self._k.tangent(_flat(d), [], True)) if self._heated() else K

    def calc_CL(self, d=None):
        """Load damping, the derivative of :meth:`calc_fext` with respect to the velocities.

        Parameters
        ----------
        d : array_like, optional
            Displacements. Zero by default.

        Returns
        -------
        scipy.sparse.csr_matrix
            Symmetric matrix, shape (n, n), zero without a flow. A flow takes energy from a vibration: the matrix is negative semidefinite.
        """
        flow = [l for l in self._load_list() if l[1] == "piston"]
        return self._csr(self._k.load_rate(flow, _flat(d))) if flow else sp.csr_matrix((self.n, self.n))

    def without_loads(self):
        """The same model without its loads: the start of another load case.

        Returns
        -------
        Shell or Structure
            New model with the same geometry, sections, supports and joints. Loads that are added to it act on it alone. The analyses in time and frequency take pairs of such a model and a function of the time or of the
            frequency.

        Raises
        ------
        ValueError
            If the model has contacts, or prescribed displacements.

        Examples
        --------
        ``gust = panel.without_loads()``, then ``gust.add_pressure(1000.0)`` and ``panel.transient(times, loads=[(gust, lambda t: np.sin(20 * t))])``.
        """
        from .imperfect import _moved
        if any(np.any(l["value"]) for l in self._links) or any(np.any(v) for v in self._constraints()[1]):
            raise ValueError("the model has prescribed displacements, which are no loads that could be left out")
        contacts, self._contacts = self._contacts, []
        try:
            new = _moved(self, None, {})
        finally:
            self._contacts = contacts
        stays = lambda n: n != "_hold" and (not n.startswith("add_") or n in ("add_support", "add_joint", "add_spring", "add_mass", "add_foundation"))
        loads = lambda log: [e for e in log if stays(e[1][1] if e[0] == "_on_shell" else e[0])]
        for m in {id(x): x for x in (new, *new.shells)}.values():
            m._log = loads(m._log)
            m._transfers, m._curves, m._vector, m._temperature, m._warm = [], [], np.zeros(m.n), [0.0, 0.0], {}
            m._loads, m._other, m._fixed_force = [], {}, None
        for i, s in enumerate(new.shells):
            if s._varies:                                       # their tables contain the temperature
                for n, k in enumerate((new._k, new._ko) if new._ko else (new._k,)):
                    s._fill(k, i, bool(n))
        return new

    # -- loads that stay constant
    def hold_loads(self):
        r"""Keep the loads that the model has now constant: only those that are added afterwards grow with the load factor.

        Raises
        ------
        ValueError
            If there is no load yet, displacements are prescribed already, or the model has contacts with sliding or with bodies that move.

        See Also
        --------
        structiga.analyses.Buckling, structiga.analyses.Nonlinear : What the analyses do with them.

        Notes
        -----
        With the constant loads :math:`f_0` and the growing loads :math:`f_1` the load is :math:`f_0 + \lambda f_1` in all analyses that know a load factor:

        - ``static`` has both, that is :math:`\lambda = 1`;
        - ``buckling`` finds :math:`(K + K_G(f_0) + \lambda K_G(f_1))\, \phi = 0`; a factor below zero belongs to the reversed growing load. If the constant loads buckle the shell alone, it is refused;
        - ``flutter`` has the factor on the growing loads as well;
        - ``nonlinear`` brings on the constant loads first. The first state of the path is theirs, with the load factor 0. Limit points, branches, first failure and all gradients follow;
        - ``frequencies(state=...)`` is about a state with both. For the constant loads alone call it before others are added, or take the state 0 of a path.

        The method can be called again, and then holds the loads that were added in between as well. All kinds of loads can be held, also temperatures and loads that follow the shell. Prescribed displacements always grow. The gradients contain the
        numbers of the constant loads like all others. Analyses in time take the loads as cases: there :meth:`constant_loads` is the case with the factor 1.

        Examples
        --------
        The axial load at which a long strip on two supports buckles under a constant tension of 40 % of its own buckling load:

        >>> import numpy as np, structiga as si
        >>> strip = si.Shell(si.Patch([[(0, 0, 0), (0, 0.1, 0)], [(1, 0, 0), (1, 0.1, 0)]], degree=1).refine(3, (8, 1)), si.isotropic(70e9, 0.0, 0.01))
        >>> strip.fix("u0")
        >>> strip.fix("u1", "yz")
        >>> critical = np.pi**2 * 70e9 * 0.01**3 / 12                        # per width
        >>> strip.add_edge_force("u1", (0.4 * critical, 0, 0))
        >>> strip.hold_loads()
        >>> strip.add_edge_force("u1", (-critical, 0, 0))
        >>> print(strip.buckling(1).values.round(3))
        [1.4]
        """
        if any(np.any(v) for v in self._constraints()[1]) or any(np.any(l["value"]) for l in self._links):
            raise ValueError("hold_loads: displacements are prescribed, and these always grow with the load factor: prescribe them after the call")
        self._no_way("hold_loads")
        self._alone("hold_loads()")
        if not np.any(self.calc_fext()) and not self._load_list() and not self._heated():
            raise ValueError("hold_loads: there are no loads yet. First add the loads that stay constant, then call hold_loads(), then add those that grow")
        self._hold()
        self._log.append(("_hold", (), {}))

    def _no_way(self, what):
        if any(c.body is None or c.body.moves for c in self._slides()):
            raise ValueError(f"{what}: not possible with a contact that slides between shells or with a body that moves with the load factor. Use quasistatic(), where every load has its own function of the time")

    def _hold(self):
        """The work of :meth:`hold_loads`, also when the calls are repeated on another mesh. Calls on a shell of a structure are noted by the structure from here on, in their order."""
        for m in {id(m): m for m in (*self.shells, self)}.values():
            m._put_aside()
            if m is not self:
                m.__dict__["_whole"] = self

    def _put_aside(self):
        old = self._other or dict(_transfers=[], _curves=[], _vector=0.0, **(dict(_loads=[], _temperature=[0.0, 0.0]) if hasattr(self, "_temperature") else {}))
        add = lambda a, b: [x + y for x, y in zip(a, b)] if any(isinstance(x, float) for x in (*a, *b)) else a + b
        self._other = {n: add(x, getattr(self, n)) if isinstance(x, list) else x + getattr(self, n) for n, x in old.items()}
        self._transfers, self._curves, self._vector, self._fixed_force = [], [], np.zeros(self.n), None
        if "_loads" in old:
            self._loads, self._temperature = [], [0.0, 0.0]

    def _on_shell(self, i, name, args, kwargs):
        """A call that was made on the shell i after loads were held, repeated."""
        from .refinement import _replay
        _replay(self.shells[i], [(name, args, kwargs)])

    def _constant_only(self):
        """Drop the growing loads and let the constant ones take their place."""
        for m in {id(m): m for m in (*self.shells, self)}.values():
            for n, x in m._other.items():
                setattr(m, n, x)
            m._other, m._fixed_force = {}, None

    def _all_of(self, name):
        """Growing and constant loads of one kind of this object."""
        return [*getattr(self, name), *self._other.get(name, ())]

    @property
    def _holds(self):
        """Whether there are constant loads; not inside of :meth:`_constant`."""
        return not self._swapped and any(m._other for m in (self, *self.shells))

    @contextlib.contextmanager
    def _constant(self):
        """Inside this block the constant loads are the only ones, in the places of those that grow."""
        def swap():
            for m in {id(m): m for m in (self, *self.shells)}.values():
                for n in m._other:
                    mine = getattr(m, n)
                    setattr(m, n, m._other[n])
                    m._other[n] = mine
            self._swapped = not self._swapped
        swap()
        try:
            yield self
        finally:
            swap()

    def _dead_and_held(self):
        if self._fixed_force is None:
            with self._constant():
                self._fixed_force = np.array(self.calc_fext()), self.follower
        return self._fixed_force

    def _held_force(self, d=None):
        """The constant loads."""
        if not self._holds:
            return 0.0
        f, follows = self._dead_and_held()
        if not follows or d is None:
            return f
        with self._constant():
            return np.array(self.calc_fext(d))

    def _held_tangent(self, d=None):
        """Their load stiffness, or None."""
        if not self._holds or not self._dead_and_held()[1]:
            return None
        with self._constant():
            return self.calc_KL(d)

    def _inner_force(self, d):
        """Internal force less the constant loads: what the growing loads have to balance."""
        f = self.calc_fint(d)
        return f - self._held_force(_flat(d)) if self._holds else f

    def _inner_tangent(self, d, before=None):
        """Derivative of :meth:`_inner_force`, with the contacts. before: as in _tangent."""
        K, L = self._with_contacts(self._tangent(_flat(d), before), d), self._held_tangent(_flat(d))
        return K if L is None else K - L

    @property
    def _turns(self):
        """Whether any load, constant or growing, depends on the displacements."""
        return self.follower or self._holds and self._dead_and_held()[1]

    @contextlib.contextmanager
    def _warmed(self, load):
        """Inside this block the temperatures are those at a load factor, with the constant ones. Gives the factor by which they still have to be multiplied."""
        warm = [s for s in self.shells if any(s._other.get("_temperature", ()))] if not self._swapped else []
        if not warm:
            yield load
            return
        before = [s._temperature for s in self.shells]
        try:
            for s in self.shells:
                s._temperature = [float(load) * t + c for t, c in zip(s._temperature, s._other.get("_temperature", (0.0, 0.0)))]
            yield 1.0
        finally:
            for s, t in zip(self.shells, before):
                s._temperature = t

    def constant_loads(self):
        """The same model with the constant loads alone, as a load case for the analyses in time.

        Returns
        -------
        Shell or Structure
            New model, whose loads are those held by :meth:`hold_loads`. None of its loads is constant in the sense of that method.

        Raises
        ------
        ValueError
            If no loads were held.

        Examples
        --------
        ``panel.transient(times, loads=[(panel.constant_loads(), 1.0), (panel, lambda t: np.sin(20 * t))])``: the constant loads act from the start.
        """
        from .imperfect import _moved
        if not self._holds:
            raise ValueError("constant_loads: no loads were held, see hold_loads()")
        self._no_way("constant_loads")
        new = _moved(self, None, {})
        new._constant_only()
        new._from_held = True
        new._log.append(("_constant_only", (), {}))
        return new

    @recorded
    def add_transfer(self, source, values, shells=None):
        """Load given at other points or on another mesh: measured pressures, or pressures and forces of another program.

        Parameters
        ----------
        source : structiga.transfer.PressurePoints, structiga.transfer.PressureMesh or structiga.transfer.ForcePoints
            Where the values are given.
        values : array_like
            Pressures or forces, in the order of the source.
        shells : int or list of int, optional
            Numbers of the shells that carry the load. By default all.

        Raises
        ------
        ValueError
            If the values do not fit the source, or a point is too far from the shells.

        See Also
        --------
        structiga.transfer : How the load is transferred, and what is kept.
        """
        use = list(range(len(self.shells))) if shells is None else [int(i) for i in np.atleast_1d(shells)]
        if not use or min(use) < 0 or max(use) >= len(self.shells):
            raise ValueError(f"shells {shells}: the model has {len(self.shells)}")
        _plain(values, "a transferred load", "; structiga.transfer.d_values gives the derivatives by all of them")
        self._alone("add_transfer(source, values, shells={})")
        self._transferred(source, use)
        self._transfers.append(source._bind(self, use, values))

    # -- at points
    def _bearer(self, place, shell):
        """The shell that takes a spring or a mass at a joint, whatever the order of the shells: the one to which the others are joined, of two the one that is stiffest in bending, of equal ones that with the smallest elements.

        The forces of a joint come from a side without other loads on the line, see joints._flux. The shell to which several are joined is never that side, and the best one of two is the softer one with the larger
        elements. A spring there would leave the joint to its penalty alone, whose error of about 1e-3 does not vanish with the elements."""
        from .joints import _stiffest
        a = _place(place)
        if a.shape != (1, 3) or len(self._which(shell)) < 2:
            return shell
        n = self.locate(a, shell)[0]
        same = sorted({int(n[0])} | {i for i, on in self._others(a, n, shell).items() if on[0]})
        if len(same) < 2:
            return shell
        self._connected(a, n, shell)                            # shells that are not joined there have other displacements
        here = [l for l in self._links if l["b"] is not None and l["a"] in same and l["b"] in same and _reaches(l, a)[0]]
        joins = {i: sum(i in (l["a"], l["b"]) for l in here) for i in same}
        same = [i for i in same if joins[i] == max(joins.values())]
        return _stiffest(self.shells, {i: self.locate(a, i)[1][0] for i in same})

    def _seat(self, place, shell):
        """A place as a Curve of one point."""
        from .joints import Curve
        uv, i = self._spot(place, self._bearer(place, shell), sided=False)
        if len(uv) != 1:
            raise ValueError(f"one place is needed, not {len(uv)}: call this for each")
        names, D = self._drift(place, i, uv[0])
        return Curve(i, uv, names=names, d_uv=D[None])

    @recorded
    def add_spring(self, place, stiffness, directions="xyz", shell=None):
        r"""Spring between a point of the shell and the ground.

        Parameters
        ----------
        place : array_like
            Point (x, y, z) or parameters (u, v), or in a structure from CAD a vertex. When the design changes, (x, y, z) stay in space and (u, v) on the surface, see :meth:`~structiga.Shell.locate`.
        stiffness : float or Value
            Force per displacement.
        directions : str or array_like, optional
            Any of the letters x, y, z, all by default: a spring along each. Or a vector: one spring along it.
        shell : int or str, optional
            Number of the shell or tag of its faces, needed with (u, v) in a structure.

        Raises
        ------
        ValueError
            If the stiffness is not positive, or there is no surface at the place.

        See Also
        --------
        structiga.Structure.add_support : A rigid support at points or along a curve.

        Notes
        -----
        The force is :math:`-k\, Q u` with the projector :math:`Q` on the directions, for displacements of any size. It is a part of the stiffness in all analyses. It has no damping: the factor b of the stiffness and the loss factor of the vibrations belong to the material. The spring counts as a support, so that a plate on springs alone needs no other. A spring at a point
        dents a shell with transverse shear without a limit under refinement, like a force at a point.

        Examples
        --------
        >>> import structiga as si
        >>> strip = si.Shell(si.Patch([[(0, 0, 0), (0, 0.1, 0)], [(1, 0, 0), (1, 0.1, 0)]], degree=1).refine(3, (6, 1)), si.isotropic(70e9, 0.0, 0.01, 2700))
        >>> strip.clamp("u0")
        >>> strip.add_spring((1, 0.05, 0), si.Value(1e4, {"k": 1}), "z")
        >>> strip.add_point_force((1, 0.5), (0, 0, 10))
        >>> print(strip.displacement(strip.static().d, (1, 0.5))[0, 2].round(7))     # F / (k + 3 EI / L^3)
        0.0008511
        """
        from .patch import _number
        from .placed import Law
        from .structure import _projector
        k = _number(stiffness, "stiffness of the spring")
        if not 0 < k < np.inf:
            raise ValueError(f"stiffness {k} of the spring: it must be positive")
        self._alone("add_spring(place, stiffness, shell={})")
        Q, c, j, no = _projector(directions), self._seat(place, shell), len(self._links), np.zeros((0, 2), np.int32)
        if not np.any(Q):
            raise ValueError("a spring needs a direction: letters x, y, z or a vector")
        kernel = self.__dict__["_core"] if "_core" in self.__dict__ else self._k
        kernel.join(c.patch, c.patch, c.uv, c.uv, c.tangents, c.tangents, c.weights, 1.0, 0.0, no, no, [0.0, 0.0], Q.ravel(), True, True, np.zeros(3), False, np.ones((1, 2)))
        self._links.append(dict(joint=None, side=0, X=self.shells[c.patch].patch.evaluate(c.uv), a=c.patch, b=None, uv=c.uv[None], tangents=c.tangents, Q=Q, rotation=False, arms=np.zeros(2), names=c.names, D=c._support(), value=np.zeros(3), single=True, plane=False, outer=None,
                                tangents_of=c.tangents[None], weights=c.weights, elements=None, laws=[Law(k)] * 2, spring=True))
        for side in (0, 1):
            kernel.joint_law(j, side, self._links[j]["laws"][0]._means().ravel())
        self._names = tuple(dict.fromkeys(self._names + c.names))

    @recorded
    def add_mass(self, place, mass, shell=None):
        """Mass at a point of the shell, as that of a part that is carried.

        Parameters
        ----------
        place : array_like
            Point (x, y, z) or parameters (u, v), or in a structure from CAD a vertex. When the design changes, (x, y, z) stay in space and (u, v) on the surface, see :meth:`~structiga.Shell.locate`.
        mass : float or Value
            The mass. It has no rotary inertia.
        shell : int or str, optional
            Number of the shell or tag of its faces, needed with (u, v) in a structure.

        Raises
        ------
        ValueError
            If the mass is not positive, or there is no surface at the place.

        Notes
        -----
        It is a part of the mass matrix in all analyses, of :meth:`mass`, and of the weight from ``add_gravity``.

        Examples
        --------
        >>> import structiga as si
        >>> strip = si.Shell(si.Patch([[(0, 0, 0), (0, 0.1, 0)], [(1, 0, 0), (1, 0.1, 0)]], degree=1).refine(3, (6, 1)), si.isotropic(70e9, 0.0, 0.01, 1.0))
        >>> strip.clamp("u0")
        >>> strip.add_mass((1, 0.05, 0), 2.0)
        >>> print(strip.frequencies(1).values.round(2), (3 * 70e9 * 0.1 * 0.01**3 / 12 / 2)**0.5)     # sqrt(3 EI / (m L^3)), of a strip without mass
        [29.58] 29.58039891549808
        """
        from .patch import _number
        from .placed import PointMass
        m = _number(mass, "mass")
        if not 0 < m < np.inf:
            raise ValueError(f"mass {m}: it must be positive")
        self._alone("add_mass(place, mass, shell={})")
        c = self._seat(place, shell)
        self._masses.append(PointMass(c, m))
        self._fixed_force = None
        self._names = tuple(dict.fromkeys(self._names + c.names))

    # -- constraints
    @recorded
    def constrain(self, C, values=None):
        r"""Impose linear constraints :math:`C d = \lambda c`.

        Parameters
        ----------
        C : array_like or scipy.sparse.spmatrix
            Coefficients, shape (m, n).
        values : array_like, optional
            Right-hand sides at the load factor 1, shape (m,). Zero by default.

        Raises
        ------
        ValueError
            If the shapes do not fit.
        """
        _plain(values, "the right-hand side of the constraints")
        C = sp.csr_matrix(C)
        v = np.zeros(C.shape[0]) if values is None else np.asarray(values, float).ravel()
        if C.shape[1] != self.n or len(v) != C.shape[0]:
            raise ValueError(f"constraints of shape {C.shape} with {len(v)} values: {self.n} columns and one value per row are needed")
        self._rows.append(C)
        self._values.append(v)

    @property
    def reduction(self):
        r"""Free displacements: :math:`d = Z q + \lambda d_0`.

        Returns
        -------
        tuple
            Sparse matrix `Z` and vector `d0`.

        Notes
        -----
        In a trimmed patch the functions that do not reach the shell are taken out, and the others are scaled, see :func:`structiga.supports.condition`. The scaling changes the
        numbers `q` but not the displacements that they can describe.
        """
        rows, values = self._constraints()
        key = len(rows), len(self._links)
        if self._red is None or self._red[0] != key:
            r = reduce(sp.vstack(rows), np.concatenate(values), self.n) if rows else (sp.identity(self.n, format="csr"), np.zeros(self.n))
            if any(s.trimmed for s in self.shells):
                r = (condition(self.calc_K0(), r[0]), r[1])
            self._red = (key,) + r
        return self._red[1:] if not self._swapped else (self._red[1], 0 * self._red[2])         # prescribed displacements belong to the growing loads

    def _link_state(self, i, d, warm, load):
        """Kernel's state of a link. For displacements of a linear analysis without the terms of second order: the state is computed for +-e times all, where those of even order cancel and the others vanish: e makes the largest displacement a small part, LINEAR, of the size of the shells, whatever the size of the load."""
        x, parts, e = _own(self, d), [], 1.0
        if _linear(d) and np.any(x):
            e = LINEAR * _size([s.patch for s in self.shells]) / np.abs(x[:3 * self._first[-1]]).max(initial=1e-300)
        for e in (e, -e) if _linear(d) else (1.0,):
            if warm is not None:
                self._k.warm = e * warm
            parts.append([np.asarray(y) for y in self._k.joint(i, e * x, e * load)])
        if warm is not None:
            self._k.warm = warm
        if len(parts) == 1:
            return parts[0]
        a, b = parts
        return [a[0], *((q - p) / (2 * e) for p, q in zip(a[1:5], b[1:5])), (a[5] + b[5]) / (2 * e**2), a[6]]      # e is the last, negative one

    def support_results(self, d, load_factor=1.0):
        """Forces of the supports made by :meth:`structiga.Structure.add_support`, and of the springs among them.

        Parameters
        ----------
        d : array_like
            Solution, shape (n,).
        load_factor : float, optional
            Factor of the prescribed displacements, 1 by default.

        Returns
        -------
        list of dict
            For every support and every direction of a spring, in the order of the calls: ``x`` (reference position), ``slip`` (displacement less the prescribed one, in the directions that are held), ``angle``, ``force`` (on the shell, per length or at a point),
            ``moment``, ``energy`` (per length) and ``length``, one row per point.
        """
        return self._support_states(d, load_factor)

    def _support_states(self, d, load_factor, only=None):
        """As :meth:`support_results`. only: a rule for the supports that are wanted, None for the others."""
        r = []
        for i, l in enumerate(self._links):
            if l["b"] is None and only is not None and not only(l):
                r.append(None)
            elif l["b"] is None:
                x, jump, angle, force, moment, energy, length = self._link_state(i, d, None, float(load_factor))
                r.append(dict(x=x.reshape(-1, 3), slip=jump.reshape(-1, 3), angle=angle, force=-force.reshape(-1, 3), moment=-moment, energy=energy, length=length))
        return r

    def _support_force(self, r, d, load, where, about, moved):
        """Force and moment of the supports: r, the forces that hold control points; moved: take the places in the deformed state."""
        about, F, M = np.asarray(about, float).ravel(), np.zeros(3), np.zeros(3)
        if about.shape != (3,):
            raise ValueError(f"about={about.tolist()}: a point (x, y, z) is needed")

        def chosen(X):
            if where is None:
                return np.ones(len(X), bool)
            if not callable(where):
                raise TypeError(f"where={where!r}: a rule for places is needed, as lambda x: x[:, 0] < 0.5")
            on = np.asarray(where(X))
            if on.dtype != bool or on.shape != (len(X),):
                raise ValueError(f"where: the rule must give True or False for each of the {len(X)} places in the rows of its argument, as lambda x: x[:, 0] < 0.5")
            return on
        found = False
        for i, s in enumerate(self.shells):                     # a rigid motion of the shell is that of its control points, so their forces have the resultant of the support
            X, at = s.patch.P.reshape(-1, 3), self._places(i)
            f, u = (np.asarray(y)[at][:3 * s.patch.n].reshape(-1, 3) for y in (r, d))
            on = chosen(X)
            F += f[on].sum(0)
            M += np.cross(X[on] + (u[on] if moved else 0) - about, f[on]).sum(0)
            found |= bool(on.any())
        if self._links:
            for l, z in zip([l for l in self._links if l["b"] is None], self.support_results(d, load)):
                X, f = z["x"], z["force"] * np.ravel(z["length"])[:, None]
                on, s = chosen(X), self.shells[l["a"]]
                u = s.displacement(np.asarray(d)[self._places(l["a"])], np.asarray(l["uv"][0]))
                F += f[on].sum(0)
                M += np.cross(X[on] + (u[on] if moved else 0) - about, f[on]).sum(0)
                if l["rotation"]:
                    uv, t = np.asarray(l["uv"][0]), np.asarray(l["tangents"], float)
                    R, P = s.patch.functions(uv), s.patch.P.reshape(-1, 3)
                    if moved:
                        P = P + np.asarray(d)[self._places(l["a"])][:3 * s.patch.n].reshape(-1, 3)
                    e = t[:, :1] * (R[1] @ P) + t[:, 1:] * (R[2] @ P)
                    M -= (np.ravel(z["moment"]) * np.ravel(z["length"]))[on] @ (e / np.linalg.norm(e, axis=1)[:, None])[on]
                found |= bool(on.any())
        if not found:
            raise ValueError("where: the rule chooses no place of the shells")
        return dict(force=F, moment=M)

    def contact_results(self, d):
        """Contact pressures of a state.

        Parameters
        ----------
        d : array_like
            Solution of a nonlinear analysis, shape (n,).

        Returns
        -------
        list of dict
            One for every pair in the order of ``add_contact``: the number of the ``shell``, the ``other`` body or shell, and at the watched points their places ``uv``, positions ``x`` in the
            deformed state, the ``gap`` between the faces, the ``pressure``, the ``area`` of the reference that belongs to the point, and between shells the ``slip`` along the surface.
            ``force`` is the resultant on the shell.

        Raises
        ------
        ValueError
            If a contact has friction, since its forces depend on the steps before.

        Notes
        -----
        Where a shell touches itself, or two shells are given to each other both ways, the points of both faces are watched, and those of each face give half of the force. The pressure between the faces is then the sum of the numbers
        of both, about twice each of them; ``sum(pressure * area)`` over both faces is the force that presses them together, and ``force`` is that of the points of the shell alone, without what they push in return on other places of the same shell.
        """
        if self._rubs():
            raise ValueError("the contact forces with friction depend on the steps before: use contact_results of the path, from quasistatic() or transient()")
        d = _own(self, d)
        return [c.results(d) for c in self._contacts]

    def _rubs(self):
        """Whether a contact has friction, so that its forces depend on the last state."""
        return any(getattr(c, "mu", 0) for c in self._contacts)

    def _slides(self):
        """Contacts whose closest points move: they remember the last state of a path."""
        return [c for c in self._contacts if hasattr(c, "accept")]

    def imperfect(self, shapes, amplitudes=1.0, names=None, normalize=None):
        r"""The same model with an imperfect surface that has no stress without load.

        Parameters
        ----------
        shapes : array_like, callable or list
            Shape of the imperfection, or several: a vector of the model, shape (n,), such as a buckling mode or a displacement; or a function of positions, shape (m, 3), that returns displacement
            vectors, shape (m, 3), or displacements along the normals, shape (m,). A field of structCAD, ``mesh.field(mesh.imperfection(modes, amplitude))``, is such a function. Matrices have modes in the columns.
        amplitudes : float, Value or list, optional
            Factor of every shape, 1 by default. A :class:`structiga.Value` can depend on design parameters, for example on the thickness.
        names : str or list of str, optional
            Names of the amplitudes as design parameters: gradients then contain the derivatives with respect to them.
        normalize : bool, optional
            Divide the shapes by their largest displacement, so that the amplitude is the largest deviation. By default True for vectors and False for functions.

        Returns
        -------
        Shell or Structure
            New model with the same sections, loads, supports and joints. The control points of the shapes are held when the geometry changes: gradients with respect to the geometry do not contain a change of a mode.

        Raises
        ------
        ValueError
            If a shape does not fit the model, is zero or not finite, or the model has contacts.

        See Also
        --------
        structiga.postbuckling.knockdown : Load-carrying capacity against the amplitude.

        Notes
        -----
        The control points move to :math:`P + \sum_k a_k \hat P_k`, so a mode is an exact change of the surface. Functions are interpolated at the Greville points; on trimmed shells
        they are fitted at the quadrature points, so they need not exist in the cutouts. A field of a finite element mesh has kinks: its fits on the two sides of a joint differ a
        little, less with a finer mesh. Loads per area and weights belong to the imperfect surface.
        """
        from .imperfect import imperfect
        return imperfect(self, shapes, amplitudes, names, normalize)

    def with_fields(self, **values):
        """The same model with other control values of its fields.

        Parameters
        ----------
        **values
            Control values by the names of the :class:`structiga.fields.SplineField`, or numbers by the names of the arguments of a :class:`structiga.fields.FunctionField`, in the sections and in the loads.

        Returns
        -------
        Shell or Structure
            New model with the same geometry, loads, supports and joints. This is much faster than to build it again, as the steps of an optimisation need it.

        Raises
        ------
        ValueError
            If neither a section nor a load has a field with the name, the name is that of a :class:`structiga.Value` as well, the number of values is wrong, or the model has contacts.

        Examples
        --------
        ``shell = shell.with_fields(theta=shell.section.fields["theta"].values + step)``
        """
        from .fields import _names, _renewed
        from .imperfect import _moved
        from .placed import Spread
        models, done = list({id(m): m for m in (self, *self.shells)}.values()), {}
        carried = lambda m: m._transfers + m._other.get("_transfers", [])
        fields = [f for s in self.shells if s._varies for f in s.section._parts] + [f for m in models for t in carried(m) if isinstance(t.source, Spread) for f in t.source.fields] + [f for _, b in self._all_beds() for f in b.fields]
        have = set().union(*(_names(f)[0] for f in fields))
        # a Value has its number and its slope, but not the way from the parameter to the number
        loads = [par for m in models for *_, par in (l[:3] for l in [*getattr(m, "_loads", ()), *m._other.get("_loads", ())])] + [par for *_, par in self._curves + self._other.get("_curves", [])]
        single = [x for s in self.shells for x in [*s._temperature, *s._other.get("_temperature", ())]] + [m.m for m in self._masses] + [l["laws"][0].k for l in self._links if l.get("spring")]
        fixed = {n for f in fields for n in _names(f)[1]} | {n for p in loads for n in p.rates} | {n for x in single for n in getattr(x, "d", ())} | {n for s in self.shells if not s._varies for n in s.section.names}
        if fixed & set(values):
            raise ValueError(f"{sorted(fixed & set(values))} are the names of numbers in this model, a Value or h_name, too, which would keep their old values: build the model again")
        if set(values) - have:
            raise ValueError(f"no field has the name {sorted(set(values) - have)}: the sections and loads have {sorted(have)}")
        sections = {id(s.section): s.section._replaced(values, done) if s._varies else s.section for s in self.shells}
        new = _moved(self, None, {}, [sections[id(s.section)] for s in self.shells])
        for m in {id(m): m for m in (new, *new.shells)}.values():
            again = lambda ts, m=m: [t.source._replaced(values, done)._bind(m, t.shells) if isinstance(t.source, Spread) else t for t in ts]
            m._transfers = again(m._transfers)
            if m._other:
                m._other["_transfers"] = again(m._other["_transfers"])
            m._log = [_renewed(e, values, done) for e in m._log]                 # for refined
        for s in new.shells:
            s._beds = [type(b)(s, [f._replaced(values, done) for f in b.fields]) for b in s._beds]
        return new

    def refined(self, where=None, distance=0.0, size=None, levels=1, elements=None, like=None):
        """The same model with smaller elements in some places: same geometry, sections, supports and loads.

        Parameters
        ----------
        where : str, array_like or list, optional
            Places near which elements are divided: ``"holes"`` (the outlines of holes), ``"outline"`` (of trimmed shells), ``"joints"``, ``"supports"``, ``"corners"``, ``"forces"`` (at points);
            points in space, shape (3,) or (m, 3); in a structure from a CAD shape also what selects edges there: tags, functions, edges, tuples of two tags. Several of them in a list.
        distance : float, optional
            Elements closer than this to a place are divided (length). 0: those that touch it.
        size : float, optional
            Elements there are divided until no side is longer. By default they are divided `levels` times.
        levels : int, optional
            How many times elements are divided, if no `size` is given. 1 by default.
        elements : array_like or dict, optional
            In the place of `where`: numbers of the elements to be divided once, as in ``shell.patch.boxes``. For a structure a dict from the number of the shell.
        like : Shell or Structure, optional
            In the place of `where`: a refined model with the same coarse meshes, whose elements are divided in the same way. In an optimisation the mesh must be the same for all designs, but with moving places other elements are near.
            If a hole moves, elements inside it can be divided in addition.

        Returns
        -------
        Shell or Structure
            A new model. It can be refined again.

        Raises
        ------
        ValueError
            If there is no such place, or a support, load or joint of the model is given by numbers of unknowns or by points that do not fit the new mesh.

        See Also
        --------
        structiga.Patch.split : The same for a patch.
        structiga.refinement.adapt : Elements chosen by the estimated error of a result.
        transfer : Displacements of this model on the refined one.

        Notes
        -----
        All calls that defined the model are repeated on the new mesh, in their order. The penalties of joints and supports follow the size of the elements, as always. The basis is described in
        :class:`structiga.LocalPatch`; it divides some neighbours in addition.

        Examples
        --------
        >>> import structiga as si
        >>> P = si.Patch([[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]], 1).refine((3, 3), (6, 6))
        >>> s = si.Shell(P, si.isotropic(70e9, 0.3, 0.01))
        >>> s.clamp("u0")
        >>> s.add_point_force((1, 1), (0, 0, 1))
        >>> t = s.refined("forces", distance=0.1, size=0.05)
        >>> len(s.patch.boxes), len(t.patch.boxes)
        (36, 87)
        """
        from .refinement import refined
        return refined(self, where, distance, size, levels, elements, like)

    def divided(self, parts=None, knots=None):
        """The same model with more knot lines along one direction, or different numbers along both: same geometry, sections, supports, joints, loads and contacts.

        Parameters
        ----------
        parts : tuple of int or dict, optional
            Into how many equal parts every element is divided along u and v: (4, 1) for finer elements along u alone. A dict from the numbers of shells gives other parts for each, and leaves the shells that it does not name.
        knots : tuple of array_like or dict, optional
            In addition, places of new knot lines along u and v: ``((0.1, 0.15), ())``. A dict as for `parts`.

        Returns
        -------
        Shell or Structure
            A new model. It can be divided again, or refined near places with :meth:`refined`.

        Raises
        ------
        ValueError
            If a knot exists already or lies outside, a shell has local refinement, or a support, load or joint is given by numbers of unknowns.

        See Also
        --------
        refined : Smaller elements near places.
        transfer : Displacements of this model on the divided one, without error.

        Notes
        -----
        The new knot lines run through the whole patch, so elements become slender. This is right where a state changes along one direction only, as at a clamped edge or beside a line of contact. The neighbours at joints keep their meshes: joints do not need equal
        ones.
        """
        from .refinement import divided
        return divided(self, parts, knots)

    def transfer(self, d, finer):
        """Displacements of this model as displacements of a model that was refined from it.

        Parameters
        ----------
        d : array_like
            Unknowns of this model.
        finer : Shell or Structure
            Model made with :meth:`refined` or :meth:`divided` from this one, once or several times.

        Returns
        -------
        numpy.ndarray
            Unknowns of the finer model for the same field: the functions of this model are sums of those of the finer one.

        Raises
        ------
        ValueError
            If the field is not contained in the finer model.
        """
        from .refinement import transfer
        x = transfer(self, finer) @ np.asarray(d, float).ravel()
        return x.view(_kind([d])) if isinstance(d, LinearState) else x

    # -- analyses
    def static(self, inertia_relief=False):
        """Linear static analysis.

        Parameters
        ----------
        inertia_relief : bool, optional
            Balance the loads of a model that can move as a rigid body by the inertia forces of its acceleration, see :class:`structiga.analyses.InertiaRelief`. False by default.

        Returns
        -------
        structiga.analyses.Static
            Displacements, reactions, and gradients of functions of them.
        """
        from .analyses import InertiaRelief, Static
        r = InertiaRelief(self) if inertia_relief else Static(self)
        return look(r, "static", r.d)

    def buckling(self, k=5, displacements=False, state=None):
        """Linear buckling analysis for the loads and prescribed displacements of the model.

        Parameters
        ----------
        k : int, optional
            Number of load factors, 5 by default.
        displacements : bool, optional
            Include the linear effect of the prebuckling displacements. False by default, as it is wrong where the shell bends before it buckles, see
            :class:`structiga.analyses.Buckling`.
        state : Nonlinear or tuple, optional
            Loaded state from which the load factors are estimated: a path of :meth:`nonlinear`, there the last step or, as ``(path, i)``, the step i. By default the unloaded shell.

        Returns
        -------
        structiga.analyses.Buckling or structiga.postbuckling.StateBuckling
            Load factors, modes, and gradients of the load factors.
        """
        if state is not None:
            from .postbuckling import StateBuckling
            return crimped(StateBuckling(self, k, *(state if isinstance(state, tuple) else (state,))), "buckling")
        from .analyses import Buckling
        r = Buckling(self, k, displacements)
        return look(r, "buckling", r.modes[:, 0]) if r.modes.shape[1] else r

    def frequencies(self, k=5, rotary=None, state=None):
        """Natural frequencies, on request about a loaded state.

        Parameters
        ----------
        k : int, optional
            Number of frequencies, 5 by default.
        rotary : bool, optional
            Include rotary inertia. By default only in shells with transverse shear.
        state : Static, Nonlinear or tuple, optional
            Loaded state of the same model about which it vibrates: the result of :meth:`static` for loads that hardly bend the shell, see :mod:`structiga.checks`, or of :meth:`nonlinear`, there the last step or, as ``(path, i)``,
            the step i. By default the unloaded shell.

        Returns
        -------
        structiga.analyses.Frequencies
            Angular frequencies, modes, and gradients of the frequencies.
        """
        from .analyses import Frequencies
        r = Frequencies(self, k, rotary, state)
        i = np.flatnonzero(r.values > 1e-4 * np.max(r.values, initial=0.0))       # not a rigid motion
        return look(r, "frequencies", r.modes[:, i[0]]) if len(i) else r

    def flutter(self, damping=(0.0, 0.0), most=None, modes=20, rotary=None):
        """Stability under loads without a potential, such as forces that turn with the shell: the load factor at which vibrations grow, or at which the shell gives way without vibrating.

        Parameters
        ----------
        damping : tuple of float, optional
            Factors (a, b) of the damping matrix a M + b K, with K of the material, without springs and joints. (0, 0) by default. A small b can lower the critical load by a large and finite amount, see :class:`structiga.flutter.Flutter`.
        most : float, optional
            Largest load factor that is searched.
        modes : int, optional
            Number of natural modes in the search, 20 by default. The result itself is that of the whole model.
        rotary : bool, optional
            Include rotary inertia. By default only in shells with transverse shear.

        Returns
        -------
        structiga.flutter.Flutter
            Load factor, frequency, mode, and the gradient of the load factor.
        """
        from .flutter import Flutter
        return Flutter(self, damping, most, modes, rotary)

    def transient(self, times, **options):
        """Response in time, with large displacements and rotations.

        Parameters
        ----------
        times : array_like
            Increasing times at which the state is wanted, from the start on.
        **options
            Loads as functions of the time, initial state, scheme, damping and steps: see :class:`structiga.dynamics.Transient`.

        Returns
        -------
        structiga.dynamics.Transient
            States, energies, and gradients of results at one time, of integrals and of bounds over the time.
        """
        from .dynamics import Transient
        r = Transient(self, times, **options)
        return motion(r, "transient", np.asarray(r.d), bool(r.linear))

    def quasistatic(self, times=(0.0, 1.0), **options):
        """Equilibrium states along a history of loads and prescribed displacements, for contact with friction.

        Parameters
        ----------
        times : array_like, optional
            Increasing numbers at which states are wanted, the first for the unloaded model. (0, 1) by default.
        **options
            Loads and prescribed displacements as functions of the time, and steps: see :class:`structiga.quasistatic.Quasistatic`.

        Returns
        -------
        structiga.quasistatic.Quasistatic
            States, contact forces, energies, and gradients of results through all steps.
        """
        from .quasistatic import Quasistatic
        return Quasistatic(self, times, **options)

    def harmonic(self, frequencies, loads=None, **options):
        """Steady vibration under loads that are harmonic in time.

        Parameters
        ----------
        frequencies : array_like
            Angular frequencies.
        loads : list, optional
            Pairs of a load case and its complex amplitude, a number or a function of the frequency. By default the loads of the model itself.
        **options
            Loaded state, damping and modes: see :class:`structiga.vibration.Harmonic`.

        Returns
        -------
        structiga.vibration.Harmonic
            Complex amplitudes, and gradients.
        """
        from .vibration import Harmonic
        r = Harmonic(self, frequencies, loads, **options)
        return motion(r, "harmonic", np.asarray(r.d))

    def random(self, spectrum, loads=None, **options):
        """Stationary random vibration under loads with given spectra.

        Parameters
        ----------
        spectrum : callable or float
            One-sided spectral density of the load as a function of the angular frequency, or the matrix of several loads. A number is a constant density.
        loads : list, optional
            Load cases. By default the loads of the model itself.
        **options
            Frequencies, loaded state, damping and modes: see :class:`structiga.vibration.Random`.

        Returns
        -------
        structiga.vibration.Random
            Root mean squares of displacements and stresses, and gradients.
        """
        from .vibration import Random
        r = Random(self, spectrum, loads, **options)
        return motion(r, "random", r._parts(), together=True)

    def panel_flutter(self, flow, **options):
        """Smallest dynamic pressure of a supersonic flow at which the shell flutters or diverges.

        Parameters
        ----------
        flow : Shell or Structure
            The same model with the flow as its only load, see :meth:`without_loads` and :meth:`structiga.Shell.add_flow`.
        **options
            Loaded state, damping and search: see :class:`structiga.flutter.PanelFlutter`.

        Returns
        -------
        structiga.flutter.PanelFlutter
            Factor of the flow, frequency, mode, and the gradient of the factor.
        """
        from .flutter import PanelFlutter
        return PanelFlutter(self, flow, **options)

    def nonlinear(self, method="NR", mixed=True, **options):
        """Geometrically nonlinear static analysis with structsolve.

        Parameters
        ----------
        method : str, optional
            ``NL_method`` of ``structsolve.Analysis``: ``"NR"`` for load control, the default, ``"arc_length_riks"``,
            ``"arc_length_crisfield"``, ``"displacement_control"`` and others.
        mixed : bool, optional
            Take the stresses of the geometric stiffness from the linearised law of the material, as if they were unknowns at the integration points. The
            solution is the same; in thin shells the iterations are far fewer. True by default, False for the plain Newton method.
        **options
            Other attributes of ``structsolve.Analysis``, e.g. ``initialInc``, ``maxInc``, ``final_load_factor`` or ``stop_criterion``.

        Returns
        -------
        structiga.analyses.Nonlinear
            Load factors and displacements of the converged steps, and gradients at them.
        """
        from .analyses import Nonlinear
        r = Nonlinear(self, method, options, mixed)
        return look(r, "nonlinear", np.asarray(r.d[-1]), False) if len(r.d) else r

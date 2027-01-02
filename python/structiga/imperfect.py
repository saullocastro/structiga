r"""Imperfect shells: the reference is moved, so the start configuration has no stress.

The surface of an imperfect model is :math:`X + \sum_k a_k \hat u_k` with the control points :math:`P + \sum_k a_k \hat P_k`. Since displacements and geometry use the same functions, a buckling mode is a change
of the control points and nothing has to be fitted. Strains are counted from the moved surface: without load there are no stresses. The amplitudes are design parameters like all others.
"""
import copy

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .hierarchy import LocalPatch
from .section import _rates


def _greville(patch):
    return patch.centers()


def _fit(shell, uv, f, weights=None):
    """Control points of the displacements f at the quadrature points of a trimmed shell, by least squares. Functions that reach the material little or not at all go on smoothly from the others."""
    P = shell.patch
    R, (n, m) = P.functions(uv)[0], P.P.shape[:2]
    if not isinstance(P, LocalPatch):
        second = lambda k: sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(max(k - 2, 0), k))
        S = sp.vstack([sp.kron(second(n), sp.identity(m)), sp.kron(sp.identity(n), second(m))])
    else:                               # no rows and columns: the second derivatives over the whole patch instead, in units of the elements
        g = P._gauss(P.p + 1, P.q + 1)
        B, D = P.boxes, P.functions(np.stack(g[:2], 1))
        h = np.repeat(B[:, 2:] - B[:, :2], (P.p + 1) * (P.q + 1), 0)
        S = sp.vstack([sp.diags(s) @ D[k] for k, s in ((3, h[:, 0]**2), (4, h[:, 1]**2), (5, np.sqrt(2) * h[:, 0] * h[:, 1]))])
    W = sp.diags(np.ones(len(uv)) if weights is None else weights)
    A = sp.csc_matrix(R.T @ W @ R)
    if not shell.trimmed:
        return splu(A).solve(R.T @ (W @ f))
    return splu(A + 1e-9 * A.diagonal().max() * sp.csc_matrix(S.T @ S)).solve(R.T @ (W @ f))


def _net(model, shape, k):
    """Displacements of all control points for one shape, (m, 3)."""
    m = 3 * int(model._first[-1])
    if not callable(shape):
        v = np.asarray(shape, float)
        if v.size not in (m, model.n):
            raise ValueError(f"shape {k} of the imperfection has {v.size} values: the model has {model.n} unknowns, {m} of them displacements")
        v = v.ravel()[:m].reshape(-1, 3)
    else:
        r = []
        for i, s in enumerate(model.shells):
            P, local = s.patch, isinstance(s.patch, LocalPatch)
            uv = s.points[0] if s.trimmed or local else _greville(P)     # inside the material only: a field of a mesh ends at the cutouts
            R, X = P.functions(uv), P.P.reshape(-1, 3)
            f = np.asarray(shape(R[0] @ X), float)
            if f.shape == (len(uv),):                           # along the normal
                n = np.cross(R[1] @ X, R[2] @ X)
                L = np.linalg.norm(n, axis=1)
                if not L.min() > 1e-12 * L.max():
                    raise ValueError(f"shape {k} of the imperfection: the shell {i} has no normal at a pole; let the function return vectors")
                f = f[:, None] * n / L[:, None]
            if f.shape != (len(uv), 3):
                raise ValueError(f"shape {k} of the imperfection: the function returns the shape {f.shape} for {len(uv)} points, ({len(uv)},) or ({len(uv)}, 3) is needed")
            if not np.all(np.isfinite(f)):
                raise ValueError(f"shape {k} of the imperfection is not finite at the point {(R[0] @ X)[np.flatnonzero(~np.isfinite(f).all(1))[0]]} of the surface of shell {i}")
            r.append(_fit(s, uv, f, s.points[1] if local and not s.trimmed else None) if s.trimmed or local else splu(sp.csc_matrix(R[0])).solve(f))
        v = np.concatenate(r)
    if not np.all(np.isfinite(v)):
        raise ValueError(f"shape {k} of the imperfection has values that are not finite")
    return v


def largest(model, v):
    """Largest displacement of a field at the quadrature points and Greville points of the shells.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    v : array_like
        Displacements of the control points, shape (n,).

    Returns
    -------
    float
        Largest length of the displacement vector.
    """
    v, r = np.asarray(v, float).ravel(), 0.0
    for i, s in enumerate(model.shells):
        uv = s.points[0] if s.trimmed else np.concatenate([s.points[0], _greville(s.patch)])
        r = max(r, np.linalg.norm(s.patch.functions(uv)[0] @ v[3 * model._first[i]:3 * model._first[i + 1]].reshape(-1, 3), axis=1).max())
    return float(r)


def _aside(model, new):
    """The constant loads of a model for its copy."""
    return {n: [t.again(new) for t in x] if n == "_transfers" else list(x) if isinstance(x, list) else x for n, x in model._other.items()}


def _moved(model, D, rates, sections=None):
    """The same model with the control points P + D; rates: {name: derivative of D}; or with other varying sections. Loads, supports, joints and curves keep their places (u, v)."""
    if model._contacts:
        raise ValueError("the model has contacts: make the imperfect model first, and add the contacts to it")
    new = model._loose()
    a, single = model._first, model.shells[0] is model
    D = np.zeros((a[-1], 3)) if D is None else D
    core = model._k.moved(D.ravel())                            # brings the joints up to date first
    shells = []
    for i, s in enumerate(model.shells):
        t = new if single else s._loose()
        P, part = s.patch, slice(a[i], a[i + 1])
        names = P.names + tuple(n for n in rates if n not in P.names)
        dP = np.zeros((len(names),) + P.P.shape)
        dP[:len(P.names)] = P.dP
        for n, r in rates.items():
            dP[names.index(n)] += r[part].reshape(P.P.shape)
        dw = np.concatenate([P.dw, np.zeros((len(names) - len(P.names),) + P.w.shape)])
        t.patch = P._with(P.P + D[part].reshape(P.P.shape), P.w, dP, dw, names)
        t.patch.T, t.patch.base, t.patch._shift = P.T, P.base, P._shift + D[part]                   # a change of the unrefined net still moves this one in the same way
        if s.outline is not None and len(names) > len(P.names):
            t.outline = s.outline[0], np.hstack([s.outline[1], np.zeros((len(s.outline[0]), len(names) - len(P.names)))])
        t._k = core if single else s._k.moved(D[part].ravel())
        if s._ko is not None:
            t._ko = s._ko.moved(D[part].ravel())
        t._warm = {}
        if sections is not None:
            t.section = sections[i]
        if t._varies:                                           # fields in space have other values on the moved surface
            t._evaluate()
            t._fill(t._k, 0)
            if t._ko is not None:
                t._fill(t._ko, 0, True)
        for x in ("_rows", "_values", "_supports", "_loads", "_tilts", "_held", "_contacts", "_curves", "_links", "_log", "_transfers", "_masses"):
            setattr(t, x, list(getattr(s, x)))
        t.shells = [t]
        for j, (row, c) in enumerate(s._tilts):                 # conditions that depend on the geometry
            c = type(c)(t, c.edge)
            t._tilts[j], t._rows[row] = (row, c), c.matrix
        if not single:
            t._transfers = [x.again(t) for x in s._transfers]
        t._other, t._fixed_force = _aside(s, t), None
        t._beds = [b.again(t) for b in s._beds]
        t._red = t._K0 = t._ext = None
        t._fix()
        shells.append(t)
    if single:
        new._names = new.patch.names
        new._transfers = [t.again(new) for t in model._transfers]
        return new
    new.shells, new._core, new._warm = shells, core, {}
    if model._ko is not None:
        new._ko = model._ko.moved(D.ravel())
    for i, t in enumerate(shells):
        if t._varies:
            t._fill(new._core, i)
            if new._ko is not None:
                t._fill(new._ko, i, True)
    for x in ("_rows", "_values", "_supports", "_contacts", "_curves", "_links", "_log", "_masses"):
        setattr(new, x, list(getattr(model, x)))
    new._transfers = [t.again(new) for t in model._transfers]
    new._other, new._fixed_force = _aside(model, new), None
    for t in shells:
        if "_whole" in t.__dict__:
            t.__dict__["_whole"] = new
    new.joints = list(model.joints)
    new._links = [dict(l, X=new._at(l["a"], l["uv"][0], l["arms"][0])) for l in model._links]
    for j, l in enumerate(new._links):
        if any(l["laws"]):
            new._stiffen(j)
    new._red = new._K0 = new._ext = new._soft = None            # _soft: the factors, forces and laminates of the joints belong to the old shells
    new._names = tuple(dict.fromkeys(model._names + tuple(rates)))
    new._fix()
    new._amplitudes = getattr(model, "_amplitudes", frozenset()) | set(rates)
    return new


def imperfect(model, shapes, amplitudes=1.0, names=None, normalize=None):
    """The same model with an imperfect surface: ``Shell.imperfect``, where the theory is explained.

    Parameters
    ----------
    model : Shell or Structure
        The perfect model.
    shapes : array_like, callable or list
        One shape or several.
    amplitudes : float, Value or list, optional
        Factor of every shape. 1 by default.
    names : str or list of str, optional
        Names of the amplitudes as design parameters.
    normalize : bool, optional
        Divide the shapes by their largest displacement. By default True for vectors and False for functions.

    Returns
    -------
    Shell or Structure
        New model.

    Raises
    ------
    ValueError
        If a shape does not fit the model, is zero or not finite, or the numbers of shapes, amplitudes and names differ.
    """
    if callable(shapes) or (isinstance(shapes, np.ndarray) and shapes.ndim == 1):
        shapes = [shapes]
    elif isinstance(shapes, np.ndarray):                        # modes in the columns, as in the results
        shapes = [shapes] if shapes.shape[1:] == (3,) and shapes.size == 3 * model._first[-1] else list(shapes.T)
    shapes = list(shapes)
    amplitudes = [amplitudes] * len(shapes) if np.ndim(amplitudes) == 0 else list(amplitudes)
    names = [names] if names is None or isinstance(names, str) else list(names)
    names = names * len(shapes) if len(names) == 1 else names
    if not len(shapes) == len(amplitudes) == len(names) or not shapes:
        raise ValueError(f"{len(shapes)} shapes of the imperfection with {len(amplitudes)} amplitudes and {len(names)} names")
    D, rates = 0.0, {}
    for k, (u, a, n) in enumerate(zip(shapes, amplitudes, names)):
        if not np.isfinite(a):
            raise ValueError(f"amplitude {a} of the shape {k}")
        v = _net(model, u, k)
        if (not callable(u)) if normalize is None else normalize:
            big = largest(model, v)
            if not big > 0:
                raise ValueError(f"shape {k} of the imperfection is zero")
            v = v / big
        D = D + float(a) * v
        for m, r in _rates(a, n).items():
            rates[m] = rates.get(m, 0.0) + r * v
    return _moved(model, D, rates)

r"""What a user should hear without asking: the mesh is too coarse for a result, or a soft support of a shell with transverse shear is much softer than that of the handbooks.

The analyses :meth:`structiga.Shell.static`, ``buckling``, ``frequencies`` and ``nonlinear`` and the ``strength`` of their results call :func:`look` themselves. Every warning comes once for meshes of the same size, so that an optimisation does not repeat it. To switch them off:
``warnings.simplefilter("ignore", si.AccuracyWarning)``; the estimates are then not computed.

Notes
-----
*Mesh.* The strains :math:`e` of the solution are fitted by one smooth field :math:`\hat e` of the functions of the shell, in the way of Zienkiewicz and Zhu [1]_. The ratio

.. math::

    \eta = \int (\hat e - e)^T C\, (\hat e - e)\, dA \Big/ \int e^T C\, e\, dA

is about the relative error of the work of the loads, of a load factor or of a squared frequency, as long as the error comes from strains that change too much from element to element. The limit is 1.5 %. It is found for waves that are too short for the mesh, the case with the largest errors: a cylinder
with an error of 44 % of the buckling load has 3 %, one with 1 % has 1 %. It costs a small part of the analysis and is no estimate to rely on: layers at supports, joints and very coarse meshes hide from it. :func:`structiga.refinement.estimate` solves on a finer mesh and gives the
error of the result itself.

*Stresses.* The integral does not see the rim of a hole. For the strength the same difference is taken at the point with the largest strain energy, as :math:`\sqrt{\cdot}`, with the limit 5 %: at a hole whose radius has two cubic elements or less. It is above the limit on every mesh where stresses have no limit, as beside a point force or a
re-entrant corner; this is worth knowing as well.

*Soft supports.* See :meth:`structiga.Shell.fix`. The limit is 2 %.

References
----------
.. [1] O. C. Zienkiewicz and J. Z. Zhu, "A simple error estimator and adaptive procedure for practical engineering analysis", *International Journal for Numerical Methods in Engineering* 24 (1987) 337-357. doi:10.1002/nme.1620240206
"""
import contextlib
import warnings

import numpy as np
import scipy.sparse as sp

MESH, STRESS, SOFT = 0.015, 0.05, 0.02                          # limits
LARGE = 40_000                                                  # unknowns above which nobody is surprised by a coarse mesh, and the time counts
_seen, _off = set(), [False]


class AccuracyWarning(UserWarning):
    """A result is less accurate, or a support softer, than a user may expect: see :mod:`structiga.checks`."""


@contextlib.contextmanager
def quiet():
    """No checks inside this block, for solutions of which the user does not see anything."""
    before, _off[0] = _off[0], True
    try:
        yield
    finally:
        _off[0] = before


def _wanted():
    if _off[0]:
        return False
    for action, message, kind, module, _ in warnings.filters:   # the first that fits decides
        if message is None and module is None and issubclass(AccuracyWarning, kind):
            return action != "ignore"
    return True


def _recovered(s, d, linear):
    """At the quadrature points of a shell: areas, twice the densities of the strain energy with that of a held temperature, and those of the difference to a smooth field."""
    (uv, w), P = s.points, s.patch
    R, X = P.functions(uv), P.P.reshape(-1, 3)
    N, J, e = R[0], w * np.linalg.norm(np.cross(R[1] @ X, R[2] @ X), axis=1), s.strains(d, uv, linear)[0]
    M, b = sp.csr_matrix(N.T @ sp.diags(J) @ N), N.T @ (J[:, None] * e)
    D = M.diagonal()
    D = np.where(D > 1e-12 * D.max(), 1 / np.maximum(D, 1e-300), 0)[:, None]
    x, r = 0 * b, b                                             # conjugate gradients: the few steps are enough for an estimate, and need no factors
    p, rz = D * r, np.sum(r * D * r, 0)
    for _ in range(12):
        q = M @ p
        a = rz / np.maximum(np.sum(p * q, 0), 1e-300)
        x, r = x + a * p, r - a * q
        p, rz = D * r + np.sum(r * D * r, 0) / np.maximum(rz, 1e-300) * p, np.sum(r * D * r, 0)
    if s._varies:
        c = s._laws[0]
        work = lambda y: np.einsum("ij,ijk,ik->i", y[:, :6], c.C, y[:, :6]) + (np.einsum("ij,ijk,ik->i", y[:, 6:], c.shear, y[:, 6:]) if y.shape[1] == 8 else 0.0)
    else:
        work = lambda y: np.einsum("ij,jk,ik->i", y, s._stiffness, y)
    heat = 0.0
    if any(float(t) for t in s._warmth()):                      # energy of the held temperature: a heated plate between rigid walls has stresses but no strains, and rounding would be compared with rounding
        T = np.array(s._warmth(), float)
        n = (s._laws[0].heat if s._varies else s.section.heat) @ T
        C = s._laws[0].C if s._varies else np.asarray(s.section.C)[:6, :6]
        heat = np.einsum("...i,...i->...", n, np.linalg.solve(C, n[..., None])[..., 0])
    return J, work(e) + heat, work(N @ x - e)


def roughness(model, d, linear=True):
    """How much the strains of a solution change from element to element, by their energy.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    d : array_like
        Displacements or a mode, shape (n,).
    linear : bool, optional
        Take the linear strains. True by default.

    Returns
    -------
    tuple of float
        The ratio of the whole model, about the relative error of an energy, and its square root at the point with the largest strain energy, a measure for the stresses there.

    Examples
    --------
    >>> import structiga as si
    >>> plate = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], degree=1).refine(degree=3, elements=8), si.isotropic(70e9, 0.3, 0.01, 2700))
    >>> plate.fix(["u0", "u1", "v0", "v1"])
    >>> mode = plate.frequencies(1).modes[:, 0]
    >>> si.checks.roughness(plate, mode)[0] < 1e-4
    True
    """
    parts = [_recovered(s, d[model._places(i)], linear) for i, s in enumerate(model.shells)]
    whole = sum(J @ e for J, e, _ in parts)
    _, e, x = max(parts, key=lambda p: p[1].max())
    k = e.argmax()
    return float(sum(J @ x for J, _, x in parts) / max(whole, 1e-300)), float(np.sqrt(x[k] / max(e[k], 1e-300)))


def softness(model, d, work):
    """Estimated share of soft supports in the work of the loads or the energy of a mode.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    d : array_like
        Displacements or a mode, shape (n,).
    work : float
        ``d . K d``.

    Returns
    -------
    float
        Zero without edges whose support was not said to be hard or soft, see :meth:`structiga.Shell.fix`.
    """
    r = 0.0
    for i, s in enumerate(model.shells):
        for e in s._soft_edges:
            k, P = 1 - "uv".index(e[0]), s.patch
            t, a = map(np.asarray, s._rules[k])
            uv = np.full((len(t), 2), ((P.V, P.U)[k][-1 if e[1] == "1" else 0]))
            uv[:, k] = t
            R = P.functions(uv)
            J = np.linalg.norm(R[1 + k] @ P.P.reshape(-1, 3), axis=1)
            g = R[0] @ np.asarray(d)[model._places(i)][3 * P.n:].reshape(-1, 2)[:, k] / J
            c = s.section.at(P, uv, True) if s._varies else s.section
            D, H = np.asarray(c.C)[..., 5, 5], np.trace(np.asarray(c.shear), axis1=-2, axis2=-1) / 2
            r += float(np.sum(np.sqrt(D * H) * a * J * g**2))
    return r / max(abs(work), 1e-300)


def look(result, what, d, linear=True, level=3):
    """Warn if the mesh is coarse for a result, or a soft support matters.

    Parameters
    ----------
    result : object
        Result of an analysis with the member `shell`; it is returned.
    what : str
        ``"static"``, ``"buckling"``, ``"frequencies"``, ``"nonlinear"`` or ``"strength"``.
    d : numpy.ndarray
        Displacements, or the first mode.
    linear : bool, optional
        Take the linear strains. True by default.
    level : int, optional
        `stacklevel` of the warnings.

    Returns
    -------
    object
        The result.

    Warns
    -----
    AccuracyWarning
        Once for each kind of result and size of the mesh.
    """
    model = result.shell
    mesh, soft = (what, model.n, len(model.shells)), ("soft", model.n, len(model.shells))
    if not _wanted() or not np.any(d):
        return result
    if soft not in _seen and what != "strength" and any(s._soft_edges for s in model.shells):
        x = softness(model, d, d @ (model.calc_K0() @ d))
        if x > SOFT:
            _seen.add(soft)
            warnings.warn(f"the edges held with fix(...) are soft supports, on which the director can turn along the edge: about {100 * x:.0f} % softer here than the hard supports of handbooks and of the thin theory. Say which one is meant: fix(edge, 'z', hard=True) or hard=False", AccuracyWarning, stacklevel=level)
    if mesh in _seen or model.n > LARGE:
        return result
    _seen.add(mesh)
    whole, peak = roughness(model, d, linear)
    if what == "strength":
        if peak > STRESS:
            warnings.warn(f"the largest stresses change by about {100 * peak:.0f} % from one element to the next: the true ones may be much higher. Use smaller elements there, as model.refined('holes', distance=..., levels=2), and check with refinement.estimate(model, StrengthBound(criterion)). "
                          "At re-entrant corners, ends of joints and point forces they have no limit: leave these out with criterion.away_from(...)", AccuracyWarning, stacklevel=level)
    elif whole > MESH:
        number = {"static": "work of the loads is too small", "buckling": "load factor is too large", "frequencies": "square of the frequency is too large", "nonlinear": "strain energy is wrong"}[what]
        warnings.warn(f"the mesh is coarse for this result: the {number} by about {100 * whole:.0f} % or, on a very coarse mesh, much more. Use smaller elements or degree 4, and check with refinement.estimate(model, goal)", AccuracyWarning, stacklevel=level)
    return result

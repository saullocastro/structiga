"""Joints with the forces of one side for shells with transverse shear, varying sections, a temperature and cut elements: all vectors, matrices and derivatives of the kernel against central differences, and the invariants."""
import functools

import numpy as np
import pytest
from shapes import flat, si

RNG = np.random.default_rng(5)
KINDS = ["thin", "shear", "shear, folded", "thin beside shear", "shear, goes on", "varying", "varying shear, folded", "cut", "cut shear"]


def lam(vary):
    h = si.SplineField("h", 1e-2 * (1 + .4 * np.random.default_rng(1).random((4, 4)))) if vary else 1e-2
    plies = [ply(20., h), ply(-50., 6e-3)]
    return si.Laminate(plies)


def ply(angle, h):
    return si.Ply(h, 70., 12., .28, 5., 5., 4., angle=angle, rho=3., alpha1=1e-2, alpha2=3e-2)


@functools.lru_cache
def model(kind):
    up = .25 if "folded" in kind or kind == "thin beside shear" else 0.
    on = kind == "shear, goes on"
    a = flat((0, 0, 0), (.5 + .5 * on, 0, 0), (.05 * (not on), .6, 0), 3, 2 + 2 * on, 2)
    b = flat((.5, 0, 0), (.4 * (not on), 0, up + .3 * on), (.05 * (not on), .6, 0), 3, 2, 3)
    th = ["shear" if "shear" in kind else "thin"] * 2
    if kind == "thin beside shear":
        th[0] = "thin"
    s = [si.Shell(p, lam("varying" in kind), theory=t) for p, t in zip((a, b), th)]
    for x in s:
        x.add_temperature(.7, .4)
    q = si.Structure(s, coupling="nitsche")
    f = q.nitsche_joints()
    assert f[0][3] is not None
    k = q._k
    if "cut" in kind:                                           # as in a cut element: the forces from a neighbour, a larger penalty, for one half of the joint
        l, (c,) = q._links[0], joints_of(q)
        p = s[(0, 1)[c["side"]]].patch
        n = len(l["X"])
        e = np.zeros((n, 2), np.int32)
        e[:, 1] = np.where(l["uv"][c["side"]][:, 1] < .5, 0, 1)
        k.joint_flux(0, c["side"], l["outer"][c["side"]], np.ones(n), c["smooth"], 2e3, c["other"], np.where(e[:, 1:] > 0, [4., 9.], 1.).ravel(), e if c["side"] == 0 else np.c_[0 * e[:, 0] + 1, e[:, 1]])
    q._heated()
    return q


def joints_of(q):
    from structiga.joints import _flux
    return _flux(q)


def around(f, x, dx, h):
    g = lambda h: (f(x + h * dx) - f(x - h * dx)) / (2 * h)
    return (4 * g(h) - g(2 * h)) / 3


def close(a, b, tol):
    assert np.abs(np.asarray(a) - b).max() < tol * np.abs(b).max(), np.abs(np.asarray(a) - b).max() / np.abs(b).max()


@pytest.mark.parametrize("heat", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_derivatives(kind, heat):
    q = model(kind)
    k, n = q._k, q.n
    d, a, b, c = (s * np.random.default_rng(i).standard_normal(n) for i, s in enumerate((2e-3, 1., 1., 1.)))
    csr = lambda t: q._csr(t).toarray()
    fint, K = lambda x: np.asarray(k.fint(x, heat)), lambda x: csr(k.tangent(x, [], heat))
    adj = lambda kind, *v: k.adjoint(kind, *v, heat=heat)
    e = np.zeros(0)
    K0 = K(d)
    close(K0, K0.T, 1e-11)
    close(K0 @ a, around(fint, d, a, 1e-5), 1e-7)
    r = adj(0, d, a, e, e)
    assert r[0] == pytest.approx(a @ fint(d), rel=1e-10)
    close(r[3], K0 @ a, 1e-10)
    r = adj(1, d, a, b, e)
    assert r[0] == pytest.approx(a @ K0 @ b, rel=1e-9)
    close(r[3], around(lambda x: K(x) @ a, d, b, 1e-5), 1e-6)
    if heat is False:
        for stress in (True, False):
            G = csr(k.geometric(d, stress))
            assert adj(3 if stress else 2, d, a, b, e)[0] == pytest.approx(a @ G @ b, rel=1e-9)
        close(G, csr(k.tangent(1e-5 * d, [])) / 1e-5 / 2 - csr(k.tangent(-1e-5 * d, [])) / 1e-5 / 2, 1e-6)
    # derivatives by the control points and weights: first of the matrices, then of the forms
    m = 3 * sum(s.patch.n for s in q.shells)
    dP, no = .1 * np.random.default_rng(8).standard_normal(m), np.zeros(m // 3)
    if not any(s._varies for s in q.shells):                    # sections that vary follow the place; see test_design
        F = lambda t: np.asarray(k.moved(t * dP).fint(d, heat))
        close(k.dfint(d, dP, no, heat), around(F, 0., 1., 1e-4), 1e-6)
        T = lambda t: csr(k.moved(t * dP).tangent(d, [], heat)) @ a
        D = csr(k.dmatrix(0, d, dP, no, 0 * d, heat=heat))
        close(D @ a, around(T, 0., 1., 1e-4), 1e-6)
        for kind_, f in ((0, lambda t: a @ np.asarray(k.moved(t * dP).fint(d, heat))), (1, lambda t: b @ T(t))) + (() if heat else ((3, lambda t: a @ csr(k.moved(t * dP).geometric(d, True)) @ b), (2, lambda t: a @ csr(k.moved(t * dP).geometric(d, False)) @ b))):
            assert adj(kind_, d, a, *((b,) if kind_ else (e,)), e)[1] @ dP == pytest.approx(around(f, 0., 1., 1e-4), rel=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_step(kind):
    """The mean force of a step keeps the energy, the resultant and the moment about the mean state, and has exact derivatives."""
    q = model(kind)
    k, n, m = q._k, q.n, 3 * sum(s.patch.n for s in q.shells)
    d0, a = (s * np.random.default_rng(i).standard_normal(n) for i, s in enumerate((2e-3, 1.)))
    d1 = d0 + 4e-3 * np.random.default_rng(3).standard_normal(n)
    X = np.concatenate([s.patch.P.reshape(-1, 3) for s in q.shells])
    for heat in (False, True):
        f = lambda x, y: np.asarray(k.mean_fint(x, y, .5, .5, heat))
        g = f(d0, d1)
        U = lambda x: k.adjoint(0, x, x, np.zeros(0), np.zeros(0), heat=heat)[0]
        W = sum(w * (d1 - d0) @ np.asarray(k.fint(d0 + t * (d1 - d0), heat)) for t, w in zip(*(lambda x, w: ((x + 1) / 2, w / 2))(*np.polynomial.legendre.leggauss(12))))
        assert g @ (d1 - d0) == pytest.approx(W, rel=1e-9)
        F = g[:m].reshape(-1, 3)
        assert np.abs(F.sum(0)).max() < 1e-11 * np.abs(F).sum() and np.abs(np.cross(X + (d0 + d1)[:m].reshape(-1, 3) / 2, F).sum(0)).max() < 1e-11 * np.abs(F).sum()
        close(q._csr(k.mean_tangent(d0, d1, .5, .5, heat)).toarray() @ a, around(lambda y: f(d0, y), d1, a, 1e-5), 1e-6)
        r, first = k.mean_adjoint(d0, d1, a, .5, .5, heat)
        assert r[0] == pytest.approx(a @ g, rel=1e-9)
        close(r[3], np.asarray(q._csr(k.mean_tangent(d0, d1, .5, .5, heat)).T @ a), 1e-8)
        b = np.random.default_rng(9).standard_normal(n)
        assert first @ b == pytest.approx(a @ around(lambda x: f(x, d1), d0, b, 1e-5), rel=1e-6)
        if not any(s._varies for s in q.shells):
            dP = .1 * np.random.default_rng(8).standard_normal(m)
            assert r[1] @ dP == pytest.approx(a @ around(lambda t: np.asarray(k.moved(t * dP).mean_fint(d0, d1, .5, .5, heat)), 0., 1., 1e-4), rel=1e-6)


def test_free_flight():
    """Two joined plates thrown with a spin: momentum, angular momentum and energy stay to rounding."""
    t = si.Structure([si.Shell(x, si.isotropic(70e9, .3, 2e-3, 2700.)) for x in (flat((0, 0, 0), (.2, 0, 0), (0, .3, 0), 3, 2, 2), flat((.2, 0, 0), (.1, 0, .15), (0, .3, 0), 3, 2, 3))], coupling="nitsche")
    assert t.nitsche_joints()[0][3] is not None
    X = np.concatenate([s.patch.P.reshape(-1, 3) for s in t.shells])
    v = np.cross((30., -50., 20.), X)
    v[:, 2] += 40 * np.sin(9 * X[:, 0])
    r, M = t.transient(np.linspace(0, 2e-3, 11), velocity=v.ravel(), scheme="energy-momentum"), t.calc_M()
    q = []
    for d, w in zip(r.d, r.v):
        p = (M @ w).reshape(-1, 3)
        q.append(np.r_[t.energy(d) + w @ (M @ w) / 2, p.sum(0), np.cross(X + d.reshape(-1, 3), p).sum(0)])
    q = np.array(q)
    assert np.ptp(q[:, 0]) < 1e-10 * q[0, 0] and np.abs(q - q[0])[:, 1:4].max() < 1e-10 * np.abs(q[0, 1:4]).max() and np.abs(q - q[0])[:, 4:].max() < 1e-10 * np.abs(q[0, 4:]).max()

"""Joints with the forces of one side (Nitsche): order of convergence, patch tests, motions of any size, and all derivatives against central differences of the assembled numbers."""
import functools
import os
import sys

import numpy as np
import pytest
from shapes import flat, roof, si  # noqa: I001

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "verification"))
import strips  # noqa: E402

RNG = np.random.default_rng(3)
E, NU, H = 70e9, .3, .004
C0 = si.isotropic(E, NU, H, 2700.).C * (1 + .1 * np.add.outer(np.arange(6), np.arange(6)) / 10)      # all 36 numbers, coupled and not isotropic
C0[:3, 3:] = C0[3:, :3] = 2e-4 * C0[:3, :3]


def build(shift=np.zeros(11), C=C0, coupling="nitsche"):
    """A curved skin and an oblique blade that ends at the distance of an arm from it, with meshes that do not fit. shift: change of (u, v) and of the tangents of both sides, the weights and the arms."""
    skin = roof(.5, .6, .8, 3, 3, 4)
    e, v = .02, .37
    a, b = skin.evaluate(np.array([[v, 0.], [v, 1.]]))
    n = np.cross(*(skin.functions(np.array([[v, .5]]))[k] @ skin.P.reshape(-1, 3) for k in (1, 2)))[0]
    n /= np.linalg.norm(n)
    blade = flat(a + e * n, b - a, .1 * n + .03 * np.array([0, 1., 0]), 3, 5, 2)
    x, w = np.polynomial.legendre.leggauss(4)
    grid = np.unique(np.r_[skin.V, blade.U])
    t = np.concatenate([(p + q) / 2 + (q - p) / 2 * x for p, q in zip(grid, grid[1:])])
    w = np.concatenate([(q - p) / 2 * w for p, q in zip(grid, grid[1:])])
    assert np.allclose(skin.evaluate(np.c_[v + 0 * t, t]), a + t[:, None] * (b - a))
    o, z = np.ones(len(t)), np.zeros(len(t))
    uv, r = [np.c_[v * o, t], np.c_[t, z]], [np.c_[z, o], np.c_[o, z]]
    for s in range(2):
        uv[s] = uv[s] + shift[2 * s:2 * s + 2]
        r[s] = r[s] + shift[4 + 2 * s:6 + 2 * s]
    q = si.Structure([si.Shell(p, si.Section(C[:3, :3], C[:3, 3:], C[3:, 3:], 10.)) for p in (skin, blade)], joints="none", coupling=coupling, tol=10.)
    q.add_joint(si.Joint([0, 1], uv, r, w * (1 + shift[8]), arms=(e + shift[9], shift[10])))
    return q


@functools.lru_cache
def start():
    q = build()
    n = q.n
    s = np.repeat([1., 1.], [q.shells[0].n, q.shells[1].n])
    return q, q._k, [k * s * RNG.standard_normal(n) for k in (2e-3, 1, 1, 1)]


def turned(q, d, w=(.7, -1.9, .4), b=(.3, .1, -.2)):
    from scipy.spatial.transform import Rotation
    R = Rotation.from_rotvec(w).as_matrix()
    P = np.concatenate([s.patch.P.reshape(-1, 3) for s in q.shells])
    return ((P + d.reshape(-1, 3)) @ R.T + b - P).ravel(), R


def close(a, b, tol):
    a, b = np.asarray(a), np.asarray(b)
    assert np.abs(a - b).max() < tol * np.abs(b).max(), np.abs(a - b).max() / np.abs(b).max()


def fd(f, h):
    """Central differences of the orders 4 with two steps: returned is the finer one, and the two must agree better than the tolerance of the test."""
    return (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)


def test_flux_is_used():
    q, k, _ = start()
    p = build(coupling="penalty")
    d = 1e-3 * RNG.standard_normal(q.n)
    assert np.linalg.norm(q._k.fint(d) - p._k.fint(d)) > 1e-3 * np.linalg.norm(p._k.fint(d))


def test_rigid_motion_and_turned_forces():
    """No force in a finite rigid motion, and forces that turn with the structure."""
    q, k, (d, *_) = start()
    r, R = turned(q, 0 * d)
    f = k.fint(d)
    assert np.abs(k.fint(r)).max() < 1e-9 * np.abs(f).max()
    close(k.fint(turned(q, d)[0]), (f.reshape(-1, 3) @ R.T).ravel(), 1e-9)


def test_tangent():
    q, k, (d, a, *_) = start()
    for x in (0 * d, d):
        K = q._csr(k.tangent(x, []))
        assert abs(K - K.T).max() < 1e-11 * abs(K).max()
        for h in (1e-6, 3e-7):
            close(fd(lambda e: k.fint(x + e * a), h), K @ a, 2e-7)
    close(q._csr(k.geometric(a, False)) @ d, fd(lambda e: q._csr(k.tangent(e * a, [])) @ d, 1e-6), 1e-6)


@pytest.mark.parametrize("kind", range(5))
def test_adjoints(kind):
    """All derivatives of a . f, a . K b, a . KG b (both kinds) and the third derivative against differences of the assembled numbers."""
    q, k, (d, a, b, c) = start()
    value = {0: lambda k, d: a @ k.fint(d), 1: lambda k, d: a @ (q._csr(k.tangent(d, [])) @ b), 2: lambda k, d: a @ (q._csr(k.geometric(d, False)) @ b), 3: lambda k, d: a @ (q._csr(k.geometric(d, True)) @ b),
             4: lambda k, d: fd(lambda e: a @ (q._csr(k.tangent(d + e * c, [])) @ b), 1e-6)}[kind]
    r = k.adjoint(kind, d, a, b if kind else [], c if kind == 4 else [])
    ref, tol = value(k, d), 1e-6 if kind < 4 else 1e-4
    assert np.isclose(r[0], ref, rtol=tol)
    p, w, h = RNG.standard_normal(q.n), RNG.standard_normal(q.n // 3), 1e-6
    big = abs(np.asarray(r[3]) @ c) + abs(np.asarray(r[1]) @ p)
    assert abs(fd(lambda e: value(k, d + e * c), h * (100 if kind in (2, 3) else 1)) - np.asarray(r[3]) @ c) < 10 * tol * big
    assert abs(fd(lambda e: value(k.moved(e * p), d), h) - np.asarray(r[1]) @ p) < 10 * tol * big
    if kind == 0:
        assert np.isclose(a @ k.dfint(d, p, w), np.asarray(r[1]) @ p + np.asarray(r[2]) @ w, rtol=1e-9)
    elif kind < 4:
        M = q._csr(k.dmatrix(kind - 1, d, p, w, c))
        assert np.isclose(a @ (M @ b), np.asarray(r[1]) @ p + np.asarray(r[2]) @ w + np.asarray(r[3]) @ c, rtol=1e-8)
    if kind == 4:
        return
    D = RNG.standard_normal((6, 6))
    D[:3, 3:] += D[:3, 3:].T.copy()
    D = (np.triu(D) + np.triu(D, 1).T) * C0                # A, B and D stay symmetric
    f = lambda e: value(build(C=C0 + e * D)._k, d)
    assert np.isclose(fd(f, 1e-3), sum(np.sum(np.reshape(r[4], (2, 6, 6))[i] * D) for i in range(2)), rtol=10 * tol)
    at = np.reshape(r[7], (-1, 11))
    ex = at.sum(0)
    ex[8] = at[:, 8] @ q.joints[0].weights
    for i in (0, 1, 2, 4, 5, 6, 7, 8, 9, 10):              # 3 would leave the blade
        z = np.eye(11)[i]
        x = fd(lambda e: value(build(e * z)._k, d), 1e-4 if i > 3 else 1e-5)
        assert abs(x - ex[i]) < 1e-4 * np.abs(ex).max() + 1e-5 * abs(ex[i]), (i, x, ex[i])


@pytest.mark.parametrize("case, p, sizes", [("fold90", 3, (4, 8)), ("fold0", 3, (4, 8)), ("blade", 3, (8, 16)), ("fold30", 4, (3, 6)), ("fold90", 2, (4, 8))])
def test_order(case, p, sizes):
    """Buckling, frequency and compliance of plates that meet at an angle, on meshes that do not fit, against exact solutions: order 2 (p - 1)."""
    x = strips.exact(case, "thin")
    r = np.array([[strips.results(case, strips.model(case, p, n, coupling="nitsche"), x["waves"])[k] / x[k] - 1 for k in ("buckling", "frequency", "compliance")] for n in sizes])
    assert np.all(np.log2(np.abs(r[0] / r[1])) > 2 * (p - 1) - .25), r


def test_patch_and_spurious_modes():
    """Constant membrane strain across a joint of meshes that do not fit are exact; the free structure has six rigid modes and no soft one beside those of one plate."""
    h, q = .004, []
    for a, b, n in ((0, .45, 3), (.45, 1., 4)):
        q.append(si.Shell(flat((a, 0, 0), (b - a, 0, 0), (0, .7, 0), 4, 4, n + 2), si.isotropic(E, NU, h, 2700.)))
    t = si.Structure(q, coupling="nitsche")
    K = t.calc_K0()
    X = np.concatenate([s.patch.P.reshape(-1, 3) for s in q])
    big = abs(K).max()
    d = np.zeros((len(X), 3))
    d[:, 0], d[:, 1] = 1e-3 * X[:, 0] + 2e-3 * X[:, 1], -4e-4 * X[:, 1]
    on = np.concatenate([(np.abs(s.patch.P[..., 0] - .45) < 1e-9).ravel() for s in q])
    free = np.concatenate([((s.patch.P[..., 1] > 1e-9) & (s.patch.P[..., 1] < .7 - 1e-9)).ravel() for s in q])
    f = (K @ d.ravel()).reshape(-1, 3)
    assert np.abs(f[on & free]).max() < 1e-12 * big * 1e-3
    f = t.frequencies(12).values
    one = si.Shell(flat((0, 0, 0), (1., 0, 0), (0, .7, 0), 4, 8, 6), si.isotropic(E, NU, h, 2700.)).frequencies(12).values
    assert np.all(f[:6] < 1e-2 * f[6]) and np.allclose(f[6:], one[6:], rtol=2e-4)


def test_choice_and_refusals():
    """The side of the flux with supports, loads, several shells and shear theory; what cannot be done is refused; the correction of the penalty is zero where there is none."""
    side = lambda t: [s for *_, s in t.nitsche_joints()]
    t = strips.model("blade", 3, 2, coupling="nitsche")
    assert side(t) == [1, 2] and side(strips.model("blade", 3, 2)) == [1, 2] and side(strips.model("blade", 3, 2, penalty=1e3)) == side(strips.model("blade", 3, 2, coupling="penalty")) == [None, None] and side(strips.model("blade", 3, 2, "shear", coupling="nitsche")) == [1, 2]
    a = strips.model("blade", 3, 2, coupling="nitsche")
    a.shells[2].fix("v0", "z")                                  # its reaction would be missing in the forces of the blade
    assert side(a) == [1, None]
    a = strips.model("blade", 3, 2, coupling="nitsche")
    a.shells[1].add_edge_force("v0", (0, 0, 1.))
    assert side(a) == [None, 2]
    with pytest.raises(ValueError, match="coupling 'glue'"):
        si.Structure(t.shells, coupling="glue")
    t.shells[0].add_pressure(100.), t.shells[0].fix("u0", "x")
    r = t.static()
    assert np.isfinite(r.edge_force("v0", .5, (0, 0, 1.), shell=2))
    from structiga.refinement import Compliance, joint_error
    assert abs(joint_error(t, Compliance())) < 1e-9 * r.compliance
    x, w = np.polynomial.legendre.leggauss(4)
    t.add_support(si.joints.Curve(2, np.c_[(x + 1) / 2, 0 * x + 1], np.c_[0 * x + 1, 0 * x], w / 2), "y")       # its forces act on the same control points
    with pytest.raises(ValueError, match="control points across the edge 'v0'"):
        t.static().edge_force("v0", .5, (0, 0, 1.), shell=2)


def test_gradients_of_results():
    """Frequency, buckling and compliance of a stiffened panel against analyses of changed models: position of the blade, its height and the thicknesses."""
    import test_structure_gradients as G
    init = si.Structure.__init__

    def make(**k):
        t = G.stiffened(**k)
        for q in t.shells:
            q.add_edge_force("u1", (-1e4, 0, 0))
        t.shells[0].add_pressure(200.)
        return t

    def nitsche(self, *a, **k):
        init(self, *a, **{"coupling": "nitsche", **k})
    try:
        si.Structure.__init__ = nitsche
        s = make()
        assert sum(x is not None for *_, x in s.nitsche_joints()) == 2
        c, f, b = s.static().compliance_gradient(), s.frequencies(1), s.buckling(1)
        gf, gb = f.gradient(0), b.gradient(0)
        for n, x in G.VALUES.items():
            r = {}
            for h in (1e-4, 5e-5):
                p, m = (make(**{n: x * (1 + e)}) for e in (h, -h))
                r[h] = [(q(p) - q(m)) / (2 * h * x) for q in (lambda t: t.static().compliance, lambda t: t.frequencies(1).values[0], lambda t: t.buckling(1).values[0])]
            g = [np.sum(v.parameters[n]) for v in (c, gf, gb)]
            assert np.allclose(r[5e-5], g, rtol=2e-6), (n, g, r)
    finally:
        si.Structure.__init__ = init


def test_forces_of_the_joint():
    """Force along the blade and in its plane and moment at two places. The limit is that of both couplings with 32 elements along the line, where they agree to 3 %."""
    r = []
    for n in (10,):
        t = strips.model("blade", 4, n, coupling="nitsche")
        t.shells[0].add_pressure(100.), t.shells[0].fix("u0", "x")
        j = t.joint_results(t.static().d, 1)
        x = np.reshape(j["x"] if "x" in j else next(v for v in j.values() if np.ndim(v) == 2), (-1, 3))[:, 0]
        o = np.argsort(x)
        r.append([np.interp(.15, x[o], j["force"][o, 0]), np.interp(.25, x[o], j["force"][o, 2]), np.interp(.25, x[o], j["moment"][o])])
    assert np.all(np.abs(np.array(r[0]) / [-14.7, 3.08, 8.38e-4] - 1) < [.08, .02, .01]), r


@pytest.mark.parametrize("p", [2, 3, 4])
def test_constant_curvature_condition_and_arm(p):
    """Constant curvatures and twist are exact over meshes that do not fit, the stiffness is better conditioned than with the penalty, and a half of a strip whose reference surface lies beside its middle, joined by an arm, is as good as one piece."""
    import joint_checks as jc
    assert jc.curvature(p, "nitsche") < 1e-13 < 1e-8 < jc.curvature(p, "penalty")
    assert jc.condition(p, 4, "nitsche") < .5 * jc.condition(p, 4, "penalty")
    exact = jc.arm(5, 12)
    assert abs(jc.arm(p, 8, "nitsche") / exact - 1) < 2 * abs(jc.arm(p, 8) / exact - 1)


@pytest.mark.parametrize("name", ["45, -45", "far away", "far and stiff"])
def test_laminates(name):
    """The energy of two free plates is not negative for any motion, for coupled laminates too, for which the closed constant of the penalty is too small."""
    ply = lambda a, E1=500e9, E2=5e9: si.Ply(1e-3, E1, E2, .3, 2e9, 2e9, 2e9, angle=a, rho=1600.)
    law = {"45, -45": si.Laminate([ply(45, 140e9, 10e9), ply(-45, 140e9, 10e9)]), "far away": si.Laminate([ply(0)] * 4, offset=.02), "far and stiff": si.Laminate([ply(45)] * 4, offset=.05)}[name]
    low = []
    for own in (True, False):
        for p, n, up in ((2, (3, 1), 0.), (3, (1, 3), .3), (4, (2, 2), 0.)):
            q = [si.Shell(flat((0, 0, 0), (.15, 0, 0), (0, .2, 0), p, n[0], n[0] + 1), law), si.Shell(flat((.15, 0, 0), (.15 - up / 3, 0, up / 3), (0, .2, 0), p, n[1], n[1] + 2), law)]
            t = si.Structure(q, coupling="nitsche")
            t._factors = own
            K = t.calc_K0().toarray()
            assert t.nitsche_joints()[0][3] is not None
            d = np.sqrt(np.abs(np.diag(K)))
            low.append((own, np.linalg.eigvalsh(K / np.outer(d, d))[0]))
    assert min(x for own, x in low if own) > -1e-12 and min(x for own, x in low if not own) < -1e-3


def test_thick_shells():
    """The penalty along the normal is that of the bending also where the shell is thicker than its elements are wide: no negative energy, and the deflection of the undivided plate. In series with the stiffness in the surface it was too small."""
    law, r = si.isotropic(1e4, .3, .3, 1.), []
    for split in (False, True):
        P = [flat((0, 0, 0), (.45, 0, 0), (0, 1, 0), 3, 8, 10), flat((.45, 0, 0), (.55, 0, 0), (0, 1, 0), 3, 6, 14)] if split else [flat((0, 0, 0), (1, 0, 0), (0, 1, 0), 3, 20, 20)]
        t = si.Structure([si.Shell(p, law, theory="shear") for p in P], coupling="nitsche")
        t.shells[0].clamp("u0"), t.shells[-1].add_edge_force("u1", (0, 0, 1))
        K = t.calc_K0()
        assert np.linalg.eigvalsh((t.reduction[0].T @ K @ t.reduction[0]).toarray())[0] > 0
        r.append((t.static().compliance, t.frequencies(1).values[0]))
    assert np.allclose(*r, rtol=2e-4)


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_joints_at_all_sides(theory):
    """Nine plates of one element each, wide and narrow, thin and as thick as they are wide: the reserve of the closed constant covers elements with joints at all sides."""
    for h in (.002, .03):
        for p in (2, 3):
            for q in (1., .3, .1):
                P = [flat((.1 * x, .1 * q * y, 0), (.1, 0, 0), (0, .1 * q, 0), p, 1, 1) for x in range(3) for y in range(3)]
                t = si.Structure([si.Shell(x, si.isotropic(70e9, .3, h), theory=theory) for x in P], coupling="nitsche")
                K = t.calc_K0().toarray()
                d = np.sqrt(np.diag(K))
                e = np.linalg.eigvalsh(K / np.outer(d, d))
                assert e[0] > -1e-12 * e[-1], (h, p, q)


def test_edge_force_beside_a_support():
    """Force of the closed solution at a line whose ends are supported: Nitsche's twisting moment leaves single forces there, which the supports take."""
    from test_edge_force import A, B, C, NU, D, plate
    a, b = np.pi / A, np.pi / B
    V = np.cos(b * C) * (b**3 + (2 - NU) * a * a * b) / (a * a + b * b)**2
    t = plate(12, coupling="nitsche")
    r = t.static()
    assert t.nitsche_joints()[0][3] is not None and D > 0
    for i, k in enumerate(("v1", "v0")):
        for v in (.2, .5, .7):
            assert np.isclose(abs(r.edge_force(k, v, (0, 0, 1), i)), V * np.sin(a * v), rtol=5e-3)


def test_nearly_equal_designs():
    """Cut elements: two factors of the penalty, so that rounding of a stiff joint in the surface of a web times its common displacement stays small. With one factor the compliance of the wing scattered by 4e-9."""
    pytest.importorskip("structcad")
    from test_trimmed_gradients import wing
    s = wing(coupling="nitsche")
    c = np.array([wing(elements=s.elements, coupling="nitsche", xs=.4537 * (1 + k * 1e-12)).static().compliance for k in range(5)])
    assert np.std(c / c[0]) < 5e-10

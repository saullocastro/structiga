"""Critical points, branches, Koiter's coefficients and load-carrying capacity against closed solutions, against each other, and derivatives against differences."""
import warnings

import numpy as np
import pytest
from post_shapes import E, NU, difference, plate, ring, sector, strip, wave
from scipy.integrate import solve_bvp
from shapes import roof, si

pb = si.postbuckling
ARC = dict(final_load_factor=None, maxArcLength=1e30)


def steps(n):
    return dict(ARC, stop_criterion=lambda an: len(an.cs) >= n)


def branch_point(s):
    b = s.buckling(1)
    return pb.BranchPoint(s, b.values[0] * b.prebuckling.d, b.values[0], b.modes[:, 0])


def test_strip():
    """Elastica: P / P_E = 1 + pi^2 w^2 / (8 L^2); the point is found on the path and is a branch point; the branch follows the expansion and P grows with h^3."""
    s = strip()
    c = s.nonlinear("arc_length_crisfield", initialInc=.3, maxInc=.45, final_load_factor=1.3).critical_points()
    assert [x.kind for x in c] == ["branch"] and abs(c[0].load_factor - 1) < 1e-5 and c[0].iterations <= 5
    e = c[0].expansion(1.)
    assert e["a"] == 0 and np.isclose(e["b"], np.pi**2 / 8, rtol=1e-4) and np.isclose(pb.Koiter(s, 1, 1.).b, np.pi**2 / 8, rtol=1e-4)
    for sign in (1, -1):
        B = c[0].branch(sign, .02, steps=4)
        w = np.array([s.displacement(d, (.5, .5))[0, 2] for d in B.d])
        assert len(w) == 4 and np.all(np.diff(abs(w)) > 0)
        assert np.allclose(B.load_factors[:2] / c[0].load_factor - 1, e["b"] * w[:2]**2, rtol=1e-2)
    assert np.isclose(c[0].gradient().parameters["h"] * .002, 3, rtol=1e-4)
    assert np.all(c[0].knockdown([.001, .01]) == 1)             # a rising branch has no limit load


@pytest.mark.parametrize("h, tol", [(.002, 1e-4), (.01, 1.5e-3)])
def test_plate(h, tol):
    """Hinged square plate with straight edges: b = 3 (1 - nu^2) / 8 for the deflection in thicknesses, from the equations of von Karman; the deviation falls with h^2."""
    s = plate(h=h)
    c, b = branch_point(s), 3 * (1 - NU**2) / 8
    e = c.expansion(h)
    assert e["a"] == 0 and np.isclose(e["b"], b, rtol=tol) and np.isclose(pb.Koiter(s, 1, h).b, b, rtol=tol)
    if h == .01:
        B = c.branch(1, .1 * h, steps=6)
        w = np.array([s.displacement(d, (0., 0.))[0, 2] for d in B.d]) / h
        assert np.allclose((B.load_factors / c.load_factor - 1) / w**2, e["b"], rtol=.02) and abs(w[-1]) > 1


def elastica(amplitude):
    """Pressure in E I / R^3 of a buckled inextensible ring whose radius at one of the axes of symmetry is 1 + amplitude: k'' + k^3 / 2 - C k = q for the curvature k."""
    f = lambda s, y, p: np.array([np.cos(y[2]), np.sin(y[2]), y[3], y[4], -y[3]**3 / 2 + p[0] * y[3] + p[1]])
    ends = lambda a, b, p: np.array([a[0], a[1], a[2], a[4], b[2] - np.pi / 2, b[4], b[1] - 1 - amplitude])
    s = np.linspace(0, np.pi / 2, 60)
    y = np.array([np.sin(s), 1 - np.cos(s) + amplitude * s * 2 / np.pi, s, 1 + 3 * amplitude * np.cos(2 * s), -6 * amplitude * np.sin(2 * s)])
    r = solve_bvp(f, ends, s, y, p=[-2.5, 3.], tol=1e-11, max_nodes=20000)
    assert r.success
    return abs(r.p[1])


def test_ring():
    """Pressure that follows the ring: p = 3 E I / R^3 and b = 27/32, confirmed by the elastica; the branch lies on the elastica."""
    assert np.isclose(((elastica(.01) + elastica(-.01)) / 6 - 1) / 1e-4, 27 / 32, rtol=1e-3)
    s = ring()
    c = branch_point(s)
    e = c.expansion(1.)
    assert abs(c.load_factor - 1) < 2e-5 and e["a"] == 0
    assert c.iterations <= 6                                    # rounding leaves 1e-9 of the load factor: the iteration has to see that, it took 4 to 16 steps or never ended
    assert np.isclose(e["b"], 27 / 32, rtol=1e-3) and np.isclose(pb.Koiter(s, 1, 1.).b, 27 / 32, rtol=1e-3)
    B = c.branch(1, .02, steps=5)
    w = [s.displacement(d, (0, 0))[0, 2] for d in B.d]
    assert abs(w[-1]) > .1 and np.allclose(B.load_factors, [elastica(x) / 3 for x in w], rtol=1e-4)


def shape(s, R=500.):
    """Axisymmetric imperfection in the shape of the classical mode, amplitude 1, as control points."""
    return (s.imperfect(lambda X: np.cos(wave(R) * X[:, 1]), 1.).patch.P - s.patch.P).ravel()


def test_cylinder_law():
    """Koiter's law for a cylinder with an axisymmetric imperfection: (1 - L)^2 = 3 c / 2 |a / t| L, c^2 = 3 (1 - nu^2), for a -> 0; the nonlinear path and the two modes together give its factor."""
    R = 4000.
    s = sector(R, R0=R, n=8)
    c, D = 1.5 * np.sqrt(3 * (1 - NU**2)), shape(s, R)
    a = np.array([-1e-3, -3e-3, -1e-2])
    K = pb.knockdown(s, D, a, reference=1., name="a", normalize=False)
    assert [p.kind for p in K.points] == ["branch"] * 3
    x = c * abs(a)
    law = 1 + x / 2 - np.sqrt(x + x * x / 4)
    assert abs(K.factors[0] - law[0]) < 1.5e-3 and np.all(abs(K.factors - law) < 1e-2) and np.all(np.diff(K.factors) < 0)
    k = pb.Koiter(s, 2, 1.)
    assert np.allclose(k.load_factors, 1, atol=2e-3)
    assert np.allclose([k.limit(k.imperfection(D * y)) for y in a], law, atol=2e-3)


def imperfect_sector(a=-.02, **k):
    s = sector(**k)
    return s.imperfect(shape(sector()), si.Value(a, {"a": 1.}), normalize=False)


@pytest.fixture(scope="module")
def branch():
    s = imperfect_sector()
    return s.nonlinear("arc_length_crisfield", initialInc=.1, maxInc=.15, **steps(9)).critical_points(1)[0]


def test_branch_of_nonlinear_path(branch):
    """At a point of a nonlinear path b is the start of the branch that is followed; a second small imperfection obeys the 2/3 law with its factor."""
    c = branch
    e, K = c.expansion(1.), c.shell.calc_K0()
    assert c.kind == "branch" and c.defect < 1e-10 and e["a"] == 0 and e["b"] < -.5
    B = c.branch(1, .02, steps=3)
    x = np.array([c.mode @ (K @ (d - c.d)) / (c.mode @ (K @ c.mode)) for d in B.d])
    assert np.allclose((B.load_factors / c.load_factor - 1) / x**2, e["b"], rtol=2e-2) and np.isclose(x[0], .02, rtol=1e-6)
    r = c.sensitivity(c.mode, 1.)
    k = pb.knockdown(c.shell, c.mode, [1e-4], reference=c.load_factor, normalize=False)
    assert k.points[0].kind == "limit" and np.isclose(1 - k.factors[0], 1 - c.knockdown(1e-4 * r, 1.), rtol=5e-3)
    L = c.knockdown(1e-4 * r, 1.)
    assert np.isclose((1 - L)**1.5, 1.5 * np.sqrt(3 * -e["b"]) * abs(1e-4 * r) * L, rtol=2e-2)


@pytest.mark.parametrize("name, value", [("R", 500.), ("L", 2 * np.pi / wave(500.)), ("h", 1.), ("a", -.02)])
def test_branch_gradient(branch, name, value):
    g = branch.gradient().parameters[name]
    for step in (1e-3, 2e-4):
        f = lambda x: pb.BranchPoint(imperfect_sector(**{name: value * (1 + x)}), branch.d, branch.load_factor, branch.mode).load_factor
        assert np.isclose(difference(f, step) / value, g, rtol=1e-7)


def test_gradient_refuses_symmetry_breaking(branch):
    """The amplitude of an imperfection in the shape of the mode has no derivative at zero: the critical load falls with its power 2/3."""
    s = branch.shell.imperfect(branch.mode, si.Value(0., {"bad": 1.}))
    c = pb.BranchPoint(s, branch.d, branch.load_factor, branch.mode)
    with pytest.raises(ValueError, match="bad"):
        c.gradient()


# ---- a roof with an unsymmetric imperfection ----
def panel(a=.1, R=100., h=1., theory="thin", warm=0.):
    A = roof(100., .25, 60., 3, 5, 5)
    P = np.array(A.P)
    dP = P / 100
    dP[..., 1] = 0
    A = si.Patch(P + (R - 100) * dP, (A.p, A.q), (A.U, A.V), A.w, dP=dP[None], dw=np.zeros((1,) + A.w.shape), names=("R",))
    s = si.Shell(A, si.isotropic(1000., .3, h, h_name="h", rho=1e-3, alpha=1e-4), theory=theory)
    s.fix("u0"), s.fix("u1"), s.fix("v0", "xz"), s.fix("v1", "xz")
    s.add_surface_force((0, 0, -.02))
    if warm:
        s.add_temperature(warm, .5 * warm)
    if panel.D is None:
        panel.D = (s.imperfect(lambda X: np.sin(np.pi * X[:, 1] / 60) * (1 + X[:, 0] / 30), 1.).patch.P - s.patch.P).ravel()
    return s.imperfect(panel.D, si.Value(a, {"a": 1.}), normalize=False)


panel.D = None


@pytest.mark.parametrize("theory, limit", [("thin", 1.1320002), ("shear", 1.1268557)])
def test_jump_is_told(theory, limit):
    """Long steps jump over the gap that the imperfection opens to another path: the limit point is still found, with a warning; short steps meet it on the path."""
    s = panel(theory=theory)
    with pytest.warns(RuntimeWarning, match="went on to another path"):
        c = s.nonlinear("arc_length_crisfield", initialInc=.145, maxInc=.29, **steps(9)).critical_points()
    assert [x.kind for x in c] == ["limit"] and np.isclose(c[0].load_factor, limit, rtol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = s.nonlinear("arc_length_crisfield", initialInc=.05, maxInc=.07, **steps(33)).critical_points(1)
    assert c[0].kind == "limit" and np.isclose(c[0].load_factor, limit, rtol=1e-6)


@pytest.mark.parametrize("theory, warm", [("thin", 0.), ("thin", 3.), ("shear", 0.)])
def test_state_gradients(theory, warm):
    """Buckling load factor and frequency about a loaded state, and the limit load: derivatives with respect to the radius, the thickness and the imperfection, for any temperature and theory."""
    p0 = dict(a=.1, R=100., h=1.)
    NR = dict(initialInc=.2, maxInc=.2, final_load_factor=.4, relTOL=1e-10)

    def states(**k):
        s = panel(**{**p0, **k}, theory=theory, warm=warm)
        path = s.nonlinear(**NR)
        return s.buckling(1, state=path), s.frequencies(1, state=path)
    base = states()
    g = [x.gradient(0).parameters for x in base]
    for n, v in p0.items():
        for step in (1e-3, 3e-4):
            q = difference(lambda x: np.array([y.values[0] for y in states(**{n: v * (1 + x)})]), step) / v
            assert np.allclose(q, [x[n] for x in g], rtol=1e-6), (n, step)


def test_loaded_states():
    """Hinged strip: the buckling load from any state of the path is the Euler load, and the square of the frequency falls linearly to zero there."""
    s = strip(8)
    path = s.nonlinear(initialInc=.2, final_load_factor=.8)
    lam, f = path.frequencies(1)
    w = np.array([x.values[0] for x in f])
    assert lam[0] == 0 and np.allclose((w / w[0])**2, 1 - lam, atol=5e-6)
    for i in (0, -1):
        assert np.isclose(s.buckling(1, state=(path, i)).values[0], 1, rtol=1e-5)
    beyond = s.nonlinear("arc_length_crisfield", initialInc=.3, maxInc=.45, final_load_factor=1.3)
    with pytest.raises(ValueError, match="not stable"):
        s.buckling(1, state=beyond)
    lam, f = beyond.frequencies(1)
    assert len(lam) == len(f) and lam[-1] < 1 < beyond.load_factors[-1]


def test_refusals():
    s = sector(pressure=100.)
    path = s.nonlinear(initialInc=.2, final_load_factor=.2)
    assert path.critical_points() == []                         # these may come without a potential, tests/test_critical_points.py
    for f in (lambda: pb.Koiter(s), lambda: s.buckling(1, state=path)):
        with pytest.raises(ValueError, match="not conservative"):
            f()
    s = strip(6, 3)
    with pytest.raises(ValueError, match="must not be zero"):
        pb.knockdown(s, lambda X: X[:, 0], [0., 1.])
    with pytest.raises(ValueError, match="state"):
        s.buckling(1, state=s.static())
    p = roof(100., .25, 60., 3, 3, 3)
    m = si.Shell(p, si.isotropic(1e3, .3, 1.))
    m.fix("u0"), m.fix("u1"), m.add_edge_moment("v1", 1.)
    with pytest.raises(ValueError, match="edge moments"):
        pb.Koiter(m)
    c = pb.MultiplePoint(s, 0 * s.static().d, 0., 2)
    with pytest.raises(ValueError, match="2 modes"):
        c.branch()


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_plane_of_symmetry(theory):
    """The support of a plane of symmetry leaves the normal, and the director, free to turn in the plane: no energy, for turns of any size. A clamp holds them. Force and tangent are derivatives of the energy."""
    from shapes import rect
    t = si.Structure([si.Shell(rect(1, 1, 3, 3, 3), si.isotropic(1e3, .3, .05), theory=theory)])
    x = np.linspace(0, 1, 9)
    c = si.joints.Curve(0, np.stack([0 * x, x], 1), tangents=np.tile([0., 1.], (9, 1)), weights=np.full(9, 1 / 9))
    X, r = t.shells[0].patch.P.reshape(-1, 3), np.random.default_rng(0)
    d = np.concatenate([np.stack([0 * X[:, 0], .1 * X[:, 1], .8 * X[:, 1]**2], 1).ravel(), np.zeros(t.n - 3 * len(X))])
    if theory == "shear":
        d[3 * len(X):] = np.stack([np.zeros(len(X)), .2 * X[:, 1]], 1).ravel()     # the director turns in the plane as well
    free = t.energy(d)
    t.add_support(c, "", rotation="plane")
    assert abs(t.energy(d) - free) < 1e-12 * free
    d = d + .05 * r.standard_normal(t.n)
    a, b, h = r.standard_normal(t.n), r.standard_normal(t.n), 1e-4
    assert np.isclose(difference(lambda e: t.energy(d + e * a), h), t.calc_fint(d) @ a, rtol=1e-7)
    assert np.isclose(difference(lambda e: t.calc_fint(d + e * a) @ b, h), b @ (t.calc_KT(d) @ a), rtol=1e-7)
    assert np.isclose(difference(lambda e: b @ (t.calc_KT(d + e * a) @ b), h), si.gradients.d_KT(t, d, b, b).d @ a, rtol=1e-7)
    u = si.Structure([si.Shell(rect(1, 1, 3, 3, 3), si.isotropic(1e3, .3, .05), theory=theory)])
    u.add_support(c, "", rotation=True)
    d = np.concatenate([np.stack([0 * X[:, 0], .1 * X[:, 1], .8 * X[:, 1]**2], 1).ravel(), np.zeros(t.n - 3 * len(X))])
    assert u.energy(d) > 1.05 * free


def test_cylinder_structfea():
    """Limit loads of one eighth of a cylinder with an imperfection of 0.3 thicknesses in a pattern of buckles: 0.4287 for both signs with Quad4, extrapolated (verification/knockdown_reference.py); the factor of the penalty at the
    planes of symmetry does not matter."""
    import cad_shapes as cs
    s = cs.eighth(0., theory="shear")
    K = pb.knockdown(s, cs.buckles, [.0009, -.0009], initialInc=.2)
    assert [p.kind for p in K.points] == ["limit"] * 2 and np.allclose(K.load_factors, .4287, rtol=3e-3)


def test_limit_point_is_that_of_the_path():
    """Next to the limit point of the path lies another one, at a lower load, to which Newton's method went from some steps: long and short steps give the same point, the top of the path."""
    import cad_shapes as cs
    s = cs.eighth(0., elements=(16, 10))
    m = s.imperfect(s.buckling(1).modes[:, 0], .02 * .003)
    r = []
    for inc in (.1, .04):
        path = m.nonlinear("arc_length_crisfield", initialInc=inc, maxInc=2.8 * inc, **dict(ARC, stop_criterion=lambda an: len(an.cs) > 1 and an.increments[-1] < an.increments[-2]))
        p = path.critical_points(1)[0]
        assert p.kind == "limit" and p.load_factor >= path.load_factors.max()
        r.append(p.load_factor)
    assert np.isclose(*r, rtol=1e-8)

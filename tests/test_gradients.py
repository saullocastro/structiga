"""Derivatives with respect to control points, weights and CAD parameters, against differences and scaling laws."""
import numpy as np
import pytest
from shapes import quarter_roof, rect, roof, si
from structiga import gradients as gr
from test_linear import D, E, H, NU, RHO, lam_section
from test_patch import cad, curved

STEPS = (1e-2, 1e-3)


def fd(f, h):
    return (8 * (f(h) - f(-h)) - f(2 * h) + f(-2 * h)) / 12 / h


def direction(p, size=0.02, seed=5):
    r = np.random.default_rng(seed)
    return size * r.standard_normal(p.P.shape), size * r.standard_normal(p.w.shape)


def loads(s):
    s.add_pressure(2.0, follower=True)
    s.add_pressure(1.0)
    s.add_edge_moment("v1", .4)
    s.add_edge_force("u1", (1, -2, .5))
    s.add_surface_force((1, 2, 3))
    s.add_point_force((.3, .6), (3, 1, 2))
    return s


@pytest.mark.parametrize("sec", [lam_section(16., angle=25), lam_section(16., direction=(1, .2, .3))])
def test_matrices_and_vectors(sec):
    """All derivatives of the discrete quantities, in the adjoint and in the direct form, with weights changing as well."""
    p = curved().refine((3, 3), (2, 1))
    dP, dw = direction(p)
    make = lambda e=0.0: loads(si.Shell(p.moved(p.P + e * dP, p.w + e * dw), sec))
    s = make()
    r = np.random.default_rng(1)
    d, a, b, dd = .05 * r.standard_normal(s.n), r.standard_normal(s.n), r.standard_normal(s.n), .1 * r.standard_normal(s.n)
    along = lambda g, with_d=True: np.sum(g.P * dP) + np.sum(g.w * dw) + (g.d @ dd if with_d else 0)
    cases = [
        (gr.d_fint(s, d, a), lambda q, e: a @ q.calc_fint(d + e * dd), lambda: a @ gr.dfint_dp(s, (dP, dw), d) + a @ (s.calc_KT(d) @ dd)),
        (gr.d_KT(s, d, a, b), lambda q, e: a @ (q.calc_KT(d + e * dd) @ b), lambda: a @ (gr.dK_dp(s, (dP, dw), d, dd) @ b)),
        (gr.d_KG(s, d, a, b), lambda q, e: a @ (q.calc_KG(d + e * dd) @ b), lambda: a @ (gr.dKG_dp(s, (dP, dw), d, dd) @ b)),
        (gr.d_fext(s, a, d), lambda q, e: a @ q.calc_fext(d + e * dd), lambda: a @ gr.dfext_dp(s, (dP, dw), d) + a @ (s.calc_KL(d) @ dd))]
    for g, f, direct in cases:
        assert np.isclose(g.value, f(s, 0), rtol=1e-10)
        assert np.isclose(along(g), direct(), rtol=1e-10)
        for h in STEPS:
            assert np.isclose(along(g), fd(lambda e: f(make(e), e), h), rtol=1e-5 if h > 5e-3 else 1e-7)
    for rotary in (False, True):
        g = gr.d_M(s, a, b, rotary)
        assert np.isclose(along(g, False), a @ (gr.dM_dp(s, (dP, dw), rotary) @ b), rtol=1e-10)
        for h in STEPS:
            assert np.isclose(along(g, False), fd(lambda e: a @ (make(e).calc_M(rotary) @ b), h), rtol=1e-6)
    g = gr.d_mass(s)
    assert np.isclose(g.value, s.mass()) and np.isclose(along(g, False), fd(lambda e: make(e).mass(), 1e-3), rtol=1e-8)


def supported(p, sec=None):
    s = si.Shell(p, sec or si.isotropic(E, NU, H, RHO))
    s.clamp("u0")
    s.fix("u1", "yz")
    return s


def test_linear_results():
    """Compliance, displacement, frequency and buckling load of a clamped curved panel; the prestress changes with the shape."""
    p = roof(2, .5, 1.5, 3, 5, 4)
    dP, dw = direction(p, .003)

    def make(e=0.0):
        s = supported(p.moved(p.P + e * dP, p.w + e * dw))
        s.add_edge_force("u1", (-1e4, 0, 0))
        s.add_pressure(-2e3)
        return s
    s = make()
    r, b, f = s.static(), s.buckling(3), s.frequencies(3)
    uv, x = (.4, .7), (0, .3, 1)
    cases = [(r.compliance_gradient(), lambda s: s.static().compliance), (r.displacement_gradient(uv, x), lambda s: s.displacement(s.static().d, uv)[0] @ x)]
    cases += [(f.gradient(i), lambda s, i=i: s.frequencies(3).values[i]) for i in (0, 1)] + [(b.gradient(i), lambda s, i=i: s.buckling(3).values[i]) for i in (0, 1)]
    for g, v in cases:
        d = np.sum(g.P * dP) + np.sum(g.w * dw)
        assert np.isclose(g.value, v(s), rtol=1e-10)
        for h in (3e-2, 1e-2):
            assert np.isclose(d, fd(lambda e: v(make(e)), h), rtol=1e-4)


def test_scaling_laws():
    """Euler's theorem: frequencies of a flat plate and its buckling load per length go with the size to the power -2, so the gradient times P is -2 times the value."""
    p = rect(1, .7, 3, 6, 5)
    for h, tol in ((.01, 2e-4), (.001, 2e-6)):                                     # KG contains the strain at buckling, which adds a part of the order h^2
        s = supported(p, si.isotropic(E, NU, h, RHO))
        s.add_edge_force("u1", (-1.0, 0, 0))
        f, b = s.frequencies(2).gradient(0), s.buckling(2)
        assert np.isclose(np.sum(f.P * p.P), -2 * f.value, rtol=1e-8)
        for i in (0, 1):
            assert np.isclose(np.sum(b.gradient(i).P * p.P), -2 * b.values[i], rtol=tol)
    assert np.isclose(np.sum(gr.d_mass(s).P * p.P), 2 * s.mass(), rtol=1e-12)


def test_plate_length_against_formula():
    """Simply supported plate a x b: derivatives of the frequency and of the buckling load with respect to a, from the closed formulas."""
    a, b = 1.3, 1.0
    q = si.Patch(1, 1, [0, 0, 1, 1], [0, 0, 1, 1], [[[0, 0, 0], [0, b, 0]], [[a, 0, 0], [a, b, 0]]], dP=[[[[0, 0, 0]] * 2, [[1, 0, 0]] * 2]], names=["a"])
    s = si.Shell(q.refine((4, 4), (8, 8)), si.isotropic(E, NU, H, RHO))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "z")
    s.fix(0, "xy")
    s.fix(s.patch.edge("v0")[-1], "y")
    s.add_edge_force("u0", (1, 0, 0))
    s.add_edge_force("u1", (-1, 0, 0))
    c = np.sqrt(D / RHO / H) * np.pi**2
    g = s.frequencies(2).gradient(0)
    assert np.isclose(g.parameters["a"], -2 * c / a**3, rtol=1e-5)
    assert np.isclose(np.sum(g.base[0][1, :, 0]), g.parameters["a"], rtol=1e-12)
    N = s.buckling(2).gradient(0)                                                 # N = pi^2 D (1/a^2 + 1/b^2)^2 a^2
    assert np.isclose(N.parameters["a"], np.pi**2 * D * (2 * a / b**4 - 2 / a**3), rtol=1e-4)


def test_repeated_eigenvalues():
    """Square plate: the frequencies (1, 2) and (2, 1) are equal. A single one is refused; along the length a they split by the closed formula."""
    p = rect(1, 1, 4, 8, 8)
    s = si.Shell(p, si.isotropic(E, NU, H, RHO))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "z")
    s.fix(0, "xy")
    s.fix(p.edge("v0")[-1], "y")
    f = s.frequencies(4)
    c = np.sqrt(D / RHO / H) * np.pi**2
    for i in (1, 2):
        with pytest.raises(si.RepeatedEigenvalueError, match="eigenvalues 1 to 2"):
            f.gradient(i)
    f.gradient(0)
    mean, split = f.cluster_gradient(1)
    dP = np.zeros(p.P.shape)
    dP[..., 0] = p.P[..., 0]                                                      # a grows, b stays
    assert np.allclose(split(dP), [-8 * c, -2 * c], rtol=2e-4)                     # omega = c (m^2/a^2 + n^2)
    assert np.isclose(np.sum(mean.P * dP), -5 * c, rtol=2e-4)
    with pytest.raises(ValueError, match="ask for more"):
        s.frequencies(1).cluster(0, gap=2.0)
    free = si.Shell(p, s.section).frequencies(7)
    assert free.values[5] < 1e-3 * free.values[6]
    with pytest.raises(ValueError):
        free.gradient(0)


def test_repeated_buckling_loads():
    """Plate a/b = sqrt(2): one and two half waves buckle at 4.5 pi^2 D/b^2 together; along a the factors split as N(m) = (m b/a + a/(m b))^2."""
    a = np.sqrt(2)
    p = rect(a, 1, 4, 10, 8)
    s = si.Shell(p, si.isotropic(E, NU, H, RHO))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "z")
    s.fix(0, "xy")
    s.fix(p.edge("v0")[-1], "y")
    s.add_edge_force("u0", (1, 0, 0))
    s.add_edge_force("u1", (-1, 0, 0))
    b = s.buckling(3)
    k = np.pi**2 * D
    assert np.allclose(b.values[:2], 4.5 * k, rtol=1e-4)
    with pytest.raises(si.RepeatedEigenvalueError):
        b.gradient(0)
    mean, split = b.cluster_gradient(0)
    dP = np.zeros(p.P.shape)
    dP[..., 0] = p.P[..., 0] / a
    ref = [k * 2 * (m / a + a / m) * (1 / m - m / a**2) for m in (1, 2)]
    assert np.allclose(split(dP), np.sort(ref), rtol=1e-3)
    assert np.isclose(np.sum(mean.P * dP), np.mean(ref), atol=1e-3 * abs(ref[0]))


def test_nonlinear_state():
    """Displacement of a converged state at fixed load, with loads that follow the shell, against analyses of changed shapes."""
    p = roof(2, .5, 1.5, 3, 5, 4)
    dP, dw = direction(p, .003)

    def make(e=0.0):
        s = supported(p.moved(p.P + e * dP, p.w + e * dw))
        s.add_pressure(4e4, follower=True)
        s.add_edge_force("u1", (3e4, 0, 0))
        s.add_edge_moment("u1", 200.0)
        return s
    solve = lambda s: s.nonlinear(initialInc=.5, maxInc=.5)
    s = make()
    r = solve(s)
    uv, x = (.5, .4), (.2, 0, 1)
    assert np.abs(r.d[-1]).max() > H / 2
    linear = s.displacement(s.static().d, uv)[0] @ x
    v = s.displacement(r.d[-1], uv)[0] @ x
    assert abs(linear / v - 1) > 1e-2                                              # clearly nonlinear
    g = r.displacement_gradient(uv, x)
    assert np.isclose(g.value, v, rtol=1e-12)
    for h in (1e-1, 3e-2):
        assert np.isclose(np.sum(g.P * dP) + np.sum(g.w * dw), fd(lambda e: (lambda q: q.displacement(solve(q).d[-1], uv)[0] @ x)(make(e)), h), rtol=1e-4)


def test_prescribed_displacements():
    """Displacement of a point, linear and nonlinear, and buckling factor, when the edge is moved instead of loaded."""
    p = roof(2, .5, 1.5, 3, 5, 4)
    dP, dw = direction(p, .003)

    def make(e=0.0):
        s = si.Shell(p.moved(p.P + e * dP, p.w + e * dw), si.isotropic(E, NU, H, RHO))
        s.clamp("v0")
        s.fix("v1", "xz")
        s.fix("v1", "y", -2e-4)
        s.add_pressure(-2e3)
        return s
    uv, x = (.4, .6), (0, .3, 1)
    solve = lambda s: s.nonlinear(initialInc=.5, maxInc=.5)
    s = make()
    cases = [(s.static().displacement_gradient(uv, x), lambda s: s.displacement(s.static().d, uv)[0] @ x),
             (solve(s).displacement_gradient(uv, x), lambda s: s.displacement(solve(s).d[-1], uv)[0] @ x),
             (s.buckling(2).gradient(0), lambda s: s.buckling(2).values[0])]
    assert abs(cases[0][0].value / cases[1][0].value - 1) > 1e-3
    for g, v in cases:
        for h in (3e-2, 1e-2):
            assert np.isclose(np.sum(g.P * dP) + np.sum(g.w * dw), fd(lambda e: v(make(e)), h), rtol=1e-4)


def test_limit_point_is_refused():
    """At the limit load of the roof the state has no derivative at a fixed load; a little below it the gradient is large but right."""
    s = si.Shell(quarter_roof(2540, .1, 254, 3, 3, 3), si.isotropic(3102.75, .3, 12.7))
    s.symmetry("u0")
    s.symmetry("v0")
    s.fix("u1")
    s.add_point_force((0, 0), (0, 0, -750.0))
    r = s.nonlinear("arc_length_crisfield", initialInc=.05, maxInc=.1, maxArcLength=60)
    k = int(np.argmax(np.diff(r.load_factors) < 0))
    g = r.displacement_gradient((0, 0), (0, 0, 1), k // 2)
    assert np.isfinite(g.P).all()
    # bisect the arc length to the limit point: the smallest pivot changes its sign between two states; the state is set by hand
    from scipy.sparse.linalg import eigsh
    Z = s.reduction[0]
    low = lambda d: eigsh(Z.T @ s.calc_KT(d) @ Z, 1, Z.T @ s.calc_K0() @ Z, sigma=-.5, which="LM")[0][0]
    a, b = r.d[k - 1], r.d[k + 1]
    lo, hi = 0.0, 1.0
    assert low(a) > 0 > low(b)
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if low(a + m * (b - a)) > 0 else (lo, m)
    r.d[k] = a + lo * (b - a)
    with pytest.raises(ValueError, match="limit or bifurcation"):
        r.displacement_gradient((0, 0), (0, 0, 1), k)


@pytest.mark.parametrize("which", ["cylinder", "cone", "sphere", "torus"])
def test_cad_parameters(which):
    """Compliance, lowest frequency and mass of structCAD parts against models rebuilt with other parameters."""
    from test_patch import VALUES
    sec = si.isotropic(E, NU, .02, RHO)

    def results(**change):
        p = cad(which, **change)
        p = p.refine((max(p.p, 3), max(p.q, 3)), (4, 4))
        s = si.Shell(p, sec)
        s.clamp("v0")
        s.add_surface_force((1e3, 200, -500))
        return s
    s = results()
    g = [s.static().compliance_gradient(), s.frequencies(2).gradient(0), gr.d_mass(s)]
    f = lambda s: np.array([s.static().compliance, s.frequencies(2).values[0], s.mass()])
    for n in s.patch.names:
        h = 1e-2
        d = fd(lambda e: f(results(**{n: VALUES[n] + e})), h)
        a = np.array([q.parameters[n] for q in g])
        assert np.allclose(a, d, rtol=1e-4, atol=1e-7 * np.abs(f(s)))


def test_exact_clamp():
    """The rows of the exact clamp change with the shape: their part of the gradient is contained."""
    p = rect(1, 1, 3, 3, 3)
    dP = np.random.default_rng(5).standard_normal(p.P.shape) * .1

    def static(t):
        s = si.Shell(p.moved(p.P + t * dP, p.w), si.isotropic(E, NU, H, RHO))
        s.clamp("u0", "exact")
        s.add_pressure(1.0, follower=True)
        return s.static()
    g = np.sum(static(0).compliance_gradient().P * dP)
    e = [abs((static(h).compliance_gradient().value - static(-h).compliance_gradient().value) / (2 * h * g) - 1) for h in (1e-2, 1e-3)]
    assert e[1] < 1e-4 and e[1] < .02 * e[0]


def test_refusals():
    s = si.Shell(rect(1, 1, 3, 3, 3), si.isotropic(E, NU, H, RHO))
    with pytest.raises(ValueError, match="unknown parameter 'q'"):
        gr.dK_dp(s, "q")

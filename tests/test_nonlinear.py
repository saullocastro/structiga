"""Large displacements and rotations: properties of the formulation and published problems."""
import warnings
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.integrate import solve_bvp
from scipy.sparse.linalg import splu
from shapes import annulus, hemisphere, quarter_roof, rect, roof, si
from test_linear import lam_section
from test_patch import curved

STEADY = dict(maxNumIter=80, too_slow_TOL=-1e9)                  # Newton in thin shells: uneven first, then quadratic


def fd(f, h):
    return (8 * (f(h) - f(-h)) - f(2 * h) + f(-2 * h)) / 12 / h


def test_finite_rotation():
    """A rotation of 200 degrees with a translation gives no strain; rotating a deformed shell rotates its forces and keeps its energy."""
    s = si.Shell(curved().refine((3, 3), (2, 2)), lam_section(direction=(1, .2, .3), angle=20))
    n = np.array([1, 2, 2]) / 3
    W = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    t = np.radians(200)
    Q = np.eye(3) + np.sin(t) * W + (1 - np.cos(t)) * W @ W
    X = s.patch.P.reshape(-1, 3)
    d = 0.05 * np.random.default_rng(0).standard_normal(X.shape)
    f = s.calc_fint(d).reshape(-1, 3)
    turned = (X + d) @ Q.T + [5, -3, 2] - X
    assert np.abs(s.calc_fint(X @ Q.T + [5, -3, 2] - X)).max() < 1e-10 * np.abs(f).max()
    assert np.allclose(s.calc_fint(turned).reshape(-1, 3), f @ Q.T, atol=1e-10 * np.abs(f).max())
    assert np.isclose(s.energy(turned), s.energy(d), rtol=1e-10)


@pytest.mark.parametrize("quadrature", [None, (3, 2)])
def test_force_and_tangent_are_derivatives(quadrature):
    """fint is the gradient of the energy and KT that of fint, KG that of KT along the linear path; differences with several steps."""
    s = si.Shell(curved().refine((3, 3), (2, 1)), lam_section(direction=(1, .2, .3)), quadrature)
    r = np.random.default_rng(0)
    d, a = 0.1 * r.standard_normal(s.n), r.standard_normal(s.n)
    for h in (1e-2, 1e-3, 1e-4):
        assert np.isclose(fd(lambda e: s.energy(d + e * a), h), s.calc_fint(d) @ a, rtol=1e-6)
        assert np.allclose(fd(lambda e: s.calc_fint(d + e * a), h), s.calc_KT(d) @ a, rtol=0, atol=1e-6 * np.abs(s.calc_KT(d) @ a).max())
        assert np.allclose(fd(lambda e: s.calc_KT(e * d) @ a, h), s.calc_KG(d) @ a, rtol=0, atol=1e-6 * np.abs(s.calc_KG(d) @ a).max())
    K = s.calc_KT(d)
    assert abs(K - K.T).max() < 1e-12 * abs(K).max()
    assert np.isclose(s.energy(1e-5 * d), .5e-10 * d @ (s.calc_K0() @ d), rtol=1e-3)


def test_load_stiffness():
    """KL is the derivative of fext; that of a pressure on a shell with fixed edges is symmetric, because the load is then conservative."""
    s = si.Shell(roof(2, .7, 3, 3, 4, 4), si.isotropic(1e6, .3, .01))
    s.add_pressure(3.0, follower=True)
    s.add_edge_moment("v1", .4)
    s.add_surface_force((1, 2, 3))
    r = np.random.default_rng(0)
    d, a = .05 * r.standard_normal(s.n), r.standard_normal(s.n)
    for h in (1e-3, 1e-4):
        assert np.allclose(fd(lambda e: s.calc_fext(d + e * a), h), s.calc_KL(d) @ a, atol=1e-6)
    p = si.Shell(s.patch, s.section, (9, 9))                                       # the symmetry follows from an integration by parts, exact only with enough points
    p.add_pressure(3.0, follower=True)
    for e in ("u0", "u1", "v0", "v1"):
        p.fix(e)
    Z = p.reduction[0]
    K = (Z.T @ p.calc_KL(d) @ Z).toarray()
    assert np.abs(K - K.T).max() < 1e-10 * np.abs(K).max()


def test_newton_is_quadratic():
    """The logarithm of the residual doubles in the last iterations."""
    s = si.Shell(rect(10, 1, 3, 8, 1), si.isotropic(1.2e6, 0, .1))
    s.clamp("u0")
    s.add_edge_force("u1", (0, 0, .4))
    Z, f, d, r = s.reduction[0], s.calc_fext(), np.zeros(s.n), []
    for _ in range(12):
        g = Z.T @ (f - s.calc_fint(d))
        r.append(np.linalg.norm(g))
        d = d + Z @ splu(sp.csc_matrix(Z.T @ s.calc_KT(d) @ Z)).solve(g)
    r = np.array(r)
    k = int(np.flatnonzero(r < 1e-2)[0])                                          # from here on in the region of quadratic convergence
    assert r[k + 1] < 1e-3 * r[k] and r[k + 2] < 1e-4 * r[k + 1]


def test_roll_up():
    """Cantilever under an end moment 2 pi EI/L: it rolls up to a circle.

    Notes
    -----
    With Green strains the axis shortens a little: the axial force on the deformed axis is zero for the membrane strain -(h k)^2/12, so with
    e = (l^2 - 1)/2 the stretch is l and the turn per length k = M/(EI l^2). The end is at x = l sin(k L)/k."""
    L, h = 12.0, .1
    s = si.Shell(rect(L, 1, 4, 16, 1), si.isotropic(1.2e6, 0, h))
    s.clamp("u0", "exact")
    s.add_edge_moment("u1", -2 * np.pi * 100 / L)
    r = s.nonlinear(initialInc=.25, maxInc=.25)
    k, l = 2 * np.pi / L, 1.0
    for _ in range(20):
        l = np.sqrt(1 - (h * k)**2 / 6)
        k = 2 * np.pi / L / l**2
    x = [l * np.sin(k * L) / k, l * (1 - np.cos(k * L)) / k]
    u = s.displacement(r.d[-1], (1, .5))[0]
    assert np.allclose([L + u[0], u[2]], x, atol=2e-4) and abs(u[1]) < 1e-9
    assert r.residual() < 1e-6
    N, M = s.resultants(r.d[-1], [(.3, .5), (.8, .2)])
    assert np.allclose(np.abs(M[:, 0]), 2 * np.pi * 100 / L, rtol=1e-3)


def test_cantilever_with_end_force():
    """Force 4 EI/L^2 that keeps its direction, against the elastica solved as a boundary value problem."""
    s = si.Shell(rect(10, 1, 4, 16, 1), si.isotropic(1.2e6, 0, .1))
    s.clamp("u0", "exact")
    s.add_edge_force("u1", (0, 0, 4.0))
    u = s.displacement(s.nonlinear(initialInc=.25, maxInc=.5).d[-1], (1, .5))[0]
    x = np.linspace(0, 1, 50)
    q = solve_bvp(lambda t, y: [y[1], -4 * np.cos(y[0]), np.cos(y[0]), np.sin(y[0])], lambda a, b: [a[0], b[1], a[2], a[3]], x, [x, 1 - x, x, x], tol=1e-9)
    assert np.allclose(u[[0, 2]], [10 * (q.y[2, -1] - 1), 10 * q.y[3, -1]], atol=3e-3)


def test_slit_annular_plate():
    """Slit ring lifted at one end by 0.8 per length: 13.835 and 17.473 with a Kirchhoff-Love isogeometric code [1]_, which quotes 13.891 and 17.528 of Sze et al.

    The mesh of the test is within 1 percent; degree 4 with 32 x 6 elements gives 13.833 and 17.468.

    References
    ----------
    .. [1] PENGoLINS, documentation, "Slit annular plate", https://hanzhao2020.github.io/PENGoLINS/docs/benchmarks/slit_annular_plate
    """
    s = si.Shell(annulus(6, 10, 4, 20, 4), si.isotropic(21e6, 0, .03))
    s.clamp("u1", "exact")
    s.add_edge_force("u0", (0, 0, .8))
    r = s.nonlinear(initialInc=.1, maxInc=.3, **STEADY)
    assert np.allclose(s.displacement(r.d[-1], [(0, 0), (0, 1)])[:, 2], [13.8346, 17.4726], rtol=1e-2)


def test_pinched_hemisphere():
    """Two pairs of opposite forces of 200: 3.427 outwards and 5.952 inwards within 2 percent [1]_; the refined solution of this theory is 3.407 and 5.863.

    References
    ----------
    .. [1] COMSOL 6.4 documentation, "Pinched Hemispherical Shell", which cites N.K. Prinja and R.A. Clegg, NAFEMS Ref. R0024, 1993.
    """
    s = si.Shell(hemisphere(10, np.radians(72), 4, 14, 14), si.isotropic(6.825e7, .3, .04))
    s.symmetry("u0")
    s.symmetry("u1")
    s.fix(0, "z")
    s.add_point_force((0, 0), (100, 0, 0))
    s.add_point_force((1, 0), (0, -100, 0))
    r = s.nonlinear(initialInc=.25, maxInc=.5, **STEADY)
    u = s.displacement(r.d[-1], [(0, 0), (1, 0)])
    assert np.allclose([u[0, 0], -u[1, 1]], [3.407, 5.863], rtol=3e-3)
    assert np.allclose([u[0, 0], -u[1, 1]], [3.427, 5.952], rtol=2e-2)


@pytest.mark.parametrize("h,limit,at,low", [(12.7, 2224.4, 10.5, 510.8), (6.35, 584.3, 13.4, -385.1)])
def test_hinged_roof(h, limit, at, low):
    """Shallow roof with hinged sides and a force in the middle: snap-through, for the thin roof with snap-back.

    Sze et al. [3]_ give the limits 0.7421 and 0.1729 (h = 12.7), 0.1953 and -0.1288 (h = 6.35) of the load 3000 with 16 x 16 and 24 x 24 S4R elements; the
    Tria3DSG elements of structfea reach 0.7425 and 0.1706 for the thick roof. Here they are 0.7415, 0.1703, 0.1948 and -0.1284.
    The limit load of the thick roof is 2208.5 at 10.5 [1]_, that of the thin one about 600 at 14.4 [2]_; the values in the test are those of refined
    meshes of this theory. Load control of the thick roof stops at the limit point and says so.

    References
    ----------
    .. [1] Altair Radioss documentation, example RD-E 0201, "Snap-thru roof".
    .. [2] Abaqus Benchmarks Manual 6.6, section 1.1.6, "Snap-through of a shallow, cylindrical roof under a point load".
    .. [3] K. Y. Sze, X. H. Liu and S. H. Lo, *Finite Elements in Analysis and Design* 40 (2004) 1551-1569, Tables 9a and 9d, as recorded in
       tests/test_nonlinear_benchmarks_sze2004.py of structfea. doi:10.1016/j.finel.2003.11.001. The paper itself could not be opened; I. Leahu-Aluas and F. Abed-Meraim, *Structural Engineering and Mechanics* 38 (2011) 767-802,
       Tables 7 and 9 (https://hal.science/hal-01206153), have 2220 and 518 N, 586 and -383 N among the points of their paths with S4R5 elements.
    """
    s = si.Shell(quarter_roof(2540, .1, 254, 4, 5, 5), si.isotropic(3102.75, .3, h))
    s.symmetry("u0")
    s.symmetry("v0")
    s.fix("u1")
    s.add_point_force((0, 0), (0, 0, -750.0))
    r = s.nonlinear("arc_length_crisfield", initialInc=.02, maxInc=.08, final_load_factor=1.0, maxArcLength=60)
    w, P = np.array([-s.displacement(d, (0, 0))[0, 2] for d in r.d]), 3000 * r.load_factors
    k = int(np.argmax(np.diff(P) < 0))
    c = np.polyfit(w[k - 1:k + 2], P[k - 1:k + 2], 2)
    assert np.isclose(np.polyval(c, -c[1] / 2 / c[0]), limit, rtol=6e-3) and np.isclose(-c[1] / 2 / c[0], at, rtol=4e-2)
    assert np.isclose(P[k:].min(), low, rtol=2e-2) and abs(P[-1] - 3000) < 1e-6
    assert np.allclose([P[:k + 2].max() / 3000, P[k:].min() / 3000], [.7421, .1729] if h > 10 else [.1953, -.1288], rtol=2e-2)
    assert (np.diff(w) < 0).any() == (h < 10)                                     # snap-back
    if h > 10:                                                                     # Newton may also jump to the other side, as the mixed one does here and the plain one for the thin roof
        with pytest.raises(RuntimeError, match="limit point"):
            s.nonlinear(mixed=False, initialInc=.1, final_load_factor=limit / 3000 + .02)
        with pytest.warns(RuntimeWarning, match="snap-through past a limit point"):
            s.nonlinear(initialInc=.1, final_load_factor=limit / 3000 + .02)
    with warnings.catch_warnings():                                                # below the limit nothing is reported
        warnings.simplefilter("error")
        s.nonlinear(initialInc=.05, final_load_factor=.9 * limit / 3000)


def test_prescribed_displacement_equals_force():
    """A prescribed end displacement gives the reaction that causes it as a load."""
    a, b = (si.Shell(rect(10, 1, 3, 8, 1), si.isotropic(1.2e6, .3, .1)) for _ in "ab")
    for s in (a, b):
        s.clamp("u0")
        s.fix(s.patch.edge("u1"), "y")
    a.fix("u1", "z", 5.0)
    d = a.nonlinear(initialInc=.25, maxInc=.5).d[-1]
    f = a.calc_fint(d).reshape(-1, 3)
    tip = a.patch.edge("u1")
    assert np.allclose(d.reshape(-1, 3)[tip, 2], 5, atol=1e-10)
    g = np.zeros((a.patch.n, 3))
    g[tip, 2] = f[tip, 2]
    b.add_load_vector(g)
    assert np.allclose(b.nonlinear(initialInc=.25, maxInc=.5).d[-1], d, atol=1e-6)


def test_follower_pressure():
    """Ring under an inner pressure p that follows: with the stretch l = r/R the force per width E h (l^2 - 1)/2 l balances p r, so E h (l^2 - 1)/2 = p R."""
    E, h, R, p = 1e4, .01, 2.0, 20.0
    s = si.Shell(quarter_roof(R, np.pi / 2, 1, 4, 6, 1), si.isotropic(E, 0, h))
    for e in ("u0", "u1", "v0", "v1"):
        s.symmetry(e)
    s.add_pressure(p, follower=True)
    r = s.nonlinear(initialInc=.25, maxInc=.5)
    d = s.displacement(r.d[-1], [(.2, .3), (.8, .8)])
    rad = np.linalg.norm((s.patch.evaluate([(.2, .3), (.8, .8)]) + d)[:, [0, 2]], axis=1)
    l = rad / R
    kap = (1 - l) / R                                                             # the second fundamental form along the circle goes from 1/R to l/R
    N, M = s.resultants(r.d[-1], [(.2, .3), (.8, .8)])
    assert np.allclose(N[:, 0], E * h * (l**2 - 1) / 2, rtol=1e-6) and np.allclose(np.abs(M[:, 0]), E * h**3 / 12 * np.abs(kap), rtol=1e-3)
    assert np.allclose(E * h * (l**2 - 1) / 2, p * R, rtol=2e-4)


def test_unknown_option():
    s = si.Shell(rect(1, 1, 2, 1, 1), si.isotropic(1, 0, .1))
    s.clamp("u0")
    s.add_surface_force((0, 0, 1e-6))
    with pytest.raises(ValueError, match="unknown option 'maxinc'"):
        s.nonlinear(maxinc=.1)

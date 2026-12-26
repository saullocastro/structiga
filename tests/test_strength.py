"""Failure criteria, reserve factors, first ply failure, places that are left out and means: against closed solutions, published values and differences."""
import numpy as np
import pytest
from scipy.integrate import solve_bvp
from scipy.optimize import brentq
from shapes import rect, si
from structiga import measures as me
from structiga import strength as st
from structiga.analyses import _counted, _weighted
from test_varying import MOVES, curved, derivatives, loaded

S = dict(Xt=1500., Xc=1100., Yt=50., Yc=180., S12=70., S23=60.)
E = dict(e1t=.012, e1c=.009, e2t=.005, e2c=.02, g12=.014, g13=.02, g23=.02)
ALL = dict(tsai_wu=st.tsai_wu({k: v for k, v in S.items() if k != "S23"}), tsai_hill=st.tsai_hill(S), hashin=st.hashin(S), rotem=st.hashin(S, 0.), max_stress=st.max_stress(S), max_strain=st.max_strain(E))
Q = dict(E1=181e3, E2=10.3e3, nu12=.28, G12=7170., G13=7170., G23=4000., alpha1=.02e-6, alpha2=22.5e-6)


def by_definition(name, s):
    """Left sides of the criteria as they are written in the sources, for one plane state of stress: 1 at failure."""
    a, b, t = s
    X, Y, T, c, y = (S["Xt"] if a > 0 else S["Xc"]), (S["Yt"] if b > 0 else S["Yc"]), S["S12"], S["S23"], S["Yc"]
    if name == "tsai_wu":
        F1, F2 = 1 / S["Xt"] - 1 / S["Xc"], 1 / S["Yt"] - 1 / y
        F11, F22 = 1 / S["Xt"] / S["Xc"], 1 / S["Yt"] / y
        return F1 * a + F2 * b + F11 * a * a + F22 * b * b + t * t / T**2 - np.sqrt(F11 * F22) * a * b
    if name == "tsai_hill":
        return a * a / X**2 - a * b / X**2 + b * b / Y**2 + t * t / T**2
    if name in ("hashin", "rotem"):
        f = (a / X)**2 + (t / T)**2 * (name == "hashin") if a > 0 else -a / X
        return max(f, (b / Y)**2 + (t / T)**2 if b > 0 else ((y / 2 / c)**2 - 1) * b / y + (b / 2 / c)**2 + (t / T)**2)
    if name == "max_strain":
        a, b, t = (a - Q["nu12"] * b) / Q["E1"], b / Q["E2"] - Q["nu12"] * a / Q["E1"], t / Q["G12"]
        return max(a / E["e1t" if a > 0 else "e1c"], -a / E["e1c"], b / E["e2t"], -b / E["e2c"], abs(t) / E["g12"])
    return max(abs(a) / X, abs(b) / Y, abs(t) / T)


@pytest.mark.parametrize("name", ALL)
def test_criteria(name):
    """The inverse index is the factor of the stresses at which the criterion, as written in its source, is 1. Derivatives against complex steps cannot be taken where absolute values occur, so against differences."""
    s = si.Shell(rect(1, 1, 2, 1, 1), si.Laminate([si.Ply(1., **Q)]))
    m, r = ALL[name], np.random.default_rng(3)
    x = r.standard_normal((200, 5)) * [900, 60, 50, 0, 0]
    m._now = [S if name != "max_strain" else E], s.section.plies
    if name == "tsai_wu":
        m._now = [m.strengths], s.section.plies
    m._prepare(*m._now, True)
    at = lambda x: m._value(np.repeat(x[:, None], 3, 1))
    v, dv = at(x)
    v = v.reshape(200, 3, -1)
    top = v[:, 0].max(-1)
    for a, i in zip(x, top):
        assert np.isclose(by_definition(name, a[:3] / i), 1, rtol=1e-12)
    assert np.allclose(at(3 * x)[0].reshape(v.shape), 3 * v, rtol=1e-13)
    k = r.standard_normal(at(x)[0].shape)
    g = (dv(k) if callable(dv) else k[..., None] * dv)[:, 0]
    d = r.standard_normal((200, 5)) * [9, .6, .5, 0, 0]
    e = [(at(x + h * d)[0] - at(x - h * d)[0])[:, 0] / 2 / h for h in (1e-3, 1e-4)]
    e = [np.sum((k[:, 0] * y).reshape(200, -1), 1) for y in e]
    exact = np.sum(g * d, 1)
    assert np.median(np.abs(e[1] / exact - 1)) < 1e-7 and np.sum(np.abs(e[1] - exact) > 1e-5 * np.abs(exact)) <= 2        # a stress may change its sign


def cross_ply(load=True, heat=0., n=2):
    """[0/90/0] of the worked example under a tension of 1 MPa m along x, free to move."""
    p = [si.Ply(.005, angle=a, **Q, strengths=dict(Xt=1500., Xc=1500., Yt=40., Yc=246., S12=68.)) for a in (0., 90., 0.)]
    s = si.Shell(rect(.2, .1, 3, n, n), si.Laminate(p, (1, 0, 0)))
    s.fix("u0", "x"), s.fix("v0", "y"), s.fix(np.arange(s.patch.n), "z")
    if load:
        s.add_edge_force("u1", (1., 0, 0))
    if heat:
        s.add_temperature(heat)
    return s


def test_worked_example():
    """S. Dag, course ME 451 of METU, files 7.1 and 7.3: first ply failure of graphite/epoxy by Tsai and Wu at 7.276559802 MPa m, and at 4.278762324 MPa m after cooling by 75 degrees; 13.39 and 11.00 for the plies at 0 degrees."""
    r = cross_ply().static()
    a = r.strength(st.tsai_wu())
    assert np.isclose(a.reserve_factor, 7.276559802, rtol=1e-8) and a.place["ply"] == 1
    assert np.isclose(1 / a.by_ply()[0, 0], 13.39441731, rtol=1e-8)
    b = r.reserve_factor(st.tsai_wu(), cross_ply(False, -75.).static())
    assert np.isclose(b.reserve_factor, 4.278762324, rtol=1e-8) and .7 * b.reserve_factor < b.bound <= b.reserve_factor
    # classical laminate theory written out again, for the other criteria
    q = si.Ply(1., **Q)._Q()
    turn = q[np.ix_([1, 0, 2], [1, 0, 2])]
    e = np.linalg.solve(.01 * q + .005 * turn, [1., 0, 0])
    plies = [q @ e, (turn @ e)[[1, 0, 2]]]
    for name in ("tsai_hill", "hashin", "max_stress", "max_strain"):
        i = r.strength(ALL[name]).index
        assert np.isclose(max(by_definition(name, s / i) for s in plies), 1, rtol=1e-7)


KINDS = {"p-norm": lambda s, c: loaded(s).static().strength(c), "KS": lambda s, c: s.static().strength(c, "ks"), "path": lambda s, c: s.nonlinear(initialInc=.5, maxInc=.5, relTOL=1e-12).strength(c),
         "mean": lambda s, c: s.static().strength(c.averaged(1.1)), "zone": lambda s, c: s.static().strength(c.away_from("supports", (1., .5, 1.8), distance=.3, width=1.)),
         "both": lambda s, c: loaded(s).static().strength(c.averaged(1.1).away_from("corners", distance=.3))}


@pytest.mark.parametrize("kind, name, theory", [(k, n, t) for k, n, t in zip(list(KINDS) * 2, [n for n in ALL] * 2, ["thin", "shear"] * 3 + ["shear", "thin"] * 3)])
@pytest.mark.filterwarnings("ignore:ply 2. the thickness of steered tows")
def test_gradients(kind, name, theory):
    """Bounds for the geometry, the control values of fields and named numbers, against models built again."""
    make = lambda i: lambda h: KINDS[kind](curved(h * np.eye(3)[i], theory), ALL[name]).bound
    r = KINDS[kind](curved((0, 0, 0), theory), ALL[name])
    assert r.index <= r.bound <= r.most * r.index * (1 + 1e-12)
    for i, x in enumerate(derivatives(r.gradient())):
        f = make(i)
        e = [(f(h) - f(-h)) / 2 / h for h in ((4e-4, 2e-4) if i == 0 else (2e-3, 1e-3))]
        assert np.isclose((4 * e[1] - e[0]) / 3, x, rtol=2e-6), (i, x, e)


# ---- trimmed structures ----
def ribbed(theory="thin", steered=False, coupling="penalty", **p):
    """Skin with a hole, a corner cut out and a blade across, which all move with the parameters. steered: the fibres of the skin turn along it."""
    sc = pytest.importorskip("structcad")
    m = sc.Model(**{**dict(y=.17, x=.42, c=.1, t=.002), **p})
    skin = (m.rect(.6, .4) - m.disk(.05, (m["x"], .3, 0)) - m.rect(m["c"], .08)).tag("skin")
    blade = m.line((.15, m["y"], 0), (.6, m["y"] + .02, 0)).extrude((0, 0, .04)).tag("blade")
    k = dict(E1=140e9, E2=10e9, nu12=.3, G12=5e9, G13=5e9, G23=3.5e9, strengths=dict(Xt=2e9, Xc=1.4e9, Yt=5e7, Yc=2e8, S12=8e7, S23=6e7))
    t = si.cad.value(m, m["t"])
    turn = si.FunctionField(lambda x: 15 * np.sin(4 * x[:, 0] + x[:, 1])) if steered else 0.
    sections = dict(skin=si.Laminate([si.Ply(si.Value(t / 4, {"t": .25}), angle=a + turn if a > 0 else a - turn, **k) for a in (45, -45, -45, 45)], (1, 0, 0)), blade=si.isotropic(70e9, .3, .003, limit=3e8))
    s = si.Structure.from_shape(m.fragment([skin, blade]), sections, elements=dict(skin=8, blade=(6, 2)), theory=theory, coupling=coupling)
    at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-9)
    s.clamp(at(0, 0.)), s.add_edge_force(at(0, .6), (6e4, 30., 10.)), s.add_pressure("skin", 800.)
    return s


@pytest.mark.parametrize("theory, criterion", [("thin", me.delamination(6e7, 6e7)), ("thin", st.hashin(shear=0.)), ("thin", st.tsai_hill().averaged(.07)), ("shear", st.tsai_wu().away_from("joints", "corners", distance=.02, width=.03))])
def test_trimmed_gradients(theory, criterion):
    """Moving hole, moving corner and moving blade: the cells of the cut elements, the zones at joints and corners and the disks of the means move as well."""
    steered = not isinstance(criterion, me.FailureIndex)
    shell = 1 if steered else None                              # the skin
    r = ribbed(theory, steered).static().strength(criterion, shell=shell)
    g, tol = r.gradient().parameters, 2e-3 if criterion._distance else 2e-5
    assert r.index <= r.bound <= r.most * np.nanmax([v.max() for _, v in r._all]) * 1.05
    for n, x in dict(y=.17, x=.42, c=.1, t=.002).items():
        f = lambda h: ribbed(theory, steered, **{n: x * (1 + h)}).static().strength(criterion, shell=shell).bound
        e = [(f(h) - f(-h)) / 2 / h / x for h in ((2e-3, 1e-3) if n == "t" else (4e-5, 2e-5))]
        assert min(abs(np.array(e) / g[n] - 1)) < tol or abs(e[1] - g[n]) * x < tol * r.bound, (n, g[n], e)


NEWTON = dict(relTOL=1e-10, maxNumIter=60, too_slow_TOL=-1e9)


def strip(h=.01, L=1., n=10, load=.25, heat=0., p=3):
    """Clamped strip bent by a force across its end, beyond the linear range."""
    q = dict(Q, strengths=dict(Xt=1500., Xc=1500., Yt=40., Yc=246., S12=68.))
    s = si.Shell(rect(L, .05, p, n, 1), si.Laminate([si.Ply(si.Value(h / 3, {"h": 1 / 3}), angle=a, **q) for a in (0., 90., 0.)], (1, 0, 0)))
    s.clamp("u0"), s.fix(np.arange(s.patch.n), "y"), s.add_edge_force("u1", (0, 0, load * .01**3 * 181e3))
    if heat:
        s.add_temperature(heat)
    return s


@pytest.mark.parametrize("how, heat", [("largest", 0.), ("pnorm", 0.), ("largest", 30.)])
def test_first_failure_on_a_path(how, heat):
    """The load at which the index is 1, on whatever steps the path was computed, and its derivative."""
    c = st.tsai_wu()
    f = lambda h, inc=.25: strip(h, heat=heat).nonlinear(**NEWTON, initialInc=inc, maxInc=inc).first_failure(c, how)
    r = f(.01)
    assert np.isclose(f(.01, .4).load_factor, r.load_factor, rtol=1e-8)
    q = strip(heat=heat).nonlinear(**NEWTON, initialInc=r.load_factor / 4, maxInc=r.load_factor / 4, final_load_factor=r.load_factor).strength(c)
    assert np.isclose(q.index if how == "largest" else q.bound, 1, rtol=1e-7)
    e = [(f(.01 + t).load_factor - f(.01 - t).load_factor) / 2 / t for t in (1e-4, 5e-5)]
    assert np.isclose((4 * e[1] - e[0]) / 3, r.gradient().parameters["h"], rtol=1e-5)


def test_first_failure_by_the_elastica():
    """The strip in cylindrical bending against the elastica with the index written out. No force acts along the axis at the clamp, but the resultant N of the shell theory is F sin(angle) - M k, so the axis
    is strained by -M k / A there. A strip that does not stretch fails at a load that is 4e-3 lower; the clamp that holds the second row of control points suppresses the strain as well and is 3e-3 off."""
    s, F = strip(n=20, p=4), .25 * .01**3 * 181e3
    s.symmetry("v0"), s.symmetry("v1")
    A, D, x = s.section.A[0, 0], s.section.D[0, 0], s.patch.evaluate([((1 - np.polynomial.legendre.leggauss(5)[0][-1]) / 40, .5)])[0, 0]    # the first point of the quadrature
    E = Q["E1"] / (1 - Q["nu12"]**2 * Q["E2"] / Q["E1"]) * np.array([[1, Q["nu12"] * Q["E2"] / Q["E1"]], [Q["nu12"] * Q["E2"] / Q["E1"], Q["E2"] / Q["E1"]]])

    def index(e, k):
        i = 0
        for angle, z in ((0, -.5), (0, -1 / 6), (90, -1 / 6), (90, 1 / 6), (0, 1 / 6), (0, .5)):
            a, b = E @ ((e + .01 * z * k, 0) if angle == 0 else (0, e + .01 * z * k))
            f, g = b * (1 / 40 - 1 / 246), a * a / 1500**2 + b * b / 40 / 246 - a * b / 1500 / np.sqrt(40 * 246)
            i = max(i, f / 2 + np.sqrt(f * f / 4 + g))
        return i

    def state(load):
        f, X = load * F / D, np.linspace(0, 1, 80)
        t, k = solve_bvp(lambda s, y: [y[1], -f * np.cos(y[0])], lambda a, b: [a[0], b[1]], X, [f * X, f * (1 - X)], tol=1e-10).sol(x)
        return (load * F * np.sin(t) - D * k * k) / A, k
    assert np.isclose(s.static().strength(st.tsai_wu()).index, index(0, F * (1 - x) / D), rtol=1e-6)
    r = s.nonlinear(**NEWTON, initialInc=.25, maxInc=.25).first_failure(st.tsai_wu())
    assert np.isclose(r.load_factor, brentq(lambda q: index(*state(q)) - 1, .2, .8), rtol=3e-4)


@pytest.mark.filterwarnings("ignore:ply 2. the thickness of steered tows")
@pytest.mark.parametrize("name, how", [("tsai_wu", "pnorm"), ("hashin", "ks")])
def test_reserve_with_fixed_loads(name, how):
    """Loads that grow over loads that stay: the derivative has one adjoint solution for each of them."""
    def make(x):
        cold = curved(x)
        cold._loads.clear(), cold.add_temperature(-15.)
        return curved(x, size=.2).static().reserve_factor(ALL[name], cold.static(), how)
    r = make((0, 0, 0))
    assert .5 * r.reserve_factor < r.bound <= r.reserve_factor
    both = curved(size=.2 * r.reserve_factor)
    both.add_temperature(-15.)
    assert np.isclose(both.static().strength(ALL[name]).index, 1, rtol=1e-9)
    for k, x in enumerate(derivatives(r.gradient())):
        f = lambda h: make(h * np.eye(3)[k]).bound
        e = [(f(h) - f(-h)) / 2 / h for h in ((4e-4, 2e-4) if k == 0 else (2e-3, 1e-3))]
        assert np.isclose((4 * e[1] - e[0]) / 3, x, rtol=5e-6), (k, x, e)


PLATE = .5, .4, .0015, dict(E1=140e3, E2=10e3, nu12=.3, G12=5e3, G13=5e3, G23=3.5e3)


def pressed(n=8):
    """Thin plate [0/90/90/0] on simple supports under sin(pi x / a) sin(pi y / b)."""
    a, b, h, p = PLATE
    s = si.Shell(rect(a, b, 4, n, n), si.Laminate([si.Ply(h, angle=t, **p, strengths=S) for t in (0, 90, 90, 0)], (1, 0, 0)))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e)
    uv, w = s.points
    f = np.zeros(s.n)
    f[2::3] = s.patch.functions(uv)[0].T @ (.03 * np.sin(np.pi * uv[:, 0]) * np.sin(np.pi * uv[:, 1]) * w * a * b)
    s.add_load_vector(f)
    return s


def closed(uv):
    """Stresses (points, 12 places, 3) of the closed solution of this plate, in the axes of the plies, by plate theory written out here."""
    a, b, h, p = PLATE
    al, be, q = np.pi / a, np.pi / b, si.Ply(1., **p)._Q()
    turn = q[np.ix_([1, 0, 2], [1, 0, 2])]
    D = 2 / 3 * h**3 * (7 * q + turn)
    W = .03 / (D[0, 0] * al**4 + 2 * (D[0, 1] + 2 * D[2, 2]) * al**2 * be**2 + D[1, 1] * be**4)
    ss, cc = np.sin(np.pi * uv[:, 0]) * np.sin(np.pi * uv[:, 1]), np.cos(np.pi * uv[:, 0]) * np.cos(np.pi * uv[:, 1])
    k = W * np.stack([al**2 * ss, be**2 * ss, -2 * al * be * cc], 1)
    r = [z * h * (k @ turn)[:, [1, 0, 2]] * [1, 1, -1] if i in (1, 2) else z * h * k @ q for i in range(4) for z in (i - 2, i - 1.5, i - 1)]
    return np.stack(r, 1)


def test_plate_under_pressure():
    """Stresses at every quadrature point, ply and height, and the largest index, against the closed solution and the formulas of the sources."""
    error = []
    for n in (8, 16):
        s = pressed(n)
        r, exact = s.static(), closed(s.points[0])
        x = s.stresses(r.d, s.points[0], True).reshape(exact.shape[:2] + (5,))[..., :3]
        error.append(np.abs(x - exact).max() / np.abs(exact).max())
    assert error[0] < 5e-4 and 7 < error[0] / error[1] < 9     # third order at the points of quadrature
    for name in ("tsai_wu", "tsai_hill", "rotem", "max_stress"):
        i = r.strength(ALL[name]).index
        assert np.isclose(max(by_definition(name, y / i) for y in exact.reshape(-1, 3)), 1, rtol=2e-3), name


def test_zones_and_means():
    """The factor near the supports and the mean over a disk at single points, against the closed solution."""
    a, b, h, p = PLATE
    r, uv = pressed().static(), np.array([[.5, .5], [.3, .42], [.15, .5], [.21, .5]])
    c = me.stress("11", 3, "top")
    at = lambda c, uv: np.array([r.measure_value(c, x) for x in uv])
    raw = at(c, uv)
    s = np.clip((uv[:, 0] * a - .06) / .06, 0, 1)
    assert np.allclose(at(c.away_from("supports", distance=.06, width=.06), uv), raw * s * s * (3 - 2 * s), rtol=1e-2)       # the edge is known at its quadrature points
    x, w = np.polynomial.legendre.leggauss(12)
    ra, t = np.meshgrid((x + 1) / 2, np.arange(24) / 12 * np.pi, indexing="ij")
    w = w[:, None] * ra * (1 - ra**2)**2
    disk = uv[:2, None] + .05 * np.stack([ra * np.cos(t) / a, ra * np.sin(t) / b], -1).reshape(-1, 2)
    y = closed(disk.reshape(-1, 2))[:, 11, 0].reshape(2, -1) @ w.ravel() / w.sum()
    assert np.allclose(at(c.averaged(.05), uv[:2]), y, rtol=3e-3)


def test_trimmed_imperfect():
    """Strength of an imperfect trimmed shell at a step of a path: the hole and the amplitude."""
    sc = pytest.importorskip("structcad")

    def make(x=.32, dent=1e-3):
        m = sc.Model(x=x)
        s = si.Structure.from_shape(m.rect(.6, .4) - m.disk(.05, (m["x"], .21, 0)), si.isotropic(70e9, .3, .002, limit=3e8), elements=6)
        at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-9)
        s.clamp(at(0, 0.)), s.add_edge_force(at(0, .6), (2e4, 0, 0)), s.shells[0].add_pressure(500.)
        X = s.shells[0].patch.P
        wave = np.stack([0 * X[..., 0], 0 * X[..., 0], np.sin(5 * X[..., 0]) * np.sin(7 * X[..., 1])], -1)
        return s.imperfect(np.r_[wave.ravel(), np.zeros(s.n - wave.size)], si.Value(dent, {"dent": 1.}), normalize=False)
    f = lambda **k: make(**k).nonlinear(initialInc=.5, maxInc=.5, **NEWTON).strength(st.von_mises(3e8))
    g = f().gradient().parameters
    for n, x, h in ("x", .32, 1e-5), ("dent", 1e-3, 1e-6):
        assert np.isclose((f(**{n: x + h}).bound - f(**{n: x - h}).bound) / 2 / h, g[n], rtol=2e-4), n


def test_cells_next_to_the_outline():
    """Cells that lie mostly outside have no part in the bound, whatever the values there, and the weight is smooth: with p = 200 the bound is the largest value inside."""
    w, dw = _counted(np.array([0., .1, .25, .26, .375, .49, .5, 1.]))
    assert np.allclose(w[[0, 1, 2, 4, 6, 7]], [0, 0, 0, .5, 1, 1]) and np.all(np.diff(w) >= 0)
    share = np.linspace(.01, .99, 50)
    assert np.allclose((_counted(share + 1e-6)[0] - _counted(share - 1e-6)[0]) / 2e-6, _counted(share)[1], atol=1e-4) and dw[0] == dw[-1] == 0
    for how in "cells", "ks_cells":
        v, dv, _ = _weighted(np.array([1., 2., 1e6]), np.array([1., 1., 0.]), how, 200.)
        assert np.isclose(v, 2, rtol=1e-12) and np.allclose(dv, [0, 1, 0])


def test_metal_and_composite():
    """A structure with both: every shell has its own strengths, and the blade of metal is checked with the equivalent stress."""
    r = ribbed().static()
    a, v = r.strength(st.hashin()), r.strength(st.von_mises(3e8), shell=0)
    ply = a.by_ply()
    assert set(ply) == {(0, 0), (1, 0), (1, 1), (1, 2), (1, 3)} and np.isclose(max(ply.values()), a.index) and np.isclose(ply[0, 0], v.index, rtol=1e-12)
    assert ply[a.place["shell"], a.place["ply"]] == a.index and a.place["mode"] in st.FAILS
    assert np.allclose(r.shell.shells[a.place["shell"]].patch.evaluate(a.place["uv"])[0], a.place["X"])


def test_refusals():
    s = cross_ply()
    r = s.static()
    for f, words in [(lambda: st.hashin(shear=2.), "share 2"), (lambda: st.max_strain(None), "limits of the strains"), (lambda: st.tsai_wu(dict(Xt=1., Xc=-1.)), "Xc|positive|missing"),
                     (lambda: st.tsai_wu().away_from("rivets", distance=.1), "rivets"), (lambda: st.tsai_wu().averaged(0), "distance 0"), (lambda: r.strength(st.tsai_wu(), how="mean"), "'mean'"),
                     (lambda: r.strength(st.tsai_wu().away_from("joints", distance=.01)), "no joints"), (lambda: r.strength(st.tsai_wu().averaged(.001)), "quadrature points"),
                     (lambda: r.strength(st.hashin()), "S23"), (lambda: r.reserve_factor(st.tsai_wu(), cross_ply(False, -7500.).static()), "fixed loads alone"),
                     (lambda: r.reserve_factor(me.von_mises(1.), pressed().static()), "another geometry"), (lambda: s.nonlinear().first_failure(st.tsai_wu()), "does not reach"),
                     (lambda: ribbed().nonlinear().first_failure(st.tsai_wu()), "is trimmed")]:
        with pytest.raises(ValueError, match=words):
            f()


def test_structfea_stresses():
    """Clamped laminate [30/-45/90/0] under pressure: largest stresses along and across the fibres and in shear at three points; Quad4 elements of structfea on 16, 32 and 64 elements a side, extrapolated (verification/strength.py structfea)."""
    s = si.Shell(rect(200., 160., 4, 16, 16), si.Laminate([si.Ply(.5, angle=t, **PLATE[3]) for t in (30., -45., 90., 0.)], (1, 0, 0)), theory="shear")
    for e in ("u0", "u1", "v0", "v1"):
        s.clamp(e), s.fix_shear(e)
    s.add_pressure(.02)
    v = np.abs(s.stresses(s.static().d, [[.5, .5], [.25, .5], [.375, .25]], True)[..., :3]).max((1, 2))
    assert np.allclose(v, [[43.248, 5.234, .329], [19.290, 2.675, .422], [27.013, 3.828, 1.243]], rtol=1.5e-3, atol=.003)

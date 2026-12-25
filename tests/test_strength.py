"""Failure criteria, reserve factors, first ply failure, places that are left out and means: against closed solutions, published values and differences."""
import numpy as np
import pytest
from shapes import rect, roof, si
from structiga import measures as me
from structiga import strength as st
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
def ribbed(theory="thin", **p):
    """Skin with a hole, a corner cut out and a blade across, which all move with the parameters."""
    sc = pytest.importorskip("structcad")
    m = sc.Model(**{**dict(y=.17, x=.42, c=.1, t=.002), **p})
    skin = (m.rect(.6, .4) - m.disk((m["x"], .3, 0), .05) - m.rect(m["c"], .08)).tag("skin")
    blade = m.line((.15, m["y"], 0), (.6, m["y"] + .02, 0)).extrude((0, 0, .04)).tag("blade")
    k = dict(E1=140e9, E2=10e9, nu12=.3, G12=5e9, G13=5e9, G23=3.5e9, strengths=dict(Xt=2e9, Xc=1.4e9, Yt=5e7, Yc=2e8, S12=8e7, S23=6e7))
    t = si.cad.value(m, m["t"])
    sections = dict(skin=si.Laminate([si.Ply(si.Value(t / 4, {"t": .25}), angle=a, **k) for a in (45, -45, -45, 45)], (1, 0, 0)), blade=si.isotropic(70e9, .3, .003, limit=3e8))
    s = si.Structure.from_shape(m.fragment([skin, blade]), sections, elements=dict(skin=8, blade=(6, 2)), theory=theory)
    at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-9)
    s.clamp(at(0, 0.)), s.add_edge_force(at(0, .6), (6e4, 30., 10.)), s.add_pressure("skin", 800.)
    return s


@pytest.mark.parametrize("theory, criterion", [("thin", st.hashin(shear=0.)), ("thin", st.tsai_hill().averaged(.07)), ("shear", st.tsai_wu().away_from("joints", "corners", distance=.02, width=.03))])
def test_trimmed_gradients(theory, criterion):
    """Moving hole, moving corner and moving blade: the cells of the cut elements, the zones at joints and corners and the disks of the means move as well."""
    r = ribbed(theory).static().strength(criterion)
    g, tol = r.gradient().parameters, 2e-3 if criterion._distance else 2e-5
    assert r.index <= r.bound <= r.most * np.nanmax([v.max() for _, v in r._all]) * 1.05
    for n, x in dict(y=.17, x=.42, c=.1, t=.002).items():
        f = lambda h: ribbed(theory, **{n: x * (1 + h)}).static().strength(criterion).bound
        e = [(f(h) - f(-h)) / 2 / h / x for h in ((2e-3, 1e-3) if n == "t" else (4e-5, 2e-5))]
        assert min(abs(np.array(e) / g[n] - 1)) < tol or abs(e[1] - g[n]) * x < tol * r.bound, (n, g[n], e)


NEWTON = dict(relTOL=1e-10, maxNumIter=60, too_slow_TOL=-1e9)


def strip(h=.01, L=1., n=10, load=.25, heat=0.):
    """Clamped strip bent by a force across its end, beyond the linear range."""
    p = dict(Q, strengths=dict(Xt=1500., Xc=1500., Yt=40., Yc=246., S12=68.))
    s = si.Shell(rect(L, .05, 3, n, 1), si.Laminate([si.Ply(si.Value(h / 3, {"h": 1 / 3}), angle=a, **p) for a in (0., 90., 0.)], (1, 0, 0)))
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
    if how == "largest" and not heat:
        assert np.isclose(r.load_factor / strip().static().strength(c).reserve_factor, .12856099 / .11262555, rtol=1e-6)     # the arm of the force gets shorter
    e = [(f(.01 + t).load_factor - f(.01 - t).load_factor) / 2 / t for t in (1e-4, 5e-5)]
    assert np.isclose((4 * e[1] - e[0]) / 3, r.gradient().parameters["h"], rtol=1e-5)

"""Laminates whose angles and thicknesses vary over the shell: constant fields against numbers, gradients against differences, plates against published buckling loads and paths of fibres against closed formulas."""
import warnings

import numpy as np
import pytest
from shapes import rect, roof, si
from structiga import gradients as gr
from structiga import measures as me
from structiga import postbuckling as pb
from test_gradients import direction

PLY = dict(E1=100e3, E2=8e3, nu12=.3, G12=5e3, G13=5e3, G23=3e3, rho=1e-3, alpha1=1e-6, alpha2=3e-5)
STRENGTHS = dict(Xt=1500, Xc=1000, Yt=50, Yc=150, S12=70)
PATH = dict(initialInc=.5, maxInc=.5, relTOL=1e-12)


def fd(f, h):
    return (f(h) - f(-h)) / (2 * h)


def check(exact, f, steps, tol=1e-5):
    """The error of the central difference falls with the square of the step, down to rounding."""
    error = lambda h: np.abs(fd(f, h) - exact).max() / np.abs(exact).max()
    e = error(steps[-1])
    assert e < tol and (e < 3e-7 or e < .03 * error(steps[0])), (exact, e)


BASE = roof(2, .7, 3, 3, 3, 3)
MOVES = BASE.P + .03 * np.sin(3 * BASE.P[..., ::-1]), direction(BASE, .2)
RNG = np.random.default_rng(2)
VALUES = dict(theta=RNG.uniform(-40, 40, (3, 4)), t=RNG.uniform(.03, .05, (3, 3)), skew=RNG.uniform(0, 20, 4))
ALONG = {k: RNG.standard_normal(v.shape) * s for (k, v), s in zip(VALUES.items(), (20, .02, 20))}
NUMBERS = dict(T1=30., k=.004, a=20.)
STEPS = dict(T1=10., k=.004, a=15.)


def curved(x=(0, 0, 0), theory="thin", supports=True, size=1.):
    """Curved shell with fields of every kind; x: geometry, control values and numbers move along fixed random directions."""
    X, (dP, dw) = MOVES
    v = {k: a + x[1] * ALONG[k] for k, a in VALUES.items()}
    n = {k: a + x[2] * STEPS[k] for k, a in NUMBERS.items()}
    theta = si.SplineField("theta", v["theta"])
    t = si.SplineField("t", v["t"], chart=si.CylinderChart((0, 0, 0), (0, -1, 0), (1, 0, -.2)), domain=((0, np.pi), (-4, 1)))
    skew = si.SplineField("skew", v["skew"], chart=lambda x: np.stack([x[:, 1] + .2 * x[:, 0], np.sin(x[:, 2])], 1), domain=((-3, 6), (-1.1, 1.1)))
    fun = si.FunctionField(lambda x, T1, k: T1 * np.cos(x[:, 0]) * np.exp(-k * x[:, 1]), T1=n["T1"], k=n["k"])
    plies = [si.Ply(t, angle=theta + si.Value(n["a"], {"a": 1.}), **PLY), si.Ply(.05, angle=-theta + skew, **PLY), si.Ply(si.steered_thickness(t * .5, fun), angle=fun, **PLY)]
    s = si.Shell(BASE.moved(X + x[0] * dP, BASE.w + x[0] * dw), si.Laminate(plies, (1, .2, .1), 10., offset=t * .3), None, theory)
    if supports:
        s.clamp("u0", "exact")
    s.add_pressure(-3. * size), s.add_edge_force("u1", np.array([2., 1, 4]) * size), s.add_gravity((5. * size, 0, -30. * size))
    return s


def derivatives(g):
    dP, dw = MOVES[1]
    return np.sum(g.P * dP) + np.sum(g.w * dw), sum(np.sum(g.fields[k] * a) for k, a in ALONG.items()), sum(g.parameters[k] * a for k, a in STEPS.items())


def loaded(s):
    s.add_temperature(6., 200.)
    return s


INDEX = me.FailureIndex(STRENGTHS)
RESULTS = {
    "mass": lambda s: gr.d_mass(s),
    "compliance": lambda s: s.static().compliance_gradient(),
    "warm compliance": lambda s: loaded(s).static().compliance_gradient(),
    "displacement": lambda s: loaded(s).static().displacement_gradient((1, .3), (0, .2, 1)),
    "p-norm": lambda s: loaded(s).static().measure_gradient(INDEX),
    "KS": lambda s: s.static().measure_gradient(INDEX, how="ks"),
    "mean": lambda s: loaded(s).static().measure_gradient(INDEX, how="integral", parameter=8),
    "moment": lambda s: loaded(s).static().measure_gradient(me.resultant("M22"), (.3, .4)),
    "stress": lambda s: loaded(s).static().measure_gradient(me.stress("11", 1, "bottom"), (.3, .4)),
    "strain": lambda s: s.static().measure_gradient(me.strain("11"), (.3, .4)),
    "shear stress": lambda s: s.static().measure_gradient(me.stress("23", 2, "middle"), (.3, .4)),
    "shear force": lambda s: s.static().measure_gradient(me.resultant("Q13"), (.3, .4)),
    "frequency": lambda s: s.frequencies(2, True).gradient(1),
    "buckling": lambda s: loaded(s).buckling(2).gradient(0),
    "loaded frequency": lambda s: s.frequencies(2, state=s.static()).gradient(0),
    "nonlinear p-norm": lambda s: loaded(s).nonlinear(**PATH).measure_gradient(INDEX),
    "nonlinear frequency": lambda s: s.frequencies(2, state=s.nonlinear(**PATH)).gradient(0)}


@pytest.mark.filterwarnings("ignore:ply 2. the thickness of steered tows")
@pytest.mark.parametrize("theory,name", [(t, n) for t in ("shear", "thin") for n in RESULTS if t == "shear" or n not in ("shear stress", "shear force")])
def test_gradients(theory, name):
    """For the geometry, with fields that stay in space, for the control values of three fields and for the numbers of functions."""
    size = .003 if name == "loaded frequency" else 1.
    make = lambda i: lambda h: RESULTS[name](curved(h * np.eye(3)[i], theory, size=size)).value
    exact = derivatives(RESULTS[name](curved((0, 0, 0), theory, size=size)))
    for i, x in enumerate(exact):
        check(x, make(i), (1e-2, 1e-3) if i else (1e-3, 1e-4), 2e-4)


def test_laminates_backwards():
    """The derivatives at a point, which go backwards through the laminate once for all plies, against complex steps for every ply."""
    from structiga.section import _laminate
    r, m, n = np.random.default_rng(0), 5, 7
    k = [dict(PLY, G13=5e3 * (1 + .2 * i), G23=3e3 / (1 + .1 * i), E2=8e3 + 900 * i) for i in range(n)]
    t, a = (lambda i: si.SplineField(f"t{i}", r.uniform(.02, .06, 4), 1)), (lambda i: si.SplineField(f"a{i}", r.uniform(-90, 90, 4), 1))
    s = si.Laminate([si.Ply(t(i), angle=a(i), **k[i]) for i in range(n)], offset=si.SplineField("o", r.uniform(-.1, .1, 4), 1))
    uv = np.stack([np.linspace(0, 1, m), np.full(m, .5)], 1)
    L = s.at(rect(1, 1, 2, 1, 1), uv)
    G, S, e = r.standard_normal((m, 6, 6)), r.standard_normal((m, 2, 2)), r.standard_normal((m, 8))
    G, S, I, E, K = G + np.swapaxes(G, 1, 2), 1e2 * (S + np.swapaxes(S, 1, 2)), r.standard_normal((m, 3)), r.standard_normal((m, 6, 2)), 1e-3 * r.standard_normal((m, n, 3, 5))
    T = np.array([3., 50.])
    one, (ke, two) = L._chain(G, S, I, E), L._pull_stresses(K, e, T)
    f = lambda v: np.sum(v["C"] * G) + np.sum(v["H"] * S) + np.sum(v["I"] * I) + np.sum(v["E"] * E)
    g_all = lambda v, e, T: np.einsum("mktij,mj->mkti", v["X"], e) - np.pad(v["Y"] @ T, ((0, 0),) * 3 + ((0, 2),))
    g = lambda v: np.sum(K * g_all(v, e, T))
    assert np.allclose(L.stresses(e, T), g_all(_laminate(s.plies, L.h, L.angle, L.offset), e, T), rtol=1e-11, atol=1e-9)
    assert np.isclose(np.sum(ke * e), np.sum(K * L.stresses(e)), rtol=1e-12)
    N = si.SplineField("n", np.eye(4)[0], 1)
    for i in range(4):                                          # the control value i of every field
        w = N.replaced(n=np.eye(4)[i]).at(rect(1, 1, 2, 1, 1), uv)
        for name, sink, q in (("chain", one, f), ("stresses", two, g)):
            for j in range(2 * n + 1):
                v = [z.astype(complex) for z in (L.h, L.angle, L.offset)]
                if j < 2 * n:
                    v[j // n][:, j % n] += 1e-30j * w
                else:
                    v[2] += 1e-30j * w
                exact = np.imag(q(_laminate(s.plies, *v))) / 1e-30
                assert np.isclose(sink.fields["o" if j == 2 * n else f"{'ta'[j // n]}{j % n}"][i], exact, rtol=1e-10, atol=1e-10), (name, i, j)


# ---- constant fields ----
def uniform(kind, theory):
    """Two joined curved shells whose laminate is made of numbers, of splines or of functions, all constant."""
    def f(name, v):
        return {"numbers": v, "splines": si.SplineField(name, np.full((3, 4), v)), "functions": si.FunctionField(lambda x, **k: k[name] + 0 * x[:, 0], **{name: v})}[kind]
    s = si.Laminate([si.Ply(f("h", .04), angle=f("a", 25.), **PLY), si.Ply(.05, angle=f("b", -50.), **PLY), si.Ply(.03, angle=70., **PLY)], (1, .2, .1), 10., offset=f("o", .01))
    q = [roof(2, .5, 1.5, 3, 3, 2, y0) for y0 in (0, 1.5)]
    t = si.Structure([si.Shell(x, s, theory=theory) for x in q])
    for x in t.shells:
        x.clamp("u0"), x.fix("u1", "z"), x.add_edge_force("u1", (-9., .5, 0)), x.add_pressure(1.), x.add_gravity((0, 0, -9.)), x.add_temperature(3., 40.)
    return t


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_constant_fields(theory):
    """The same as a laminate of numbers, to rounding: matrices, forces, temperature, results of all analyses and the gradients for the geometry."""
    def results(s):
        r, n = s.static(), s.nonlinear(**PATH)
        k = pb.Koiter(s, 1, 1.)
        g = [r.measure_gradient(INDEX), s.frequencies(1, True).gradient(0), n.measure_gradient(me.stress("22", 0), how="integral", parameter=2), s.buckling(1).gradient(0)]
        d = n.d[-1]
        return [s.calc_K0().data, s.calc_KT(d).data, s.calc_KG(d).data, s.calc_M(True).data, s.calc_fint(d), s.calc_fext(d), r.d, d, s.frequencies(2, True).values, s.buckling(2).values, [k.a, k.b], [s.mass(), s.energy(d)],
                r.measure_value(INDEX, how="ks"), *(x.P for x in g), *(x.w for x in g)]
    a = results(uniform("numbers", theory))
    for kind in ("splines", "functions"):
        for i, (x, y) in enumerate(zip(a, results(uniform(kind, theory)))):
            assert np.abs(np.subtract(x, y)).max() < (1e-13 if i in (0, 3, 5) else 1e-8) * np.abs(x).max(), (kind, i)


# ---- trimmed structures ----
def ribbed(theory="thin", move=(0, 0, 0), coupling="penalty", **p):
    """Skin with a hole and an oblique blade, both with steered fibres: hole and blade move over the skin, whose fields stay in space or on the patch."""
    sc = pytest.importorskip("structcad")
    m = sc.Model(**{**dict(y=.17, a=.115, x=.42), **p})
    skin = (m.rect(.6, .4) - m.disk(.05, (m["x"], .3, 0))).tag("skin")
    blade = m.line((m["a"], m["y"], 0), (.45, m["y"] + .02, 0)).extrude((0, 0, .04)).tag("blade")
    k = dict(E1=140e9, E2=10e9, nu12=.3, G12=5e9, G13=5e9, G23=3.5e9, rho=1600.)
    r = np.random.default_rng(4)
    v = [r.uniform(-50, 50, (4, 3)) + move[1] * 20 * r.standard_normal((4, 3)), r.uniform(.8, 1.2, (3, 3)) + move[1] * .2 * r.standard_normal((3, 3))]
    theta = si.SplineField("theta", v[0], chart=si.PlaneChart(), domain=((0, .6), (0, .4)))
    size = si.SplineField("size", v[1])
    fun = si.FunctionField(lambda X, T: T * np.cos(4 * X[:, 0] + 9 * X[:, 2]), T=40. + 10 * move[2])
    a = [si.Ply(size * .001, angle=theta, **k), si.Ply(.0015, angle=-theta, **k), si.Ply(.001, angle=fun, **k)]
    sections = dict(skin=si.Laminate(a, (1, 0, 0)), blade=si.Laminate([si.Ply(.002, angle=fun, **k), si.Ply(size * .001, angle=0., **k)], (1, 0, 0)))
    s = si.Structure.from_shape(m.fragment([skin, blade]), sections, elements=dict(skin=6, blade=(5, 2)), theory=theory, coupling=coupling)        # the differences below ask for less scatter than Nitsche's method leaves, 4e-10 of the buckling load
    at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-9)
    s.clamp(at(0, 0.)), s.add_edge_force(at(0, .6), (-1e4, 30., 10.)), s.add_pressure("skin", 800.)
    d = np.random.default_rng(4)
    along = []
    for shape, step, lo, hi in (((4, 3), 20, -50, 50), ((3, 3), .2, .8, 1.2)):
        d.uniform(lo, hi, shape), along.append(step * d.standard_normal(shape))
    return s, dict(theta=along[0], size=along[1])


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_trimmed_structure(theory):
    """Moving hole and moving blade over skins with fields: the outline, the joints that slide to another laminate and the fields all contribute."""
    mises = me.von_mises(1e6)
    mean = dict(how="integral", parameter=6)

    def results(s, gradients=False):
        r, f, b = s.static(), s.frequencies(1), s.buckling(1)
        n = s.nonlinear(initialInc=1., maxInc=1., relTOL=1e-11) if theory == "thin" else r
        if not gradients:
            return np.array([s.mass(), r.compliance, r.measure_value(mises, **mean), f.values[0], b.values[0], n.measure_value(mises, **mean)])
        return [gr.d_mass(s), r.compliance_gradient(), r.measure_gradient(mises, **mean), f.gradient(0), b.gradient(0), n.measure_gradient(mises, **mean)]
    s, along = ribbed(theory)
    g = results(s, True)
    v0 = np.array([q.value for q in g])
    for name, v in dict(y=.17, x=.42, a=.115).items():
        if theory == "shear" and name != "y":
            continue
        e = []
        for h in (3e-4 * v, 3e-3 * v):
            if e and np.all(e[0] < 1e-3):
                break
            fd = (results(ribbed(theory, **{name: v + h})[0]) - results(ribbed(theory, **{name: v - h})[0])) / (2 * h)
            x = np.array([q.parameters.get(name, 0.) for q in g])
            e.append(np.abs(fd - x) / np.maximum(np.abs(x), 1e-2 * np.abs(v0 / v)))
        assert np.all(np.min(e, 0) < 1e-3), (name, e)
    for i, x in ((1, [sum(np.sum(q.fields[k] * a) for k, a in along.items()) for q in g]), (2, [q.parameters["T"] * 10 for q in g])):
        h = 1e-3 * np.eye(3)[i]                                 # the other tests of the fields take several steps
        e = np.abs((results(ribbed(theory, h)[0]) - results(ribbed(theory, -h)[0])) / 2e-3 - x) / np.maximum(np.abs(x), 1e-3 * np.abs(v0))
        assert np.all(e < 1e-5), (i, e)


# ---- buckling about loaded states, limit points, imperfections ----
def panel(move=0., a=.1, theory="thin", warm=0.):
    """Roof of steered fibres with an imperfection; `move` goes along fixed random directions of both fields."""
    r = np.random.default_rng(7)
    k = dict(E1=3000., E2=500., nu12=.3, G12=300., G13=300., G23=200., rho=1e-3, alpha1=1e-5, alpha2=1e-4)
    theta = si.SplineField("theta", r.uniform(-60, 60, (3, 3)) + move * 20 * r.standard_normal((3, 3)))
    t = si.SplineField("t", r.uniform(.22, .28, (3, 3)) + move * .05 * r.standard_normal((3, 3)))
    s = si.Shell(roof(100., .25, 60., 3, 5, 5), si.Laminate([si.Ply(t, angle=x, **k) for x in (theta, -theta, -theta, theta)], (0, 1, 0)), theory=theory)
    s.fix("u0"), s.fix("u1"), s.fix("v0", "xz"), s.fix("v1", "xz"), s.add_surface_force((0, 0, -.02))
    if warm:
        s.add_temperature(warm, .5 * warm)
    return s.imperfect(lambda X: np.sin(np.pi * X[:, 1] / 60) * (1 + X[:, 0] / 30), si.Value(a, {"a": 1.}))


def moved_fields():
    r = np.random.default_rng(7)
    r.uniform(-60, 60, (3, 3))
    theta = 20 * r.standard_normal((3, 3))
    r.uniform(.22, .28, (3, 3))
    return dict(theta=theta, t=.05 * r.standard_normal((3, 3)))


@pytest.mark.parametrize("theory, warm", [("thin", 3.), ("shear", 0.)])
def test_loaded_states(theory, warm):
    """Buckling and vibration about a loaded state, the limit load, Koiter's critical load: derivatives with respect to the control values and to the amplitude of an imperfection of a steered shell."""
    along = moved_fields()

    def results(s, at=None):
        path = s.nonlinear(initialInc=.2, maxInc=.2, final_load_factor=.4, relTOL=1e-10)
        if at is None:
            at = s.nonlinear("arc_length_crisfield", initialInc=.1, maxInc=.15, final_load_factor=None, maxArcLength=1e30, stop_criterion=lambda an: len(an.cs) > 14).critical_points(1)[0]
        return [s.buckling(1, state=path), s.frequencies(1, state=path), pb.LimitPoint(s, at.d, at.load_factor)], at
    base, at = results(panel(theory=theory, warm=warm))
    assert at.kind == "limit"
    value = lambda r: np.array([r[0].values[0], r[1].values[0], r[2].load_factor])
    g = [base[0].gradient(0), base[1].gradient(0), base[2].gradient()]
    for x, exact in (("move", [sum(np.sum(q.fields[k] * v) for k, v in along.items()) for q in g]), ("a", [q.parameters["a"] for q in g])):
        p0 = dict(move=0., a=.1)
        e = [np.abs(fd(lambda h: value(results(panel(**{**p0, x: p0[x] + h}, theory=theory, warm=warm), at)[0]), h) / exact - 1) for h in (3e-3, 5e-4)]
        assert np.all(e[1] < 1e-5), (x, e)


# ---- paths of fibres ----
def test_curvature_of_known_paths():
    """Circles and radii in a plane, parallels and meridians of a sphere of the radius 2, and lines that cross them at 30 degrees."""
    from shapes import hemisphere
    uv = np.random.default_rng(0).random((6, 2))
    p = rect(1, 1, 3, 3, 3)
    circle = si.FunctionField(lambda x: 90 + np.arctan(x[:, 1] / x[:, 0]) * 180 / np.pi)
    s = si.Shell(p.moved(p.P + (1., .2, 0)), si.Laminate([si.Ply(.1, angle=a, **PLY) for a in (circle, circle - 90.)], (1, 0, 0)))
    r = np.linalg.norm(s.patch.evaluate(uv), axis=1)
    for (ply, kind), v in {(0, "curvature"): 1, (0, "divergence"): 0, (1, "curvature"): 0, (1, "divergence"): 1}.items():
        assert np.allclose(s.fiber_curvature(ply, uv, kind) * r, v, atol=1e-13)
    s = si.Shell(hemisphere(2., 1.2, 3, 3, 3), si.Laminate([si.Ply(.1, angle=a, **PLY) for a in (0., 90., 30.)], (0, 0, 1.)))
    t = np.tan(np.arcsin(s.patch.evaluate(uv)[:, 2] / 2)) / 2
    assert np.allclose([s.fiber_curvature(k, uv) for k in range(3)], [0 * t, -t, -t / 2], atol=1e-12) and np.allclose(s.fiber_curvature(0, uv, "divergence"), -t, atol=1e-12)


@pytest.mark.parametrize("kind", ["curvature", "divergence"])
def test_curvature_gradient(kind):
    """For geometry, control values and numbers, for fields on the patch, in charts and by functions, as a smooth maximum, a mean and at a point."""
    warnings.simplefilter("ignore", RuntimeWarning)             # ply 2 has the thickness of steered tows, which does not matter here
    for ply, how in ((0, dict()), (1, dict(how="integral", parameter=4)), (2, dict(uv=(.3, .4)))):
        f = lambda s: s.fiber_curvature_gradient(ply, kind=kind, **how)
        dP, dw = MOVES[1]
        g = f(curved())
        exact = [np.sum(g.P * dP) + np.sum(g.w * dw), sum(np.sum(g.fields.get(k, 0.) * a) for k, a in ALONG.items()), sum(g.parameters.get(k, 0.) * a for k, a in STEPS.items())]
        for i, x in enumerate(exact):
            if x:
                check(x, lambda h: f(curved(h * np.eye(3)[i])).value, (1e-3, 1e-4), 1e-6)
    s = curved()
    assert np.abs(s.fiber_curvature(0, kind=kind)).max() < s.fiber_curvature_gradient(0, kind=kind).value


def test_thickness_of_steered_tows():
    """h / cos(angle) keeps the flow of the tows, as the divergence of the paths says; the warning and the refusal of what the formula does not hold for."""
    def shell(f, axis=0.):
        t = si.SplineField("t", f)
        return si.Shell(rect(1, 1, 3, 2, 2), si.Laminate([si.Ply(si.steered_thickness(.1, t, axis), angle=t, **PLY)], (1, 0, 0)))
    s, h = shell([10., 60., 30.]), 1e-5
    uv = np.array([(.1, .2), (.4, .4), (.8, .3)])
    at = lambda d: s.section_at(uv + (d, 0))
    x = at(0)
    assert np.allclose(x.h[:, 0] * np.cos(np.radians(x.angle[:, 0])), .1, rtol=1e-14)
    flow = (at(h).h - at(-h).h)[:, 0] / (2 * h) * np.cos(np.radians(x.angle[:, 0])) + x.h[:, 0] * s.fiber_curvature(0, uv, "divergence")
    assert np.abs(flow).max() < 1e-8 and np.abs(s.fiber_curvature(0, uv, "divergence")).max() > .3
    with pytest.warns(RuntimeWarning, match="changes by up to .* across it"):
        shell([[10., 60.], [20., 30.]])
    with pytest.warns(RuntimeWarning, match="axis at 90 degrees"):
        shell([10., 60., 30.], 90.).with_fields(t=[11., 60., 30.])
    with pytest.raises(ValueError, match="degrees with the axis at .* more than 80"):
        shell([10., 90., 90.])


def test_refusals():
    ply = lambda **k: si.Ply(**{**dict(h=.1), **PLY, **k})
    p = rect(1, 1, 3, 2, 2)
    s = si.Shell(p, si.Laminate([ply(angle=si.SplineField("a", [0., 40.])), ply()]))
    s.clamp("u0"), s.add_edge_force("u1", (0, 0, 1.))
    for f, text in ((lambda: s.section.C, "use Shell.section_at"), (lambda: si.Shell(p, si.Laminate([ply(h=si.SplineField("h", [.1, -.1]))])), "thickness .* must be positive"),
                    (lambda: s.with_fields(b=[1.]), r"no field has the name \['b'\]"), (lambda: s.with_fields(a=[1., 2., 3.]), "3 new values, 2"), (lambda: loaded(s.with_fields()).interlaminar(np.zeros(s.n), (.5, .5)), "not available with a temperature"),
                    (lambda: si.Laminate([ply(angle=si.SplineField("a", [0., 1.])), ply(angle=si.SplineField("a", [0., 1.]))]), "two different fields have the name 'a'"),
                    (lambda: si.SplineField("a", [1., np.nan]), "finite control values"), (lambda: si.SplineField("a", np.ones(5), knots=([0, 0, 1, 1], None)), "need 8"),
                    (lambda: si.steered_thickness(.1, 30.), "needs a field"), (lambda: s.fiber_curvature(2), "ply 2 does not exist"), (lambda: me.fiber_curvature(0, "radius"), "'curvature' or 'divergence'"),
                    (lambda: s.section.fields["a"] / s.section.fields["a"], "not defined")):
        with pytest.raises((ValueError, TypeError), match=text):
            f()
    bad = si.Shell(p, si.Laminate([ply(angle=si.FunctionField(lambda x: 9 * np.abs(x[:, 0] - .5)))]))      # the values are right, but not the derivative by a complex step
    bad.clamp("u0"), bad.add_edge_force("u1", (0, 0, 1.))
    with pytest.raises(ValueError, match="not analytic"):
        bad.static().compliance_gradient()
    with pytest.raises(ValueError, match="use the adjoint form"):
        gr.dK_dp(bad, (np.ones(p.P.shape), None))


# ---- plates against published results and finite elements ----
GRAPHITE = dict(E1=181e9, E2=10.27e9, nu12=.28, G12=7.17e9, G13=7.17e9, G23=7.17e9, rho=1600.)


def compressed(a, b, sheet, signs, angle, field, elements, theory="thin", free=False):
    """Factor of the load per length at buckling and lowest frequency of a plate a x b on simple supports, shortened uniformly along x while its long edges are free in the plane; free: the edge y = 0 has no support."""
    from post_shapes import equal, net
    s = si.Shell(rect(a, b, 4, *elements), si.Laminate([si.Ply(sheet, angle=q * field + angle, **GRAPHITE) for q in signs], (1, 0, 0)), theory=theory)
    for e, along in (("u0", "v"), ("u1", "v"), ("v0", "u"), ("v1", "u")):
        if e != "v0" or not free:
            s.fix(e, "z")
            if theory == "shear":
                s.fix_shear(e, along)
    k = net(s)
    s.fix("u0", "x"), equal(s, k[-1], 0), s.fix(k[0, :1], "y"), s.add_edge_force("u1", (-1e3, 0, 0))
    return s.buckling(1).values[0] * 1e3, s.frequencies(1).values[0]


SYMMETRIC = [1., -1.] * 3 + [-1., 1.] * 3
KINK = si.SplineField("T", [[75., 0., 75.]], degree=1)


def test_published_buckling_loads():
    """[90 +- <0|75>]3s of Gurdal, Tatting and Wu: 3.067 (finite elements) and 3.077 (differential quadrature) for a square plate, 45.33 and 45.64 for the length 4 b, in Raju, Wu, Kim and Weaver, Table 1; and the loads
    of long plates with one free edge, 168.47 N for [+-45]2s and 309.78 N for angles from 80 at the free edge to 10 degrees, in Wu, Weaver, Raju and Kim, Table 3 (finite elements: 168.32 and 309.53)."""
    t, b = 1.272e-4, .254
    factor = lambda a, N: N * a * a / (181e9 * (12 * t)**3)
    assert 3.067 < factor(b, compressed(b, b, t, SYMMETRIC, 90., KINK, (12, 12))[0]) < 3.077
    assert 45.33 < factor(4 * b, compressed(4 * b, b, t, SYMMETRIC, 90., KINK, (24, 8))[0]) < 46.0
    for T, load in (([45., 45.], 168.47), ([80., 10.], 309.78)):
        N = compressed(20 * b, b, .127e-3, [1., -1., 1., -1., -1., 1., -1., 1.], 0., si.SplineField("T", [T], 1), (30, 4), free=True)[0]
        assert np.isclose(N * b, load, rtol=4e-3)


@pytest.mark.parametrize("tows, factor, omega", [(False, (3.06778, 3.06751), (945.4515, 945.1708)), (True, (21.69766, 21.73382), (1710.4560, 1710.3967))])
def test_steered_plate_structfea(tows, factor, omega):
    """The square plate, with constant thickness and with that of steered tows, against Quad4 elements of structfea with one property for each of 64 x 64 and 128 x 128 elements, extrapolated for an error of the second order
    (verification/structfea_reference.py steered)."""
    t, a = 1.272e-4, .254
    h = si.steered_thickness(t, KINK + 90., 90.) if tows else t
    N, w = compressed(a, a, h, SYMMETRIC, 90., KINK, (16, 16), "shear")
    exact = [y + (y - x) / 3 for x, y in (factor, omega)]
    assert np.isclose(N * a * a / (181e9 * (12 * t)**3), exact[0], rtol=2e-4) and np.isclose(w, exact[1], rtol=5e-5)


def test_terms_at_joints_are_added_first(monkeypatch):
    """Derivatives at the joints are led back through the laminates once for a sum of gradients, and the result is the sum of those led back one by one."""
    from shapes import flat
    from structiga.varying import Laminates
    chart = si.PlaneChart((0, 0, 0), (1, 0, 0), (0, 1, 0))

    def model():
        h = si.SplineField("h", np.linspace(.004, .006, 6).reshape(3, 2), chart=chart, domain=((0, .4), (0, .4)))
        sec = si.Laminate([si.Ply(h, E1=70e9, E2=70e9, nu12=.3, G12=27e9, G13=27e9, G23=27e9, rho=2700.)], direction=(1, 0, 0))
        return si.Structure([si.Shell(flat((0, .2 * k, 0), (.4, 0, 0), (0, .2, 0), 3, 4, 2), sec) for k in range(2)])
    s, rng = model(), np.random.default_rng(0)
    d, a, b = (1e-5 * rng.standard_normal(s.n) for _ in range(3))
    count, pull = [], Laminates._pull
    monkeypatch.setattr(Laminates, "_pull", lambda self, *x: count.append(1) or pull(self, *x))
    terms = lambda: (gr.d_KT(s, d, a, b), gr.d_KG(s, d, a, a), gr.d_KT(s, None, b, b))
    x, y, z = terms()
    together = (x * 2.0 + y - z).fields["h"]
    once = len(count)
    count.clear()
    apart = [g.fields["h"] for g in terms()]
    assert len(count) == 3 * once and np.allclose(together, 2 * apart[0] + apart[1] - apart[2], rtol=1e-11, atol=1e-13 * np.abs(apart[0]).max())

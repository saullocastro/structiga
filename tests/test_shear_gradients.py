"""Derivatives of the shell with transverse shear, of laminates, of strains and stresses and of limit loads, against differences with two step sizes."""
import numpy as np
import pytest
from shapes import cylinder, flat, quarter_roof, roof, si
from structiga import gradients as gr
from structiga import measures as me
from structiga.analyses import LimitPoint
from test_gradients import direction, loads
from test_patch import VALUES, cad

A = np.array([[5.0, 1, .3], [1, 3, .2], [.3, .2, 1]]) * 1e4
B = A * .01 * np.array([[1, .2, .1], [.2, -1, .3], [.1, .3, .5]])
H = np.array([[30.0, 4], [4, 20]]) * 1e3
R = np.random.default_rng(1)


def fd(f, h):
    return (f(h) - f(-h)) / (2 * h)


def check(exact, f, steps=(1e-3, 1e-4), tol=1e-5):
    """The error of the central difference falls with the square of the step, down to rounding."""
    exact = np.asarray(exact)
    e = [np.abs(fd(f, h) - exact).max() / np.abs(exact).max() for h in steps]
    assert e[1] < tol and (e[1] < .03 * e[0] or e[1] < 2e-7), e


def coupled(P=None, w=None, dC=0.0, dH=0.0):
    p = roof(2, .7, 3, 3, 2, 2)
    p = p.moved(p.P + .03 * np.sin(3 * p.P[..., ::-1]), p.w) if P is None else p.moved(P, w)
    return loads(si.Shell(p, si.Section(A + dC, B + dC * .1, A * .02 + dC * .02, (2.0, .01, .02), (1, .2, .1), 20.0, H + dH), None, "shear"))


def test_force_and_tangent():
    s = coupled()
    d, a = .05 * R.standard_normal(s.n), R.standard_normal(s.n)
    check(s.calc_fint(d) @ a, lambda h: s.energy(d + h * a))
    check(s.calc_KT(d) @ a, lambda h: s.calc_fint(d + h * a))
    check(s.calc_KG(d) @ a, lambda h: s.calc_KT(h * d) @ a)
    assert abs(s.calc_KT(d) - s.calc_KT(d).T).max() < 1e-13 * abs(s.calc_KT(d)).max()


def test_matrices_and_vectors():
    """Adjoint and direct derivatives with control points, weights and all unknowns changing."""
    s = coupled()
    dP, dw = direction(s.patch)
    d, a, b, dd = .05 * R.standard_normal(s.n), R.standard_normal(s.n), R.standard_normal(s.n), R.standard_normal(s.n)
    make = lambda h: coupled(s.patch.P + h * dP, s.patch.w + h * dw)
    along = lambda g, u: np.sum(g.P * dP) + np.sum(g.w * dw) + g.d @ u
    assert abs(gr.dK_dp(s, (dP, None), d) - gr.dK_dp(s, (dP, 0 * dw), d)).max() == 0
    for g, f, direct in ((gr.d_fint(s, d, a), lambda q, u: a @ q.calc_fint(u), a @ gr.dfint_dp(s, (dP, dw), d) + a @ (s.calc_KT(d) @ dd)),
                         (gr.d_KT(s, d, a, b), lambda q, u: a @ (q.calc_KT(u) @ b), a @ (gr.dK_dp(s, (dP, dw), d, dd) @ b)),
                         (gr.d_KG(s, d, a, b), lambda q, u: a @ (q.calc_KG(u) @ b), a @ (gr.dKG_dp(s, (dP, dw), d, dd) @ b)),
                         (gr.d_M(s, a, b, True, d), lambda q, u: a @ (q.calc_M(True, u) @ b), a @ (gr.dM_dp(s, (dP, dw), True, d, dd) @ b)),
                         (gr.d_fext(s, a, d), lambda q, u: a @ q.calc_fext(u), a @ gr.dfext_dp(s, (dP, dw), d) + a @ (s.calc_KL(d) @ dd))):
        assert np.isclose(g.value, f(s, d), rtol=1e-10) and np.isclose(along(g, dd), direct, rtol=1e-9)
        check(along(g, dd), lambda h: f(make(h), d + h * dd))
    g, X = gr.d_KT(s, d, a, b), np.array([[1.0, .3, .2], [.3, -.5, .1], [.2, .1, .4]])
    check(np.sum((g.A + .1 * g.B + .02 * g.D) * X), lambda h: a @ (coupled(dC=h * X).calc_KT(d) @ b), (100.0, 10.0))
    check(np.sum(g.shear * X[:2, :2]), lambda h: a @ (coupled(dH=h * X[:2, :2]).calc_KT(d) @ b), (100.0, 10.0))


@pytest.mark.parametrize("linear", [False, True])
def test_strains(linear):
    s = coupled()
    dP, dw = direction(s.patch)
    uv, d = R.random((5, 2)), .05 * R.standard_normal(s.n)
    c, dd = R.standard_normal((5, 8)) * np.r_[1, 1, 1, .1, .1, .1, 1, 1], R.standard_normal(s.n)
    g = gr.d_strains(s, d, uv, c, linear)
    f = lambda h: np.sum(c * coupled(s.patch.P + h * dP, s.patch.w + h * dw).strains(d + h * dd, uv, linear)[0])
    assert np.isclose(g.value, f(0))
    check(np.sum(g.P * dP) + np.sum(g.w * dw) + g.d @ dd, f)


@pytest.mark.parametrize("kink", [False, True])
@pytest.mark.parametrize("first", ["thin", "shear"])
def test_joint(kink, first):
    """A thin or shear shell joined to a shear shell: force, tangent and their derivatives with the shape of both."""
    p = [cylinder(2, 0, .5, 0, 1, 3, 2, 2)]
    e = p[0].evaluate([[1, 0], [1, 1]])
    p.append(flat(e[0], e[1] - e[0], (.3, .1, .8), 3, 3, 2) if kink else cylinder(2, .5, 1.0, 0, 1, 3, 2, 3))
    D = [direction(q, .05) for q in p]

    def make(h, j=None):
        t = si.Structure([si.Shell(q.moved(q.P + h * x, q.w + h * y), si.Section(A, B, A * .02, 0.0, None, 0, H), None, k) for q, (x, y), k in zip(p, D, (first, "shear"))],
                         **({} if j is None else dict(joints="none", tol=1.0)))
        if j is not None:
            t.add_joint(j)
        return t
    t = make(0)
    d, a, b = .02 * R.standard_normal(t.n), R.standard_normal(t.n), R.standard_normal(t.n)
    check(t.calc_fint(d) @ a, lambda h: t.energy(d + h * a), (1e-4, 1e-5))
    check(t.calc_KT(d) @ a, lambda h: t.calc_fint(d + h * a), (1e-4, 1e-5))
    for g, f in ((gr.d_fint(t, d, a), lambda q: a @ q.calc_fint(d)), (gr.d_KT(t, d, a, b), lambda q: a @ (q.calc_KT(d) @ b)), (gr.d_KG(t, d, a, b), lambda q: a @ (q.calc_KG(d) @ b))):
        check(sum(np.sum(x.P * u) + np.sum(x.w * v) for x, (u, v) in zip(g.shells, D)), lambda h: f(make(h, t.joints[0])), (1e-4, 1e-5))


STRENGTHS = dict(Xt=1500, Xc=1000, Yt=50, Yc=150, S12=70)
PATH = dict(initialInc=.5, maxInc=.5, relTOL=1e-12)
TSAI_WU = {"shear": me.FailureIndex(STRENGTHS | dict(S13=80, S23=60)), "thin": me.FailureIndex(STRENGTHS)}
RESULTS = {
    "compliance": lambda s: s.static().compliance_gradient(),
    "displacement": lambda s: s.static().displacement_gradient((1, .3), (0, .2, 1)),
    "p-norm": lambda s: s.static().measure_gradient(TSAI_WU[s.theory]),
    "KS": lambda s: s.static().measure_gradient(TSAI_WU[s.theory], how="ks"),
    "moment": lambda s: s.static().measure_gradient(me.resultant("M22"), (.3, .4)),
    "stress": lambda s: s.static().measure_gradient(me.stress("11", 1, "bottom"), (.3, .4)),
    "shear stress": lambda s: s.static().measure_gradient(me.stress("23", 1, "middle"), (.3, .4)),
    "frequency": lambda s: s.frequencies(2, True).gradient(1),
    "buckling": lambda s: s.buckling(2).gradient(0),
    "loaded frequency": lambda s: s.frequencies(2, state=s.static()).gradient(0),
    "interlaminar": lambda s: s.static().measure_gradient(me.interlaminar("13", 1, "bottom"), (.3, .4)),
    "interlaminar, two points": lambda s: s.static().measure_gradient(me.interlaminar("23", 0), [(.3, .4), (.9, .7)], parameter=6),
    "delamination": lambda s: s.static().measure_gradient(me.delamination(80, 60), how="integral"),
    "nonlinear delamination": lambda s: s.nonlinear(**PATH).measure_gradient(me.delamination(80, 60), how="ks", parameter=8),
    "nonlinear p-norm": lambda s: s.nonlinear(**PATH).measure_gradient(TSAI_WU[s.theory]),
    "nonlinear frequency": lambda s: s.frequencies(2, state=s.nonlinear(**PATH)).gradient(0)}


@pytest.mark.parametrize("theory,name", [(t, n) for t in ("shear", "thin") for n in RESULTS if (t, n) != ("thin", "shear stress")])
def test_results(theory, name):
    """Gradients of the analyses against rebuilt shells: curved laminate with the exact clamp, for the control points and weights, a named thickness and a named angle."""
    p = roof(2, .7, 3, 3, 3, 3)
    P, (dP, dw) = p.P + .03 * np.sin(3 * p.P[..., ::-1]), direction(p, .2)
    k = dict(E1=100e3, E2=8e3, nu12=.3, G12=5e3, G13=5e3, G23=3e3, rho=1e-3)
    size = .003 if name == "loaded frequency" else 1.0                              # the load of the linear state has to stay below the buckling load

    def make(x):
        plies = [si.Ply(.03 + x[1], angle=20 + x[2], h_name="t", angle_name="a", **k), si.Ply(.05, angle=-30, **k), si.Ply(.03 + x[1], angle=70 + x[2], h_name="t", angle_name="a", **k)]
        s = si.Shell(p.moved(P + x[0] * dP, p.w + x[0] * dw), si.Laminate(plies, (1, .2, .1), 10.0), None, theory)
        s.clamp("u0", "exact")
        s.add_pressure(-3.0 * size)
        s.add_edge_force("u1", np.array([2.0, 1, 4]) * size)
        if "frequency" not in name:
            s.add_edge_moment("v1", .2)
        return s
    g = RESULTS[name](make((0, 0, 0)))
    f = lambda i: lambda h: RESULTS[name](make(h * np.eye(3)[i])).value
    check(np.sum(g.P * dP) + np.sum(g.w * dw), f(0), (1e-3, 1e-4), 2e-4)
    check(g.parameters["t"], f(1), (1e-4, 1e-5))
    check(g.parameters["a"], f(2), (1e-1, 1e-2))


@pytest.mark.parametrize("which", ["cone", "torus"])
def test_cad_parameters(which):
    """Largest von Mises stress (p-norm) and first frequency of structCAD parts with transverse shear."""
    def results(**change):
        p = cad(which, **change)
        p = p.refine((max(p.p, 3), max(p.q, 3)), (3, 3))
        s = si.Shell(p, si.isotropic(70e9, .3, .02, 2700.0), None, "shear")
        s.clamp("v0", "exact")
        s.add_surface_force((1e3, 200, -500))
        return s.static().measure_gradient(me.von_mises(1e6)), s.frequencies(2).gradient(0)
    g = results()
    for n in g[0].parameters:
        exact, f = [q.parameters[n] for q in g], lambda h: np.array([q.value for q in results(**{n: VALUES[n] + h})])
        if np.any(exact):
            check(exact, f, (1e-3, 1e-4), 1e-4)
        else:                                                                     # the part does not have this parameter
            assert np.allclose(f(1e-3), f(0), rtol=1e-12)


@pytest.mark.parametrize("theory", ["shear", "thin"])
def test_limit_load(theory):
    """Upper and lower limit load of the hinged roof (Sze et al. 2004: 0.7421, 0.1729 of 3000, see test_nonlinear) and their derivatives against limit points found again."""
    p = quarter_roof(2540, .1, 254, 3, 4, 4)
    dP = np.random.default_rng(3).standard_normal(p.P.shape)
    dP[..., 1] = dP[0, :, 0] = dP[1, :, 0] = 0
    dP[1], dP[:, 1] = dP[0], dP[:, 0]                                             # the planes of symmetry stay

    def make(t=0.0, h=0.0):
        s = si.Shell(p.moved(p.P + t * dP, p.w), si.isotropic(3102.75, .3, 12.7 + h, h_name="h"), None, theory)
        s.symmetry("u0")
        s.symmetry("v0")
        s.fix("u1")
        s.add_point_force((0, 0), (0, 0, -750.0))
        return s
    r = make().nonlinear("arc_length_crisfield", initialInc=.05, maxInc=.1, maxArcLength=60)
    for k, ref in enumerate((.7421, .1729)):
        q = r.limit_point(k)
        g = q.gradient()
        assert np.isclose(q.load_factor, ref, rtol=.03) and np.isclose(g.value, q.load_factor)
        s = q.shell
        assert np.linalg.norm(s.reduction[0].T @ (s.calc_KT(q.d) @ q.mode)) < 1e-7 * abs(s.calc_KT(q.d)).max()
        again = lambda **x: LimitPoint(make(**x), q.d, q.load_factor).load_factor
        check(np.sum(g.P * dP), lambda e: again(t=e), (1e-2, 1e-3))
        check(g.parameters["h"], lambda e: again(h=e), (1e-1, 1e-2))
    with pytest.raises(ValueError, match="turn 2 times"):
        r.limit_point(2)


def test_smooth_maximum():
    """Bounds and derivatives of both functions; a failure index is proportional to the stress and 1 at each strength."""
    v = R.random((4, 5))
    for how, p, over in (("pnorm", 20.0, v.max() * 20**(1 / 20)), ("ks", 50.0, v.max() + np.log(20) / 50)):
        m, g = me.smooth_maximum(v, how, p)
        assert v.max() <= m <= over
        dv = R.standard_normal(v.shape)
        check(np.sum(g * dv), lambda h: me.smooth_maximum(v + h * dv, how, p)[0], (1e-3, 1e-4))
    f = me.FailureIndex(STRENGTHS)
    f._F, f._f = (a[None] for a in f._form(STRENGTHS))
    s = np.array([[1500.0, 0, 0, 0, 0], [-1000, 0, 0, 0, 0], [0, 50, 0, 0, 0], [0, -150, 0, 0, 0], [0, 0, 70, 0, 0]])[:, None]
    assert np.allclose(f._value(s)[0], 1) and np.allclose(f._value(3 * s)[0], 3) and f._value(0 * s)[0].max() == 0
    for bad, text in (({"Xt": 1.0}, "together"), ({"S12": -1.0}, "positive"), ({"Z": 1.0}, "unknown")):
        with pytest.raises(ValueError, match=text):
            f._form(bad)
    for bad in ((v, "max"), (v, "pnorm", .5), (v, "ks", 0.0)):
        with pytest.raises(ValueError):
            me.smooth_maximum(*bad)

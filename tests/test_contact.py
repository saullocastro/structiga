"""Contact without friction in the nonlinear analysis: derivatives by differences, closed solutions of strips, an elastica, and gradients against models built again."""
import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import cad_shapes  # noqa: E402
from shapes import rect, roof, si
from structiga import contact as ct
from structiga.analyses import _measure

E, NU, H, L = 70e9, .3, .005, 1.
D = E * H**3 / 12 / (1 - NU**2)
STEPS = dict(initialInc=.25, maxInc=.25)
BODIES = {"plane": lambda z, n: ct.Plane((0., 0., z), (n, .2, 1.)), "sphere": lambda z, n: ct.Sphere(si.Value(n + 1.7, n.d), (.1, .2, si.Value(z - 2, z.d))),
          "cylinder": lambda z, n: ct.Cylinder(.8, (.1, .2, si.Value(z - 1, z.d)), (1., n, .1)), "bore": lambda z, n: ct.Cylinder(1.6, (.1, 0., z), (1., n, .1), True)}

VALUES = dict(thick=np.array([[.03, .034, .028], [.033, .03, .036], [.029, .031, .03]]), turn=np.array([[20., 50.], [-10., 35.]]))
ALONG = dict(thick=.01 * np.array([[1., -2, .5], [.7, 1, -1], [.2, .8, 1.5]]), turn=np.array([[10., -5.], [20., 8.]]))


def curved(kind, theory="thin", t=0., change=None, h=0., z=0., n=0., fields=0., number=0.):
    """One or two curved laminates of coupled plies, moved by t along `change` of points and weights; h: thickness, z, n: numbers of the body. If the kind ends with "varying", angles and thicknesses are fields, whose control values
    move with `fields` along ALONG, and one number with `number`."""
    kind, varying = kind.replace(" varying", ""), "varying" in kind
    a, b = roof(2, .3, 1.1, 3, 2, 2), roof(2, .6, 2, 3, 3, 2)
    dP, dQ, dw, dv = change or (0, 0, 0, 0)
    P, Q = a.P - a.P.reshape(-1, 3).mean(0) + (.02, .03, .4 if kind == "pair" else 0), b.P - b.P.reshape(-1, 3).mean(0)
    ply = lambda x, angle, name=None: si.Ply(x, 140e3, 10e3, .3, 5e3, 5e3, 3e3, angle=angle, h_name=name)
    if varying:
        v = {k: x + fields * ALONG[k] for k, x in VALUES.items()}
        chart = dict(chart=si.PlaneChart((-1.5, -1.5, 0), (1, 0, 0), (0, 1, 0)), domain=((0, 3), (0, 3)))
        thick = si.SplineField("thick", v["thick"], **chart), si.FunctionField(lambda x, q: .02 + q * np.sin(x[:, 0] + 2 * x[:, 1]), q=.004 + number)
        plies = [ply(thick[0], si.SplineField("turn", v["turn"], **chart)), ply(thick[1], -30)]
    else:
        plies = [ply(.03 + h, 20, "h"), ply(.02, -30)]
    one = lambda p, X, w: si.Shell(p.moved(X, w), si.Laminate(plies, (1, .2, .1), offset=.3 * thick[0] if varying else 0.), theory=theory)
    s = si.Structure([one(a, P + t * dP, a.w + t * dw)] + [one(b, Q + t * dQ, b.w + t * dv)] * (kind == "pair"), joints="none")
    s.add_contact(0, 1 if kind == "pair" else BODIES[kind](si.Value(-.4 + z, dict(z=1.)), si.Value(.1 + n, dict(n=1.))))
    return s


@pytest.mark.parametrize("kind, theory", [("plane", "thin"), ("sphere", "thin"), ("cylinder", "thin"), ("bore", "shear"), ("pair", "thin"), ("pair", "shear"), ("sphere varying", "thin"), ("pair varying", "thin"), ("pair varying", "shear")])
def test_forces_and_derivatives(kind, theory):
    """Force from the energy, stiffness from the force, and the derivatives for points, weights, thickness and the body, with half of the points in contact at large random displacements."""
    s, rng = curved(kind, theory), np.random.default_rng(3)
    p = s._contacts[0].points
    d, a, v = .01 * rng.standard_normal(s.n), rng.standard_normal(s.n), rng.standard_normal(s.n)
    depth = np.sort(p.depth(p.at(d)))[::-1]
    n, i = p.body.slope(p.at(0 * d), p.body.par)[:, :3].mean(0), len(depth) // 2
    m = 3 * s.shells[0].patch.n
    d[:m] += np.tile(n / np.linalg.norm(n) * ((depth[i] + depth[i + 1]) / 2 - 1e-3), m // 3)
    assert .1 < np.mean(p.depth(p.at(d)) > 0) < .9

    def force(q, d):
        f = np.zeros(q.n)
        q._contacts[0].points.add_force(d, f)
        return f
    energy = lambda d: sum(np.sum(x["pressure"] * np.maximum(-x["gap"], 0) * x["area"]) / 2 for x in s.contact_results(d))
    K, slope = p.stiffness(d, s.n), lambda f, h: (f(h) - f(-h)) / (2 * h)
    assert np.isclose(slope(lambda h: energy(d + h * a), 1e-6), force(s, d) @ a, rtol=1e-7)
    assert np.allclose(slope(lambda h: force(s, d + h * a), 1e-6), K @ a, atol=1e-7 * np.abs(K @ a).max())
    assert abs(K - K.T).max() < 1e-14 * abs(K).max()
    shapes = [q.patch for q in s.shells] * (3 - len(s.shells))
    x = [.05 * rng.standard_normal(y) for y in (shapes[0].P.shape, roof(2, .6, 2, 3, 3, 2).P.shape, shapes[0].w.shape, roof(2, .6, 2, 3, 3, 2).w.shape)]
    g = ct.d_contact(s, d, v)
    assert np.isclose(g.value, force(s, d) @ v) and np.allclose(g.d, K @ v)
    f = lambda **k: force(curved(kind, theory, **k), d) @ v
    along = sum(np.sum(q.P * x[i]) + np.sum(q.w * x[2 + i]) for i, q in enumerate(g.shells))
    assert np.isclose(slope(lambda h: f(t=h, change=x), 1e-5), along, rtol=1e-7)
    if "varying" in kind:                                       # the opponents slide over fields with slopes: that is part of `along`
        assert np.isclose(slope(lambda h: f(fields=h), 1e-5), sum(np.sum(q.fields[k] * a) for q in g.shells for k, a in ALONG.items()), rtol=1e-7)
        assert np.isclose(slope(lambda h: f(number=h), 1e-6), sum(q.parameters["q"] for q in g.shells), rtol=1e-6)
    else:
        assert np.isclose(slope(lambda h: f(h=h), 1e-6), sum(q.parameters["h"] for q in g.shells), rtol=1e-6)
    if "pair" not in kind:
        assert all(np.isclose(slope(lambda h: f(**{k: h}), 1e-6), g.moved[k], rtol=1e-6) for k in "zn")
    else:                                                       # action and reaction, and a rigid motion of both
        F, X = force(s, d)[:len(p.X)].reshape(-1, 3), (p.X + d[:len(p.X)]).reshape(-1, 3)
        assert np.abs(F.sum(0)).max() < 1e-13 * np.abs(F).sum() and np.abs(np.cross(X, F).sum(0)).max() < 1e-13 * np.abs(F).sum()
        Q = np.linalg.qr(rng.standard_normal((3, 3)))[0]
        Q *= np.linalg.det(Q)
        assert np.isclose(energy(np.r_[(X @ Q.T + (1, 2, 3)).ravel() - p.X, d[len(p.X):]]), energy(d), rtol=1e-9)


def strip(p, n, h=H, z=0.):
    """Strip in cylindrical bending."""
    a = rect(L, .1, p, n, 1)
    s = si.Shell(a.moved(a.P + (0, 0, z), a.w), si.isotropic(E, NU, h))
    s.symmetry("v0"), s.symmetry("v1")
    return s


@pytest.mark.parametrize("p, n, most", [(2, 32, 4e-3), (3, 16, 6e-4), (3, 32, 1e-4)])
def test_strip_on_a_floor(p, n, most):
    """Clamped above a floor at the distance e under the load q: it lies flat beyond l = (72 D e / q)^(1/4), where slope and moment vanish; the floor carries q (L - l) and a force q l / 3 at the start."""
    q, e = 1000., .002
    s = strip(p, n)
    s.clamp("u0"), s.add_surface_force((0, 0, -q)), s.add_contact(ct.Plane((0, 0, -e - H / 2), (0, 0, 1)))
    r = s.nonlinear(**STEPS)
    c = s.contact_results(r.d[-1])[0]
    l = (72 * D * e / q)**.25
    x = c["uv"][:, 0] * L / s.patch.U[-1]
    assert np.isclose(c["force"][2] / .1, q * (L - l) + q * l / 3, rtol=most) and np.allclose(c["force"][:2], 0, atol=1e-9)
    assert abs(x[c["pressure"] > 0].min() - l) < 1.1 * L / n and -c["gap"].min() < 5e-4 * e
    w = s.displacement(r.d[-1], [(s.patch.U[-1] * l / 2 / L, 0)])[0, 2]
    assert np.isclose(w, -e + q * l / (18 * D) * (l / 2)**3 - q * (l / 2)**4 / (24 * D), rtol=3 * most)


def test_strip_around_a_cylinder():
    """A strip that a force at its end bends around a cylinder, against the elastica that continues the arc with the moment D / R."""
    R = 5.
    F = D / R / .4

    def end(a):
        t = a / R
        f = lambda s, y: [y[1], -F / D * np.cos(y[0]), -np.sin(y[0])]
        return solve_ivp(f, (0, L - a), [t, 1 / R, -R * (1 - np.cos(t))], rtol=1e-12, atol=1e-14).y[:, -1]
    a = brentq(lambda a: end(a)[1], .3, .9)
    s = strip(3, 40)
    s.clamp("u0"), s.add_edge_force("u1", (0, 0, -F)), s.add_contact(ct.Cylinder(R - H / 2, (0, 0, -R), (0, 1, 0)))
    r = s.nonlinear(**STEPS)
    c = s.contact_results(r.d[-1])[0]
    assert np.isclose(s.displacement(r.d[-1], [(s.patch.U[-1], 0)])[0, 2], end(a)[2], rtol=1e-6)
    assert abs(c["uv"][c["pressure"] > 0, 0].max() * L / s.patch.U[-1] - a) < L / 40


def test_strip_of_varying_thickness():
    """A strip whose thickness changes along it, pressed on a floor: constant fields give the state of a constant thickness, the lower face lies on the floor, and the displacement has the derivative for the thickness as models built again."""
    def state(t):
        s = strip(3, 16)
        s = si.Shell(s.patch, si.isotropic(E, NU, t if isinstance(t, float) else si.SplineField("t", t)))
        s.symmetry("v0"), s.symmetry("v1"), s.clamp("u0"), s.add_surface_force((0, 0, -4000.))
        s.add_contact(ct.Plane((0, 0, -.006), (0, 0, 1)))
        return s, s.nonlinear(**STEPS, relTOL=1e-10)
    (a, x), (b, y) = state(H), state(np.full(3, H))
    assert np.allclose(x.d[-1], y.d[-1], rtol=1e-8, atol=1e-10 * np.abs(x.d[-1]).max())
    t = np.array([.005, .0055, .0045])
    s, r = state(t)
    c = s.contact_results(r.d[-1])[0]
    on = (c["pressure"] > 0) & (c["uv"][:, 0] > .75 * s.patch.U[-1])
    h = s.section_at(c["uv"][on]).h[:, 0]
    assert on.sum() > 20 and np.allclose(c["x"][on, 2] - h / 2, -.006, atol=2e-6)
    g = r.displacement_gradient((s.patch.U[-1], 0), (0, 0, 1.)).fields["t"].ravel()
    for i in range(3):
        f = lambda e: (lambda q: q[0].displacement(q[1].d[-1], (s.patch.U[-1], 0))[0, 2])(state(t + e * np.eye(3)[i]))
        assert np.isclose((f(2e-7) - f(-2e-7)) / 4e-7, g[i], rtol=1e-4, atol=1e-4 * np.abs(g).max())


def test_two_strips_share_the_load():
    """Hinged strips on each other bend alike, and the pressure between them is q D2 / (D1 + D2)."""
    h, q = (.005, .007), 100.
    s = [strip(3, 16, h[0]), strip(3, 19, h[1], -sum(h) / 2)]
    for x in s:
        x.fix("u0", "xz"), x.fix("u1", "z")
    s[0].add_surface_force((0, 0, -q))
    t = si.Structure(s, joints="none")
    t.add_contact(0, 1)
    r = t.nonlinear(**STEPS)
    D1, D2 = (E * x**3 / 12 / (1 - NU**2) for x in h)
    w = [x.displacement(d, (x.patch.U[-1] / 2, 0))[0, 2] for x, d in zip(s, t.split(r.d[-1]))]
    assert np.allclose(w, -5 * q * L**4 / 384 / (D1 + D2), rtol=1e-4)
    c = t.contact_results(r.d[-1])[0]
    m = np.abs(c["uv"][:, 0] / s[0].patch.U[-1] - .5) < .35
    assert np.isclose(np.sum((c["pressure"] * c["area"])[m]) / np.sum(c["area"][m]), q * D2 / (D1 + D2), rtol=5e-3)


def tongue(elements=((6, 3), (5, 5)), theory="thin", **p):
    """Tongue with a hole over a larger plate with a hole, pressed on it, and the plate on a rigid ball: everything moves with the parameters."""
    sc = pytest.importorskip("structcad")
    m = sc.Model(**{**dict(x=.463, r=.052, t=.004, gap=.002, ball=-.3), **p})
    v = lambda e: si.cad.value(m, e)
    up = m.rect(.6, .2).cut(m.disk(m["r"], (m["x"], .1, 0))).translate(.1, .2, m["gap"] + (m["t"] + .006) / 2).tag("up")
    low = m.rect(.9, .6).cut(m.disk(.04, (.8, m["x"], 0))).tag("low")
    s = si.Structure.from_shape(m.collect([up, low]), {"up": si.isotropic(E, NU, v(m["t"])), "low": si.isotropic(E, NU, .006)}, elements=dict(up=elements[0], low=elements[1]), theory=theory)
    s.clamp(lambda e: abs(e.midpoint[0] - .1) < 1e-9 and abs(e.midpoint[1] - .3) < 1e-9 and e.midpoint[2] > .001)
    s.clamp(lambda e: abs(e.midpoint[0]) < 1e-9), s.add_surface_force("up", (0, 0, -3000.))
    s.add_contact("up", "low", density=1), s.add_contact("low", ct.Sphere(.294, (.5, .3, v(m["ball"]))), density=1)
    return s


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_gradients_of_the_analysis(theory):
    """Displacement and mean stress for the position and size of a hole, a thickness, the distance of the plates and the place of the ball, against models built again. The hole
    does not touch a knot line: there the set of cut elements changes and the results jump."""
    stress, tip = dict(how="integral", parameter=6), ((.95, .5), (0, 0, 1.))
    mises = si.measures.von_mises(1e6)
    path = lambda s: s.nonlinear(initialInc=1., maxInc=1., relTOL=1e-10)
    s = tongue(theory=theory)
    n = path(s)
    c = s.contact_results(n.d[-1])
    assert .2 < np.mean(c[0]["pressure"] > 0) < .95 and 0 < np.sum(c[1]["pressure"] > 0) < 20 and c[1]["force"][2] > 50        # part of the tongue, and the tip of the ball
    g = [n.displacement_gradient(*tip).parameters, n.measure_gradient(mises, **stress).parameters]

    def value(**k):
        q = tongue(theory=theory, **k)
        d = cad_shapes.state_next_to(q, n.d[-1])
        return np.array([q.shells[0].displacement(q.split(d)[0], tip[0])[0, 2], _measure(q, mises, d, None, None, "integral", stress["parameter"], False, True)])
    v0 = value()
    for name, v, h in ("x", .463, 1e-5), ("r", .052, 1e-5), ("t", .004, 1e-7), ("gap", .002, 1e-7), ("ball", -.3, 1e-7):
        if theory == "shear" and name not in ("x", "t"):
            continue
        fd = (value(**{name: v + h}) - value(**{name: v - h})) / (2 * h)
        exact = np.array([x.get(name, 0.) for x in g])
        assert np.all(np.abs(fd - exact) < 1e-5 * np.maximum(np.abs(exact), .01 * np.abs(v0 / v))), (name, fd, exact)


def test_refused():
    s = strip(3, 4)
    s.clamp("u0"), s.add_surface_force((0, 0, -1.))
    with pytest.raises(ValueError, match="faces overlap by 0.0005"):
        s.add_contact(ct.Plane((0, 0, -.002), (0, 0, 1)))
    with pytest.raises(ValueError, match="a Plane, Sphere, Cylinder or another shell is needed"):
        s.add_contact("floor")
    s.add_contact(ct.Plane((0, 0, -.01), (0, 0, 1)))
    for f in s.static, s.buckling, s.frequencies:
        with pytest.raises(ValueError, match="contact is only possible in the nonlinear static analysis"):
            f()
    with pytest.raises(ValueError, match="positive radius"):
        ct.Cylinder(-1., (0, 0, 0), (0, 0, 1))
    with pytest.raises(ValueError, match="normal not zero"):
        ct.Plane((0, 0, 0), (0, 0, 0))
    a, b = strip(3, 4), strip(3, 4, z=-.01)
    b = si.Shell(b.patch.moved(b.patch.P + (2., 0, 0), b.patch.w), b.section)
    with pytest.raises(ValueError, match="no point of the shell 0 lies opposite to the shell 1"):
        si.Structure([a, b], joints="none").add_contact(0, 1)
    # half of the upper one hangs over the edge: the solution is right, its derivative would miss the edge
    b = strip(3, 4, z=-.006)
    b = si.Shell(b.patch.moved(b.patch.P * (.55, 1, 1), b.patch.w), b.section)
    for x in a, b:
        x.clamp("u0")
    a.add_surface_force((0, 0, -100.))
    t = si.Structure([a, b], joints="none")
    t.add_contact(0, 1)
    r = t.nonlinear(**STEPS)
    with pytest.raises(ValueError, match="presses on the edge of the shell 1"):
        r.gradient(np.ones(t.n))


def test_sliding_far_is_reported():
    """The upper one of two strips is moved along by less and by more than an element of the lower one."""
    def run(u):
        a, b = strip(3, 4), strip(3, 40, z=-H)
        a.fix("u0", "x", u), a.fix("u0", "z"), a.fix("u1", "z"), b.clamp("u0"), b.clamp("u1"), a.add_surface_force((0, 0, -1000.))
        s = si.Structure([a, b], joints="none")
        s.add_contact(0, 1, density=1)
        r = s.nonlinear(**STEPS)
        assert s.contact_results(r.d[-1])[0]["force"][2] > 20
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", "the contact between the shell 0 and the shell 1 near")       # the ends of the upper strip press on a narrow zone
        run(.001)
    with pytest.warns(RuntimeWarning, match="slides by 0.03 over the shell 1, more than an element"):
        run(.03)

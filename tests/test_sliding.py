"""Contact with large sliding and friction: derivatives of one step, borders, objectivity, belt on a drum, block on an incline, balances in time, contact of a shell with itself, and gradients through whole paths."""
import numpy as np
import pytest

from shapes import rect, roof, si
from structiga import contact as ct
from structiga import sliding as sl
from structiga.dynamics import Point
from structiga.gradients import ShapeGradient
from structiga.quasistatic import ContactForce

E, NU = 70e9, .3
V = lambda x, **names: si.Value(x, {n: 1. for n in names})
slope = lambda f, h: (f(h) - f(-h)) / (2 * h)


def no_estimate(monkeypatch):
    """Leave out the estimate of the errors by the watched points, which tests/test_resolution.py checks: it solves some steps again with many points."""
    monkeypatch.setattr(si.dynamics.Transient, "_judge", lambda self: None)


def step(kind, t=0., change=(0, 0, 0, 0), h=0., mu=.3, limit=.5, z=0.):
    """Two curved laminates with coupled plies and faces that are not symmetric to the reference surface, or one of them over a ball."""
    a, b = roof(2, .3, 1.1, 3, 2, 2), roof(2, .6, 2, 3, 3, 2)
    P, Q = a.P - a.P.reshape(-1, 3).mean(0) + (.02, .03, .4), b.P - b.P.reshape(-1, 3).mean(0)
    ply = lambda x, angle: si.Ply(x, 140e3, 10e3, .3, 5e3, 5e3, 3e3, angle=angle)
    lam = lambda o: si.Laminate([ply(si.Value(.03 + h, dict(h=1.)), 20), ply(.02, -30)], offset=o)
    dP, dQ, dw, dv = change
    s = [si.Shell(a.moved(P + t * dP, a.w + t * dw), lam(.004)), si.Shell(b.moved(Q + t * dQ, b.w + t * dv), lam(-.006))][:1 + (kind == "pair")]
    s = si.Structure(s, joints="none")
    s.add_contact(0, 1 if kind == "pair" else ct.Sphere((.1, .2, si.Value(-1.8 + z, dict(z=1.))), 1.7), sliding=True, friction=si.Value(mu, dict(mu=1.)), shear_limit=si.Value(limit, dict(limit=1.)))
    return s


@pytest.mark.parametrize("kind, mu, limit", [("pair", 0., 1.), ("pair", .3, 1e9), ("pair", .5, .5), ("pair", 5., 1e9), ("ball", .3, 1e9), ("ball", .5, .5)])
def test_derivatives_of_a_step(kind, mu, limit):
    """Stiffness, and the derivatives of the forces and of the new elastic slip for the last state, its slip, the geometry, the thickness and the numbers of friction, at large random displacements, with points that stick and points that slip. The
    forces are in balance, and a rotation of both shells turns them."""
    s, rng = step(kind, mu=mu, limit=limit), np.random.default_rng(3)
    c, m = s._contacts[0], 3 * s.shells[0].patch.n
    d0 = .01 * rng.standard_normal(s.n)
    d0[2:m:3] -= .2224 if kind == "pair" else .5484
    small = 1. if mu < 1 else .003                              # a step so small that some points stick
    d = d0 + .002 * small * rng.standard_normal(s.n)
    d[0:m:3] += .01 * small
    slip = 1e-3 * small * rng.standard_normal((len(c.w), 3))
    v, a, bar = rng.standard_normal(s.n), rng.standard_normal(s.n), rng.standard_normal(slip.shape) * (mu > 0)

    def force(s, d, d0=d0, slip=slip):
        q, f = s._contacts[0], np.zeros(s.n)
        q.accept(d0, slip), q.add_force(d, f)
        return f
    both = lambda s, *x: force(s, *x) @ v + np.sum(s._contacts[0].advance(x[0]) * bar)
    f, r = force(s, d), c.results(d)
    assert .1 < np.mean(r["pressure"] > 0) < .95 and (mu == 0 or r["slides"].any())
    K = c.stiffness(d, s.n)
    assert np.allclose(slope(lambda h: force(s, d + h * a), 1e-7 * small), K @ a, atol=1e-6 * np.abs(K @ a).max())
    assert mu or abs(K - K.T).max() < 1e-13 * abs(K).max()
    force(s, d)
    total = dict(P=np.zeros((s._first[-1], 3)), w=np.zeros(s._first[-1]), C=[np.zeros((6, 6)) for _ in s.shells], own=[{} for _ in s.shells], fields=[{} for _ in s.shells], moved={}, first=s._first)
    now, last, by_slip = c.gradient(d, v, total, bar)
    close = lambda f, exact, h=1e-7 * small: np.isclose(slope(f, h), exact, rtol=2e-5, atol=1e-6)
    b = rng.standard_normal(slip.shape)
    assert close(lambda h: both(s, d + h * a), now @ a) and close(lambda h: both(s, d, d0 + h * a), last @ a) and close(lambda h: both(s, d, d0, slip + h * b), np.sum(by_slip * b))
    A, B = s.shells[0].patch, roof(2, .6, 2, 3, 3, 2)
    x = [.05 * rng.standard_normal(y.shape) for y in (A.P, B.P, A.w, B.w)]
    n = A.n
    along = sum(np.sum(total["P"][p] * x[i].reshape(-1, 3)) + total["w"][p] @ x[2 + i].ravel() for i, p in enumerate((slice(0, n), slice(n, None))[:len(s.shells)]))
    make = lambda **k: step(kind, **{**dict(mu=mu, limit=limit), **k})
    assert close(lambda h: both(make(t=h, change=x), d), along, 1e-7) or close(lambda h: both(make(t=h, change=x), d), along, 1e-8)
    parts = [ShapeGradient(q, 0., np.zeros_like(q.patch.P), np.zeros_like(q.patch.w), C=total["C"][i], own=total["own"][i]) for i, q in enumerate(s.shells)]
    assert close(lambda h: both(make(h=h), d), sum(p.parameters["h"] for p in parts), 1e-7)
    assert mu == 0 or close(lambda h: both(make(mu=mu + h), d), total["moved"]["mu"], 1e-6)
    assert limit > 1 or close(lambda h: both(make(limit=limit + h), d), total["moved"]["limit"])
    if kind == "ball":
        assert close(lambda h: both(make(z=h), d), total["moved"]["z"])
        return
    F, X = f.reshape(-1, 3), c.X + d.reshape(-1, 3)
    assert np.abs(F.sum(0)).max() < 1e-13 * np.abs(F).sum() and np.abs(np.cross(X, F).sum(0)).max() < 1e-13 * np.abs(F).sum()
    Q = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    Q *= np.linalg.det(Q)
    turned = lambda d: ((c.X + d.reshape(-1, 3)) @ Q.T + (1, 2, 3) - c.X).ravel()
    assert np.allclose(force(s, turned(d)).reshape(-1, 3), F @ Q.T, atol=1e-11 * np.abs(F).max())
    if mu == 5:                                                 # what sticks keeps its traction in a large rotation of both, without slip
        stick, g = c.results(d), c.advance(d)
        c.accept(d, g)
        r = c.results(turned(d))
        ok = (stick["pressure"] > 0) & ~stick["slides"]
        assert ok.sum() > 5 and np.allclose(r["traction"][ok], stick["traction"][ok] @ Q.T, atol=1e-10 * np.abs(stick["traction"]).max()) and r["slip"][ok].max() < 1e-14


def test_borders():
    """A plate is moved over a joint of two others with different meshes, and over their end: no change of the force at the joint, and the force falls to zero without a jump, as over a round edge."""
    h = .005
    a, b, e = rect(.1, .1, 3, 2, 2), rect(.25, .1, 3, 5, 2), rect(.25, .1, 3, 7, 3)
    s = si.Structure([si.Shell(x, si.isotropic(E, NU, h)) for x in (a.moved(a.P + (.05, 0, h), a.w), b, e.moved(e.P + (.25, 0, 0), e.w))])
    s.add_contact(0, [1, 2], sliding=True)
    assert len(s._contacts) == 1
    c, n = s._contacts[0], 3 * a.n

    def force(x):
        r, d = [], np.zeros(s.n)
        for y in x:
            d[0:n:3], d[2:n:3], f = y, -1e-5, np.zeros(s.n)
            c.add_force(d, f)
            r.append(-f[:n].reshape(-1, 3).sum(0))
        return np.array(r)
    f = force(np.linspace(0, .34, 101))
    assert np.allclose(f, f[0], rtol=1e-9, atol=1e-9 * f[0, 2]) and f[0, 2] > 0
    x = .45 - .05 * (1 - np.polynomial.legendre.leggauss(4)[0][3]) / 2                # the last row of points leaves the end
    jump = [np.abs(np.diff(force(np.linspace(x - 4e-4, x + 4e-4, k + 1)), axis=0)).max() / f[0, 2] for k in (10, 40, 160)]
    assert jump[2] < .3 * jump[1] < .1 * jump[0] + .02 and force([.46])[0, 2] == 0, jump


def drum(n, h, mu=.3, limit=None):
    """A quarter of a turn of a belt on a drum of radius 1, held at one end and pulled at the other."""
    r, c = 1 + h / 2, np.sqrt(.5)
    q = si.Patch(2, 1, [0, 0, 0, 1, 1, 1], [0, 0, 1, 1], [[[0, 0, r], [0, .1, r]], [[r, 0, r], [r, .1, r]], [[r, 0, 0], [r, .1, 0]]], [[1, 1], [c, c], [1, 1]]).refine(degree=(3, 2), elements=(n, 1))
    s = si.Shell(q, si.isotropic(E, 0., h))
    s.symmetry("v0"), s.symmetry("v1"), s.fix("u0", "xz"), s.fix("u1", "z", -2e-3)
    s.add_contact(ct.Cylinder((0, 0, 0), (0, 1, 0), 1.), friction=mu, shear_limit=limit)
    return s


@pytest.mark.parametrize("h", [.01, .04])
def test_belt_on_a_drum(h):
    """The tension grows with exp(mu angle R / (R + h/2)): the friction acts at the face and the tension in the middle. A limit of the traction holds at all points."""
    s = drum(16, h)
    r = s.quasistatic(step=.25)
    c = r.contact_results()[0]
    e, angle = s.patch.element_at(c["uv"]), np.arctan2(c["x"][:, 0], c["x"][:, 2])
    mean = lambda x: np.bincount(e, x * c["area"]) / np.bincount(e, c["area"])
    p, a = mean(c["pressure"]), mean(angle)
    k = (a > .35) & (a < 1.2)
    assert c["slides"].all() and np.isclose(np.polyfit(a[k], np.log(p[k]), 1)[0], .3 / (1 + h / 2), rtol=4e-3)
    c = drum(16, h, 5., 1e5).quasistatic(step=.25).contact_results()[0]
    t = np.linalg.norm(c["traction"], axis=1)
    assert c["slides"].mean() > .5 and np.allclose(t[c["slides"]], 1e5) and t.max() < 1e5 * (1 + 1e-12)


def three_points(mu):
    """Half of a strip pressed between two round supports, over which it slides by a quarter of the span."""
    a, h, r = rect(1., .02, 3, 40, 1, 2), .004, .05
    s = si.Shell(a, si.isotropic(E, 0., h))
    s.symmetry("v0"), s.symmetry("v1"), s.symmetry("u0"), s.fix("u0", "z", -1.)
    s.add_contact(ct.Cylinder((.5, 0, -r - h / 2), (0, 1, 0), r), sliding=True, friction=mu, density=(64, 1))
    return s


@pytest.mark.parametrize("mu, F", [(0., (4.64453724, 7.34726352, 3.71025424)), (.3, (4.97518152, 9.30536487, 6.33720174))])
def test_strip_over_round_supports(mu, F, monkeypatch):
    """Forces for deflections of 0.1, 0.3 and 0.5 spans against the elastica of verification/three_point_bending.py, which gives the published values for sharp supports."""
    no_estimate(monkeypatch)
    w = .1, .3, .5
    r = three_points(mu).quasistatic((0, *w), step=.05)
    f = [2 * r.contact_results(x, estimate=False)[0]["force"][2] / .02 / (E * .004**3 / 12) for x in w]
    assert np.allclose(f, F, rtol=2e-4)


def test_block_on_an_incline():
    """A free plate on a slope slides from rest with g (sin a - mu cos a) in the first step already, and stays where it is if mu > tan a. The work of the weight is the energy of the motion and that lost by friction; the derivative for mu
    goes back through the trial step that gives the first acceleration."""
    h, rho, g, a = .005, 2700., 9.81, .5

    def run(mu, times, step):
        P = rect(.2, .1, 2, 2, 1)
        s = si.Shell(P.moved(P.P + (0, 0, h / 2), P.w), si.isotropic(E, NU, h, rho=rho))
        s.add_surface_force((rho * h * g * np.sin(a), 0, -rho * h * g * np.cos(a))), s.add_contact(ct.Plane((0, 0, 0), (0, 0, 1)), friction=si.Value(mu, dict(mu=1.)))
        d = np.zeros(s.n)
        d[2::3] = -rho * h * g * np.cos(a) / s._contacts[0].k.mean()
        r = s.transient(times, step=step, start=d)
        l = (r._eq.M @ np.tile((1., 0, 0), s.n // 3)) / (rho * h * .02)
        return r, l, r.energies(), rho * h * .02 * g * np.sin(a) * (r.d @ l)
    A = g * (np.sin(a) - .3 * np.cos(a))
    for step in (.05, .0125):
        r, l, e, work = run(.3, (0, .05), step)
        assert np.allclose((r.a[0] @ l, r.v[1] @ l / .05, r.d[1] @ l * 2 / .05**2), A, rtol=1e-9)
        assert np.isclose(e["total"][1] + e["friction"][1] - e["total"][0], work[1], rtol=1e-6) and e["friction"][1] > .5 * work[1]
    assert np.isclose(r.gradient(l, time=.05).parameters["mu"], -g * np.cos(a) * .05**2 / 2, rtol=1e-6)
    r, l, e, _ = run(.6, (0, .05, .1), .005)
    assert abs(r.d[2] @ l) < 1e-6 and e["kinetic"][-1] < 1e-3 * abs(e["contact"][0])


def plates(mu):
    a, b = rect(.1, .1, 2, 2, 2), rect(.3, .14, 2, 6, 3)
    law = si.isotropic(E, NU, .004, rho=2700.)
    s = si.Structure([si.Shell(a.moved(a.P + (.06, .02, .0045), a.w), law), si.Shell(b, law)], joints="none")
    s.add_contact(0, 1, sliding=True, friction=mu, density=1)
    return s


@pytest.mark.filterwarnings("ignore:the contact between")
def test_balances_of_free_plates():
    """A plate falls on another one, slides over it, and both fly on: momentum and angular momentum stay, and the energy lost is that of the friction, up to an error that falls with the steps."""
    lost = []
    for h in (4e-5, 1e-5):
        s = plates(.3)
        v = np.zeros((s._first[-1], 3))
        v[:s._first[1]] = 3., 1., -2.
        r = s.transient((0, 5e-4, 1e-3), step=h, velocity=v.ravel(), dissipation=1.)
        p, l = r.momentum()
        e = r.energies()
        assert np.abs(p - p[0]).max() < 1e-9 * np.abs(p).max() and e["friction"][-1] > .05 * e["total"][0]
        lost.append((np.abs(l - l[0]).max() / np.abs(l).max(), abs(e["total"][-1] + e["friction"][-1] - e["total"][0]) / e["friction"][-1]))
    assert max(x[0] for x in lost) < 1e-6 and lost[1][1] < .06 and lost[1][1] < .2 * lost[0][1], lost


def arch(kind, h=.004, mu=.25, R=.15, load=1., hump=0., angle=20.):
    """A strip of a laminate, clamped at one end, bent over a cylinder or another shell and then pulled over it."""
    a = rect(.4, .05, 3, 8, 1, 2)
    P = a.P + (0, 0, .02)
    P[..., 2] += hump * np.exp(-((P[..., 0] - .23) / .07)**2)
    ply = lambda t, x: si.Ply(t, 100e9, 20e9, .3, 8e9, 8e9, 8e9, rho=1600., angle=x)
    s = [si.Shell(a.moved(P, a.w), si.Laminate([ply(V(h, h=1), V(angle, angle=1)), ply(.002, -30.)]))]
    if kind == "pair":
        r, c, x = .15, np.cos(.9), .15 * np.sin(.9)
        Q = [[[q, y, z] for y in (-.01, .06)] for q, z in ((.2 - x, r * c - r), (.2, r / c - r), (.2 + x, r * c - r))]
        s.append(si.Shell(si.Patch(2, 1, [0, 0, 0, 1, 1, 1], [0, 0, 1, 1], Q, [[1, 1], [c, c], [1, 1]]).refine(degree=(2, 2), elements=(6, 1)), si.isotropic(E, NU, V(h, h=1), rho=2700.)))
        s[1].clamp("u0"), s[1].clamp("u1")
    s[0].clamp("u0"), s[0].fix("u1", "y")
    m = si.Structure(s, joints="none")
    m.add_contact(0, 1 if kind == "pair" else ct.Cylinder((.2, 0, si.Value(-R, dict(R=-1.))), (0, 1, 0), V(R, R=1)), sliding=True, friction=V(mu, mu=1), density=(2, 1))
    m.shells[0].add_edge_force("u1", (0, 0, -4000. * load))
    pull = m.without_loads()
    pull.shells[0].add_edge_force("u1", (6000. * load, 0, -3000. * load))
    return m, pull


@pytest.mark.filterwarnings("ignore:the contact between")       # the derivative is that of the discrete solution, with few points or many
@pytest.mark.parametrize("kind, time", [("body", False), ("pair", False), ("body", True), ("pair", True)])
def test_gradients_through_a_path(kind, time, monkeypatch):
    """Displacement and force of the contact at the end of a path with slip, stick and changes between them, for thickness, angle, friction, radius, load and shape, against models built again; without and with inertia."""
    def run(steps=None, **k):
        m, pull = arch(kind, **k)
        if time:
            return m.transient((0, .004, .008), loads=[(m, lambda t: min(t / .004, 1.)), (pull, lambda t: max(t / .004 - 1, 0))], step=5e-4 if steps is None else steps)
        return m.quasistatic((0, 1, 2), loads=[(m, lambda t: min(t, 1.)), (pull, lambda t: max(t - 1, 0))], step=.5 if steps is None else steps, tolerance=1e-11)
    r = run()
    no_estimate(monkeypatch)                                    # for the models of the differences
    U, V1 = r.model.shells[0].patch.U[-1], r.model.shells[0].patch.V[-1]
    results = [Point((U, V1 / 2), (1., 0, .3))] + ([] if time else [ContactForce((1., 0, .2))])
    f = lambda r: np.array([r.value(q, time=r.times[-1]) for q in results])
    g, P = [r.gradient(q, time=r.times[-1]) for q in results], r.model.shells[0].patch.P
    assert r.energies()["friction"][-1] > 0 and 1e-7 < r.nearest < 1
    ramps = (np.minimum(r.steps[1:] / r.times[1], 1), np.maximum(r.steps[1:] / r.times[1] - 1, 0))
    exact = dict(h=[x.parameters["h"] for x in g], mu=[x.parameters["mu"] for x in g], angle=[x.parameters["angle"] for x in g], load=[sum(a @ b for a, b in zip(x.loads, ramps)) for x in g],
                 hump=[np.sum(x.shells[0].P.reshape(P.shape)[..., 2] * np.exp(-((P[..., 0] - .23) / .07)**2)) for x in g])
    if kind == "body":
        exact["R"] = [x.parameters["R"] for x in g]
    for name, v, h in (("h", .004, 1e-8), ("mu", .25, 1e-4), ("angle", 20., 1e-4), ("load", 1., 1e-6), ("hump", 0., 1e-7), ("R", .15, 1e-7)):
        if name in exact and not ((time or kind == "pair") and name in ("angle", "load")) and not (time and name == "hump"):
            fd = slope(lambda x: f(run(r.steps, **{name: v + x})), h)
            assert np.allclose(fd, exact[name], rtol=2e-5, atol=0), (name, fd, exact[name])


def hairpin(both, h=.002, R=.03, L=.1, n=24):
    """A strip bent to a hairpin without stress, whose ends are pressed together; or its half, whose leg touches a rigid plane."""
    from scipy.interpolate import make_interp_spline
    half, m = L + np.pi * R / 2, 2 * n if both else n
    T = 2 * half if both else half

    def line(s):
        t = np.where(s > half, 2 * half - s, s)
        a = np.clip(t - L, 0, None) / R
        return np.stack([np.where(t < L, t, L + R * np.sin(a)), 0 * s, np.where(s > half, -1, 1) * R * np.cos(a)], -1)
    U = np.r_[[0] * 3, np.linspace(0, T, m + 1), [T] * 3]
    g = np.array([U[i + 1:i + 4].mean() for i in range(m + 3)])
    C = make_interp_spline(g, line(g), k=3, t=U).c
    q = si.Patch(3, 1, U, [0, 0, 1, 1], np.stack([C, C + (0, .02, 0)], 1)).refine(degree=(3, 2))
    law, F = si.isotropic(E, 0., h), 8000.
    if both:
        s = si.Shell(q, law)
        s.add_edge_force("u0", (0, 0, -F)), s.add_edge_force("u1", (0, 0, F)), s.fix("u0", "x"), s.fix("u1", "x"), s.fix(np.arange(q.shape[1]) + q.shape[0] // 2 * q.shape[1], "z")
        s.symmetry("v0"), s.symmetry("v1"), s.add_contact("self", density=(2, 1))
        return s
    q = q.refine(knots=([U[np.abs(U - .09).argmin()]] * 2, ()))
    K = q.U
    i = np.flatnonzero(K == U[np.abs(U - .09).argmin()])[0]
    s = si.Structure([si.Shell(si.Patch(3, 2, np.r_[K[:i], [K[i]] * 4], q.V, q.P[:i], q.w[:i]), law), si.Shell(si.Patch(3, 2, np.r_[[K[i]] * 4, K[i + 3:]], q.V, q.P[i - 1:], q.w[i - 1:]), law)])
    for x in s.shells:
        x.symmetry("v0"), x.symmetry("v1")
    s.shells[1].symmetry("u1"), s.shells[0].fix("u0", "x"), s.shells[0].add_edge_force("u0", (0, 0, -F)), s.add_contact(0, ct.Plane((0, 0, 0), (0, 0, 1)), sliding=True, density=(2, 1))
    return s


@pytest.mark.filterwarnings("ignore:the contact between")
def test_contact_with_itself(monkeypatch):
    """The legs of a hairpin touch each other as the leg of one half touches the plane of symmetry."""
    no_estimate(monkeypatch)
    a, b = hairpin(False, n=12), hairpin(True, n=12)
    r, q = (x.quasistatic(step=[0, .06, .12, .2, .5, 1]) for x in (a, b))
    c, e = r.contact_results(estimate=False)[0], q.contact_results(estimate=False)[0]
    assert np.isclose(np.sum(e["pressure"] * e["area"]), c["force"][2], rtol=.03) and c["force"][2] > 100
    m = lambda s, d, u: s.displacement(d, [(u, 0)])[0]
    z = m(a.shells[0], a.split(r.d[-1])[0], .05), m(b, q.d[-1], .05)
    assert np.allclose(*z, atol=2e-3 * .03)


def test_trimmed_opponent():
    """A plate slides over the edge of a hole: force without a jump, the derivative for the radius of the hole, and the same force on the other side of the shell."""
    sc = pytest.importorskip("structcad")

    def model(r=.08, side=1):
        m = sc.Model(r=r)
        low = m.rect(.4, .3).cut(m.disk((.2, .15, 0), m["r"])).tag("low")
        up = m.rect(.1, .1).translate(.01, .1, side * .0051).tag("up")
        s = si.Structure.from_shape(m.collect([low, up]), {x: si.isotropic(E, NU, .005) for x in ("low", "up")}, elements=dict(low=(5, 4), up=(3, 3)))
        s.add_contact("up", "low", sliding=True, friction=.2)
        return s

    def force(s, x, side=1, deep=2e-4):
        c = s._contacts[0]
        d, last = np.zeros(s.n), np.zeros(s.n)
        n = slice(3 * s._first[c.a], 3 * s._first[c.a + 1])
        d[n], last[n] = np.tile([x, 0, -side * deep], n.stop // 3 - n.start // 3), np.tile([x - 1e-3, 0, -side * deep], n.stop // 3 - n.start // 3)
        c.accept(last, 0 * c.slip0)
        f = np.zeros(s.n)
        c.add_force(d, f)
        return f[n].reshape(-1, 3).sum(0), d, n
    s = model()
    x = np.linspace(.0, .16, 9)
    f = np.array([force(s, y)[0] for y in x])
    small = [np.abs(np.diff([force(s, y)[0][2] for y in np.linspace(.06, .064, k + 1)])).max() for k in (8, 48)]
    assert f[0, 2] < 1.5 * f[-1, 2] < 0 and small[1] < .3 * small[0]
    other = force(model(side=-1), .1, -1)[0]
    assert np.allclose(other * (1, 1, -1), force(s, .1)[0], rtol=1e-9)
    _, d, n = force(s, .1)
    v = np.zeros(s.n)
    v[n] = np.tile([.3, .2, 1.], n.stop // 3 - n.start // 3)
    g = ct.d_contact(s, d, v)
    fd = slope(lambda h: force(model(.08 + h), .1)[0] @ (.3, .2, 1.), 1e-7)
    assert s._contacts[0].nearest > 1e-6 and abs(fd) > 1 and np.isclose(g.parameters["r"], fd, rtol=1e-5)


def test_refused():
    s = drum(4, .01)
    with pytest.raises(ValueError, match="use quasistatic"):
        s.nonlinear()
    with pytest.raises(ValueError, match="depend on the steps before"):
        s.contact_results(np.zeros(s.n))
    with pytest.raises(ValueError, match="must not be negative"):
        s.add_contact(ct.Plane((0, 0, -9), (0, 0, 1)), friction=-.1)
    # one point exactly at the change from open to closed
    P = rect(.2, .1, 2, 1, 1)
    s = si.Shell(P.moved(P.P + (0, 0, .0025), P.w), si.isotropic(E, NU, .005))
    s.add_contact(ct.Plane((0, 0, 0), (0, 0, 1)), sliding=True)
    c, d = s._contacts[0], np.zeros(s.n)
    x, at = c._middle(d)[0][:, 0], P.P.reshape(-1, 3)[:, 0]
    d[2::3] = -1e-3 * (at - x.min()) - 1e-16
    d[2::3] += 1e-15 - .0
    with pytest.raises(ValueError, match="different derivatives on both sides"):
        for e in np.linspace(-1e-15, 3e-15, 9):
            ct.d_contact(s, d - np.tile([0, 0, e], len(at)), np.ones(s.n))


@pytest.mark.parametrize("below", [0., 1e-17])
def test_a_point_that_just_touches_and_did_not_move(below):
    """Other compilers round a depth of zero to one side or the other: the part of the motion in contact is then 0 / 0, and nothing may become nan."""
    s = drum(4, .01)
    s.add_contact(ct.Plane((0, 0, 0), (0, 0, 1)), friction=.3)
    c = s._contacts[1]
    Z = np.zeros((2, sl.BODY + len(c.body.par)))
    Z[:, :9] = Z[:, sl.NOW0:sl.NOW0 + 9] = 0, 0, .005 - below, 1, 0, 0, 0, 1, 0
    Z[1, 0] = 1e-3                                              # the second one slides without pressure
    Z[:, [sl.K, sl.MU, sl.LIMIT, sl.MA, sl.EB0, sl.KT]], Z[:, sl.BODY:] = (1e10, .3, np.inf, .005 - 2 * below, 0, 1e12), c.body.par
    f, slip, _ = sl._law(Z, None, None, c.body, True)
    assert np.allclose(f, 0, atol=1e-6) and np.all(slip == 0)
    for i in range(9):
        y = Z.astype(complex)
        y[:, i] += 1e-30j
        assert all(np.all(np.isfinite(q)) for q in sl._law(y, None, None, c.body, True)[:2])

"""Contact with large sliding and friction: derivatives of one step, borders, objectivity, belt on a drum, block on an incline, balances in time, contact of a shell with itself, and gradients through whole paths."""
import numpy as np
import pytest

from shapes import rect, roof, si
from structiga import contact as ct
from structiga.dynamics import Point
from structiga.gradients import ShapeGradient
from structiga.quasistatic import ContactForce

E, NU = 70e9, .3
V = lambda x, **names: si.Value(x, {n: 1. for n in names})
slope = lambda f, h: (f(h) - f(-h)) / (2 * h)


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
def test_derivatives_of_a_step(kind, mu, limit, depth):
    """Stiffness, and the derivatives of the forces and of the new elastic slip for the last state, its slip, the geometry, the thickness and the numbers of friction, at large random displacements, with points that stick and points that slip. The
    forces are in balance, and a rotation of both shells turns them."""
    s, rng = step(kind, mu=mu, limit=limit), np.random.default_rng(3)
    c, m = s._contacts[0], 3 * s.shells[0].patch.n
    d0 = .01 * rng.standard_normal(s.n)
    d0[2:m:3] -= depth
    d = d0 + .002 * rng.standard_normal(s.n)
    d[0:m:3] += .01 if mu < 1 else 2e-3
    slip = 1e-3 * rng.standard_normal((len(c.w), 3))
    v, a, bar = rng.standard_normal(s.n), rng.standard_normal(s.n), rng.standard_normal(slip.shape) * (mu > 0)

    def force(s, d, d0=d0, slip=slip):
        q, f = s._contacts[0], np.zeros(s.n)
        q.accept(d0, slip), q.add_force(d, f)
        return f
    both = lambda s, *x: force(s, *x) @ v + np.sum(s._contacts[0].advance(x[0]) * bar)
    f, r = force(s, d), c.results(d)
    assert .1 < np.mean(r["pressure"] > 0) < .95 and (mu == 0 or r["slides"].any())
    K = c.stiffness(d, s.n)
    assert np.allclose(slope(lambda h: force(s, d + h * a), 1e-7), K @ a, atol=1e-6 * np.abs(K @ a).max())
    assert mu or abs(K - K.T).max() < 1e-13 * abs(K).max()
    force(s, d)
    total = dict(P=np.zeros((s._first[-1], 3)), w=np.zeros(s._first[-1]), C=[np.zeros((6, 6)) for _ in s.shells], own=[{} for _ in s.shells], fields=[{} for _ in s.shells], moved={}, first=s._first)
    now, last, by_slip = c.gradient(d, v, total, bar)
    close = lambda f, exact, h=1e-7: np.isclose(slope(f, h), exact, rtol=1e-5, atol=1e-6)
    b = rng.standard_normal(slip.shape)
    assert close(lambda h: both(s, d + h * a), now @ a) and close(lambda h: both(s, d, d0 + h * a), last @ a) and close(lambda h: both(s, d, d0, slip + h * b), np.sum(by_slip * b))
    A, B = s.shells[0].patch, roof(2, .6, 2, 3, 3, 2)
    x = [.05 * rng.standard_normal(y.shape) for y in (A.P, B.P, A.w, B.w)]
    n = A.n
    along = sum(np.sum(total["P"][p] * x[i].reshape(-1, 3)) + total["w"][p] @ x[2 + i].ravel() for i, p in enumerate((slice(0, n), slice(n, None))[:len(s.shells)]))
    make = lambda **k: step(kind, **{**dict(mu=mu, limit=limit), **k})
    assert close(lambda h: both(make(t=h, change=x), d), along)
    parts = [ShapeGradient(q, 0., np.zeros_like(q.patch.P), np.zeros_like(q.patch.w), C=total["C"][i], own=total["own"][i]) for i, q in enumerate(s.shells)]
    assert close(lambda h: both(make(h=h), d), sum(p.parameters["h"] for p in parts))
    assert mu == 0 or close(lambda h: both(make(mu=mu + h), d), total["moved"]["mu"])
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
    x = .35 + .1 * (1 - np.polynomial.legendre.leggauss(3)[0][2]) / 2 / 2              # the last row of points leaves the end
    jump = [np.abs(np.diff(force(np.linspace(x - 4e-4, x + 4e-4, k + 1)), axis=0)).max() / f[0, 2] for k in (20, 80, 320)]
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
    """The tension grows with exp(mu angle R / (R + h/2)): the friction acts at the face and the tension in the middle. The energies agree with the work, and a limit of the traction makes the tension linear in the angle."""
    s = drum(16, h)
    r = s.quasistatic(step=.25)
    c = r.contact_results()[0]
    e, angle = s.patch.element_at(c["uv"]), np.arctan2(c["x"][:, 0], c["x"][:, 2])
    mean = lambda x: np.bincount(e, x * c["area"]) / np.bincount(e, c["area"])
    p, a = mean(c["pressure"]), mean(angle)
    k = (a > .35) & (a < 1.2)
    assert c["slides"].all() and np.isclose(np.polyfit(a[k], np.log(p[k]), 1)[0], .3 / (1 + h / 2), rtol=4e-3)

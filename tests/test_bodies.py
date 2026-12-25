"""Rigid bodies that move on a given way, and free ones with a mass."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from shapes import rect, si
from structiga import contact as ct
from structiga.bodies import RigidMotion
from structiga.dynamics import Point

E, NU = 70e9, .3
V = lambda x, **k: si.Value(x, {n: float(r) for n, r in k.items()})


def pinned(body, mu, **values):
    """A strip held by pins at both ends over a cylinder; the values move the pins."""
    s = si.Shell(rect(.4, .02, 3, 12, 1, 2), si.isotropic(E, 0., .002))
    s.symmetry("v0"), s.symmetry("v1")
    for e in ("u0", "u1"):
        for x in "xz":
            s.fix(e, x, values.get(e + x, 0.))
    s.add_contact(body, friction=mu, sliding=True, density=(4, 1))
    return s


BAR = ct.Cylinder((.17, 0, -.0312), (0, 1, 0), .03)


@pytest.mark.filterwarnings("ignore:the contact between")
@pytest.mark.parametrize("mu", [0., .3])
def test_body_or_supports_move(mu):
    """Pins that move and turn against a round bar at rest, and the bar with the opposite motion against pins at rest: the same strip with the same forces, only seen from another place."""
    p = np.array((.1, 0, .05))
    drop, angle = lambda t: np.array((0, 0, -.02 * min(t, 1.))), lambda t: .4 * max(t - 1, 0)
    turn = lambda t: ct.rotation(np.array((0, angle(t), 0)))
    way = lambda X, k: lambda t: float((turn(t) @ (X + drop(t) - p) + p - X)[k])
    t = 0, 1, 2
    unit = [(pinned(BAR, mu, **{e + x: 1.}), way(np.array((X, 0, 0)), k)) for e, X in (("u0", 0.), ("u1", .4)) for x, k in (("x", 0), ("z", 2))]
    a = unit[0][0].quasistatic(t, moves=unit, step=.1)
    b = pinned(BAR.moving(lambda t: -drop(t), lambda t: (0, -angle(t), 0), p), mu).quasistatic(t, step=.1)
    X = b.model.patch.P.reshape(-1, 3)
    for i in (1, 2):
        Q, F, G = turn(t[i]), a.contact_results(t[i])[0]["force"], b.contact_results(t[i])[0]["force"]
        x = (X + b.d[i].reshape(-1, 3) + drop(t[i]) - p) @ Q.T + p
        assert np.abs(X + a.d[i].reshape(-1, 3) - x).max() < 1e-7 * .02 and np.allclose(F, Q @ G, atol=1e-6 * np.linalg.norm(F))
    assert np.linalg.norm(F) > 1
    if mu:
        assert b.energies()["friction"][-1] > 0 and np.isclose(a.energies()["friction"][-1], b.energies()["friction"][-1], rtol=1e-6)


@pytest.mark.filterwarnings("ignore:the contact between")
def test_moving_body_in_nonlinear():
    """The load factor moves the bar, or the pins; the derivative at the last step is that of the discrete solution."""
    run = lambda body, z=0.: pinned(body, 0., u0z=z, u1z=z).nonlinear(initialInc=.25, maxInc=.25)
    a, b = run(BAR, -.02), run(BAR.moving(lambda t: (0, 0, .02 * t)))
    d = a.d[-1].copy()
    d[2::3] += .02
    assert np.abs(d - b.d[-1]).max() < 1e-7 * .02
    assert np.allclose(a.contact_results()[0]["force"], b.contact_results()[0]["force"], rtol=1e-6)
    with pytest.raises(ValueError, match="moves"):
        b.shell.contact_results(b.d[-1])
    with pytest.raises(ValueError, match="load control"):
        b.shell.nonlinear(method="arc_length_crisfield")
    with pytest.raises(ValueError, match="moves with the load factor"):
        b.critical_points()
    bar = lambda R: ct.Cylinder((.17, 0, -.0012 - R), (0, 1, 0), R).moving(lambda t: (0, 0, .02 * t))
    g = run(ct.Cylinder((.17, 0, V(-.0312, R=-1)), (0, 1, 0), V(.03, R=1)).moving(lambda t: (0, 0, .02 * t))).displacement_gradient((.5 * b.shell.patch.U[-1], 0), (0, 0, 1)).parameters["R"]
    e, f = 1e-5, lambda R: (lambda r: r.shell.displacement(r.d[-1], [(.5 * r.shell.patch.U[-1], 0)])[0, 2])(run(bar(R)))
    assert np.isclose(g, (f(.03 + e) - f(.03 - e)) / (2 * e), rtol=1e-4)


def flight(m=.02, R=.02, z=-8., w=30., g=-9.81, J=None, free=True, mu=.3, h=.003, up=0., times=(0, 4e-4, 8e-4), step=1e-5, density=(4, 4), **k):
    """A ball with a spin hits a plate beside its middle and flies away. With J it is a body with unequal inertia whose centre of mass is not that of the sphere."""
    s = si.Shell(rect(.2, .15, 2, 3, 3), si.isotropic(E, NU, V(h, h=1), rho=2700.))
    if not free:
        s.clamp("u0"), s.clamp("u1")
    b = ct.Sphere((.12, .08, V(.0016 + R, R=1)), V(R, R=1))
    s.add_contact(b.free(V(m, m=1), None if J is None else [V(J, J=1), 5e-6, 2e-6], (3., 1., V(z, z=1)), (0, V(w, w=1), 10. if J is None else 900.), (0, 0, V(g, g=1)), about=None if J is None else (.121, .083, .025)), friction=V(mu, mu=1), density=density)
    return s.transient(times, step=step, start=np.tile((0, 0, up), s.n // 3), **k)


@pytest.mark.filterwarnings("ignore:the contact between")
@pytest.mark.parametrize("J", [None, 4e-6])
def test_balances_of_an_impact(J):
    """The momentum and the angular momentum of the plate and the ball change by the constant force on the ball alone. The energy lost is that of the friction, up to an error that falls with the steps."""
    lost, t = [], np.linspace(0, 1.6e-4, 17)
    for h in (2e-6, 5e-7):
        r = flight(step=h, dissipation=1., J=J, times=t)
        p, l = r.momentum()
        e, u, F = r.energies(), r.bodies[0], (0, 0, -9.81)
        assert np.abs(p - p[0] - np.outer(t, F)).max() < 1e-9 * np.abs(p).max()
        assert np.linalg.norm(u["velocity"][-1] - u["velocity"][0]) > 3 and np.linalg.norm(u["spin"][-1] - u["spin"][0]) > 10
        assert np.allclose(u["turn"] @ u["turn"].transpose(0, 2, 1), np.eye(3), atol=1e-12)
        c = np.array((.12, .08, 0) if J is None else (.121, .083, 0)) + u["displacement"]
        M = np.cross((c[1:] + c[:-1]) / 2, F) * np.diff(t)[:, None]
        lost.append((np.abs(l[1:] - l[0] - np.cumsum(M, 0)).max() / np.abs(l).max(), np.abs(e["total"] + e["friction"] - e["total"][0] + 9.81 * u["displacement"][:, 2]).max() / e["total"][0], e["friction"][-1] / e["total"][0]))
    assert max(x[0] for x in lost) < 2e-6 and lost[1][1] < 1e-3 and lost[1][1] < .4 * lost[0][1] and lost[1][2] > .02, lost


def test_heavy_body_is_a_prescribed_motion(monkeypatch):
    """A ball with a very large mass moves on as if it were led."""
    monkeypatch.setattr(si.dynamics.Transient, "_judge", lambda self: None)
    a = flight(m=1e9, g=0., w=0.)
    s = si.Shell(rect(.2, .15, 2, 3, 3), si.isotropic(E, NU, .003, rho=2700.))
    s.add_contact(ct.Sphere((.12, .08, .0216), .02).moving(lambda t: np.array((3., 1., -8.)) * t, lambda t: (0, 0, 10. * t)), friction=.3, density=(4, 4))
    r = s.transient(a.times, step=a.steps)
    assert np.abs(r.d - a.d).max() < 1e-7 * np.abs(r.d).max() and np.abs(r.d).max() > 1e-3


@pytest.mark.parametrize("case", [dict(), dict(up=1.4e-4), dict(J=4e-6, free=False)])
def test_gradients_of_an_impact(case, monkeypatch):
    """Displacement of the plate, and displacement, velocity and acceleration of the ball, for the mass, radius, speed, spin, force and inertia of the ball, friction and thickness, against models built again; also for a plate that is touched at the start, and a clamped one with a body that tumbles."""
    monkeypatch.setattr(si.dynamics.Transient, "_judge", lambda self: None)
    monkeypatch.setattr(si.dynamics.Transient, "_enough", 1e-12)
    t, k = 7e-5, dict(times=(0, 4e-5, 7e-5), **case)
    r = flight(**k)
    q = [Point((.6, .5), (0, .1, 1.)), RigidMotion((.2, .3, 1.)), RigidMotion((0, .3, 1.), of="velocity"), RigidMotion((0, 0, 1.), of="acceleration")]
    ways = [dict(time=t), dict(how="pnorm")]
    exact = [r.gradient(i, **how).parameters for i in q for how in ways]
    values = lambda **x: np.array([a.value(i, **how) for a in [flight(**{**k, **x})] for i in q for how in ways])
    for name, x in dict(m=.02, R=.02, z=-8., w=30., g=-9.81, mu=.3, h=.003, **({"J": 4e-6} if "J" in case else {})).items():
        e = 1e-4 * abs(x)
        n = (values(**{name: x + e}) - values(**{name: x - e})) / (2 * e)
        assert np.allclose([p[name] for p in exact], n, rtol=2e-5, atol=0), (name, n)


def attached(m, v0, t, L, D, mass, N=50):
    """Velocity of a point mass that hits the middle of a simply supported square plate and stays on it, from Navier's series: frequencies from 1 = m W^2 sum phi^2/(w^2 - W^2)."""
    k = np.arange(1, 2 * N, 2) * np.pi / L
    w, c = np.unique(np.round(np.add.outer(k**2, k**2).ravel() * np.sqrt(D / mass), 6), return_counts=True)
    p, lo, hi = 4 / L**2 / mass * c, np.r_[0, w[:-1]], w.copy()
    for _ in range(60):
        x = (lo + hi) / 2
        low = m * np.sum(x[:, None]**2 * p / (w**2 - x[:, None]**2), 1) < 1
        lo, hi = np.where(low, x, lo), np.where(low, hi, x)
    x = (lo + hi) / 2
    modal = m + np.sum(p * (m * x[:, None]**2 / (w**2 - x[:, None]**2))**2, 1)
    return (m * v0 / modal * np.cos(np.outer(t, x))).sum(1)


def test_ball_on_a_large_plate():
    """A stiff ball on a thin plate against Zener's equation for a large plate, as printed by Akay and Latcha, J. Acoust. Soc. Am. 74 (1983) 641, eqs. (5) to (7): m dv/dt = -F, d(delta)/dt = v - F/Z with the impedance Z = 8 sqrt(D rho h). In the place
    of Hertz's law stands that of this contact, a layer of the stiffness k per area, F = pi R k delta^2. With a hard contact it becomes v = v0 exp(-Z t/m), which Navier's series of a finite plate with the mass on it confirms, and with it Z."""
    h, L, m, R, v0, nu = .001, .2, .01, .007, .2, .3
    D, t = E * h**3 / 12 / (1 - nu**2), np.linspace(0, 2e-4, 11)
    Z = 8 * np.sqrt(D * 2700. * h)
    assert np.abs(attached(m, 1., 2 * t, L, D, 2700. * h) - np.exp(-Z * 2 * t / m)).max() < .006
    x = np.linspace(-1, 1, 17)[1:-1]
    P = rect(L, L, 3, 1, 1)
    k = .5 + .5 * np.sign(x) * abs(x)**2                        # small elements in the middle
    s = si.Shell(P.refine(knots=(k * P.U[-1], k * P.V[-1])), si.isotropic(E, nu, h, rho=2700.))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "xyz")
    s.add_contact(ct.Sphere((L / 2, L / 2, h / 2 + R), R).free(m, velocity=(0, 0, -v0)), density=8)
    r, c = s.transient(t, step=1e-5), s._contacts[0].k.max()
    force = lambda y: np.pi * R * c * max(y[1], 0)**2
    zener = solve_ivp(lambda _, y: (-force(y) / m, y[0] - force(y) / Z), (0, t[-1]), (v0, 0), t_eval=t, rtol=1e-10, atol=1e-14, method="LSODA").y[0]
    assert np.abs(r.bodies[0]["velocity"][:, 2] + zener).max() < .012 * v0
    assert np.abs(zener / v0 - np.exp(-Z * t / m)).max() > .03  # the layer is felt


def test_ball_between_two_shells(monkeypatch):
    """One ball hits two plates at once: the momentum stays, and the gradient is the same if most states are computed again. Analyses without inertia refuse a free body."""
    monkeypatch.setattr(si.dynamics.Transient, "_judge", lambda self: None)
    a = rect(.1, .1, 2, 2, 2)
    law = si.isotropic(E, NU, .002, rho=2700.)
    s = si.Structure([si.Shell(a.moved(a.P - (.101, 0, 0), a.w), law), si.Shell(a.moved(a.P + (.001, 0, 0), a.w), law)], joints="none")
    s.add_contact([0, 1], ct.Sphere((.0004, .05, .0212), .02).free(V(.02, m=1), velocity=(0, 0, -5.)), friction=.2, density=(8, 4))
    t = 0, 1e-4, 2e-4
    r = s.transient(t, step=5e-6)
    p, F = r.momentum()[0], RigidMotion((1., 0, 1.))
    assert len(r.bodies) == 1 and np.abs(p - p[0]).max() < 1e-9 * np.abs(p).max()
    assert all(np.linalg.norm(r.v[-1][k]) > .1 for k in (slice(0, 48), slice(48, 96)))
    q = s.transient(t, step=r.steps, memory=.02)
    assert q.gradient(F, time=2e-4).parameters["m"] == r.gradient(F, time=2e-4).parameters["m"] != 0
    for x in s.shells:
        x.clamp("v0")
    for f in (s.quasistatic, s.nonlinear):
        with pytest.raises(ValueError, match="needs its inertia"):
            f()
    with pytest.raises(ValueError, match="mass"):
        ct.Sphere((0, 0, 0), 1.).free(-1.)

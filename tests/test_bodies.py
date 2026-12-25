"""Rigid bodies that move on a given way, and free ones with a mass."""
import numpy as np
import pytest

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

"""Harmonic and random vibration: double series of a plate, white noise in closed form, modes with a static correction against direct solutions, and gradients against differences."""
import numpy as np
import pytest
from shapes import rect, si
from structiga import measures as ms
from structiga.dynamics import Bound, Point
from test_dynamics import DP, DW, case, shell, supported

CENTRE = Point((.5, .5), (0, 0, 1))


def test_plate():
    """Simply supported plate under uniform pressure with a damping by the mass: amplitude and phase of a harmonic load, and the response to white noise, where the covariance of two modes is pi S / m^2 2 a / ((l_i - l_j)^2 + 2 a^2 (l_i + l_j)) with the squares l of
    the frequencies; both by the double series of Navier."""
    s, m, a, S, w = supported(p=5, n=6), 27., 3., 2., 600.
    q = [((16e3 / np.pi**2 / i / j * (-1)**((i + j) // 2 - 1)) / m, 70e9 * 1e-6 / 12 / .91 / m * np.pi**4 * (i * i + j * j)**2) for i in range(1, 60, 2) for j in range(1, 60, 2)]
    q, l = np.array(q).T
    exact = np.sum(q / (l - w * w + 1j * w * a))
    direct, short = (s.harmonic([w], damping=(a, 0), modes=n) for n in (None, 6))
    assert abs(direct.amplitude(CENTRE)[0] / exact - 1) < 1e-4 and abs(short.amplitude(CENTRE)[0] / exact - 1) < 1e-3
    exact = np.sqrt(q @ (np.pi * S * 2 * a / ((l[:, None] - l)**2 + 2 * a * a * (l[:, None] + l))) @ q)
    r = s.random(lambda w: S, band=(0, 3e4), damping=(a, 0), modes=20)
    assert np.isclose(r.value(CENTRE), exact, rtol=1e-3)
    # structural damping: at the lowest frequency the static displacement of the mode is divided by the loss factor
    r = s.harmonic(np.sqrt(l[:1]), structural=.01)
    assert np.isclose(abs(r.amplitude(CENTRE)[0]), q[0] / l[0] / .01, rtol=1e-3)
    v, d = (r.amplitude(Point((.5, .5), (0, 0, 1), of=x))[0] for x in ("velocity", "displacement"))
    assert np.isclose(v, 1j * r.frequencies[0] * d)


def test_moving_with_the_wave():
    """A steady vibration is the end of a motion from rest: the time integration reaches the amplitudes, about a loaded state with a flow."""
    s = shell(pressure=1e6)
    state, load, flow, w = s.static(), case(s, "dead"), s.without_loads(), 8000.
    flow.add_flow((1, .5, 0), 4e7, 3e4)                         # below the flutter of the shell
    h = s.harmonic([w], [(load, 1.)], state=state, damping=(1500., 0), flow=flow)
    T = 2 * np.pi / w
    r = s.transient([0, 12 * T, 12.25 * T], loads=[(load, lambda t: np.cos(w * t)), (flow, 1.)], linear=state, damping=(1500., 0), step=T / 80, dissipation=1.)
    z = h.amplitude(CENTRE)[0]
    assert np.allclose([r.value(CENTRE, 12 * T), r.value(CENTRE, 12.25 * T)], [z.real, -z.imag], rtol=0, atol=6e-3 * abs(z))


def spectrum(w):
    return np.array([[1, .3j], [-.3j, .5]]) / (1 + (w / 2000)**2)


def gust(w):
    return np.array([1, 1j, .5, .2, -w / 3000]) * 1e3


BAND, DAMP = np.linspace(100, 9000, 25), dict(damping=(20., 2e-6), structural=.02)
CASES = {
    "direct": ({}, lambda s: s.harmonic([700., 6000.], [(case(s, "dead"), 1 + .5j), (case(s, "points"), gust)], **DAMP)),
    "about a static state, flow": (dict(heat=20., pressure=2e4), lambda s: s.harmonic([700., 6000.], [(case(s, "dead"), 1.)], state=s.static(), flow=case(s, "flow"), **DAMP)),
    "about a state, shear": (dict(heat=20., pressure=2e4, theory="shear"), lambda s: s.harmonic([700., 6000.], [(case(s, "dead"), 1.)], state=s.nonlinear(initialInc=.5), **DAMP)),
    "modes": ({}, lambda s: s.harmonic([700., 6000.], [(case(s, "dead"), 1.)], modes=40, **DAMP)),
    "random": ({}, lambda s: s.random(spectrum, [case(s, "dead"), case(s, "points")], band=BAND, modes=None, **DAMP)),
    "random, modes": (dict(heat=20., pressure=0), lambda s: s.random(spectrum, [case(s, "dead"), case(s, "points")], band=BAND, modes=40, state=s.static(), flow=case(s, "flow"), **DAMP))}


@pytest.mark.parametrize("name", CASES)
def test_gradients(name):
    """Acceleration of a point, equivalent stress and a stress component, for the geometry with the weights and for the thickness. The gradients by modes have the error of the modes that are left out."""
    k, f = CASES[name]
    r = f(shell(**k))
    wanted = [Point((.4, .6), (.3, .2, 1), of="acceleration"), Bound(ms.von_mises(1e8)), Bound(ms.stress("11"), how="ks", parameter=1e-7)]
    gs = [r.gradient(q) for q in wanted]
    for along, unit in ((lambda h: dict(t=h), lambda g: np.sum(g.P * DP) + np.sum(g.w * DW)), (lambda h: dict(dt=.004 * h), lambda g: .004 * g.parameters["t"])):
        e = []
        for h in (1e-3, 1e-4):
            a, b = (f(shell(**k, **along(x))) for x in (h, -h))
            e.append([(a.value(q) - b.value(q)) / 2 / h / unit(g) - 1 for q, g in zip(wanted, gs)])
        e = np.dot([-1 / 99, 100 / 99], e)                      # the error of the second order of the differences is taken out
        assert np.all(np.abs(e) < (5e-3 if "modes" in name else 1e-5)), (name, e)


def test_load_derivatives():
    s = shell()
    c = [case(s, "dead"), case(s, "points")]
    run = lambda x, y: s.harmonic([700., 6000.], [(c[0], lambda w: 1 + .5j + x * (w < 1000)), (c[1], lambda w: gust(w) + y * np.eye(5)[1] * (w > 1000))], **DAMP)
    q = Bound(ms.von_mises(1e8))
    g = run(0, 0).gradient(q)
    for z in (1, 1j):
        assert np.isclose((run(1e-4 * z, 0).value(q) - run(-1e-4 * z, 0).value(q)) / 2e-4, np.real(g.loads[0][0] * z), rtol=1e-5)
        assert np.isclose((run(0, z).value(q) - run(0, -z).value(q)) / 2, np.real(g.loads[1][1, 1] * z), rtol=1e-5)


def test_refusals():
    s = supported(p=3, n=2)
    free = si.Shell(rect(1, 1, 3, 2, 2), si.isotropic(70e9, .3, .01, 2700.))
    free.add_pressure(1.)
    strength = si.measures.FailureIndex(dict(Xt=1., Xc=2., Yt=1., Yc=1., S12=1.))
    for f, words in [(lambda: s.harmonic([-1.]), "positive"), (lambda: s.harmonic([1.], structural=-1), "loss factor"), (lambda: s.harmonic([1.], damping=(-1, 0)), "not negative"), (lambda: s.harmonic([1.], flow=s), "no flow"),
                     (lambda: free.harmonic([1.], modes=3), "rigid body"), (lambda: s.random(lambda w: 1., band=(0, 10)), "need a damping"), (lambda: s.random(lambda w: -1., band=(0, 10), structural=.1), "not negative"), (lambda: s.random(lambda w: 1., structural=.1), "band"),
                     (lambda: s.harmonic([10.]).value(CENTRE, 11.), "not one of those"), (lambda: s.harmonic([10.], [(s, 0.)]), "loads are zero"), (lambda: s.harmonic([10.]).value(Bound(strength)), "both signs")]:
        with pytest.raises(ValueError, match=words):
            f()
    assert abs(free.harmonic([1e-3]).amplitude(CENTRE)[0] / (-1 / 27. / 1e-6) - 1) < 1e-4        # a free plate moves like a mass

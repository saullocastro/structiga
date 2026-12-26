"""Response in time: the mean forces of a step, closed solutions, order of the schemes, conserved quantities, a tumbling cylinder against verification/tumbling_cylinder.py, and gradients against differences."""
import os
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from shapes import arc, flat, net, rect, roof, si
from structiga import gradients as gr
from structiga import measures as ms
from structiga.dynamics import Bound, Point
from structiga.transfer import PressurePoints
from test_gradients import direction

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verification"))
EM = "energy-momentum"


def joined(theory="thin", t=0.0, A=None):
    """Plate with a blade; t: affine change of both, so that the joint stays closed."""
    ps = [flat((0, 0, 0), (0, .5, 0), (1, 0, 0), 3, 2, 2), flat((0, .2, 0), (0, 0, .3), (1, 0, 0), 3, 2, 3)]
    ps = [p.moved(p.P + (0 if A is None else t * p.P @ A.T), p.w) for p in ps]
    return si.Structure([si.Shell(p, si.isotropic(1e3, .3, h, 1.), theory=q) for p, h, q in zip(ps, (.05, .03), (theory, "thin"))], tol=1e-4)


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_mean_forces(theory):
    """Over a step with a turn of 70 degrees: the work is the change of the energy, no resultant and no moment, the internal force if nothing moves; tangents, and derivatives for both states and the geometry."""
    r = np.random.default_rng(3)
    A = .1 * r.standard_normal((3, 3))
    s, small = joined(theory), .002
    n3, P = 3 * s._first[-1], np.concatenate([x.patch.P.reshape(-1, 3) for x in s.shells])
    d0, d1 = (np.r_[small * r.standard_normal(n3), .1 * r.standard_normal(s.n - n3)] for _ in range(2))
    Q = Rotation.from_rotvec([.4, -.9, .7]).as_matrix()
    d1[:n3] = ((P + d1[:n3].reshape(-1, 3)) @ Q.T - P + [.3, .1, 2]).ravel()
    k = s._k
    f = np.array(k.mean_fint(d0, d1, .5, .5, False))
    assert np.isclose(f @ (d1 - d0), s.energy(d1) - s.energy(d0), rtol=1e-9)
    F, size = f[:n3].reshape(-1, 3), np.abs(f[:n3]).sum()
    assert np.abs(F.sum(0)).max() < 1e-14 * size and np.abs(np.cross(P + (d0 + d1)[:n3].reshape(-1, 3) / 2, F).sum(0)).max() < 1e-14 * size
    assert np.allclose(k.mean_fint(d1, d1, .5, .5, False), s.calc_fint(d1), rtol=0, atol=1e-12 * np.abs(s.calc_fint(d1)).max())
    a, e, v = (r.standard_normal(s.n) for _ in range(3))
    w, h = (.2, .8), 1e-6
    slope = lambda g, h=h: (np.array(g(h)) - np.array(g(-h))) / 2 / h
    close = lambda x, y, t: np.abs(x - y).max() < t * np.abs(y).max()
    assert close(s._csr(k.mean_tangent(d0, d1, *w, False)) @ e, slope(lambda h: k.mean_fint(d0, d1 + h * e, *w, False)), 1e-6)
    t, first = k.mean_adjoint(d0, d1, a, *w, False)
    g = gr._get(s, t, None, gr._joints(s))
    along = lambda g: sum(np.sum(x.P * (p.patch.P @ A.T)) for x, p in zip(g.shells, s.shells))
    assert np.isclose(first @ e, slope(lambda h: a @ np.array(k.mean_fint(d0 + h * e, d1, *w, False))), rtol=1e-6)
    assert np.isclose(along(g), slope(lambda h: a @ np.array(joined(theory, h, A)._k.mean_fint(d0, d1, *w, False)), 1e-5), rtol=1e-6)
    # forces of the strain rates: none for a rigid motion
    K = s._csr(k.rate_tangent(d1, v, False))
    x = np.zeros(s.n)
    x[:n3] = np.cross([1., 2, 3], P + d1[:n3].reshape(-1, 3)).ravel()
    assert np.abs(k.rate_fint(d1, x)).max() < 1e-12 * np.abs(K).max() * np.abs(x).max() and close(K @ v, np.array(k.rate_fint(d1, v)), 1e-12)
    assert close(s._csr(k.rate_tangent(d1, v, True)) @ e, slope(lambda h: k.rate_fint(d1 + h * e, v)), 1e-7)


def supported(h=.01, p=4, n=4):
    s = si.Shell(rect(1, 1, p, n, n), si.isotropic(70e9, .3, h, 2700.))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "xyz")
    s.add_pressure(1e3)
    return s


def test_plate_under_a_pulse():
    """Simply supported plate with damping under a pressure that rises like 1 - cos: the double series with exact integrals over the time; both parts of the damping, second order, step control, and small motions with large displacements allowed."""
    s, D, m, a, b = supported(), 70e9 * 1e-6 / 12 / .91, 27., 4., 2e-5
    top, end = .02, .013
    f = lambda t: (1 - np.cos(2 * np.pi * t / top)) / 2
    W, p = 2 * np.pi / top, Point((.5, .5), (0, 0, 1))
    exact = 0
    for i in range(1, 40, 2):
        for j in range(1, 40, 2):
            q, l = 16e3 / np.pi**2 / i / j / m * (-1)**((i + j) // 2 - 1), D / m * np.pi**4 * (i * i + j * j)**2
            c = a + b * l
            r = np.roots([1, c, l]).astype(complex)             # response to 1/2 - 1/4 (exp(iWt) + exp(-iWt)) from rest
            y = 0
            for z, g in ((0, .5), (1j * W, -.25), (-1j * W, -.25)):
                k = g / (z * z + c * z + l)
                y += k * (np.exp(z * end) - ((r[1] - z) * np.exp(r[0] * end) - (r[0] - z) * np.exp(r[1] * end)) / (r[1] - r[0]))
            exact += q * y.real
    run = lambda **k: s.transient([0, end], loads=[(s, f)], damping=(a, b), linear=True, **k)
    e = [run(step=end / n, dissipation=x).value(p, end) / exact - 1 for x in (.8, 1.) for n in (40, 80, 320)]
    assert abs(e[2]) < 2e-4 and abs(e[5]) < 2e-4 and all(3.7 < (e[i] - e[i + 2]) / (e[i + 1] - e[i + 2]) < 4.5 for i in (0, 3)), e
    auto = run(tolerance=1e-4)
    assert abs(auto.value(p, end) / exact - 1) < 2e-3 and np.diff(auto.steps).max() > 5 * np.diff(auto.steps).min()
    # large displacements: the plate stretches with the square of the load
    small = s.without_loads()
    small.add_pressure(1.)
    for scheme in ("generalized-alpha", EM):
        r = s.transient([0, end], loads=[(small, f)], damping=(a, b), step=end / 40, scheme=scheme)
        assert abs(r.value(p, end) / exact * 1e3 - 1) < 2e-3
    # a load that stretches the plate: second order as well, against the next finer steps
    s = supported(p=3, n=2)
    s.add_pressure(1e5)
    for scheme in ("generalized-alpha", EM):
        x = [s.transient([0, .005], loads=[(s, f)], step=.005 / n, scheme=scheme) for n in (32, 64, 128)]
        assert x[2].value(p, .005) > .005
        for k in "dv":
            e = [np.abs(getattr(x[i], k)[1] - getattr(x[i + 1], k)[1]).max() for i in (0, 1)]
            assert 3.5 < e[0] / e[1] < 4.6, (scheme, e)
    s = supported()
    # a lumped mass is less accurate, but has the same total
    r = run(step=end / 40, lumped=True)
    assert np.isclose(r._eq.M.sum(), run(step=end)._eq.M.sum()) and 1e-4 < abs(r.value(p, end) / exact - 1) < .1


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_free_motion(theory):
    """A bent piece of a tube thrown with a spin and a blow that bends it: energy, momentum and angular momentum over some turns. The other scheme loses energy in steps that follow the motion; in steps twice as long it can gain some."""
    s = si.Shell(roof(2, .6, 3, 3, 2, 2), si.isotropic(1e3, .3, .05, 1.), theory=theory)
    kick = s.without_loads()
    kick.add_transfer(PressurePoints([[0, 0, 2], [1, 0, 1.7], [-1, 0, 1.7], [0, 3, 2], [1, 3, 1.7], [-1, 3, 1.7]]), .05 * np.array([1, -1, -.5, .5, .3, -.7]))
    run = lambda T, h, scheme: s.transient(np.linspace(0, T, 5), loads=[], step=h, scheme=scheme, velocity=((.1, 0, .2), (.3, .5, -.2)), impulse=[(kick, 1.)])
    r = run(10., .25, EM)
    (p, L), E = r.momentum(), r.energies()
    assert np.ptp(p, 0).max() < 1e-12 * np.abs(p).max() and np.ptp(L, 0).max() < 1e-11 * np.abs(L).max() and np.abs(E["total"] / E["total"][0] - 1).max() < 1e-11
    assert E["strain"].max() > .02 * E["kinetic"].max() and np.abs(r.d).max() > 5
    if theory == "thin":
        a = run(10., .125, "generalized-alpha")
        assert np.all(np.diff(a.energies()["total"]) < 0) and np.ptp(a.momentum()[0], 0).max() < 1e-11


def test_tumbling_cylinder():
    """Ring of radius 7.5 under four forces for one second. The energies and the position are those of Fourier and Legendre series with explicit steps (verification/tumbling_cylinder.py 10 4). The figure 3 of [1] shows 435 and, at 0.83 s, 88; these
    are the values of its mesh of 32 x 3 cubic elements, which this code gives as well (434.1 and 88.3), and which bends too stiffly by 5 %.

    .. [1] Y. Guo, M. Pan, X. Wei, F. Luo, F. Sun and M. Ruess, "Implicit dynamic buckling analysis of thin-shell isogeometric structures considering geometric imperfections", International Journal for Numerical Methods in Engineering 124 (2023) 1055-1088. doi:10.1002/nme.7150"""
    from tumbling_cylinder import E, FORCES, H, NU, R, RHO, T, pulse

    def ring(p, n, m, coupling=None):
        s = si.Structure([si.Shell(net(2, 1, [[(x, y, w * z, w) for z in (-H / 2, H / 2)] for x, y, w in arc(R, k * np.pi / 2, (k + 1) * np.pi / 2)]).refine((p, p), (n, m)), si.isotropic(E, NU, T, RHO)) for k in range(4)], coupling=coupling)
        for k, f in FORCES.items():
            s.shells[k].add_edge_force("u0", 4 / 3 * np.array(f, float))
        return s
    s = ring(4, 8, 1)
    r = s.transient([0, .83, 1, 1.25], loads=[(s, pulse)], step=.02, scheme=EM)
    e, x = r.energies(), r.value(Point((0, .5), (1, 0, 0)), 1.25) + R
    assert np.allclose(e["strain"][1:], [93.6144, 73.6262, 4.3224], rtol=0, atol=2.) and np.allclose(e["total"][2:], 438.6603, rtol=2e-3) and np.isclose(x, 7.6675, atol=.04), (e, x)
    assert s.nitsche_joints()[0][3] is not None and np.isclose(e["total"][3], e["total"][2], rtol=1e-10)
    # the turn of a step must not strain the joints: no step is divided, and Newton's method needs as many iterations as with penalties
    q = [ring(3, 4, 1, c) for c in (None, "penalty")]
    q = [x.transient([0, .5], loads=[(x, pulse)], step=.02, scheme=EM) for x in q]
    assert r.refused == q[0].refused == q[1].refused == 0 and q[0].iterations < 1.1 * q[1].iterations + 5
    # what the forces give: their integrals over the time are 10 / 3 H (F1 + ...), and the moments about the axis
    p = r.momentum()[0]
    assert np.allclose(p[2:], 10 / 3 * H * np.sum(list(FORCES.values()), 0), atol=2e-2)


X = roof(.5, .6, .4, 3, 2, 2)
DP, DW = (y * x for y, x in zip((.4, 1), direction(X, .02)))
END = .002


def shell(t=0., theory="thin", free=False, heat=0., pressure=1.5e6, contact=False, dt=0.):
    s = si.Shell(X.moved(X.P + t * DP, X.w + t * DW), si.isotropic(7e10, .3, si.Value(.004 + dt, {"t": 1.}), 2700., alpha=2e-5), theory=theory)
    if not free:
        s.clamp("u0"), s.fix("u1", "xyz")
    if heat:
        s.add_temperature(heat)
    if pressure:
        s.add_pressure(pressure, follower=True)
    if contact:
        s.add_contact(si.contact.Plane((0, 0, .5022), (0, 0, -1)), density=1)
    return s


def case(s, kind):
    c = s.without_loads()
    if kind == "flow":
        c.add_flow((1, .5, 0), 4e8, 3e4)
    elif kind == "dead":
        c.add_pressure(1e5)
    else:
        c.add_transfer(PressurePoints([[0, 0, .5], [.2, 0, .4], [-.2, .1, .4], [0, .4, .5], [.2, .4, .4]]), np.ones(5))
    return c


def wave(t):
    return np.sin(900 * t) + .3


def values(t):
    return 8e5 * np.array([1, -t / END, .5, t / END, -.3])


THROW = dict(loads=[], velocity=((1, 2, 3), (30, 20, -90)))
CASES = {
    "all loads": ({}, lambda s: dict(loads=[(s, wave), (case(s, "flow"), 1.), (case(s, "points"), values)], damping=(20., 2e-6))),
    "shear, lumped": (dict(theory="shear"), lambda s: dict(loads=[(s, wave)], damping=(20., 2e-6), lumped=True)),
    "contact": (dict(contact=True), lambda s: dict(loads=[(s, wave)])),
    "from a static state": (dict(pressure=1e6), lambda s: dict(loads=[], start=s.static())),
    "conserving, heat": (dict(heat=60.), lambda s: dict(loads=[(s, wave), (case(s, "points"), values)], damping=(20., 2e-6), scheme=EM)),
    "conserving, shear, flow": (dict(theory="shear"), lambda s: dict(loads=[(s, wave), (case(s, "flow"), 1.)], scheme=EM)),
    "conserving, from a state": (dict(pressure=1e6), lambda s: dict(loads=[(s, lambda t: 1 + t / END)], start=s.nonlinear(initialInc=.5), scheme=EM)),
    "conserving, thrown": (dict(free=True, pressure=0), lambda s: dict(**THROW, scheme=EM, impulse=[(case(s, "points"), 100.)])),
    "small, about a state": (dict(heat=30., pressure=1e6), lambda s: dict(loads=[(case(s, "dead"), wave), (case(s, "flow"), .1), (case(s, "points"), values)], linear=s.nonlinear(initialInc=.5), damping=(20., 2e-6)))}


@pytest.mark.parametrize("name", CASES)
def test_gradients(name):
    """Displacement at the end, velocity over the time, and equivalent stress over space and time, for the geometry with the weights and for the thickness, against differences with the steps of the first run."""
    k, o = CASES[name]
    run = lambda steps, **p: (lambda s: s.transient([0, END / 2, END], step=steps, **o(s)))(shell(**k, **p))
    r = run(END / 8)
    wanted = [(Point((.4, .6), (.3, .2, 1)), dict(time=END)), (Point((.4, .6), (.3, .2, 1), of="velocity"), dict(how="rms")), (Bound(ms.von_mises(1e8)), dict(window=(END / 2, END)))]
    if name in ("all loads", "contact"):
        wanted.append((Point((.4, .6), (.3, .2, 1), of="acceleration"), dict(how="mean")))
    gs = [r.gradient(q, **w) for q, w in wanted]
    if name == "contact":
        assert r.model.contact_results(r.d[1])[0]["force"][2] < 0 or r.model.contact_results(r.d[2])[0]["force"][2] < 0
    for along, unit in ((lambda h: dict(t=h), lambda g: np.sum(g.P * DP) + np.sum(g.w * DW)), (lambda h: dict(dt=.004 * h), lambda g: .004 * g.parameters["t"])):
        e = []
        for h in (1e-3, 1e-4):
            a, b = (run(r.steps, **along(x)) for x in (h, -h))
            e.append([(a.value(q, **w) - b.value(q, **w)) / 2 / h / unit(g) - 1 for (q, w), g in zip(wanted, gs)])
        e = np.dot([-1 / 99, 100 / 99], e)                      # the error of the second order of the differences is taken out
        assert np.all(np.abs(e) < 1e-5), (name, e)


def test_load_derivatives_and_checkpoints():
    """Derivatives for the factors and values of the loads at one time; states computed again from a few that are kept give the same gradient to the last bit."""
    s = shell()
    q, loads = Point((.4, .6), (.3, .2, 1)), [(s, wave), (case(s, "points"), values)]
    for scheme in ("generalized-alpha", EM):
        r = s.transient([0, END], loads=loads, step=END / 40, scheme=scheme)
        low = s.transient([0, END], loads=loads, step=END / 40, scheme=scheme, memory=0)
        g, l = (x.gradient(q, how="ks", parameter=2e3) for x in (r, low))
        assert len(low._marks) < 12 and np.array_equal(g.P, l.P) and g.value == l.value
        j = 15
        for i, unit, h in ((0, 1., 1e-3), (1, np.eye(5)[2], 1e3)):
            def value(h):
                new = [(m, (lambda t, f=f, k=k: f(t) + h * unit * (abs(t - r.load_times[j]) < 1e-9) if k == i else f(t))) for k, (m, f) in enumerate(loads)]
                return s.transient([0, END], loads=new, step=r.steps, scheme=scheme).value(q, how="ks", parameter=2e3)
            assert np.isclose((value(h) - value(-h)) / 2 / h, np.sum(g.loads[i][j] * unit), rtol=1e-5)


def test_trimmed_structure():
    """Stiffened panel with a cutout, struck by a pulse: a parameter that moves the hole, one that moves the blades and one for the height of the blades, whose supports depend on the geometry, against panels built again."""
    pytest.importorskip("structcad")
    import cad_shapes as cs
    at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-9)

    def make(**p):
        shape, t = cs.panel(**p)
        s = si.Structure.from_shape(shape, {k: si.isotropic(cs.E, cs.NU, si.cad.value(shape.model, h), cs.RHO) for k, h in t.items()}, elements=dict(skin=4, blade=(3, 1)))
        s.clamp(at(0, 0.)), s.fix(at(0, .6), "z"), s.add_pressure("skin", 2e3)
        return s
    s, f = make(), lambda t: np.sin(np.pi * t / .004)
    o = dict(scheme=EM, damping=(0., 1e-5))
    r = s.transient([0, .004], loads=[(s, f)], step=.001, **o)
    skin = next(i for i, x in enumerate(s.shells) if np.ptp(x.patch.P[..., 2]) < 1e-9)
    q = Point((.8, .5), (0, 0, 1), skin)
    g = r.gradient(q, time=.004).parameters
    for n, x in (("x", .3), ("y", .13), ("h", .03)):
        v = []
        for h in (1e-5, -1e-5):
            b = make(**{n: x + h})
            v.append(b.transient([0, .004], loads=[(b, f)], step=r.steps, **o).value(q, time=.004))
        e = (v[0] - v[1]) / 2e-5
        assert np.isclose(e, g[n], rtol=1e-4, atol=1e-6 * abs(g["h"])), (n, e, g[n])


@pytest.mark.parametrize("scheme", ["generalized-alpha", EM])
def test_steered(scheme):
    """Curved strip of a steered laminate without symmetry under a force that turns with its end: the control values of the angle and a thickness, and the force of the strain rates."""
    from test_flutter import DA, blade
    end = .02
    run = lambda steps, *x: (lambda s: s.transient([0, end], loads=[(s, lambda t: .1 * np.sin(np.pi * t / end))], step=steps, scheme=scheme, damping=(1., 1e-4)))(blade((0, *x)))
    r = run(end / 8, 0, 0)
    q = Point((1, .3), (0, 0, 1))
    g = r.gradient(q, how="rms")
    assert np.abs(r.d).max() > .2
    for i, x in enumerate((np.sum(g.fields["angle"].ravel() * DA), .001 * g.parameters["t"])):
        e = [(run(r.steps, *(h * np.eye(2)[i])).value(q, how="rms") - run(r.steps, *(-h * np.eye(2)[i])).value(q, how="rms")) / 2 / h for h in (2e-3, 1e-3)]
        assert np.isclose((4 * e[1] - e[0]) / 3, x, rtol=1e-5), (i, x, e)


def test_bounce():
    """A free plate falls flat on a plane and leaves it with the opposite speed if the steps resolve the contact. With long steps the full dissipation takes the energy of the blow."""
    s = si.Shell(rect(1, 1, 2, 2, 2), si.isotropic(1e6, .3, .1, 1.))
    s.add_contact(si.contact.Plane((0, 0, -.06), (0, 0, 1)))
    run = lambda **k: s.transient([0, .05, .1], loads=[], velocity=((0, 0, -1.), (0, 0, 0)), **k).momentum()[0][:, 2]
    p = run(step=np.r_[np.linspace(0, .009, 4), np.linspace(.009, .013, 100)[1:], .05, .1], dissipation=1.)
    assert np.isclose(p[1], .1, rtol=.02) and np.isclose(p[2], p[1]) and np.isclose(p[0], -.1), p
    assert np.abs(run(step=1e-3, dissipation=0.)[1:]).max() < .1


def test_refusals():
    s = shell()
    run = lambda **k: s.transient([0, 1e-4], **k)
    for f, words in [(lambda: s.transient([0]), "two increasing"), (lambda: run(scheme="explicit"), "are possible"), (lambda: run(dissipation=2.), "between 0 and 1"), (lambda: run(damping=(-1, 0)), "not negative"), (lambda: run(tolerance=0), "positive"),
                     (lambda: run(linear=True, scheme=EM), "dissipation=1"), (lambda: run(rotary=True), "small displacements"), (lambda: run(velocity=((1, 0, 0), (0, 0, 0))), "do not fit the supports"), (lambda: run(step=[0, 1e-5]), "contain all others"),
                     (lambda: run(start=shell().static()), "same model"), (lambda: run(loads=[s]), "list of pairs"), (lambda: run(loads=[(rect, 1.)]), "same patches"), (lambda: run(loads=[(s, lambda t: np.nan)]), "is nan"),
                     (lambda: run(loads=[(s, lambda t: np.ones(3))]), "one transferred load"), (lambda: run(step=1e-5).value(Point((.5, .5), (0, 0, 1)), 3e-5 / 7), "no step ends"), (lambda: Point((0, 0), (0, 0, 1), of="jerk"), "are possible"),
                     (lambda: run(step=1e-4, scheme=EM).value(Point((.5, .5), (0, 0, 1), of="acceleration")), "no accelerations"), (lambda: shell(contact=True).transient([0, 1], scheme=EM), "contact")]:
        with pytest.raises(ValueError, match=words):
            f()
    q = si.Shell(rect(1, 1, 3, 2, 2), si.isotropic(1e3, .3, .01))
    with pytest.raises(ValueError, match="no mass"):
        q.transient([0, 1])
    q = si.Shell(rect(1, 1, 3, 2, 2), si.isotropic(1e3, .3, .01, 1.))
    q.clamp("u0"), q.fix("u1", "x", .1)
    with pytest.raises(ValueError, match="prescribed"):
        q.transient([0, 1])

"""Loads that stay constant beside those that grow: closed solutions, equal states on other ways, and gradients against models built again."""
import warnings

import numpy as np
import pytest
import scipy.linalg as la
from shapes import cylinder, quarter_roof, rect, si

E, H = 70e9, 0.01
EULER = np.pi**2 * E * H**3 / 12                                # of a strip of the length 1, per width


def strip(before=(), after=(), n=8, joined=False, E=E, **values):
    """Strip 1 x 0.1 on two supports; before and after hold_loads: functions of the model. joined: of two shells."""
    x = (0, .4, 1) if joined else (0, 1)
    parts = [si.Shell(si.Patch([[(a, 0, 0), (a, .1, 0)], [(b, 0, 0), (b, .1, 0)]], 1).refine(3, (max(round(n * (b - a)), 2), 1)), si.isotropic(si.Value(E, {"E": 1}), 0., H, 2700, alpha=2e-5)) for a, b in zip(x[:-1], x[1:])]
    parts[0].fix("u0"), parts[-1].fix("u1", "yz")
    s = si.Structure(parts) if joined else parts[0]
    for f in before:
        f(s, parts)
    if before:
        s.hold_loads()
    for f in after:
        f(s, parts)
    return s


def end(N, name=None):
    return lambda s, parts: parts[-1].add_edge_force("u1", (si.Value(N, {name: EULER}) if name else N, 0, 0))


@pytest.mark.parametrize("joined", [False, True])
def test_column(joined):
    """Euler's load less a constant force, frequencies of a strip in tension, and all of it for one shell and two."""
    s = strip([end(.4 * EULER, "T")], [end(-EULER)], joined=joined)
    b = s.buckling(2)
    assert np.allclose(b.values, [1.4, 4.4], rtol=1e-3)
    g = b.gradient(0).parameters
    assert np.isclose(g["T"], 1, rtol=2e-3) and np.isclose(g["E"], 1 / E, rtol=1e-2)
    p = s.nonlinear()
    assert p.load_factors[0] == 0 and p.load_factors[-1] == 1
    m, w = 2700 * H, lambda N: np.pi * np.sqrt((EULER + N) / (2700 * H))
    assert np.isclose(s.frequencies(1, state=(p, 0)).values[0], w(.4 * EULER), rtol=1e-3) and np.isclose(s.frequencies(1, state=s.static()).values[0], w(-.6 * EULER), rtol=1e-3)
    lam, f = p.frequencies()
    assert np.allclose([x.values[0] for x in f], np.pi * np.sqrt((1.4 - lam) * EULER / m), rtol=1e-3)


def test_plate_under_two_forces():
    """Simply supported plate, constant force along y and growing one along x: N_x (m/a)^2 + N_y (n/b)^2 = pi^2 D ((m/a)^2 + (n/b)^2)^2, from the differential equation."""
    a, b, nu = 1.2, .8, .3
    D = E * H**3 / 12 / (1 - nu**2)

    def plate(Ny):
        s = si.Shell(rect(a, b, 3, 12, 10), si.isotropic(E, nu, H))
        s.fix(["u0", "u1", "v0", "v1"], "z"), s.fix("u0v0"), s.fix("u1v0", "y")
        s.add_edge_force("v0", (0, si.Value(Ny, {"Ny": 1}), 0)), s.add_edge_force("v1", (0, si.Value(-Ny, {"Ny": -1}), 0)), s.hold_loads()
        s.add_edge_force("u0", (1e5, 0, 0)), s.add_edge_force("u1", (-1e5, 0, 0))
        return s.buckling(1)
    for Ny in (-3e5, 2e5):
        exact = min(((np.pi**2 * D * ((m / a)**2 + (n / b)**2)**2 - Ny * (n / b)**2) / (m / a)**2, m, n) for m in range(1, 9) for n in range(1, 5))
        r = plate(Ny)
        assert abs(r.values[0] * 1e5 - exact[0]) < 2e-4 * (exact[0] + abs(Ny) * (exact[2] / b)**2 / (exact[1] / a)**2)          # one force takes much of what the other leaves
        assert np.isclose(r.gradient(0).parameters["Ny"] * 1e5, -(exact[2] / b)**2 / (exact[1] / a)**2, rtol=1e-3)
        d = 2e-4 * Ny
        assert np.isclose(r.gradient(0).parameters["Ny"], (plate(Ny + d).values[0] - plate(Ny - d).values[0]) / 2 / d, rtol=1e-6)
    with pytest.raises(ValueError, match="alone buckle"):
        plate(2e6)


def ring_modes(R, L, h, nu, p, waves):
    """Smallest axial force per length that buckles a cylinder with planes of symmetry at both ends under the pressure p inside: the energy of the linear shell with the exact change of the second fundamental form, and the stresses
    times the squares of all first derivatives of the displacements, for u = U sin sin, v = V cos sin, w = W cos cos."""
    C, D, best = E * h / (1 - nu**2), E * h**3 / 12 / (1 - nu**2), []
    for n in waves:
        for m in range(1, 16):
            a, q = m * np.pi / L, n / R
            ex, et, g = np.array([a, 0, 0]), np.array([0, q, 1 / R]), np.array([-q, -a, 0])
            kx, kt, kxt = np.array([0, 0, -a * a]), np.array([0, -2 * q / R, -q * q - 1 / R**2]), np.array([0, a / R, a * q])
            o = np.outer
            S = lambda A, x, y, t: A * (o(x, x) + o(y, y) + nu * (o(x, y) + o(y, x)) + (1 - nu) / 2 * o(t, t))
            K = S(C, ex, et, g) + S(D, kx, kt, 2 * kxt)
            along = a * a * np.eye(3)                           # (u_,x)^2 + (v_,x)^2 + (w_,x)^2
            round_ = o([q, 0, 0], [q, 0, 0]) + o(et, et) + o([0, 1 / R, q], [0, 1 / R, q])
            mu = la.eigh(along, K + p * R * round_, eigvals_only=True)[-1]
            best.append((1 / mu, n, m))
    return min(best)


def test_cylinder_with_pressure():
    """Constant pressure inside, growing axial force: modes round the cylinder are held back by the hoop stress, up to the axisymmetric mode, which no pressure moves (NACA Report 1027: the stress never exceeds 0.605 E h / R). The sector of 90 degrees has the waves n = 0, 2, 4, ..."""
    R, L, h, nu = .5, .3, .004, .3

    def shell(p, k):
        s = si.Shell(cylinder(R, 0, np.pi / 2, 0, L, 3, 16, k), si.isotropic(E, nu, h))
        s.symmetry("u0"), s.symmetry("u1"), s.symmetry("v0"), s.straight("v1", "y")
        row, next_ = ([3 * i + c for i in s.patch.edge("v1", k) for c in (0, 2)] for k in (0, 1))
        A = np.zeros((len(row), s.n))
        A[range(len(row)), row], A[range(len(row)), next_] = 1, -1
        s.constrain(A)                                          # no slope at the end
        if p:
            s.add_pressure(si.Value(p, {"p": 1}))
            s.hold_loads()
        s.add_edge_force("v1", (0, -1e5, 0))
        return s.buckling(1)
    waves, r = range(0, 41, 2), {}
    for p in (0, 4e5):
        N, n, m = ring_modes(R, L, h, nu, p, waves)
        r[p] = shell(p, 14)
        assert np.isclose(r[p].values[0] * 1e5, N, rtol=2e-3), (p, n, m)
    assert r[4e5].values[0] > 1.01 * r[0].values[0] and np.isclose(r[4e5].values[0] * 1e5, E * h * h / R / np.sqrt(3 * (1 - nu**2)), rtol=5e-3)


def roof(q=0., h=.0127, k=1., T=0., follower=False, path=None):
    """Hinged roof with a force in the middle and, before it, a constant pressure on the outside or a temperature."""
    s = si.Shell(quarter_roof(2.54, .1, .254, 3, 4, 4), si.isotropic(3.10275e9, .3, h, 1200, h_name="h", alpha=1e-5))
    s.symmetry("u0"), s.symmetry("v0"), s.fix("u1")
    if q:
        s.add_pressure(si.Value(q, {"q": 1}), follower=follower)
    if T:
        s.add_temperature(si.Value(T, {"T": 1}))
    s.hold_loads()
    s.add_point_force((0, 0), (0, 0, si.Value(-250. * k, {"k": -250.})))
    return s


@pytest.mark.parametrize("kind", ["pressure", "follower", "temperature"])
def test_limit_point_of_a_loaded_roof(kind):
    """The limit load beside a constant load, its state and its gradient by all numbers, against models built again; and the state from one path on which both loads grow together."""
    p = dict(T=30.) if kind == "temperature" else dict(q=-2e3)
    more = dict(follower=kind == "follower")

    def limit(**x):
        path = roof(**x, **more).nonlinear("arc_length_crisfield", initialInc=.2, maxInc=.4, final_load_factor=None, maxArcLength=1e30, stop_criterion=lambda an: len(an.cs) > 3 and an.increments[-1] < an.increments[-2])
        return path, path.limit_point()
    path, a = limit(**p)
    assert abs(a.load_factor - path.critical_points(1)[0].load_factor) < 1e-8
    p = {**p, "h": .0127, "k": 1.}
    g = a.gradient().parameters
    for n in p:
        d = 1e-3 * p[n]
        x = [limit(**{**p, n: p[n] + c * d})[1].load_factor for c in (-1, 1)]
        assert np.isclose(g[n], (x[1] - x[0]) / 2 / d, rtol=1e-4), n
    l = np.zeros(path.shell.n)
    l[2::3] = 1
    g = path.gradient(l, 1).parameters                          # of a state on the path
    lam = float(path.load_factors[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in ("q", "T", "h"):
            if n in p:
                x = [l @ roof(**{**p, n: p[n] * (1 + c * 1e-3)}, **more).nonlinear(final_load_factor=lam).d[-1] for c in (-1, 1)]
                assert np.isclose(g[n], (x[1] - x[0]) / 2e-3 / p[n], rtol=1e-4), n


def test_the_way_of_the_loads_does_not_matter():
    """First the pressure and then the force, or both together: one state, as the forces have a potential."""
    a, b = roof(-2e3), roof(-2e3)
    b._constant_only()
    b.add_point_force((0, 0), (0, 0, -250. * .5))
    x, y = a.nonlinear(final_load_factor=.5), b.nonlinear()
    assert np.abs(x.d[-1] - y.d[-1]).max() < 1e-7 * np.abs(y.d[-1]).max() and x.residual(0) < 1e-9
    assert np.allclose(a.frequencies(2, state=x).values, b.frequencies(2, state=y).values, rtol=1e-6)


def test_temperature():
    """A held strip, warmed and then warmed further: the stresses are those of both, and 30 % of the critical temperature leave 70 %."""
    critical = np.pi**2 * H**2 / 12 / 2e-5
    s = strip([lambda s, p: s.add_temperature(si.Value(.3 * critical, {"T": 1}))], [lambda s, p: s.add_temperature(critical)])
    s.fix("u1", "x"), s.fix(["v0", "v1"], "y")
    b = s.buckling(1)
    assert np.isclose(b.values[0], .7, rtol=1e-3) and np.isclose(b.gradient(0).parameters["T"], -1 / critical, rtol=1e-3)
    p = s.nonlinear(final_load_factor=.5)
    for d, factor, whole in ((p.d[0], 0, .3), (p.d[-1], .5, .8), (s.static().d, 1, 1.3)):
        assert np.isclose(s.resultants(d, (.5, .5), load_factor=factor)[0][0, 0], -whole * E * H * 2e-5 * critical, rtol=1e-6)
        assert np.isclose(s.stresses(d, (.5, .5), load_factor=factor)[0, 0, 1, 0], -whole * E * 2e-5 * critical, rtol=1e-6)
    stress = si.measures.stress("11")
    assert np.isclose(p.measure_value(stress, (.5, .5)), -.8 * E * 2e-5 * critical, rtol=1e-6) and np.isclose(p.measure_gradient(stress, (.5, .5)).parameters["T"], -E * 2e-5, rtol=1e-6)


def beam_flutter(P0, n=16):
    """Critical follower force of a cantilever with E I = m = L = 1 under a constant dead force P0 at its tip, by cubic beam elements."""
    h, K, G, M, S = 1 / n, *(np.zeros((2 * n + 2, 2 * n + 2)) for _ in range(4))
    k = np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h], [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]]) / h**3
    g = np.array([[36, 3 * h, -36, 3 * h], [3 * h, 4 * h * h, -3 * h, -h * h], [-36, -3 * h, 36, -3 * h], [3 * h, -h * h, -3 * h, 4 * h * h]]) / 30 / h
    m = np.array([[156, 22 * h, 54, -13 * h], [22 * h, 4 * h * h, 13 * h, -3 * h * h], [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h * h, -22 * h, 4 * h * h]]) * h / 420
    for e in range(n):
        i = np.ix_(range(2 * e, 2 * e + 4), range(2 * e, 2 * e + 4))
        K[i] += k
        G[i] += g
        M[i] += m
    S[-2, -1] = -1                                              # the force -P w' of the end that turns
    K, G, M, S = (x[2:, 2:] for x in (K, G, M, S))
    lo, hi = 1., 40.
    while hi - lo > 1e-8:
        P = (lo + hi) / 2
        mu = la.eigvals(K - (P0 + P) * G - P * S, M)
        lo, hi = (P, hi) if np.abs(mu.imag).max() < 1e-6 * np.abs(mu).max() and np.sort(mu.real)[0] > 0 and np.abs(np.sort(mu)[:2].imag).max() < 1e-9 else (lo, P)
    return lo


def test_flutter_beside_a_constant_force():
    """Beck's column with a constant dead force: own beam elements, which give Beck's 20.05 without it."""
    unit = E * H**3 / 12

    def column(P0):
        s = si.Shell(rect(1, .1, 3, 8, 1), si.isotropic(E, 0., H, 2700))
        s.clamp("u0")
        if P0:
            s.add_edge_force("u1", (si.Value(-P0 * unit, {"P0": -unit}), 0, 0)), s.hold_loads()
        s.add_edge_force("u1", (-unit, 0, 0), follower=True)
        return s.flutter()
    assert np.isclose(beam_flutter(0.), 20.051, rtol=1e-4)
    f = column(1.2)
    assert f.kind == "flutter" and np.isclose(f.load_factor, beam_flutter(1.2), rtol=1e-3)
    assert np.isclose(f.gradient().parameters["P0"], (column(1.21).load_factor - column(1.19).load_factor) / .02, rtol=1e-4)


def test_repeated_on_other_meshes():
    """The calls are repeated in their order, also those on the shells of a structure, and copies keep what is constant."""
    pressure = lambda q: lambda s, parts: parts[0].add_pressure(q)
    s = strip([end(.4 * EULER), pressure(3.)], [end(-EULER), pressure(lambda x: 5 * x[:, 0])], joined=True)
    f = lambda m: (m.static().d @ (m.calc_fext() + m._held_force()), m.buckling(1).values[0], m._held_force()[2::3].sum(), m.calc_fext()[2::3].sum())
    a = f(s)
    assert np.isclose(a[2], 3 * .04) and np.isclose(a[3], 5 * .1 * .08)
    for t in (s.refined(elements={0: [0], 1: [0]}), s.divided((2, 1)), s.imperfect(lambda x: 1e-9 * x[:, 0], 1.), s.refined(elements={0: [0]}).refined(elements={1: [1]})):
        assert np.allclose(f(t), a, rtol=1e-3)
    c = s.constant_loads()
    for t in (c, c.divided((2, 1))):
        assert not t._holds and np.isclose(t.calc_fext()[2::3].sum(), .12) and np.isclose(t.calc_fext()[::3].sum(), .04 * EULER) and np.allclose(c.calc_fext(), s._held_force())
    assert np.allclose(s.without_loads().calc_fext(), 0) and not s.without_loads()._holds
    e = si.refinement.estimate(strip([end(.4 * EULER)], [end(-EULER)], n=2), si.refinement.BucklingLoad())
    assert abs(e.corrected - 1.4) < .2 * abs(e.value - 1.4)


def test_time_and_refusals():
    """A state under the constant loads stays at rest; the analyses in time ask for the constant loads as a case."""
    s = strip([lambda s, p: s.add_pressure(50.)], [end(-.5 * EULER)])
    path = s.nonlinear()
    t = s.transient([0, 2e-5, 4e-5], start=(path, 0), step=2e-5, tolerance=1.)
    assert np.abs(t.d - path.d[0]).max() < 1e-6 * np.abs(path.d[0]).max()
    with pytest.raises(ValueError, match="constant_loads"):
        s.transient([0, .01], loads=[(s, 1.0)])
    with pytest.raises(ValueError, match="state="):
        s.harmonic([10.])
    with pytest.raises(ValueError, match="no loads yet"):
        strip().hold_loads()
    with pytest.raises(ValueError, match="all loads are constant"):
        strip([end(-1.)]).buckling()
    m = strip()
    m.fix("u1", "x", -1e-6)
    with pytest.raises(ValueError, match="prescribed"):
        m.hold_loads()


def test_first_failure_and_koiter():
    s = strip([lambda s, p: s.add_pressure(si.Value(200., {"q": 1}))], [lambda s, p: s.add_pressure(3e4)])
    limit = si.measures.von_mises() * (1 / 100e6) if hasattr(si.measures.von_mises(), "__mul__") else si.strength.von_mises(100e6)
    f = lambda q: strip([lambda s, p: s.add_pressure(si.Value(q, {"q": 1}))], [lambda s, p: s.add_pressure(3e4)]).nonlinear().first_failure(limit)
    a = s.nonlinear().first_failure(limit)
    assert np.isclose(a.gradient().parameters["q"], (f(202.).load_factor - f(198.).load_factor) / 4, rtol=1e-4) and np.isclose(a.gradient().parameters["q"], -1 / 3e4, rtol=1e-3)
    with pytest.raises(ValueError, match="needs a state"):
        si.postbuckling.Koiter(strip([end(.4 * EULER)], [end(-EULER)]))

"""Elastic foundation: closed solutions of Winkler's beam and plate, energy and balance, all analyses, and gradients against models built again."""
import numpy as np
import pytest
from shapes import cylinder, rect, si

E, H = 70e9, 0.01


def bed(k=1e8, t=0., n=24, L=1.2, joined=False, h=H):
    """Strip L x 0.1 without Poisson's effect, held in its plane only."""
    x = (0, L / 3, L) if joined else (0, L)
    parts = [si.Shell(si.Patch([[(a, 0, 0), (a, .1, 0)], [(b, 0, 0), (b, .1, 0)]], 1).refine(3, (round(n * (b - a) / L), 1)), si.isotropic(E, 0., h, 2700)) for a, b in zip(x[:-1], x[1:])]
    for s in parts:
        s.add_foundation(k, t)
    return (si.Structure(parts) if joined else parts[0]), parts


@pytest.mark.parametrize("joined", [False, True])
def test_beam_on_a_bed(joined):
    """A long beam with a force at one free end, from E I w'''' + k w = 0: w = 2 P beta / k e^(-beta x) cos(beta x), M = -P / beta e^(-beta x) sin(beta x); its forces, energy and balance."""
    k, P = 1e8, 1000.                                           # per area, per width
    s, parts = bed(k, joined=joined)
    for x in parts:
        x.fix(["v0", "v1"], "y")
    parts[0].fix("u0", "x"), parts[-1].fix("u1", "x")
    parts[0].add_edge_force("u0", (0, 0, P))
    beta, d = (k / (4 * E * H**3 / 12))**.25, s.static().d
    x = np.linspace(0, .38, 7)
    shell = dict(shell=0) if joined else {}
    X = np.stack([x, 0 * x + .05, 0 * x], 1)
    w, M = 2 * P * beta / k * np.exp(-beta * x) * np.cos(beta * x), P / beta * np.exp(-beta * x) * np.sin(beta * x)
    assert np.abs(s.displacement(d, X, **shell)[:, 2] - w).max() < 2e-4 * w[0]
    m = s.resultants(d, X, **shell)[1][:, 0]
    assert np.abs(np.abs(m) - M)[1:].max() < 1e-2 * M.max()       # at the free end itself the moment is that of the first element, 8 % of the largest
    r = s.foundation_results(d)
    assert np.isclose(sum(y["force"][2] for y in r), -P * .1, rtol=1e-8) and np.abs(sum(y["moment"][1] for y in r)) < 1e-7 * P * .1            # balance of the free strip
    assert np.isclose(s.energy(d), .5 * P * .1 * w[0], rtol=1e-3) and np.isclose(sum(y["energy"] for y in r), .75 * .5 * P * .1 * w[0], rtol=1e-3)         # k / 2 int w^2 = 3 P^2 beta / (4 k)
    assert np.allclose(r[0]["pressure"], -k * s.displacement(d, r[0]["uv"], **shell)[:, 2], rtol=1e-9)


def plate(k=1e7, t=0., n=6, k_name=None):
    a, b = 1., .8
    s = si.Shell(rect(a, b, 4, n, n), si.isotropic(E, .3, H, 2700))
    s.fix(["u0", "u1", "v0", "v1"], "z"), s.fix(["u0", "u1"], "y"), s.fix(["v0", "v1"], "x")
    s.add_foundation(k, t)
    return s, a, b, E * H**3 / 12 / (1 - .3**2)


def test_plate_static_vibration_and_buckling():
    """Navier's solutions of D (nabla^2)^2 w + k w = p, with the frequencies and the buckling load of single waves."""
    s, a, b, D = plate()
    k, q, m = 1e7, lambda i, j: np.pi**2 * ((i / a)**2 + (j / b)**2), 2700 * H
    s.add_pressure(lambda x: 1e4 * np.sin(np.pi * x[:, 0] / a) * np.sin(np.pi * x[:, 1] / b))
    assert np.isclose(s.displacement(s.static().d, (.5, .5))[0, 2], 1e4 / (D * q(1, 1)**2 + k), rtol=1e-5)
    w = sorted(np.sqrt((D * q(i, j)**2 + k) / m) for i in range(1, 5) for j in range(1, 5))
    assert np.allclose(s.frequencies(4).values, w[:4], rtol=1e-3)
    s = si.Shell(s.patch.refine(elements=2), s.section)
    s.fix(["u0", "u1", "v0", "v1"], "z"), s.fix("u0v0"), s.fix("u0v1", "x"), s.add_foundation(k), s.add_edge_force("u1", (-1e5, 0, 0)), s.add_edge_force("u0", (1e5, 0, 0))
    load = min((D * q(i, j)**2 + k) / (i * np.pi / a)**2 for i in range(1, 9) for j in range(1, 4))
    assert np.isclose(s.buckling(1).values[0], load / 1e5, rtol=2e-3)


def test_tangential_bed():
    """A strip pulled along its bed, E h u'' = k_t u: u = F / (E h c) coth(c L) at the end, and no force along the normal."""
    t, L = 1e9, 1.2
    s, (p,) = bed(0., t)
    p.fix(["v0", "v1"], "y"), p.fix("u0", "x"), p.fix("u0", "z"), p.fix("u1", "z"), p.add_edge_force("u1", (1e4, 0, 0))
    r, c = s.static(), np.sqrt(t / E / H)
    assert np.isclose(s.displacement(r.d, (1, .5))[0, 0], 1e4 / (E * H * c) * np.tanh(c * L), rtol=1e-6)
    f = s.foundation_results(r.d)[0]
    assert np.abs(f["pressure"]).max() < 1e-9 * np.abs(f["shear"]).max() and np.isclose(f["force"][0] + r.reactions[::3].sum(), -1e3, rtol=1e-9)


def curved(L=.6, R=.8, h=.008, k=5e6, t=2e6, foll=False, q=2e4):
    """Part of a cylinder with a radius and length to be changed, a bed that differs from place to place along the normal and is even along the surface."""
    P = lambda R, L: cylinder(R, -.4, .4, 0, L, 2, 1, 1)
    p = P(R, L)
    d = [(P(R + 1e-3, L).P - P(R - 1e-3, L).P) / 2e-3, (P(R, L + 1e-3).P - P(R, L - 1e-3).P) / 2e-3]
    s = si.Shell(si.Patch(p.P, (p.p, p.q), (p.U, p.V), p.w, names=("R", "L"), dP=np.array(d), dw=np.zeros((2,) + p.w.shape)).refine(3, (4, 3)), si.isotropic(E, .3, h, 2700, h_name="h"))
    s.fix("v0")
    s.add_foundation(si.FunctionField(lambda x, k: k * (1 + x[:, 1] + 3 * x[:, 0]**2), k=k), si.Value(t, {"t": 1}))
    s.add_pressure(-1e4, follower=foll), s.hold_loads()
    s.add_edge_force("v1", (0, -2e6, 0)), s.add_pressure(-q)
    return s


def results(s, _):
    l = np.zeros(s.n)
    l[2::3] = np.arange(s.n // 3)
    r, b, f = s.static(), s.buckling(1), s.frequencies(1)
    path = s.nonlinear(initialInc=.1, final_load_factor=.1)
    v = s.frequencies(1, state=path)
    return [(l @ r.d, r.gradient(l)), (b.values[0], b.gradient(0)), (f.values[0], f.gradient(0)), (l @ path.d[-1], path.gradient(l)), (v.values[0], v.gradient(0))]


def test_gradients():
    """Static, buckling, vibration, paths and vibration of the loaded shell, by the shape and by the stiffnesses of a bed that varies."""
    p = dict(L=.6, R=.8, h=.008, k=5e6, t=2e6)
    a = results(curved(**p), False)
    for n, x in p.items():
        lo, hi = (results(curved(**{**p, n: x * (1 + c * 2e-4)}), False) for c in (-1, 1))
        for (_, g), u, v in zip(a, lo, hi):
            y = (v[0] - u[0]) / (4e-4 * x)
            assert abs(g.parameters[n] - y) < 2e-5 * max(abs(y), 1e-2 * abs(v[0] / x)), (n, g.parameters[n], y)
    s = curved(**p)
    u = np.random.default_rng(1).standard_normal((2, s.n))
    K = s.calc_KT(1e-3 * u[0])
    d = lambda e: (s.calc_fint(1e-3 * u[0] + e * u[1]) - s.calc_fint(1e-3 * u[0] - e * u[1])) / 2 / e
    assert np.abs(d(1e-7) - K @ u[1]).max() < 1e-6 * np.abs(K @ u[1]).max()
    w = lambda x: s.energy(x)
    assert np.isclose((w(1e-3 * u[0] + 1e-6 * u[1]) - w(1e-3 * u[0] - 1e-6 * u[1])) / 2e-6, s.calc_fint(1e-3 * u[0]) @ u[1], rtol=1e-6)


def test_paths_and_time():
    """A strip on a bed beyond its buckling load: critical points at that of linear buckling, whose waves are known; and in time the energy stays."""
    L, k, D = .5, 2e7, E * H**3 / 12
    s, (p,) = bed(k, L=L, n=12)
    p.fix("u0"), p.fix("u1", "yz"), p.fix(["v0", "v1"], "y")
    load = min(D * (n * np.pi / L)**2 + k / (n * np.pi / L)**2 for n in range(1, 6))
    p.add_edge_force("u1", (-load, 0, 0))
    assert np.isclose(s.buckling(1).values[0], 1, rtol=1e-3)
    point = s.nonlinear("arc_length_crisfield", initialInc=.3, maxInc=.3, final_load_factor=1.2, maxArcLength=1e30).critical_points(1)[0]
    assert point.kind == "branch" and np.isclose(point.load_factor, 1, rtol=5e-3)
    free, (q,) = bed(k, L=L, n=6)
    q.fix(["v0", "v1"], "y"), q.fix("u0", "x")
    up = np.zeros(free.n)
    up[2::3] = 1e-2 * H
    w = np.sqrt(k / (2700 * H))                                 # a rigid strip that bounces on its bed
    t = free.transient(np.linspace(0, np.pi / w, 3), start=up, loads=[], scheme="energy-momentum", step=np.pi / w / 60)
    assert np.allclose(t.d[-1][2::3], -1e-2 * H, rtol=1e-4) and np.allclose(t.d[1][2::3], 0, atol=1e-4 * H)


def test_flutter():
    """A uniform bed below Beck's column raises all squares of the frequencies by k / m and changes neither the critical force nor the mode: T. E. Smith and G. Herrmann, "Stability of a beam on an elastic foundation subjected to a follower force" (1972), abstract read. The gradient by k is zero."""
    def column(k):
        s = si.Shell(rect(1, .1, 3, 8, 1), si.isotropic(E, 0., H, 2700))
        s.clamp("u0")
        if k:
            s.add_foundation(si.Value(k, {"k": 1}))
        s.add_edge_force("u1", (-E * H**3 / 12, 0, 0), follower=True)
        return s.flutter()
    a, b = column(0), column(2e5)
    assert np.isclose(a.load_factor, 20.051, rtol=1e-3) and np.isclose(b.load_factor, a.load_factor, rtol=1e-4)
    assert np.isclose(b.frequency**2 - a.frequency**2, 2e5 / (2700 * H), rtol=1e-3) and abs(b.gradient().parameters["k"]) * 2e5 < 1e-3 * b.load_factor


def test_cad_and_copies():
    """Beds on trimmed faces, chosen by tags, with a hole that moves: gradients against models built again; copies and finer meshes keep the bed; refusals."""
    sc = pytest.importorskip("structcad")

    def panel(r=.08, k=2e6):
        m = sc.Model(r=r, k=k)
        skin = (m.rect(.6, .4) - m.disk(m["r"], (.25, .2, 0))).tag("skin")
        blade = m.line((0, .33, 0), (.6, .33, 0)).extrude((0, 0, .03)).tag("blade")
        s = si.Structure.from_shape(m.fragment([skin, blade]), si.isotropic(E, .3, .003, 2700), size=.08)
        s.add_foundation("skin", si.cad.value(m, m["k"]), 1e6)
        s.add_pressure("skin", 2e3), s.hold_loads()
        s.add_edge_force(lambda e: abs(e.midpoint[0] - .6) < 1e-9, (-1e4, 0, 0))
        s.fix(lambda e: abs(e.midpoint[0]) < 1e-9)
        return s
    s = panel()
    c, b = s.static(), s.buckling(1)
    g = c.compliance_gradient().parameters, b.gradient(0).parameters
    f = lambda **p: (lambda x: np.array([x.static().compliance, x.buckling(1).values[0]]))(panel(**p))
    for n, x, h in (("r", .08, 2e-4), ("k", 2e6, 2e3)):
        d = (f(**{n: x + h}) - f(**{n: x - h})) / 2 / h
        assert np.allclose([y[n] for y in g], d, rtol=1e-3), (n, g, d)
    r = s.foundation_results(c.d)
    assert np.isclose(sum(y["area"].sum() for y in r), .6 * .4 - np.pi * .08**2, rtol=1e-6)
    t = s.refined("holes", distance=.02)
    assert np.isclose(t.static().compliance, c.compliance, rtol=1e-2) and len(t._all_beds()) == len(s._all_beds()) and s.without_loads()._bedded
    assert np.isclose(s.imperfect(lambda x: 0 * x[:, 0], 1.).static().compliance, c.compliance, rtol=1e-9)
    p = bed()[1][0]
    for bad in (-1., np.inf, 0., lambda x: x[:, 0] - .5):
        with pytest.raises(ValueError, match="foundation"):
            p.add_foundation(bad)
    with pytest.raises(ValueError, match="direct form"):
        si.gradients.dfint_dp(p, (p.patch.P, None), np.zeros(p.n))

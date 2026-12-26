"""Stability under loads that turn with the shell: their derivatives, columns against the equation of the beam (verification/follower_columns.py), and gradients of the critical load."""
import numpy as np
import pytest
from shapes import rect, roof, si
from structiga import gradients as gr
from test_gradients import direction

BECK, LEIPHOLZ = (20.050954, 11.015558), (40.053737, 11.030217)
DAMPED = {(0, 1e-4): (10.938852, 5.398614), (0, 1e-2): (10.966112, 5.399709), (.1, 1e-3): (17.550108, 7.80999), (.1, 0): (20.051482, 11.0154)}


@pytest.mark.parametrize("theory", ["thin", "shear"])
@pytest.mark.parametrize("kind", ["edge", "surface"])
def test_turning_forces(kind, theory):
    """Forces that turn with the shell: size kept, turned by rigid motions, and the load stiffness and the derivatives for points and weights against differences."""
    r, X = np.random.default_rng(1), roof(2, .6, 3, 3, 3, 3)
    dP, dw = direction(X, .2)

    def make(t=0.):
        s = si.Shell(X.moved(X.P + t * dP, X.w + t * dw), si.isotropic(1e3, .3, .05), theory=theory)
        s.add_edge_force("u1", (1, 2, .5), True) if kind == "edge" else s.add_surface_force((1, 2, .5), True)
        return s
    s = make()
    d, a, b = (.1 * r.standard_normal(s.n) for _ in range(3))
    slope = lambda f, h=1e-5: (f(h) - f(-h)) / 2 / h
    K = s.calc_KL(d) @ b
    assert np.abs(slope(lambda h: s.calc_fext(d + h * b)) - K).max() < 1e-8 * np.abs(K).max()
    along = lambda g: np.sum(g.P * dP) + np.sum(g.w * dw)
    assert np.isclose(along(gr.d_fext(s, a, d)), slope(lambda h: make(h).calc_fext(d) @ a), rtol=1e-6, atol=1e-9)
    assert np.isclose(along(gr.d_KL(s, d, a, b)), slope(lambda h: a @ make(h).calc_KL(d) @ b), rtol=1e-6, atol=1e-9)
    Q, P, e = np.linalg.qr(r.standard_normal((3, 3)))[0], X.P.reshape(-1, 3), np.zeros(s.n)
    Q *= np.linalg.det(Q)
    e[:P.size] = (P @ Q.T - P).ravel()
    f, g = (s.calc_fext(x)[:P.size].reshape(-1, 3) for x in (0 * e, e))
    assert np.abs(g - f @ Q.T).max() < 1e-13 * np.abs(f).max()
    # the resultant of a constant force without displacements is that of the force of constant direction
    s._loads[:] = [("edge" if kind == "edge" else "surface", *s._loads[0][1:])]
    assert np.allclose(f, s.calc_fext()[:P.size].reshape(-1, 3), atol=1e-13 * np.abs(f).max())


def column(kind="beck", p=4, n=8, theory="thin", h=.01):
    """Strip of the length 1 with EI = 1 and the mass 1 per length."""
    s = si.Shell(rect(1, .1, p, n, 1), si.isotropic(12 / h**3, 0., h, 1 / h), theory=theory)
    s.clamp("u0")
    s.add_edge_force("u1", (-1, 0, 0), True) if kind == "beck" else s.add_surface_force((-1, 0, 0), True)
    return s


@pytest.mark.parametrize("kind, exact", [("beck", BECK), ("leipholz", LEIPHOLZ)])
def test_columns(kind, exact):
    """Beck 20.05 EI / L^2 and Leipholz 40.05 EI / L^3 with the frequencies; the thin theory converges to the beam."""
    e = []
    for n in (8, 16):
        f = column(kind, n=n).flutter()
        assert f.kind == "flutter"
        e.append(abs(f.load_factor / exact[0] - 1))
    assert e[1] < 5e-6 and e[1] < e[0] / 10 and np.isclose(f.frequency, exact[1], rtol=2e-5)
    # transverse shear and rotary inertia, h / L = 1 / 100, take off a little
    assert -1.5e-3 < column(kind, theory="shear").flutter().load_factor / exact[0] - 1 < 0
    assert np.all(np.abs(f.exponents(.99 * f.load_factor, 3).real) < 1e-6) and np.isclose(f.exponents(1.01 * f.load_factor, 3).real.max(), 1, atol=.1)


@pytest.mark.parametrize("damping", DAMPED)
def test_damped_column(damping):
    """Damping by the stiffness halves Beck's load, however small it is; damping by the mass does not."""
    f, (load, omega) = column().flutter(damping), DAMPED[damping]
    assert np.isclose(f.load_factor, load, rtol=1e-4) and np.isclose(f.frequency, omega, rtol=1e-4)
    s = f.exponents(f.load_factor, 5)
    assert np.isclose(s[np.abs(s.real).argmin()], 1j * f.frequency, rtol=1e-6)


def test_conservative_loads():
    """With a force of constant direction it is the buckling load, with or without damping, and a load that pulls is never critical."""
    s = si.Shell(rect(1, .1, 4, 8, 1), si.isotropic(12e6, 0., .01, 100.))
    s.clamp("u0"), s.add_edge_force("u1", (-1, 0, 0))
    for damping in (0, 0), (.1, .01):
        f = s.flutter(damping)
        assert f.kind == "divergence" and f.frequency == 0 and np.isclose(f.load_factor, s.buckling(1).values[0], rtol=1e-9) and np.isclose(f.load_factor, np.pi**2 / 4, rtol=1e-4)
        for q in 1 + 1e-13 * np.random.default_rng(1).normal(size=(12, 2)):       # whatever the last digits: near the limit the exponents of all modes differ only by rounding
            v = si.Shell(rect(q[0], .1, 4, 8, 1), si.isotropic(12e6 * q[1], 0., .01, 100.))
            v.clamp("u0"), v.add_edge_force("u1", (-1, 0, 0))
            v = v.flutter(damping)
            assert v.kind == "divergence" and np.isclose(v.load_factor, f.load_factor, rtol=1e-9)
    g, b = f.gradient(), s.buckling(1).gradient()
    assert np.allclose(g.P, b.P, atol=1e-6 * np.abs(b.P).max())
    s._loads.clear(), s.add_edge_force("u1", (1, 0, 0))
    with pytest.raises(ValueError, match="stable up to the load factor 50"):
        s.flutter(most=50)


BASE = roof(4, .12, .3, 3, 5, 2)
DP, DW = direction(BASE, .03)
ANGLE, DA = np.array([10., 40., -20.]), np.array([5., -12., 9.])


def blade(x=(0, 0, 0), theory="thin", steady=False):
    """Slightly curved cantilever with a steered laminate without symmetry under a force that turns with its end; x: geometry, control values of the angle, thickness."""
    ply = dict(E1=140e3, E2=10e3, nu12=.3, G12=5e3, G13=5e3, G23=3e3, rho=1.6e-3)
    turn = si.SplineField("angle", ANGLE + x[1] * DA)
    s = si.Shell(BASE.moved(BASE.P + x[0] * DP, BASE.w + x[0] * DW), si.Laminate([si.Ply(si.Value(.004 + .001 * x[2], {"t": 1.}), angle=turn, **ply), si.Ply(.003, angle=75., **ply), si.Ply(.004, angle=-turn, **ply)], (1, .2, .1)), theory=theory)
    s.clamp("u0"), s.add_edge_force("u1", (-1., 0, .3), not steady)
    return s


@pytest.mark.parametrize("theory, damping, steady", [("thin", (0, 0), False), ("shear", (0, 0), False), ("thin", (.3, 2e-3), False), ("shear", (0, 1e-3), False), ("thin", (0, 1e-3), True)])
def test_gradients(theory, damping, steady):
    """Critical load for the geometry, the control values of the angle and a thickness, against models built again."""
    f = lambda x: blade(x, theory, steady).flutter(damping, modes=12)       # those of the search only: the load is that of the whole model
    r = f((0, 0, 0))
    assert r.kind == ("divergence" if steady else "flutter")
    assert np.isclose(blade((0, 0, 0), theory, steady).flutter(damping).load_factor, r.load_factor, rtol=1e-9)
    g = r.gradient()
    for i, x in enumerate((np.sum(g.P * DP) + np.sum(g.w * DW), np.sum(g.fields["angle"].ravel() * DA), .001 * g.parameters["t"])):
        e = [(f(h * np.eye(3)[i]).load_factor - f(-h * np.eye(3)[i]).load_factor) / 2 / h for h in (2e-3, 1e-3)]
        assert np.isclose((4 * e[1] - e[0]) / 3, x, rtol=1e-5), (i, x, e)


def test_structure():
    """A stiffened tongue pushed along itself: a parameter that moves the blade and the cut of the end."""
    sc = pytest.importorskip("structcad")

    def make(**p):
        m = sc.Model(**{**dict(y=.031, r=.013), **p})
        skin = (m.rect(.3, .08) - m.disk((.2, .055, 0), m["r"])).tag("skin")
        web = m.line((0, m["y"], 0), (.3, m["y"], 0)).extrude((0, 0, .006)).tag("web")
        s = si.Structure.from_shape(m.fragment([skin, web]), {"skin": si.isotropic(70e9, .3, .001, 2700.), "web": si.isotropic(70e9, .3, .002, 2700.)}, elements=dict(skin=(7, 3), web=(7, 1)))
        at = lambda x: (lambda e: abs(e.midpoint[0] - x) < 1e-9)
        s.clamp(at(0.)), s.add_edge_force(at(.3), (-1e3, 0, 0), follower=True)
        return s
    r = make().flutter()
    g = r.gradient().parameters
    for n, x in ("y", .031), ("r", .013):
        e = [(make(**{n: x + h}).flutter().load_factor - make(**{n: x - h}).flutter().load_factor) / 2 / h for h in (4e-6, 2e-6)]
        assert min(abs(np.array(e) / g[n] - 1)) < 1e-4, (n, r.kind, g[n], e)


def test_refusals():
    s = column()
    for f, words in [(lambda: s.flutter((-1, 0)), "not negative"), (lambda: s.flutter(most=-1), "must be positive"), (lambda: s.add_edge_force("u1", (0, 0, 0), True), "must not be zero"),
                     (lambda: s.buckling(4), "flutter"), (lambda: s.frequencies(2, state=s.static()), "not conservative")]:
        with pytest.raises(ValueError, match=words):
            f()
    q = si.Shell(rect(1, 1, 3, 2, 2), si.isotropic(1e3, .3, .01))
    q.clamp("u0"), q.add_edge_force("u1", (-1, 0, 0), True)
    with pytest.raises(ValueError, match="no mass"):
        q.flutter()

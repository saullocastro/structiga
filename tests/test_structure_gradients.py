"""Gradients of the results of structures with respect to design parameters, against analyses of changed models."""
import numpy as np
import pytest
from shapes import flat, rect, roof, si
from structiga import gradients as gr
from test_linear import E, NU, RHO, lam_section
from test_nonlinear import fd

VALUES = dict(height=.05, position=.4, skin=.004, blade=.003)
A_, B_ = .6, 1.0


def stiffened(p=3, **change):
    """Plate A_ x B_ of two skins that meet at a blade; the blade can move, and both thicknesses are parameters."""
    v = {**VALUES, **change}
    c, k = v["position"], dict(names=["position"])
    y = lambda s: [[(0, s[0], 0), (0, s[1], 0)]] * 2                               # velocity of the four corners along y
    S = [flat((0, 0, 0), (A_, 0, 0), (0, c, 0), p, 4, 3, dP=[y((0, 1))], **k), flat((0, c, 0), (A_, 0, 0), (0, B_ - c, 0), p, 5, 4, dP=[y((1, 0))], **k),
         flat((0, c, 0), (A_, 0, 0), (0, 0, v["height"]), p, 6, 2, dP=[y((1, 1)), [[(0, 0, 0), (0, 0, 1)]] * 2], names=["position", "height"])]
    t = si.Structure([si.Shell(q, si.isotropic(E, NU, v["blade" if i == 2 else "skin"], RHO, h_name="blade" if i == 2 else "skin")) for i, q in enumerate(S)])
    for i, q in enumerate(t.shells):
        q.clamp("u0")
        q.fix("u1", "yz")
        if i < 2:
            q.fix("v0" if i == 0 else "v1", "z")
    return t


def compare(cases, make, names, steps, rtol=1e-4):
    base, models = make(), {}

    def at(n, x):                                               # each changed model serves all results
        if (n, x) not in models:
            models[n, x] = make(**{n: x})
        return models[n, x]
    for g, f in cases:
        g = g(base)
        assert np.isclose(g.value, f(base), rtol=1e-8)
        assert set(g.parameters) == set(names)
        for n in names:
            h = steps[n]
            d = fd(lambda e: f(at(n, VALUES[n] + e)), h)
            assert np.isclose(g.parameters[n], d, rtol=rtol, atol=1e-7 * abs(g.value) / VALUES[n]), n


def test_linear_results():
    def make(**k):
        t = stiffened(**k)
        for s in t.shells:
            s.add_edge_force("u1", (-1e4, 0, 0))
            s.add_gravity((0, 0, -9.81))
        t.shells[0].add_pressure(200.0)
        return t
    uv, x, states = (.7, .5), (0, .2, 1), {}

    def state(t):                                               # one solution for all results of a model
        if t not in states:
            states[t] = t.static()
        return states[t]
    compare([(lambda t: state(t).compliance_gradient(), lambda t: state(t).compliance),
             (lambda t: state(t).displacement_gradient(uv, x, shell=1), lambda t: t.displacement(state(t).d, uv, 1)[0] @ x),
             (lambda t: t.frequencies(3).gradient(0), lambda t: t.frequencies(3).values[0]),
             (lambda t: t.frequencies(3, rotary=True).gradient(1), lambda t: t.frequencies(3, rotary=True).values[1]),
             (lambda t: t.buckling(3).gradient(0), lambda t: t.buckling(3).values[0]),
             (gr.d_mass, lambda t: t.mass())], make, VALUES, dict(height=1e-3, position=4e-3, skin=4e-5, blade=3e-5))


def test_nonlinear_state():
    def make(**k):
        t = stiffened(**k)
        for s in t.shells[:2]:
            s.add_pressure(2e4, follower=True)
        t.shells[2].add_edge_force("v1", (0, 300.0, 0))
        return t
    solve = lambda t: t.nonlinear(initialInc=.5, maxInc=.5)
    uv, x = (.5, .3), (0, .2, 1)
    t = make()
    r = solve(t)
    assert abs(t.displacement(t.static().d, uv)[0] @ x / (t.displacement(r.d[-1], uv)[0] @ x) - 1) > 5e-2
    compare([(lambda t: solve(t).displacement_gradient(uv, x), lambda t: t.displacement(solve(t).d[-1], uv)[0] @ x)], make, VALUES, dict(height=1e-3, position=4e-3, skin=4e-5, blade=3e-5), 1e-3)


@pytest.mark.parametrize("conservative", [True, False])
def test_buckling_with_follower_loads(conservative):
    """Curved panel under a pressure that follows. With a free edge the load stiffness is not symmetric and the left modes enter."""
    p = roof(2, .5, 1.5, 3, 5, 4)
    r = np.random.default_rng(5)
    dP, dw = .002 * r.standard_normal(p.P.shape), .002 * r.standard_normal(p.w.shape)

    def make(e=0.0):
        s = si.Shell(p.moved(p.P + e * dP, p.w + e * dw), si.isotropic(E, NU, .01, RHO), None if not conservative else (9, 9))
        for k in ("u0", "u1", "v0", "v1") if conservative else ("u0", "u1"):
            s.fix(k)
        s.add_pressure(-1e4, follower=True)
        return s
    b = make().buckling(3)
    assert (b._left is None) == conservative
    dead = make()
    dead._loads = [("pressure",) + l[1:] for l in dead._loads]
    assert abs(dead.buckling(3).values[0] / b.values[0] - 1) > 1e-3                 # the load stiffness matters
    for i in (0, 1):
        g = b.gradient(i)
        for h in (3e-2, 1e-2):
            assert np.isclose(np.sum(g.P * dP) + np.sum(g.w * dw), fd(lambda e: make(e).buckling(3).values[i], h), rtol=1e-4)


def test_thickness_laws():
    """Frequencies of a plate go with the thickness and the buckling load with its third power; for a laminate the derivatives with respect to A, B, D satisfy Euler's theorem."""
    h = .01
    s = si.Shell(rect(1, .7, 3, 6, 5), si.isotropic(E, NU, h, RHO, h_name="h"))
    s.clamp("u0")
    s.fix("u1", "yz")
    s.add_edge_force("u1", (-1.0, 0, 0))
    f, b = s.frequencies(2).gradient(0), s.buckling(2).gradient(0)
    assert np.isclose(f.parameters["h"], f.value / h, rtol=1e-9) and np.isclose(b.parameters["h"], 3 * b.value / h, rtol=1e-3)
    sec = lam_section(16., angle=20)
    s = si.Shell(rect(1, .7, 3, 6, 5), sec)
    s.clamp("u0")
    s.add_pressure(100.0)
    c = s.static().compliance_gradient()
    C = sec.C
    assert np.isclose(np.sum(c.A * C[:3, :3]) + np.sum(c.B * C[:3, 3:]) + np.sum(c.D * C[3:, 3:]), -c.value, rtol=1e-9)      # compliance ~ 1 / C
    w = s.frequencies(2).gradient(0)
    assert np.isclose(np.sum(w.A * C[:3, :3]) + np.sum(w.B * C[:3, 3:]) + np.sum(w.D * C[3:, 3:]), w.value / 2, rtol=1e-9) and np.isclose(w.mass @ sec.mass, -w.value / 2, rtol=1e-9)


def test_scaling_laws():
    """A structure enlarged s times with thicknesses that grow as well has frequencies divided by s: control points and thicknesses together."""
    t = stiffened()
    f = t.frequencies(3).gradient(0)
    X = np.concatenate([s.patch.P.reshape(-1, 3) for s in t.shells])
    v = np.sum(f.P * X) + f.parameters["skin"] * VALUES["skin"] + f.parameters["blade"] * VALUES["blade"]
    assert np.isclose(v, -f.value, rtol=1e-8)

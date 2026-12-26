"""Public results that no other test looked at: loads along curves, the gradient of a reserve factor, and the fourth derivative of the energy."""
import numpy as np
import pytest

from shapes import si
from structiga import gradients as gr
from structiga import strength as st


def curved(theory="thin", h=.004, w=0.):
    """A shallow curved patch in general position, with an unsymmetric laminate."""
    x, y = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, .6, 4), indexing="ij")
    P = np.stack([x, y + .1 * x**2, .15 * x * (1 - x) + .1 * y**2 + w * x * y], 2)
    ply = lambda a, n=None: si.Ply(h / 2, 140e9, 10e9, .3, 5e9, 5e9, 3e9, angle=a, h_name=n, strengths=dict(Xt=1500e6, Xc=1200e6, Yt=50e6, Yc=200e6, S12=70e6))
    return si.Shell(si.Patch(P, 3).refine(elements=(4, 3)), si.Laminate([ply(20., "h"), ply(-50.)], direction=(1, .1, 0)), theory=theory)


def line(shell, a, b, n=5, m=6):
    """Points of the curve from (u, v) = a to b, straight in the parameters, in m parts that keep away from knot lines only by the number of points."""
    x, w = np.polynomial.legendre.leggauss(n)
    t = np.concatenate([(k + (1 + x) / 2) / m for k in range(m)])
    a, b = np.array(a, float), np.array(b, float)
    return si.Curve(0, a + t[:, None] * (b - a), np.tile(b - a, (len(t), 1)), np.tile(w / 2 / m, m))


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_loads_along_curves(theory):
    """On an edge the forces and moments along a curve are those of the edge; along any curve, their work in a rigid motion is that of the force F L, and of the moment M times the turn about the chord."""
    s = curved(theory)
    d = 1e-3 * np.random.default_rng(0).normal(size=s.n)         # the two rules differ by the points only: 1e-14 for constant forces, 1e-7 for forces that turn with this state
    for follower in (False, True):
        a, b = si.Structure([curved(theory)]), si.Structure([curved(theory)])
        a.shells[0].add_edge_force("u1", (3., -2., 5.), follower=follower)
        b.add_curve_force(line(s, (1, 0), (1, 1), 8, 3), (3., -2., 5.), follower=follower)
        assert np.linalg.norm(a.calc_fext(d) - b.calc_fext(d)) < 1e-5 * np.linalg.norm(a.calc_fext(d)), follower
    a, b = si.Structure([curved(theory)]), si.Structure([curved(theory)])
    a.shells[0].add_edge_moment("u1", 7.), b.add_curve_moment(line(s, (1, 0), (1, 1), 8, 3), 7.)
    assert np.linalg.norm(a.calc_fext(d) - b.calc_fext(d)) < 1e-5 * np.linalg.norm(a.calc_fext(d))
    c, X = line(s, (.1, .9), (.8, .2)), s.patch.P.reshape(-1, 3)
    R = s.patch.functions(c.uv)
    T = R[1] @ X * c.tangents[:, :1] + R[2] @ X * c.tangents[:, 1:]
    L, chord = c.weights @ np.linalg.norm(T, axis=1), c.weights @ T
    q, m = si.Structure([curved(theory)]), si.Structure([curved(theory)])
    q.add_curve_force(c, (3., -2., 5.)), m.add_curve_moment(c, 7.)
    f = q.calc_fext()[:X.size].reshape(-1, 3)
    assert np.allclose(f.sum(0), np.array([3., -2., 5.]) * L, rtol=1e-12)
    f = m.calc_fext()[:X.size].reshape(-1, 3)
    assert np.abs(f.sum(0)).max() < 1e-10 * np.abs(f).sum() and np.allclose(np.cross(X, f).sum(0), 7. * chord, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_gradient_of_the_reserve_factor(theory):
    def result(**k):
        s = curved(theory, **k)
        s.clamp("u0"), s.add_edge_force("u1", (0, 40., 30.))
        return s.static().strength(st.tsai_wu())
    r = result()
    g = r.reserve_gradient()
    assert np.isclose(g.value, 1 / r.bound) and g.value <= r.reserve_factor * (1 + 1e-9)
    X = curved().patch
    fd = lambda f, t: (8 * (f(t) - f(-t)) - f(2 * t) + f(-2 * t)) / 12 / t
    assert np.isclose(fd(lambda t: 1 / result(w=t).bound, 1e-3), np.sum(g.P[..., 2] * curved(w=1.).patch.P[..., 2] - g.P[..., 2] * X.P[..., 2]), rtol=1e-5)
    # both plies have half of h, and only the first one is named
    assert np.isclose(fd(lambda t: 1 / _first_ply(theory, t), 2e-6), g.parameters["h"], rtol=1e-5)


def _first_ply(theory, t):
    s = curved(theory)
    p = [q._loose() for q in s.section.plies]
    p[0].h += t
    s = si.Shell(s.patch, si.Laminate(p, direction=(1, .1, 0)), theory=theory)
    s.clamp("u0"), s.add_edge_force("u1", (0, 40., 30.))
    return s.static().strength(st.tsai_wu()).bound


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_fourth_derivative_of_the_energy(theory):
    """The change of the tangent stiffness along a vector, and its derivatives with respect to the displacements and the shape."""
    rng = np.random.default_rng(1)
    s = curved(theory)
    d, a, b, c, v = (k * rng.normal(size=s.n) for k in (3e-3, 1, 1, 1, 1))
    g = gr.d_KT_along(s, d, a, b, c)
    fd = lambda f, t: (8 * (f(t) - f(-t)) - f(2 * t) + f(-2 * t)) / 12 / t
    assert np.isclose(fd(lambda t: a @ (s.calc_KT(d + t * c) @ b), 1e-4), g.value, rtol=1e-7)
    assert np.isclose(fd(lambda t: gr.d_KT_along(s, d + t * v, a, b, c).value, 1e-4), g.d @ v, rtol=1e-6)
    dP = curved(w=1.).patch.P - s.patch.P
    assert np.isclose(fd(lambda t: gr.d_KT_along(curved(theory, w=t), d, a, b, c).value, 1e-3), np.sum(g.P * dP), rtol=1e-6)

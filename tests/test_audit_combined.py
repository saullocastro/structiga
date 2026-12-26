"""Combinations and functions that had no check of their own before the audit of the first release."""
import numpy as np
import pytest
from shapes import annulus, flat, rect, si
from structiga import postbuckling as pb

E, NU, H = 70e9, .3, .004


def test_charts():
    """Derivatives of the coordinates against central differences with several steps, for oblique axes that are not of unit length and for points all around a cylinder."""
    r = np.random.default_rng(4)
    X = r.uniform(-1, 1, (60, 3))
    for c in (si.PlaneChart((.1, .2, .3), (1., .3, 0), (-.2, 2., .5)), si.CylinderChart((.1, -.2, .3), (.2, 1., .4), (.1, .1, 1.))):
        D, V = c.derivative(X), r.normal(size=X.shape)
        e = []
        for h in (1e-4, 1e-5, 1e-6):
            d = c(X + h * V) - c(X - h * V)
            if isinstance(c, si.CylinderChart):
                d[:, 0] = (d[:, 0] + np.pi) % (2 * np.pi) - np.pi
            e.append(np.abs(d / 2 / h - np.einsum("mij,mj->mi", D, V)).max(1))
        assert np.median(e, axis=1)[1] < 1e-8 and np.min(e, axis=0).max() < 1e-6
    # angle and length along the axis of a point that was turned and moved
    c = si.CylinderChart((0, 0, 0), (0, 1, 0), (0, 0, 1))
    a = np.array([.3, 2., 4., 6.])
    assert np.allclose(c(np.stack([2 * np.sin(a), a, 2 * np.cos(a)], 1)), np.stack([a, a], 1))


def test_as_tensor():
    """The tensor product patch of a locally refined rational patch has the same places and derivatives."""
    P = si.Shell(annulus(6, 10, 3, 5, 3), si.isotropic(E, NU, H)).refined((6., 0, 0), distance=1.5, levels=2).patch
    T = P.as_tensor()
    uv = np.random.default_rng(2).uniform(0, 1, (300, 2)) * [P.U[-1], P.V[-1]]
    assert isinstance(P, si.LocalPatch) and not isinstance(T, si.LocalPatch) and T.n > P.n
    for a, b in zip(P.functions(uv), T.functions(uv)):
        a, b = a @ P.P.reshape(-1, 3), b @ T.P.reshape(-1, 3)
        assert np.abs(a - b).max() < 1e-10 * 10                      # the outer radius


def test_from_spline():
    """The patch of a face of a cylinder has its places, and moves with the parameters of the model as the face built again does."""
    sc = pytest.importorskip("structcad")

    def face(R=.5, L=.8):
        m = sc.Model(R=R, L=L)
        return m.arc(m["R"], .2, 1.4, (0, 0, 0), normal=(0, -1, 0), xdir=(1, 0, 0)).extrude((0, m["L"], 0)).faces[0].spline()
    P, uv = si.Patch.from_spline(face()), np.random.default_rng(3).uniform(0, 1, (50, 2))
    X = P.evaluate(uv * [P.U[-1], P.V[-1]])
    assert np.allclose(np.hypot(X[:, 0], X[:, 2]), .5, rtol=1e-14) and np.ptp(X[:, 1]) > .7
    r = np.random.default_rng(5)
    G, g = r.normal(size=P.P.shape), r.normal(size=P.w.shape)
    d = dict(zip(P.names, P.chain(G, g)))
    for k, x in (("R", .5), ("L", .8)):
        f = lambda y: (lambda q: np.sum(G * q.P) + np.sum(g * q.w))(si.Patch.from_spline(face(**{k: y})))
        assert np.isclose((f(x + 1e-5) - f(x - 1e-5)) / 2e-5, d[k], rtol=1e-8)


def test_energy_momentum_refuses_contact():
    s = si.Shell(rect(1, .1, 3, 6, 1), si.isotropic(E, NU, H, 2700.))
    s.clamp("u0"), s.add_surface_force((0, 0, -10.)), s.add_contact(si.contact.Plane((0, 0, -.01), (0, 0, 1)))
    with pytest.raises(ValueError, match="contact is only possible with the generalized-alpha scheme"):
        s.transient([0, 1e-3], step=1e-3, scheme="energy-momentum")


def test_flutter_of_a_hot_clamped_panel():
    """Heat that presses along the flow only, in a clamped plate, against Galerkin's method with the compression 10 D / a^2, and against the cold plate."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verification"))
    from panel_flutter import flutter
    h = 1e-3
    D = E * h**3 / 12
    s = si.Shell(rect(1, 1, 4, 8, 8), si.Laminate([si.Ply(h, E, E, 0., E / 2, E / 2, E / 2, alpha1=1e-5, alpha2=0., rho=2700.)]))
    for e in ("u0", "u1", "v0", "v1"):
        s.clamp(e)
    f = s.without_loads()
    f.add_flow((1, 0, 0), D)
    s.add_temperature(10 * D / (E * h * 1e-5))
    r, exact, cold = s.panel_flutter(f, state=s.static()), flutter("C", pull=-10.), flutter("C")
    assert np.isclose(r.load_factor, exact[0], rtol=1e-3) and np.isclose(r.frequency * np.sqrt(2700 * h / D), exact[1], rtol=1e-3) and exact[0] < .97 * cold[0]


def test_random_vibration_over_a_joint():
    """Root mean square of a displacement of a plate in two parts whose meshes do not fit, against the plate in one piece."""
    from structiga.dynamics import Point

    def make(parts):
        q = [si.Shell(flat((x, 0, 0), (a, 0, 0), (0, .7, 0), 4, n, m), si.isotropic(E, NU, H, 2700.)) for x, a, n, m in parts]
        for k, s in enumerate(q):
            for e in ("v0", "v1", *(["u0"] if k == 0 else []), *(["u1"] if k == len(q) - 1 else [])):
                s.fix(e)
            s.add_pressure(1.)
        return si.Structure(q)
    one, two = make([(0., 1., 8, 6)]), make([(0., .4, 4, 6), (.4, .6, 5, 7)])
    rms = []
    for s, p in ((one, dict(shell=0, uv=(.7, .5))), (two, dict(shell=1, uv=(.5, .5)))):
        r = s.random(lambda w: 1., band=(0, 2000.), structural=.05, modes=12)
        rms.append(r.value(Point(p["uv"], (0, 0, 1), shell=p["shell"])))
    assert np.isclose(rms[1], rms[0], rtol=1e-4)


def test_koiter_with_rigid_arms():
    """Hinged strip whose middle part has its reference surface at the distance e from the middle surface, joined by rigid arms: the same body as the strip in one piece, so the same load and b,
    but for one term. The strains are linear over the thickness and leave out (z w'')^2 / 2, so the force at the distance e from the reference surface misses N (e w'')^2 / 2: with w = sin(pi x) over the middle part (pi e)^2 (0.4 + sin(0.4 pi) / pi) of the load."""
    e, law = .003, lambda o=0.: si.isotropic(E, 0., H, 2700., offset=o)

    def make(arms, fine=1, e=e):
        if not arms:
            q = [si.Shell(rect(1, .1, 4, 18 * fine, 1), law())]
        else:
            q = [si.Shell(flat((x, 0, z), (a, 0, 0), (0, .1, 0), 4, n * fine, 1), law(-z)) for x, a, z, n in ((0., .3, 0., 6), (.3, .4, e, 8), (.7, .3, 0., 6))]
        s = si.Structure(q, joints="none")
        x, w = np.polynomial.legendre.leggauss(6)
        t, w, o = (1 + x) / 2, w / 2, np.ones(6)
        for k in range(2 * arms):
            s.add_joint(si.Joint([k, k + 1], [np.c_[o * q[k].patch.U[-1], t * q[k].patch.V[-1]], np.c_[0 * o, t * q[k + 1].patch.V[-1]]], [np.c_[0 * o, o]] * 2, w, arms=(0., -e) if k == 0 else (-e, 0.)))
        q[0].fix("u0", "xz"), q[-1].fix("u1", "z"), q[-1].add_edge_force("u1", (-1., 0, 0))
        for i in q:
            i.fix(np.arange(i.patch.n), "y")
        return s
    one, two = make(0), make(1)
    a, b = pb.Koiter(one, 1, 1.), pb.Koiter(two, 1, 1.)
    assert np.isclose(two.buckling(1).values[0] / one.buckling(1).values[0] - 1, (np.pi * e)**2 * (.4 + np.sin(.4 * np.pi) / np.pi), rtol=2e-2)
    assert np.isclose(a.b, np.pi**2 / 8, rtol=1e-3) and np.isclose(b.b, a.b, rtol=5e-3)


@pytest.mark.parametrize("p, angle", [(2, 0.), (3, np.pi / 2)])
def test_order_of_the_shells(p, angle):
    """Of two sides that are equally stiff the one with the larger elements gives the forces of the joint, whichever comes first. The order used to decide, and changed results by up to 3e-3 on coarse meshes."""
    def make(turn):
        q = [si.Shell(flat((0, 0, 0), (.4, 0, 0), (0, 1, 0), p, 2, 3), si.isotropic(E, NU, .01, 2700.)), si.Shell(flat((.4, 0, 0), (.5 * np.cos(angle), 0, .5 * np.sin(angle)), (0, 1, 0), p, 4, 6), si.isotropic(E, NU, .01, 2700.))]
        for s in q:
            s.fix("v0", "xz"), s.fix("v1", "xz"), s.add_pressure(1e3)
        q[0].fix("u0"), q[1].fix("u1", "z")
        s = si.Structure(q[::-1] if turn else q)
        return np.array([s.static().compliance, *s.frequencies(2).values])
    assert np.allclose(make(True), make(False), rtol=1e-8)

"""Shells closed at a side of the patch that is one point, with transverse shear."""
import numpy as np
import pytest
from scipy.special import iv, ivp

from shapes import disc, si

E, NU, Q0 = 70e9, .3, 1.


def closed(h, shear):
    """Clamped plate of radius 1 under the load x: w / cos, psi_r / cos and psi_t / sin at r for the slopes psi of the director.

    psi = grad F + curl C, w = F - D/S lap F, D lap lap F = q, (1 - nu)/2 D lap C = S C; F = cos (r^5/192 D + A r^3 + B r), C = sin c I1(k r)."""
    D = E * h**3 / 12 / (1 - NU**2)
    k = np.sqrt(2 * shear / D / (1 - NU))
    M = lambda r: np.array([[r**3 - 8 * r * D / shear, r, 0], [3 * r**2, 1, iv(1, k * r) / r / iv(1, k)], [-r**2, -1, -k * ivp(1, k * r) / iv(1, k)]])
    b = lambda r: np.array([r**5 / 192 - r**3 * D / shear / 8, 5 * r**4 / 192, -r**4 / 192]) / D
    x = np.linalg.solve(M(1.), -b(1.))
    return lambda r: M(r) @ x + b(r)


@pytest.mark.parametrize("p,n,most", [(2, 16, 5e-3), (3, 8, 3e-5), (4, 8, 1e-6)])
def test_plate_with_shear_at_the_pole(p, n, most):
    """The load x gives a transverse shear force that is not zero at the pole and has one direction there, although it lies on a whole side of the patch."""
    h = .2
    s = si.Shell(disc(p, n), si.isotropic(E, NU, h), theory="shear")
    s.pole("u0"), s.clamp("u1"), s.symmetry("v0"), s.fix("v1", "yz"), s.fix_shear("v1", "u")
    uv, w = s.points
    R, X = s.patch.functions(uv), s.patch.P.reshape(-1, 3)
    f = np.zeros(s.n)
    f[2:len(X) * 3:3] = R[0].T @ (w * np.linalg.norm(np.cross(R[1] @ X, R[2] @ X), axis=1) * (R[0] @ X)[:, 0])
    s.add_load_vector(f)
    d, S = s.static().d, s.section.shear[0, 0]
    exact, x = closed(h, S), s.patch.evaluate((.5, .5))[0]
    r = np.hypot(*x[:2])
    assert np.isclose(s.displacement(d, (.5, .5))[0, 2], exact(r)[0] * x[0] / r, rtol=most)
    if p > 2:
        at = np.array([[1e-4, .1], [1e-4, .5], [1e-4, .9]])
        e, axes = s.strains(d, at, True)
        force = np.einsum("mi,mij->mj", e[:, 6:] * S, axes[:, :2])
        true = S * (exact(1e-4)[0] / 1e-4 - exact(1e-4)[1])
        assert np.allclose(force, [true, 0, 0], atol=2e-3 * abs(true))


TURN = np.array([.2, -.3])


def dome(P, w, U, V, theory="shear", load=1.):
    s = si.Shell(si.Patch(P, 3, (U, V), w), si.isotropic(E, NU, .05, 2700.), theory=theory)
    s.pole("u0"), s.clamp("u1", "exact"), s.add_pressure(load * 3e6), s.add_surface_force((load * 3e6, load * 2e6, 0))
    return s


@pytest.fixture(scope="module")
def shape():
    """Dome without any symmetry, and a direction of change of its points and weights that keeps the pole and turns its tangent plane."""
    b, rng = disc(3, 3), np.random.default_rng(1)
    P, w = b.P.copy(), b.w.copy()
    P[2:, :, 2] -= .3 * (np.arange(2, len(P)) / 5)[:, None]**2
    P[1, :, :2] *= 1 + .1 * rng.random((P.shape[1], 1))
    w[1:] *= 1 + .1 * rng.random(w[1:].shape)
    dP, dw = .1 * rng.normal(size=P.shape), .1 * rng.normal(size=w.shape)
    dP[0] = .1, .2, .3
    dP[1] = dP[0] + np.c_[.1 * rng.normal(size=(P.shape[1], 2)), P[1, :, :2] @ TURN]
    return P, w, dP, dw, b.U, b.V


@pytest.mark.parametrize("which", ["static", "frequency", "nonlinear"])
def test_gradients(shape, which):
    """Derivatives with the condition at the pole, which depends on the points and the weights, against central differences."""
    P, w, dP, dw, U, V = shape

    def result(t):
        X = P + t * dP
        X[1, :, 2] += t**2 * (dP[1] - dP[0])[:, :2] @ TURN       # the tangents stay exactly in one plane
        s = dome(X, w + t * dw, U, V)
        if which == "frequency":
            r = s.frequencies(1)
            return r.values[0], r.gradient
        r = s.static() if which == "static" else s.nonlinear(initialInc=.5, maxInc=.5)
        l = np.zeros(s.n)
        l[:3 * s.patch.n] = np.tile([1., 2, 3], s.patch.n)
        return l @ (r.d if which == "static" else r.d[-1]), lambda: r.gradient(l)
    v, gradient = result(0.)
    g = gradient()
    exact = np.sum(g.P * dP) + np.sum(g.w * dw)
    steps = (4e-3, 2e-3, 1e-3)
    e = [abs((result(t)[0] - result(-t)[0]) / 2 / t / exact - 1) for t in steps]
    assert e[2] < 1e-4 and e[2] < .3 * e[1] < .09 * e[0] * 1.2


def test_thin_limit_with_large_displacements(shape):
    """Without shear flexibility the nonlinear solution is that of the thin shell; the condition at the pole does not depend on the displacements."""
    P, w, _, _, U, V = shape
    r = []
    for theory in ("thin", "shear"):
        s = dome(P, w, U, V, theory, 8.)
        if theory == "shear":
            c = s.section
            s = si.Shell(s.patch, si.Section(c.C[:3, :3], c.C[:3, 3:], c.C[3:, 3:], shear=1e5 * c.shear), theory="shear")
            s.pole("u0"), s.clamp("u1"), s.add_pressure(24e6), s.add_surface_force((24e6, 16e6, 0))
        r.append(s.displacement(s.nonlinear(initialInc=.25, maxInc=.25).d[-1], [(.3, .3), (.5, .8)]))
        linear = s.displacement(s.static().d, [(.3, .3), (.5, .8)])
    assert np.abs(r[0]).max() > .03 and np.abs(linear - r[1]).max() > .1 * np.abs(r[1]).max() and np.allclose(*r, atol=2e-4 * np.abs(r[0]).max())


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_stresses_between_the_plies_at_a_pole(theory):
    """Clamped circular plate under constant pressure: the parabola 3 q r / 4 h over the thickness, for any point but the pole itself; its derivative with respect to the size is that of the formula."""
    h, q = .02, 1000.
    s = si.Shell(disc(4, 6), si.isotropic(E, NU, h), theory=theory)
    s.pole("u0"), s.clamp("u1", "exact"), s.symmetry("v0"), s.symmetry("v1"), s.add_pressure(q)
    r = s.static()
    at = np.array([(.05, .5), (.4, .2), (.9, .7)])
    t = s.interlaminar(r.d, at, True)
    size = np.hypot(*s.patch.evaluate(at)[:, :2].T)
    assert np.allclose(np.abs(t[:, 0, 1, 0]), .75 * q * size / h, rtol=3e-5) and np.allclose(t[:, 0, 1, 1], 0, atol=1e-3 * q)
    assert np.allclose(t[:, 0, [0, 2]], 0, atol=1e-6 * q / h)
    g = r.measure_gradient(si.measures.interlaminar("13", 0, "middle"), at[1:2])
    assert np.isclose(np.sum(g.P * s.patch.P), g.value, rtol=1e-5)
    with pytest.raises(ValueError, match="is a pole, where the material axes have no direction"):
        s.interlaminar(r.d, (0, .5))


def test_refused():
    b = disc(3, 2)
    for theory in ("thin", "shear"):
        s = si.Shell(b, si.isotropic(E, NU, .01), theory=theory)
        with pytest.raises(ValueError, match="'u1' is not a pole: its control points are up to 1.41 apart"):
            s.pole("u1")
    P = b.P.copy()
    P[..., 2] = -np.hypot(P[..., 0], P[..., 1])
    s = si.Shell(si.Patch(P, 3, (b.U, b.V), b.w), si.isotropic(E, NU, .01), theory="shear")
    with pytest.raises(ValueError, match="tip, its tangents leave a plane by"):
        s.pole("u0")


# ---- domes of structCAD
def cap(pole, R=1., angle=40., moving=(), size=.1):
    """Spherical cap clamped at its edge. The revolved arc has a pole; the sphere cut by a box is trimmed on a patch without one, and brings a flat face that is held at the same edge and carries nothing."""
    sc = pytest.importorskip("structcad")
    m = sc.Model()
    r, a = m.param("R", R) if moving else R, m.param("angle", angle) if moving else angle
    if pole:
        s = m.revolve(m.arc(r, sc.rad(90 - a), sc.rad(90), (0, 0, 0), normal=(0, -1, 0))).tag("sphere")
    else:
        s = m.sphere(r).common(m.box(4, 4, 4, origin=(-2, -2, r * sc.cos(sc.rad(a)))))
    s = si.Structure.from_shape(s, si.isotropic(E, NU, .05, 2700.), size=size, theory="shear")
    s.clamp(lambda e: all(abs(e.point_at(t)[2] - R * np.cos(np.radians(angle))) < 1e-9 for t in (0, .3, 1)))
    s.add_surface_force("sphere", (1e5, 0, -1e5))
    return s


def test_dome_with_and_without_a_pole():
    a, b = cap(True), cap(False, size=.035)            # the clamp of the second one, which holds two shells at one line, keeps the penalty and its error of the first order; the limit of both is 2.12831
    assert [x.poles for x in a.splines] == [("v1",), ("v1",)] and not any(x.poles for x in b.splines)
    a, b = a.static(), b.static()
    assert np.isclose(a.compliance, b.compliance, rtol=2e-4) and a.accuracy < 2e-5 and b.accuracy < 1e-8
    # the frequencies too: those of the flat face are left out
    fa, fb = a.shell.frequencies(4).values, b.shell.frequencies(12).values
    assert np.all(np.abs(fb[:, None] / fa - 1).min(0) < 1e-3)


def test_design_parameters_of_a_dome():
    """Radius and opening angle, against domes built again with the same elements."""
    s = cap(True, moving=True, size=.2)
    g = s.static().compliance_gradient().parameters
    at = lambda R, a: si_compliance(R, a, s.elements)
    for name, dR, da in ("R", 1e-3, 0), ("angle", 0, 4e-2):
        t = dR + da
        assert np.isclose(g[name], (at(1 + dR, 40 + da) - at(1 - dR, 40 - da)) / 2 / t, rtol=2e-5)


def si_compliance(R, a, elements):
    """The knots of the revolved arc go from 0 to 1 or with its angle: the same division of both."""
    s = cap(True, R, a, size=.2)
    assert [[len(k) for k in e] for e in s.elements] == [[len(k) for k in e] for e in elements]
    return s.static().compliance

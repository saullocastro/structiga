"""Temperatures and inertia relief: closed solutions, properties, values of structfea (verification/structfea_reference.py) and derivatives against differences."""
import cad_shapes
import numpy as np
import pytest
from post_shapes import difference
from shapes import flat, rect, roof, si
from test_patch import curved

E, NU, ALPHA = 70e9, .3, 2e-5
M = si.measures


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_free_expansion(theory):
    """A free plate becomes larger and bends without stress; so does a perforated one, and two plates at an angle become larger together."""
    sec = si.isotropic(E, NU, .01, alpha=ALPHA)
    s = si.Shell(rect(1, .6, 3, 4, 4), sec, theory=theory)
    s.fix(0), s.fix(s.patch.edge("v0")[-1], "yz"), s.fix(s.patch.edge("u0")[-1], "z")
    s.add_temperature(50., 2000.)
    r, uv = s.static(), np.array([[.3, .4], [.8, .2]])
    assert np.allclose(s.strains(r.d, uv, True)[0][:, :6], ALPHA * np.array([50, 50, 0, 2000, 2000, 0]), atol=1e-7 * ALPHA * 2000)
    assert np.nanmax(np.abs(s.stresses(r.d, uv, True))) < 1e-6 * E * ALPHA * 50
    shape, _ = cad_shapes.perforated()
    a, b = (flat((0, y, 0), (1, 0, 0), q, 3, 4, 3) for y, q in ((0, (0, .5, 0)), (.5, (0, .2, .3))))
    for t in (si.Structure.from_shape(shape, sec, elements=6, theory=theory), si.Structure([si.Shell(x, sec, theory=theory) for x in (a, b)])):
        for x in t.shells:
            x.add_temperature(50.)
        r = t.static(inertia_relief=True) if all(x.section.mass[0] for x in t.shells) else None
        d = r.d if r else ALPHA * 50 * np.concatenate([np.r_[x.patch.P.ravel(), np.zeros(x.n - 3 * x.patch.n)] for x in t.shells]) if theory == "thin" else None
        if d is not None:
            assert np.abs(t.calc_K0() @ d - t.calc_fext()).max() < 1e-8 * np.abs(t.calc_fext()).max()


def test_two_metals():
    """Curvature of a free strip of two metals (Timoshenko 1925) without a Poisson effect."""
    h, E1, E2, a1, a2, dT = (.002, .003), 200e9, 70e9, 1.2e-5, 2.3e-5, 40.
    sec = si.Laminate([si.Ply(h[0], E1, E1, 0., E1 / 2, E1 / 2, E1 / 2, alpha1=a1, alpha2=a1), si.Ply(h[1], E2, E2, 0., E2 / 2, E2 / 2, E2 / 2, alpha1=a2, alpha2=a2)])
    s = si.Shell(rect(1, .1, 3, 4, 1), sec)
    s.fix(0), s.fix(s.patch.edge("v0")[-1], "yz"), s.fix(s.patch.edge("u0")[-1], "z"), s.add_temperature(dT)
    k = s.strains(s.static().d, [(.5, .5)], True)[0][0, 3:5]
    m, n = h[0] / h[1], E1 / E2
    ref = 6 * (a2 - a1) * dT * (1 + m)**2 / (sum(h) * (3 * (1 + m)**2 + (1 + m * n) * (m * m + 1 / (m * n))))
    assert np.allclose(np.abs(k), ref, rtol=1e-8)


def test_thermal_buckling():
    """Held square plate on hinges: alpha T = pi^2 h^2 / (6 (1 + nu) a^2), so h dT / dh = 2 T."""
    h = .01
    s = si.Shell(rect(1, 1, 4, 8, 8), si.isotropic(E, NU, h, alpha=ALPHA, h_name="h"))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e)
    s.add_temperature(1.)
    b = s.buckling(1)
    assert np.isclose(b.values[0], np.pi**2 * h**2 / 6 / (1 + NU) / ALPHA, rtol=1e-6)
    assert np.isclose(b.gradient(0).parameters["h"] * h / b.values[0], 2, rtol=1e-6)
    c = si.postbuckling.BranchPoint(s, b.values[0] * b.prebuckling.d, b.values[0], b.modes[:, 0])
    assert np.isclose(c.load_factor, b.values[0], rtol=1e-3) and c.expansion(h)["b"] > 0
    path = s.nonlinear(initialInc=1., maxInc=3., final_load_factor=8.)          # no displacement at all before the buckling
    c = path.critical_points()
    assert [x.kind for x in c] == ["branch"] and np.isclose(c[0].load_factor, b.values[0], rtol=1e-3)


def panel(t=1., T=20., slope=15., theory="thin"):
    ply = lambda a: si.Ply(si.Value(t / 4, {"t": .25}), 100e3, 5e3, .3, 3e3, 3e3, 3e3, angle=a, rho=1e-9, alpha1=-1e-6, alpha2=3e-5)
    s = si.Shell(roof(100., .25, 60., 3, 4, 4), si.Laminate([ply(a) for a in (17., -40., 70., 5.)], direction=(0, 1., 0)), theory=theory)
    s.clamp("u0"), s.fix("u1", "xyz"), s.add_pressure(1e-3)
    s.add_temperature(si.Value(T, {"T": 1.}), si.Value(slope, {"slope": 1.}))
    return s


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_laminate_gradients(theory):
    """Measures, compliance and load factor of an unsymmetric laminate, linear and nonlinear: derivatives with respect to the thickness and the temperatures."""
    p0, uv = dict(t=1., T=20., slope=15.), (.4, .6)
    ms = [M.stress("22", 1, "top"), M.resultant("N11"), M.resultant("M22"), M.strain("11"), M.FailureIndex(dict(Xt=1500., Xc=1200., Yt=50., Yc=200., S12=70.))]

    def results(**k):
        s = panel(**{**p0, **k}, theory=theory)
        return s.static(), s.nonlinear(initialInc=.5, relTOL=1e-10), s.buckling(1)

    def values(**k):
        a, b, c = results(**k)
        return np.array([x.measure_value(m, uv=uv) for m in ms for x in (a, b)] + [x.measure_value(ms[4]) for x in (a, b)] + [a.compliance, c.values[0]])
    a, b, c = results()
    g = [x.measure_gradient(m, uv=uv).parameters for m in ms for x in (a, b)] + [x.measure_gradient(ms[4]).parameters for x in (a, b)] + [a.compliance_gradient().parameters, c.gradient(0).parameters]
    for n, v in p0.items():
        for step in (1e-3, 3e-4):
            d = difference(lambda x: values(**{n: v + x}), step * v)
            assert np.allclose(d, [x[n] for x in g], rtol=3e-6, atol=1e-12), (n, step)


def test_thermal_refusals():
    s = panel()
    with pytest.raises(ValueError, match="interlaminar"):
        s.interlaminar(s.static().d, (.5, .5))
    with pytest.raises(ValueError, match="nan"):
        s.add_temperature(np.nan)


def test_pushed_strip():
    """A free strip pushed at one end by F: N = -F (1 - x / L), acceleration F / m."""
    s = si.Shell(rect(2, .3, 3, 6, 2), si.isotropic(E, 0., .01, 2700.))
    s.add_edge_force("u0", (1e4, 0, 0))
    r, uv = s.static(inertia_relief=True), np.array([[.25, .5], [.75, .5]])
    assert np.allclose(s.resultants(r.d, uv, True)[0][:, 0], -1e4 * (1 - uv[:, 0]), rtol=1e-6)
    assert np.allclose(r.linear, [1e4 * .3 / s.mass(), 0, 0], atol=1e-8) and np.allclose(r.angular, 0, atol=1e-6)


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_relief_gradient(theory):
    def build(P=None):
        p = curved().refine((3, 3), (2, 2))
        s = si.Shell(p if P is None else p.moved(P), si.isotropic(1e3, .3, .05, 2., h_name="h"), theory=theory)
        s.add_edge_force("u1", (1, 2, 3)), s.add_surface_force((.3, .1, -1)), s.add_point_force((.2, .7), (0, 1, 0))
        return s
    s = build()
    r, l = s.static(inertia_relief=True), np.random.default_rng(0).standard_normal(s.n)
    dP = .1 * np.random.default_rng(1).standard_normal(s.patch.P.shape)
    g = [np.sum(r.gradient(l).P * dP), np.sum(r.compliance_gradient().P * dP)]

    def f(e):
        q = build(s.patch.P + e * dP).static(inertia_relief=True)
        return np.array([l @ q.d, q.compliance])
    for e in (3e-3, 1e-3):
        assert np.allclose(difference(f, e), g, rtol=1e-6)


def test_relief_structfea():
    """Free folded plate of 60 degrees pushed at one end. The work of loads and inertia forces of Quad4 is 0.15341, 0.15671, 0.15821 on 12, 24 and 48 elements, which tends to 0.1594; the accelerations agree."""
    a, h, b = .6, .01, np.radians(60)
    sec = si.isotropic(E, NU, h, 2700.)
    s = si.Structure([si.Shell(x, sec, theory="shear") for x in (flat((0, 0, 0), (a, 0, 0), (0, a / 2, 0), 4, 16, 8), flat((0, a / 2, 0), (a, 0, 0), (0, a / 2 * np.cos(b), a / 2 * np.sin(b)), 4, 16, 8))])
    for x in s.shells:
        x.add_edge_force("u0", (3e3, 1e3, 2e3))
    r = s.static(inertia_relief=True)
    assert np.allclose(r.linear, [185.185185, 61.728395, 123.456790], rtol=1e-7) and np.isclose(r.compliance, .1594, rtol=6e-3)


def test_loaded_plate_structfea():
    """Plate with held edges under a transverse load that bends it by more than its thickness: deflection and frequencies about this state, Quad4 on 16, 32, 64 elements extrapolated."""
    a, h = .6, .01
    s = si.Shell(rect(a, a, 4, 12, 12), si.isotropic(E, NU, h, 2700.), theory="shear")
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e)
    s.add_surface_force((0, 0, 4e5))
    q = s.nonlinear(initialInc=.25)
    assert np.isclose(s.displacement(q.d[-1], (.5, .5))[0, 2] / h, 1.1202, rtol=1e-3)
    assert np.allclose(s.frequencies(4, state=q).values[:4] * a * a * np.sqrt(12 * 2700 / E) / h, [52.810, 74.319, 74.319, 101.398], rtol=1.5e-3)

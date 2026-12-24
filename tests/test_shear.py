"""Shell with transverse shear, laminates and sandwiches, quadrature: against closed and three-dimensional solutions, structfea elements and properties."""
import numpy as np
import pytest
import scipy.linalg as la
from exact import Elasticity, cylinder_frequency, navier, sheared_elastica
from shapes import cylinder, flat, hemisphere, rect, roof, si
from structiga.analyses import LimitPoint

PLY = dict(E1=25.0, E2=1.0, nu12=.25, G12=.5, G13=.5, G23=.2, rho=1.0)
CORE = dict(E1=.04, E2=.04, nu12=.25, G12=.016, G13=.06, G23=.06, rho=.1)
FACE = dict(E1=70e3, E2=70e3, nu12=0.0, G12=35e3, G13=35e3, G23=35e3, rho=2.7e-9)


def cross_ply(h):
    return si.Laminate([si.Ply(h / 3, **PLY), si.Ply(h / 3, angle=90, **PLY), si.Ply(h / 3, **PLY)])


def two_ply(h):
    return si.Laminate([si.Ply(h / 2, **PLY), si.Ply(h / 2, angle=90, **PLY)])


def sandwich(h):
    return si.Laminate([si.Ply(.1 * h, **PLY), si.Ply(.8 * h, **CORE), si.Ply(.1 * h, **PLY)])


def soft_panel(G=10.0):
    return si.Laminate([si.Ply(.5, **FACE), si.Ply(9.0, E1=1.0, E2=1.0, nu12=0.0, G12=G, G13=G, G23=G, rho=1e-10), si.Ply(.5, **FACE)])


def solid(layers):
    """The same layers for the three-dimensional solution, with the stiffness across the core that Pagano gives."""
    return Elasticity([(h, m["E1"], m["E2"]) + ((.5, .25, .02, .02) if m is CORE else (m["E2"], .25, .25, .25)) + (m["G12"], m["G13"], m["G23"], m["rho"], turned) for h, m, turned in layers], 1, 1)


def held(s):
    """Hard simple supports that leave the normal displacement of each edge free."""
    for e, x, y in (("u0", "yz", "v"), ("u1", "yz", "v"), ("v0", "xz", "u"), ("v1", "xz", "u")):
        s.fix(e, x)
        if s.theory == "shear":
            s.fix_shear(e, y)
    return s


def plate(sec, p=4, n=8, theory="shear"):
    """Unit square under the pressure sin(pi x) sin(pi y)."""
    s = held(si.Shell(rect(1, 1, p, n, n), sec, None, theory))
    uv, w = s.points
    f = np.zeros(s.n)
    f[2:3 * s.patch.n:3] = s.patch.functions(uv)[0].T @ (np.sin(np.pi * uv[:, 0]) * np.sin(np.pi * uv[:, 1]) * w)
    s.add_load_vector(f)
    return s


def middle(s, d):
    return s.displacement(d, (.5, .5))[0, 2]


@pytest.mark.parametrize("sec", [lambda h: si.isotropic(1, .3, h, 1.0), cross_ply, two_ply, sandwich])
@pytest.mark.parametrize("h", [.25, .1, .01, 1e-3])
def test_navier(sec, h):
    """Plates from thick to thin against the closed solution: deflection, frequency and shear force. One tolerance for all thicknesses: no locking."""
    sec = sec(h)
    x, om = navier(sec, 1, 1)
    s = plate(sec)
    d = s.static().d
    assert np.isclose(middle(s, d), x[2], rtol=1e-4)
    assert np.isclose(s.shear_forces(d, (0, .5), True)[0, 0], sec.shear[0, 0] * (np.pi * x[2] + x[3]), rtol=6e-3)
    assert np.isclose(s.frequencies(1).values[0], om[0], rtol=1e-4)


@pytest.mark.parametrize("sec,h,w,omega", [(cross_ply, .25, (1.4294, 1.4210), (1.6642, 1.6611)), (cross_ply, .1, (7.6831, 7.6484), (1.1430, 1.1401)),
                                           (sandwich, .25, (5.0598, 5.0286), (1.6602, 1.6574)), (sandwich, .1, (22.264, 22.147), (1.2655, 1.2627))])
def test_structfea(sec, h, w, omega):
    """Quad4 elements of structfea with 16 x 16 and 32 x 32 elements, extrapolated for an error of the second order (verification/structfea_reference.py plate)."""
    s = plate(sec(h))
    for f, v in ((w, middle(s, s.static().d)), (omega, s.frequencies(1).values[0])):
        assert np.isclose((4 * f[1] - f[0]) / 3, v, rtol=2e-4)


def test_thin_limit():
    """The difference to the thin shell falls with h^2 and is below 1e-6; the shear strains need no condition on the displacements, so a coarse mesh of low degree agrees as well."""
    for p, n in ((2, 4), (3, 6)):
        r = []
        for h in (1e-2, 1e-3, 1e-4):
            sec = si.isotropic(1e6, .3, h, 1.0)
            a, b = (plate(sec, p, n, t) for t in ("thin", "shear"))
            r.append([middle(b, b.static().d) / middle(a, a.static().d) - 1, b.frequencies(1).values[0] / a.frequencies(1).values[0] - 1])
        r = np.abs(r)
        assert np.all(r[2] < 1e-6) and np.allclose(r[0] / r[1], 100, rtol=.05)


def test_thin_limit_of_a_curved_shell():
    """Hinged roof: equal to 1e-6. With clamped edges the zone near them must be resolved first: the difference is far below the error of the mesh and falls with it."""
    def compliance(theory, n, h, clamp):
        s = si.Shell(roof(2, .5, 2, 3, n, n), si.isotropic(1e6, .3, h), None, theory)
        for e, x, y in (("v0", "xz", "u"), ("v1", "xz", "u"), ("u0", "xz", "v"), ("u1", "xz", "v")):
            if clamp:
                s.clamp(e, "exact")
            else:
                s.fix(e, x)
                if theory == "shear":
                    s.fix_shear(e, y)
        if not clamp:
            s.fix(0, "y")
        s.add_pressure(h)
        return s.static().compliance
    assert abs(compliance("shear", 8, 3e-4, False) / compliance("thin", 8, 3e-4, False) - 1) < 1e-6
    a, b = ([compliance(t, n, 1e-3, True) for n in (8, 16)] for t in ("thin", "shear"))
    gap = np.abs(np.divide(b, a) - 1)
    assert gap[1] < .2 * gap[0] and gap[0] < .02 * abs(a[0] / a[1] - 1)


def test_shear_stiffness():
    """5/6 G h for one material however it is divided; a sandwich near G d^2 / hc of the thin faces; turning the laminate turns the stiffness."""
    k = dict(E1=10.0, E2=10.0, nu12=.3, G12=10 / 2.6, G13=10 / 2.6, G23=10 / 2.6)
    one = si.isotropic(10.0, .3, .3)
    assert np.allclose(one.shear, np.eye(2) * 5 / 6 * .3 * 10 / 2.6, rtol=1e-12)
    many = si.Laminate([si.Ply(.05, **k), si.Ply(.2, angle=37, **k), si.Ply(.05, **k)])
    assert np.allclose(many.shear, one.shear, rtol=1e-10, atol=1e-12) and np.allclose(many.C, one.C, atol=1e-12)
    s = soft_panel().shear[0, 0]
    assert np.isclose(s, 10 * 9.5**2 / 9, rtol=4e-3) and s < 5 / 6 * (10 * 9 + 35e3) / 100
    a, b = (si.Laminate([si.Ply(.1, angle=x + t, **PLY) for x in (0, 50, -20)]).shear for t in (0, 30))
    c = np.radians(30)
    Q = np.array([[np.cos(c), -np.sin(c)], [np.sin(c), np.cos(c)]])
    assert np.allclose(np.linalg.eigvalsh(a), np.linalg.eigvalsh(b), rtol=2e-1) and a[0, 1] == pytest.approx(a[1, 0])
    a, b = (si.Laminate([si.Ply(.3, angle=t, **PLY)]).shear for t in (0, 30))
    assert np.allclose(Q @ a @ Q.T, b, rtol=1e-10)


@pytest.mark.parametrize("sec,layers,tol", [(cross_ply, lambda h: [(h / 3, PLY, 0), (h / 3, PLY, 1), (h / 3, PLY, 0)], (.11, .015, 2e-4)),
                                            (sandwich, lambda h: [(.1 * h, PLY, 0), (.8 * h, CORE, 0), (.1 * h, PLY, 0)], (.035, .006, 1e-4))])
def test_elasticity(sec, layers, tol):
    """Deflection of cross-ply and sandwich plates against the solution of Pagano's type at a / h = 4, 10 and 100, and the first frequency."""
    for h, e in zip((.25, .1, .01), tol):
        w = solid(layers(h)).bend()(0)[2]
        assert np.isclose(navier(sec(h), 1, 1)[0][2], w, rtol=e)
    h = .1
    om = navier(sec(h), 1, 1)[1][0]
    assert np.isclose(om, solid(layers(h)).frequency(om), rtol=7e-3)


@pytest.mark.parametrize("sec,layers", [(cross_ply, lambda h: [(h / 3, PLY, 0), (h / 3, PLY, 1), (h / 3, PLY, 0)]), (sandwich, lambda h: [(.1 * h, PLY, 0), (.8 * h, CORE, 0), (.1 * h, PLY, 0)])])
@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_interlaminar(sec, layers, theory):
    """Transverse shear stresses from the equilibrium of the layers, for a / h = 100 against three-dimensional elasticity, for both theories."""
    h = .01
    s, f = plate(sec(h), 5, 8, theory), solid(layers(h)).bend()
    r = s.interlaminar(s.static().d, [(0, .5), (.5, 0)], True)
    z = np.cumsum([0] + [p.h for p in s.section.plies]) - h / 2
    for k in (0, 1):
        t = f((z[1] + z[2]) / 2)
        assert np.isclose(np.abs(r[k]).max(), abs(t[3 + k]), rtol=.02)


def test_thick_plate_frequency():
    """Isotropic plate with a / h = 5: 0.5 % below elasticity with shear, 12 % above without."""
    G = 1 / 2.6
    e = Elasticity([(.2, 1, 1, 1, .3, .3, .3, G, G, G, 1.0, False)], 1, 1).frequency(1.0)
    f = [plate(si.isotropic(1, .3, .2, 1.0), theory=t).frequencies(1).values[0] / e - 1 for t in ("shear", "thin")]
    assert -.006 < f[0] < 0 and .12 < f[1] < .13


@pytest.mark.parametrize("ratio,tol", [(10, .007), (5, .022)])
def test_thick_cylinder(ratio, tol):
    """Cylinder between diaphragms, L = 2 R, three waves around, against three-dimensional elasticity."""
    if ratio == 10:                                                               # the reference itself against Leissa, NASA SP-288, Table 2.8, see test_linear.py
        assert np.allclose([cylinder_frequency(1, .05, 4, .3, 1, n, w) * np.sqrt(1 - .3**2) for n, w in ((2, .127), (3, .136))], [.121249, .129881], rtol=1e-5)
    n, h = 3, 1 / ratio
    s = si.Shell(cylinder(1, 0, np.pi / n, 0, 1, 4, 8, 5), si.isotropic(1, .3, h, 1.0), None, "shear")
    for e in ("u0", "u1", "v1"):
        s.symmetry(e)
    s.fix("v0", "xz")
    s.fix_shear("v0", "u")
    w = s.frequencies(1).values[0]
    assert np.isclose(w, cylinder_frequency(1, h, 2, .3, 1, n, w), rtol=tol)


@pytest.mark.parametrize("theory", ["shear", "thin"])
def test_large_deflection(theory):
    """Sandwich cantilever bent by a third of its length, shear angle 0.2, against the exact beam with the same strains."""
    s, sec = None, soft_panel()
    s = si.Shell(rect(200, 10, 4, 12, 1), sec, None, theory)
    s.clamp("u0", "exact")
    s.fix(np.arange(s.patch.n), "y")
    if theory == "shear":
        s.fix_shear(np.arange(s.patch.n), "v")
    s.add_edge_force("u1", (0, 0, 20.0))
    r = s.nonlinear(initialInc=.25, maxInc=.5)
    assert np.allclose(s.displacement(r.d[-1], (1, .5))[0, [0, 2]], sheared_elastica(sec.C[0, 0], sec.C[3, 3], sec.shear[0, 0] if theory == "shear" else 1e12, 200, 20.0), rtol=1e-7)


def column(theory, F=1.0):
    s = si.Shell(rect(200, 20, 4, 10, 1), soft_panel(), None, theory)
    n = np.arange(s.patch.n)
    s.fix("u0", "xz")
    s.fix("u1", "z")
    s.fix(n, "y")
    if theory == "shear":
        s.fix_shear(n, "v")
    s.add_edge_force("u1", (-F, 0, 0))
    return s


@pytest.mark.parametrize("theory", ["shear", "thin"])
def test_buckling_and_vibration_under_load(theory):
    """Sandwich column: N = N_E / (1 + N_E / H), a quarter of the load of the thin theory; the squared frequency falls in proportion to the load. A bifurcation is no limit point."""
    s = column(theory)
    N = np.pi**2 * s.section.C[3, 3] / 200**2
    b = s.buckling(1).values[0]
    assert np.isclose(b, N / (1 + N / s.section.shear[0, 0]) if theory == "shear" else N, rtol=1e-6)
    w0 = s.frequencies(1).values[0]
    for f in (.5, .99):
        q = column(theory, f * b)
        assert np.isclose((q.frequencies(1, state=q.static()).values[0] / w0)**2, 1 - f, atol=1e-6)
    with pytest.raises(ValueError, match="not stable"):
        q = column(theory, 1.1 * b)
        q.frequencies(1, state=q.static())
    with pytest.raises(ValueError, match="bifurcation"):
        LimitPoint(s, b * s.static().d, b)


def curved(theory="shear", quadrature=None, p=3):
    g = roof(2, .7, 3, p, 4, 3)
    return si.Shell(g.moved(g.P + .03 * np.sin(3 * g.P[..., ::-1]), g.w), si.isotropic(1e3, .3, .05, 1.0), quadrature, theory)


def scaled(K, by):
    x = 1 / np.sqrt(by.diagonal())
    return K.toarray() * x * x[:, None]


@pytest.mark.parametrize("theory", ["thin", "shear"])
@pytest.mark.parametrize("p", [2, 3, 4])
def test_greville_rank(theory, p):
    """One point per function keeps the rank: six rigid motions and no other deformation without energy."""
    K0, K = curved(theory, None, p).calc_K0(), curved(theory, "greville", p).calc_K0()
    f, K = scaled(K0, K0), scaled(K, K0)
    e = np.linalg.eigvalsh(K)
    assert np.sum(e < 1e-11 * e[-1]) == 6
    w, V = np.linalg.eigh(f)
    V = V[:, 6:] / np.sqrt(w[6:])
    assert la.eigvalsh(V.T @ K @ V)[0] > .02


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_membrane_locking(theory):
    """Pinched hemisphere with h / R = 1e-3 and 8 x 8 elements: the error of degree 3 falls from a quarter to 3 % with the Greville points; degree 5 needs no remedy."""
    def energy(p, n, q):
        s = si.Shell(hemisphere(10, np.radians(72), p, n, n), si.isotropic(6.825e7, .3, .01), q, theory)
        s.symmetry("u0")
        s.symmetry("u1")
        s.fix(0, "z")
        s.add_point_force((0, 0), (1, 0, 0))
        s.add_point_force((1, 0), (0, -1, 0))
        return s.static().compliance
    ref = energy(6, 14, None)
    e = [energy(p, 8, q) / ref - 1 for p, q in ((3, None), (3, "greville"), (5, None))]
    assert -.35 < e[0] < -.15 and abs(e[1]) < .03 and abs(e[2]) < .01


def test_quadrature_list():
    """The Gauss points as a list in any order give the matrices of the rule, for elements left out the rest; the other rules give the exact area of a plane patch."""
    s = curved()
    uv, w = s.points
    k = np.random.default_rng(0).permutation(len(w))
    q = curved(quadrature=(uv[k], w[k]))
    d = .05 * np.random.default_rng(1).standard_normal(s.n)
    for f in (lambda s: s.calc_KT(d), lambda s: s.calc_M(True), lambda s: s.calc_fint(d)):
        a, b = f(s), f(q)
        assert abs(a - b).max() < 1e-12 * abs(a).max()
    half = uv[:, 0] < .5                                                          # an even number of elements: the halves add up to the whole
    a, b = (curved(quadrature=(uv[x], w[x])).calc_KT(d) for x in (half, ~half))
    assert abs(a + b - s.calc_KT(d)).max() < 1e-12 * abs(a).max()
    t = si.Shell(rect(2, 3, 3, 4, 5), si.isotropic(1, .3, .1, 1.0), "greville")
    assert np.isclose(t.mass(), .6, rtol=1e-12)


@pytest.mark.parametrize("kink", [False, True])
def test_joint(kink):
    """Two patches with other meshes: six rigid motions, no force from a large rotation, and for the plane pair the result of one patch."""
    sec = si.isotropic(1e4, .3, .3, 1.0)

    def make(split, k=1):
        S = [flat((0, 0, 0), (.45, 0, 0), (0, 1, 0), 3, 4 * k, 5 * k), flat((.45, 0, 0), (.4, 0, .3) if kink else (.55, 0, 0), (0, 1, 0), 3, 3 * k, 7 * k)] if split else [rect(1, 1, 3, 10, 10)]
        return si.Structure([si.Shell(p, sec, None, "shear") for p in S], penalty=1e3)
    t = make(True)
    K = t.calc_K0()
    e = np.linalg.eigvalsh(scaled(K, K))
    assert np.sum(e < 1e-11 * e[-1]) == 6
    m, d = 3 * sum(s.patch.n for s in t.shells), .005 * np.random.default_rng(0).standard_normal(t.n)
    X, Q = np.concatenate([s.patch.P.reshape(-1, 3) for s in t.shells]), la.expm(np.array([[0, -1.0, .5], [1, 0, -2], [-.5, 2, 0]]))
    turned = np.r_[((X + d[:m].reshape(-1, 3)) @ Q.T - X).ravel(), d[m:]]
    assert np.isclose(t.energy(turned), t.energy(d), rtol=1e-11)
    if not kink:
        r = []
        for q in (make(False), make(True, 2)):
            q.shells[0].clamp("u0")
            q.shells[-1].add_edge_force("u1", (0, 0, 1))
            r.append((q.displacement(q.static().d, (1, .7), len(q.shells) - 1)[0, 2], q.frequencies(2).values[1]))
        assert np.allclose(r[0], r[1], rtol=5e-4)


def test_refusals():
    p = rect(1, 1, 3, 2, 2)
    A = np.eye(3)
    with pytest.raises(ValueError, match="theory 'thick'"):
        si.Shell(p, si.isotropic(1, .3, .1), None, "thick")
    with pytest.raises(ValueError, match="shear stiffness"):
        si.Shell(p, si.Section(A, 0 * A, A), None, "shear")
    with pytest.raises(ValueError, match="S13"):
        s = held(si.Shell(p, si.isotropic(1, .3, .1)))
        s.fix(0, "xy")
        s.add_pressure(1)
        s.static().measure_gradient(si.measures.FailureIndex({"S13": 1.0}))
    with pytest.raises(ValueError, match="no transverse shear"):
        si.Shell(p, si.isotropic(1, .3, .1)).fix_shear("u0")
    for q in ("lobatto", (np.zeros((3, 2)), np.ones(2)), (np.full((1, 2), 1.5), np.ones(1))):
        with pytest.raises(ValueError):
            si.Shell(p, si.isotropic(1, .3, .1), q)
    s = column("shear")
    d = np.zeros(s.n)
    d[3 * s.patch.n::2] = 1.05 * 200                                              # the chart is 200 long: a shear strain of 1.05
    with pytest.raises(ValueError, match="90 degrees"):
        s.energy(d)

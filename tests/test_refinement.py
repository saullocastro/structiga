"""Local refinement by truncated hierarchical splines, error estimates and refinement to a tolerance."""
import cad_shapes as cs
import numpy as np
import pytest
import structcad as sc
from exact import hole_in_square
from scipy.spatial.transform import Rotation
from shapes import disc, flat, quarter_roof, rect, roof, si
from test_varying import ALONG, RESULTS, curved

from structiga import contact as ct
from structiga import measures as me
from structiga import refinement as rf

E, NU = 70e9, .3
RNG = np.random.default_rng(5)
everything = lambda s: {i: np.arange(len(x.patch.boxes)) for i, x in enumerate(s.shells)}
on = lambda f: lambda e: all(f(*e.at(t)) for t in (0., .5, 1.))


def wavy(p, q, n=5):
    """Curved patch with weights that are not equal."""
    P = roof(1., .5, 1., 2, 1, 1).refine((p, q), (n, n))
    return P.moved(P.P + .05 * np.random.default_rng(1).standard_normal(P.P.shape), P.w * np.random.default_rng(2).uniform(.8, 1.2, P.w.shape))


@pytest.mark.parametrize("p, q", [(2, 2), (3, 3), (2, 4), (5, 3)])
def test_functions(p, q):
    """After two divisions at two places: the same surface and derivatives; functions not negative with the sum 1, linearly independent; the coarse splines are contained."""
    P = wavy(p, q)
    L = P.split([7]).split([0, 1])
    uv = RNG.random((300, 2))
    assert L.boxes.shape[0] > len(P.boxes) and len(L.levels) == 3 and np.isclose(np.prod(L.boxes[:, 2:] - L.boxes[:, :2], 1).sum(), 1, rtol=1e-14)
    a, b, X, Y = P.functions(uv), L.functions(uv), P.P.reshape(-1, 3), L.P.reshape(-1, 3)
    for k in range(6):
        assert np.allclose(b[k] @ Y, a[k] @ X, rtol=0, atol=1e-10 * abs(a[k] @ X).max())
    assert np.allclose(b[0].sum(1), 1, atol=1e-13) and b[0].data.min() >= 0 and L.w.min() > 0
    g = L._gauss(p + 1, q + 1)
    R = L.functions(np.stack(g[:2], 1))[0].toarray() * np.sqrt(np.abs(g[2]))[:, None]
    R /= np.linalg.norm(R, axis=0)
    assert np.linalg.eigvalsh(R.T @ R)[0] > 1e-6
    d, w = RNG.standard_normal(len(X)), P.w.ravel()
    assert np.allclose(b[0] @ (L._from(P) @ (w * d) / L.w.ravel()), a[0] @ d, atol=1e-13)
    h = 1e-6
    for k, e in ((1, (h, 0)), (2, (0, h))):
        x = .01 + .98 * uv
        slope = (L.functions(x + e)[0] - L.functions(x - np.array(e))[0]).toarray() / 2 / h
        assert np.abs(slope - L.functions(x)[k]).max() < 1e-6
    again = L.split(L.element_at(P.centres()[:0]))
    assert np.array_equal(again.boxes, L.boxes)                 # nothing to divide: the same mesh, no creeping


def plate(n, p=3, h=.02, theory="thin", supports=True, load=True):
    s = si.Shell(rect(1, 1, p, n, n), si.isotropic(E, NU, h, 2700.), theory=theory)
    if supports:
        for e in ("u0", "u1", "v0", "v1"):
            s.fix(e)
            if theory == "shear":
                s.fix_shear(e, "v" if e[0] == "u" else "u")
    if load:
        s.add_pressure(-1e3)
    return s


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_patch_and_rigid_motion(theory):
    """Constant membrane strains and constant curvatures leave no force inside a locally refined mesh; a finite rotation leaves none at all."""
    s = si.Shell(rect(1, 1, 3, 4, 4).split([5]).split([14, 20]), si.isotropic(E, NU, .02), theory=theory)
    X = s.patch.P.reshape(-1, 3)
    from structiga.hierarchy import EDGES
    inner = np.setdiff1d(np.arange(len(X)), np.concatenate([s.patch.edge(e, r) for e in EDGES for r in (0, 1)]))
    K = s.calc_K0()
    d = np.zeros(s.n)
    d[:X.size] = (X @ np.array([[1e-3, 2e-3, 0], [-1e-3, 5e-4, 0], [0, 0, 0]])).ravel()
    f = (K @ d)[:X.size].reshape(-1, 3)
    assert np.abs(f[inner]).max() < 1e-12 * np.abs(f).max()
    P = rect(1, 1, 3, 4, 4)
    g = np.array([[U[i + 1:i + 4] @ np.roll(U[i + 1:i + 4], 1) / 3 for i in range(len(U) - 4)] for U in (P.U, P.V)])       # x^2 is the mean of the products of the knots
    d[:] = 0
    d[2:X.size:3] = s.patch._from(P) @ (g[0][:, None] + .5 * g[1][None]).ravel()
    f = (K @ d)[:X.size].reshape(-1, 3)
    assert np.abs(f[inner]).max() < 1e-10 * np.abs(f).max()
    s = si.Shell(wavy(3, 3).split([5]), si.isotropic(E, NU, .02), theory=theory)
    X, d = s.patch.P.reshape(-1, 3), np.zeros(s.n)
    d[:X.size] = (X @ Rotation.from_rotvec([1., .5, -2.]).as_matrix().T - X).ravel()
    assert np.abs(s.calc_fint(d)).max() < 1e-13 * abs(s.calc_K0()).max()


def tee(n=1, theory="thin"):
    """Plate with a blade that crosses the inside of its elements."""
    sec = si.isotropic(E, NU, .004, 2700.)
    s = si.Structure([si.Shell(flat((0, 0, 0), (.6, 0, 0), (0, .4, 0), n=5 * n, m=4 * n), sec, theory=theory), si.Shell(flat((0, .17, 0), (.6, 0, 0), (0, 0, .1), n=4 * n, m=2 * n), sec, theory=theory)])
    for x in s.shells:
        x.clamp("u0", "exact")
    s.shells[0].add_pressure(-1e3), s.shells[1].add_edge_force("v1", (0, 20., -300.))
    return s


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_all_divided_is_uniform(theory):
    a, b = tee(1, theory), tee(2, theory)
    c = a.refined(elements=everything(a))
    assert c.n == b.n and np.isclose(c.static().compliance, b.static().compliance, rtol=1e-11) and np.allclose(c.frequencies(3).values, b.frequencies(3).values, rtol=1e-9)
    s = a.refined("joints", .02)
    assert a.n < s.n < b.n or s.n == b.n
    p = plate(4, theory=theory)
    p.add_edge_force("u1", (-1e4, 0, 0))
    q, r = p.refined((.5, .5, 0), .1), p.static()
    assert p.n < q.n
    d = p.transfer(r.d, q)
    assert np.isclose(d @ (q.calc_K0() @ d), r.compliance, rtol=1e-11) and q.static().compliance > r.compliance
    x = d * 3
    v = RNG.standard_normal(q.n) * 1e-3
    h = 1e-6
    assert np.allclose((q.calc_fint(x + h * v) - q.calc_fint(x - h * v)) / 2 / h, q.calc_KT(x) @ v, rtol=0, atol=1e-6 * np.abs(q.calc_KT(x) @ v).max())


@pytest.mark.parametrize("p", [2, 3])
def test_convergence_order(p):
    """First frequency of a supported plate against Navier's: on a locally refined mesh the error falls with h^(2p - 2) when all elements are halved; so the estimate has the ratio 1 - 2^(2 - 2p) to the error."""
    exact = 2 * np.pi**2 * np.sqrt(E * .02**2 / 12 / (1 - NU**2) / 2700.)
    s = plate(6, p, load=False).refined((.3, .3, 0), .1)
    a = rf.estimate(s, rf.Frequency())
    b = rf.estimate(a.finer, rf.Frequency())
    assert np.isclose(b.value, a.corrected, rtol=1e-9)
    for r in (a, b):
        assert r.value > exact and np.isclose(r.error / (exact - r.value), 1 - 4.**(1 - p), atol=.02)
        assert np.isclose(np.log2((r.value - exact) / (r.corrected - exact)), 2 * p - 2, atol=.35)


def test_estimates():
    """Buckling and the deflection under a single force against Navier's solutions; the parts belong to the elements at the force; the loop reaches its tolerance with fewer unknowns than a uniform mesh."""
    D = E * .02**3 / 12 / (1 - NU**2)
    s = si.Shell(rect(1, 1, 3, 6, 6), si.isotropic(E, 0., .02))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "z")
    s.fix("u0", "x"), s.fix("v0", "y"), s.add_edge_force("u1", (-1., 0, 0))
    r, exact = rf.estimate(s, rf.BucklingLoad()), 4 * np.pi**2 * E * .02**3 / 12
    assert np.isclose(r.error / (exact - r.value), 15 / 16, atol=.02) and np.isclose(sum(x.sum() for x in r.indicators), abs(r.error), rtol=.5)
    m, n = np.meshgrid(*[np.arange(1, 2000, 2)] * 2)
    w = 4 / np.pi**4 / D * np.sum(1. / (m * m + n * n)**2)
    s = plate(6, load=False)
    s.add_point_force((.5, .5), (0, 0, 1.))
    goal = rf.Displacement((.5, .5), (0, 0, 1))
    r = rf.estimate(s, goal)
    assert .7 < r.error / (w - r.value) < .95
    B = s.patch.boxes[r.elements(.5)[0]]
    assert np.all(np.abs((B[:, :2] + B[:, 2:]) / 2 - .5) < .2)
    a = rf.adapt(s, goal, 3e-4)
    uniform = plate(24, load=False)
    uniform.add_point_force((.5, .5), (0, 0, 1.))
    d = uniform.static().compliance
    assert a.reached and abs(a.estimate.value / w - 1) < 3e-4 and a.model.n < uniform.n / 2 and abs(a.estimate.value - w) < abs(d - w) * 1.5
    with pytest.warns(RuntimeWarning, match="is not reached"):
        assert not rf.adapt(s, goal, 1e-9, most=2).reached


def holed(n, p=3, r=.05):
    """Square with a hole under tension; the rules use the variable of a loop, which has another value when the model is refined."""
    m = sc.Model(r=r)
    s = si.Structure.from_shape((m.rect(1., 1., origin=(-.5, -.5, 0)) - m.disk((0, 0, 0), m["r"])).tag("skin"), {"skin": si.isotropic(E, NU, .01)}, elements=n, degree=p)
    f = np.zeros(3)
    for x in (-.5, .5):
        f[0] = np.sign(x)
        s.add_edge_force(on(lambda a, b, c: abs(a - x) < 1e-7), f)
        s.fix(on(lambda a, b, c: abs(a - x) < 1e-7), "z")
        s.fix((x, -.5, 0), "y")
    s.fix((-.5, -.5, 0), "x")
    return s


def test_hole():
    """Stress at the rim against Airy's series: a uniform mesh with more unknowns has a hundred times the error. The loop for the bound of the failure index finds the hole by itself."""
    exact, left = hole_in_square(.05)
    at = lambda s: s.static().measure_gradient(me.resultant("N11"), (.5, .55)).value
    assert left < 1e-4 and np.isclose(hole_in_square(.002)[0], 3, atol=2e-4)
    coarse = holed(10)
    fine, uniform = coarse.refined("holes", .05, levels=4), holed(40)
    assert uniform.n > fine.n and abs(at(fine) / exact - 1) < 2e-4 and abs(at(uniform) / exact - 1) > .02
    a = rf.adapt(coarse.refined("holes", .05, levels=2), rf.StrengthBound(si.strength.von_mises(100.)), 2e-3)
    assert a.reached and a.model.n < 2500 and abs(at(a.model) / exact - 1) < 2e-3


def test_trimmed_gradients():
    """Panel with cutout and blades, refined at the cutout and at a joint: work and buckling load, derivatives by the parameters of the shape against differences on the same mesh."""
    def panel(**k):
        shape, h = cs.panel(**k)
        s = si.Structure.from_shape(shape, {t: si.isotropic(E, NU, si.cad.value(shape.model, x), 2700.) for t, x in h.items()}, size=.08)
        s.clamp(on(lambda x, y, z: abs(x) < 1e-7)), s.fix(on(lambda x, y, z: abs(x - .6) < 1e-7), "yz"), s.add_edge_force(on(lambda x, y, z: abs(x - .6) < 1e-7), (-2e4, 0, 0))
        return s.refined(like=pattern[0]) if pattern else s.refined("holes", .02).refined((.42, .2, 0), .02)
    pattern = []
    s = panel()
    pattern.append(s)
    assert panel(y=.128).n == s.n and all(np.array_equal(a.patch.boxes, b.patch.boxes) for a, b in zip(panel(y=.128).shells, s.shells))
    g, b = s.static().compliance_gradient(), s.buckling(1).gradient()
    for k, x, h in (("y", .13, 1e-6), ("r", .05, 1e-6)):
        a, c = panel(**{k: x + h}), panel(**{k: x - h})
        assert a.n == s.n and np.isclose((a.static().compliance - c.static().compliance) / 2 / h, g.parameters[k], rtol=2e-5)
        assert np.isclose((a.buckling(1).values[0] - c.buckling(1).values[0]) / 2 / h, np.ravel(b.parameters[k])[0], rtol=2e-4)


@pytest.mark.filterwarnings("ignore:ply 2")
@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_varying_laminate(theory):
    """Derivatives by the control values of the fields on a locally refined mesh."""
    at = curved().patch.evaluate([(1., .3)])[0]
    s = lambda x: curved((0, x, 0), theory).refined(at, .4)
    for name in ("compliance", "p-norm", "stress"):
        r, h = RESULTS[name], 1e-4
        assert np.isclose((r(s(h)).value - r(s(-h)).value) / 2 / h, sum(np.sum(r(s(0)).fields[k] * a) for k, a in ALONG.items()), rtol=2e-6)


def test_stresses_between_the_plies():
    """The least squares of the local patches and the interpolation of the others go to the same stresses."""
    def make(P):
        s = si.Shell(P, si.Laminate([si.Ply(.01, 140e9, 10e9, .3, 5e9, 5e9, 4e9, angle=a) for a in (30., -20., 75.)], (0, 1, 0)), theory="shear")
        for e in ("u0", "u1", "v0", "v1"):
            s.fix(e)
        s.add_pressure(-1e4)
        return s
    P, uv = roof(1., .5, 1., 3, 6, 6), [(.3, .4), (.7, .2), (.52, .47)]
    a = make(P)
    for _ in range(2):
        a = a.refined(elements=everything(a))
    b = make(P.refine((3, 3), (4, 4)))
    x, y = (s.interlaminar(s.static().d, uv, True) for s in (a, b))
    assert a.n == b.n and np.abs(x - y).max() < .02 * np.abs(y).max()


def test_supports():
    """Planes of symmetry whose edges have functions of several levels, and a pole beside which the mesh is divided."""
    def quarter(n):
        s = si.Shell(quarter_roof(1., .5, .5, 3, n, n), si.isotropic(E, NU, .01, 2700.))
        s.symmetry("u0"), s.symmetry("v0"), s.fix("v1", "xz"), s.add_pressure(-1e4)
        return s
    exact, a = quarter(12).static().compliance, quarter(4)
    b = a.refined((0, 0, 1.), .2, levels=2)
    assert abs(b.static().compliance / exact - 1) < 2e-4 < abs(a.static().compliance / exact - 1)
    D = E * .01**3 / 12 / (1 - NU**2)
    s = si.Shell(disc(3, 4), si.isotropic(E, NU, .01), theory="shear")
    s.symmetry("v0"), s.symmetry("v1"), s.clamp("u1"), s.add_pressure(1e3)
    s = s.refined((0, 0, 0), .3)
    assert np.isclose(s.displacement(s.static().d, [(1e-9, .4)])[0, 2], 1e3 / 64 / D, rtol=1e-3)


def test_imperfections_and_contact():
    """A refined imperfect shell has the same surface and derivative by the amplitude; contact goes on with the finer points."""
    f = lambda X: .002 * np.sin(3 * X[:, 0] + 1) * np.cos(5 * X[:, 1])

    def shell(a):
        s = si.Shell(roof(1., .5, 1., 3, 5, 5).split([6]), si.isotropic(E, NU, .004))
        for e in ("u0", "u1", "v0", "v1"):
            s.fix(e)
        s.add_pressure(-1e4)
        return s.imperfect(f, a, ["am"]).refined((0, .5, 1.), .05)
    a, uv, h = shell(1.), RNG.random((40, 2)), 1e-3
    b = shell(1. + h)
    assert np.allclose((b.patch.evaluate(uv) - a.patch.evaluate(uv)) / h, a.patch.evaluate(uv, a.patch.dP[0].reshape(-1, 3)), atol=1e-12)
    q = a.calc_fext()
    load = lambda s: s.nonlinear().d[-1] @ q
    assert np.isclose((load(b) - load(shell(1. - h))) / 2 / h, a.nonlinear().gradient(q).parameters["am"], rtol=1e-6)
    s = si.Shell(rect(1., .2, 3, 6, 2), si.isotropic(E, 0., .01))
    s.clamp("u0"), s.add_edge_force("u1", (0, 0, -60.)), s.add_contact(ct.Plane((0, 0, -.007), (0, 0, 1)), density=1)
    t = s.refined((1., .1, 0), .3)
    force = [np.sum(x["pressure"] * x["area"]) for q in (s, t) for x in q.contact_results(q.nonlinear().d[-1])]
    assert t.n > s.n and np.allclose(force, 5, rtol=.01) and abs(force[1] - 5) < abs(force[0] - 5)      # beam theory: 12 N less those of 2 mm, 3 E I w / L^3 = 7 N


def test_refusals():
    s = plate(4)
    for call, word in ((lambda: s.refined("nowhere", .1), "nowhere"), (lambda: s.refined((5., 5., 5.), .1), "no element"), (lambda: s.refined(elements=[99]), "99"), (lambda: s.refined("joints", .1), "joints"),
                       (lambda: s.refined(like=plate(5).refined((.5, .5, 0), .1)), "coarse meshes"), (lambda: s.patch.split([3]).refine((4, 4)), "refine"), (lambda: s.patch.split([3]).greville(), "centres"), (lambda: s.patch.split([3]).edge("u0", 2), "row 2"),
                       (lambda: rf.adapt(s, rf.Compliance(), 0.), "tolerance 0"), (lambda: rf.estimate(s, rf.Compliance()).elements(2.), "share 2")):
        with pytest.raises((ValueError, NotImplementedError), match=word):
            call()
    s.fix([3], "x")
    with pytest.raises(ValueError, match="fix was called with numbers"):
        s.refined((.5, .5, 0), .1)


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_knots_along_one_direction(theory):
    """New knot lines along one direction in shells joined to others and in a trimmed one: the same surface, the same field after the transfer with the same energy, which is balanced again in few iterations; and the wrong uses."""
    sc = pytest.importorskip("structcad")
    m = sc.Model(r=.06)
    skin = m.rect(.6, .4).cut(m.disk((.15, .2, 0), m["r"])).tag("skin")
    web = m.rect(.6, .05).rotate(90, (1, 0, 0), (0, 0, 0)).translate(0, .3, 0).tag("web")
    s = si.Structure.from_shape(m.collect([skin, web]), {"skin": si.isotropic(70e9, .3, .004), "web": si.isotropic(70e9, .3, .003)}, elements=dict(skin=(5, 4), web=(4, 2)), theory=theory)
    s.clamp(lambda e: abs(e.midpoint[0]) < 1e-9), s.add_surface_force("skin", (0, 0, -2000.)), s.add_contact("skin", si.contact.Plane((0, 0, -.005), (0, 0, 1)))
    r = s.quasistatic(step=.25) if theory == "thin" else type("State", (), dict(d=[1e-3 * s.reduction[0] @ np.random.default_rng(1).standard_normal(s.reduction[0].shape[1])]))
    t = s.divided({0: (3, 1), 1: (1, 2)}, {0: ((), (.11,))})
    assert [x.patch.shape for x in t.shells] != [x.patch.shape for x in s.shells] and len(t._contacts) == 1
    e = [len(np.unique(getattr(x.shells[0].patch, k))) - 1 for x in (s, t) for k in "UV"]
    assert e == [5, 4, 15, 5]
    d = s.transfer(r.d[-1], t)
    for a, b, x, y in zip(s.shells, t.shells, s.split(r.d[-1]), t.split(d)):
        uv = np.random.default_rng(0).random((40, 2)) * (a.patch.U[-1] - a.patch.U[0], a.patch.V[-1] - a.patch.V[0]) + (a.patch.U[0], a.patch.V[0])
        assert np.allclose(a.patch.evaluate(uv), b.patch.evaluate(uv), atol=1e-14)
        assert np.allclose(a.displacement(x, uv), b.displacement(y, uv), atol=1e-12 * np.abs(x).max())
        assert np.allclose(a.strains(x, uv)[0], b.strains(y, uv)[0], atol=1e-9 * np.abs(a.strains(x, uv)[0]).max())
    assert np.allclose(s.transfer(r.d[-1], t.divided((1, 2))), t.transfer(d, t.divided((1, 2))), atol=1e-13)
    if theory == "shear":
        return
    w = [x.shells[0].displacement(x.split(q)[0], [(x.shells[0].patch.U[-1], x.shells[0].patch.V[0])])[0, 2] for x, q in ((s, r.d[-1]), (t, t.quasistatic(step=.25).d[-1]))]
    assert np.isclose(*w, rtol=.05)
    with pytest.raises(ValueError, match="differ from each other and from those that exist"):
        s.divided(knots={0: ((np.unique(s.shells[0].patch.U)[1],), ())})
    with pytest.raises(ValueError, match="do not exist"):
        s.divided({5: (2, 1)})
    with pytest.raises(ValueError, match="divided in some places"):
        s.refined("holes").divided((2, 1))

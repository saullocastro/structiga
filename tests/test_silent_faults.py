"""Faults that gave wrong numbers without a word: each test failed before its repair. Derivatives of numbers that were computed with, loads after a step of an optimisation, places on shells that are not joined."""
import warnings

import numpy as np
import pytest
import scipy.linalg as la
import shapes  # noqa: F401  (sets the paths)

import structiga as si
from structiga.dynamics import Point

PLATE = np.array([[(0, 0, 0), (0, 0.6, 0)], [(1, 0, 0), (1, 0.6, 0)]], float)
W = (0.7, 0.4)


def plate(at=(0, 0, 0), elements=(4, 3), section=None, **options):
    return si.Shell(si.Patch(PLATE + at, 1).refine(3, elements), section or si.isotropic(70e9, 0.3, 0.01, 2700, alpha=2e-5), **options)


# ---- numbers with derivatives ----
def test_arithmetic_of_values():
    """Sums, products, quotients and powers, also with the scalars of NumPy on the left, against differences."""
    f = lambda a, b: [a + b, a - b, a * b, a / b, 2 + a, 2 - a, 2 * a, 2 / a, a**2, a**0.5, 2**a, a**b, -a, abs(-a), np.float64(3) * a, np.float64(3) / a, np.float64(3) - a, np.int64(3) + a, a * np.float64(3), np.float64(2)**a, sum([a, b]), 3 * a * b / 2 - 1]
    x, h = np.array([1.3, 0.7]), 1e-6
    r = f(si.Value(x[0], {"a": 1}), si.Value(x[1], {"b": 1}))
    assert np.array_equal(np.array(r, float), f(*x))
    for k, n in enumerate("ab"):
        e = h * np.eye(2)[k]
        assert np.allclose([v.d.get(n, 0.0) for v in r], (np.array(f(*(x + e))) - f(*(x - e))) / (2 * h), rtol=1e-8, atol=1e-9)


def test_loads_that_are_computed():
    """A pressure q * 10, a force F / b, a mass and a stiffness that are products have their part in the gradient."""
    def solve(q):
        s = plate(section=si.isotropic(70e9, 0.3, q * 0.01, 2700))
        s.clamp("u0")
        s.add_pressure(q * 10), s.add_edge_force("u1", (0, 0, 3 / q), total=True), s.add_spring((1, 0.5), np.float64(1e4) * q, "z"), s.add_mass((0.5, 0.5), 2 * q), s.add_gravity((0, 0, -q**2))
        return s.static().displacement_gradient(W, "z")
    d = (solve(1.0001).value - solve(0.9999).value) / 2e-4
    assert solve(si.Value(1.0, {"q": 1})).parameters["q"] == pytest.approx(d, rel=1e-6)


def test_values_without_a_term_in_the_gradients_are_refused():
    from structiga.joints import Curve
    from structiga.transfer import ForcePoints
    v, two = si.Value(1e-3, {"q": 1}), si.Structure([plate(), plate((1, 0, 0))])
    s, times = plate(), dict(times=[0, 1e-3], step=1e-3)
    s.clamp("u0")
    c = s.without_loads()
    c.add_pressure(1.0)
    for call in (lambda: s.fix("u1", "z", v), lambda: s.fix("u1", "normal", v), lambda: s.constrain(np.eye(1, s.n), [v]), lambda: two.add_support(Curve(0, [[1.0, 0.5]]), "z", value=v), lambda: s.add_spring(W, 1.0, (0, 1, v)),
                 lambda: s.add_transfer(ForcePoints([(1, 0.3, 0)]), [(0, 0, v)]), lambda: s.transient(loads=[(c, lambda t: v)], **times), lambda: s.harmonic([50.0], loads=[(c, v)], structural=0.01), lambda: s.harmonic([50.0], structural=v),
                 lambda: s.transient(damping=(0, v), **times)):
        with pytest.raises(ValueError, match="depends on 'q', but the gradients do not contain"):
            call()


# ---- the next step of an optimisation ----
@pytest.mark.parametrize("several", [False, True])
def test_fields_of_loads_in_the_next_design(several):
    """with_fields gives the loads the new numbers as well, on shells and structures, and in a model that is refined afterwards."""
    ply = dict(E1=140e9, E2=10e9, nu12=.3, G12=5e9, G13=5e9, G23=3e9, rho=1600)

    def new(a, H):
        lam = si.Laminate([si.Ply(si.FunctionField(lambda x, H: 1e-3 * (1 + H * x[:, 0]), H=H), angle=si.SplineField("a", a, degree=1), **ply)])
        parts = [plate((k, 0, 0), section=lam) for k in range(1 + several)]
        parts[0].clamp("u0")
        for s in parts:
            s.add_pressure(si.FunctionField(lambda x, H: H * x[:, 0], H=H))
        m = si.Structure(parts) if several else parts[0]
        parts[-1].add_edge_force("u1", (0, 0, si.FunctionField(lambda x, H: H**2 * x[:, 1], H=H)))
        return m
    a = np.array([[10.0, 40.0], [20.0, -30.0]])
    m, want = new(a, 1.0).with_fields(a=a + 5, H=1.4), new(a + 5, 1.4)
    for x, y in ((m, want), (m.refined("supports"), want.refined("supports"))):
        x, y = x.static(), y.static()
        assert x.compliance == pytest.approx(y.compliance, rel=1e-12)
        assert x.compliance_gradient().parameters["H"] == pytest.approx(y.compliance_gradient().parameters["H"], rel=1e-10)


def test_numbers_that_cannot_be_renewed():
    """A name that belongs to a Value as well would change one place and not the other."""
    s = plate(section=si.isotropic(70e9, 0.3, 0.01, h_name="H"))
    s.add_pressure(si.FunctionField(lambda x, H: H * x[:, 0], H=1.0))
    with pytest.raises(ValueError, match="build the model again"):
        s.with_fields(H=2.0)
    ply = dict(E1=140e9, E2=10e9, nu12=.3, G12=5e9, G13=5e9, G23=3e9)
    s = plate(section=si.Laminate([si.Ply(si.Value(1e-3, {"t": 1}), angle=si.SplineField("a", [[10.0, 40.0], [20.0, -30.0]], degree=1), **ply)]))
    with pytest.raises(ValueError, match="build the model again"):
        s.with_fields(t=2e-3)


# ---- places ----
def test_places_on_shells_that_are_not_joined():
    """Two plates cross without a joint: the place on both has two displacements, so the shell must be named. At a joint it need not."""
    from structiga.dynamics import Point
    a, b = plate(), si.Shell(si.Patch([[(.5, 0, -.5), (.5, .6, -.5)], [(.5, 0, .5), (.5, .6, .5)]], 1).refine(3, (4, 3)), si.isotropic(70e9, .3, .01, 2700))
    a.clamp("u0"), b.clamp("u0"), a.add_pressure(1e3)
    m, x = si.Structure([b, a]), (0.5, 0.3, 0.0)
    r = m.static()
    for call in (lambda: m.displacement(r.d, x), lambda: m.add_spring(x, 1e3), lambda: m.add_mass(x, 1.0), lambda: r.displacement_gradient(x, "z"), lambda: Point(x, "z")._load(m)):
        with pytest.raises(ValueError, match="not joined there"):
            call()
    assert m.displacement(r.d, x, shell=1)[0, 2] == pytest.approx(a.displacement(m.split(r.d)[1], (.5, .5))[0, 2], rel=1e-12)
    m = si.Structure([plate(), plate((1, 0, 0)), plate((1, 0.6, 0))])
    assert m.displacement(np.ones(m.n), [(1, 0, 0), (1, 0.3, 0), (1, 0.6, 0), (1.4, 0.6, 0)]).shape == (4, 3)      # ends of joints, and a corner of two shells that meet in a third


def test_places_in_cutouts_of_a_single_shell():
    """The shells of a CAD shape know their outline too, when they are asked themselves."""
    sc = pytest.importorskip("structcad")
    m = sc.Model()
    s_shape = m.rect(1, 1) - m.disk(0.1, (0.5, 0.5, 0))
    s = si.Structure.from_shape(s_shape, si.isotropic(70e9, 0.3, 0.01), size=0.25).shells[0]
    with pytest.warns(UserWarning, match="cutout"):
        s.add_point_force((0.55, 0.5), (0, 0, 1.0))
    with pytest.warns(UserWarning, match="cutout"):
        s.strains(np.zeros(s.n), (0.55, 0.5))
    with pytest.raises(ValueError, match="cutout"):
        s.locate((0.55, 0.5, 0))
    with warnings.catch_warnings():                             # points of the means over the area, some beyond the outline, are no places that somebody asked for
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", si.AccuracyWarning)      # the mesh is coarse, but that is not the matter here
        t = si.Structure.from_shape(s_shape, si.isotropic(70e9, 0.3, 0.01), size=0.25)
        t.clamp(lambda e: abs(e.midpoint[0]) < 1e-9), t.add_edge_force(lambda e: abs(e.midpoint[0] - 1) < 1e-9, (1e3, 0, 0))
        t.static().measure_gradient(si.measures.von_mises(1.0), how="integral")


@pytest.mark.parametrize("kind", ["result", "force", "spring", "mass", "support", "time", "stress"])
def test_points_in_space_when_the_model_is_made_again(kind):
    """The derivative is that of the model built again by the same lines: a point given by numbers stays, one given by expressions or values moves; at the rim of a hole that grows as well. Before, all kept their (u, v)."""
    sc = pytest.importorskip("structcad")
    from structiga import measures
    from structiga.dynamics import Point

    def solve(how, w=1.0, r=0.1):
        m = sc.Model(w=w, r=r)
        s = si.Structure.from_shape(m.rect(m["w"], .6) - m.disk(m["r"], (.35, .3, 0)), si.isotropic(70e9, .3, .01, 2700), size=.15)            # not 0.2: there the number of elements changes at w = 1
        s.fix(lambda e: abs(float(e.midpoint[0])) < 1e-9 or abs(float(e.midpoint[1])) < 1e-9, "xyz")
        R = si.Value(r, {"r": 1})
        X = dict(numbers=(.8, .5, 0), expressions=(.8 * m["w"], .5, 0), rim=(.35 + R * np.cos(.7), .3 + R * np.sin(.7), 0))[how]
        s.add_pressure(lambda f: True, 1e3)
        if kind == "force":
            s.add_point_force(X, (0, 0, 100.0))
        elif kind == "support":
            s.fix(X, "z")
        elif kind in ("spring", "mass"):
            getattr(s, "add_" + kind)(X, 1e5 if kind == "spring" else 10.0)
        if kind == "mass":
            return s.frequencies(1).gradient(0)
        if kind == "time":
            return s.transient([0, .002], step=1e-3, linear=True).gradient(Point(X, "z"))
        a = s.static()
        return a.displacement_gradient(X, "z") if kind == "result" else a.measure_gradient(measures.von_mises(1.0), X) if kind == "stress" else a.compliance_gradient()
    for how in ("numbers", "expressions", "rim"):
        g = solve(how).parameters
        for n, x in (("w", 1.0), ("r", 0.1)):
            v = [solve(how, **{n: x + k * 2e-4}).value for k in (-2, -1, 1, 2)]
            assert g[n] == pytest.approx((v[0] - 8 * v[1] + 8 * v[2] - v[3]) / 24e-4, rel=2e-7), (how, n)


def test_a_force_of_a_single_shell_at_a_point_that_slides():
    """Its place is fixed in (u, v), so a point in space that the material passes is refused."""
    P = PLATE + 0.0
    s = si.Shell(si.Patch(P, 1, names=("w",), dP=np.array([P * (1, 0, 0)])).refine(3, 4), si.isotropic(70e9, .3, .01))
    s.add_point_force((0.8, 0.5), (0, 0, 1)), s.add_point_force((1, 0.6, 0), (0, 0, 1))
    with pytest.raises(ValueError, match="moves over the shell"):
        s.add_point_force((0.8, 0.3, 0), (0, 0, 1))


@pytest.mark.parametrize("word", ["normal", "across", "along", "face"])
def test_a_displacement_along_opposite_directions(word):
    """Two faces of one plane with opposite normals: a displacement along the normal of the common edge tore them apart, 1 mm up and 1 mm down."""
    sc = pytest.importorskip("structcad")

    def make(turned):
        m = sc.Model()
        x = (1., .4) if turned else (.4, 1.)
        a, b = m.line((0, 0, 0), (.4, 0, 0)).extrude((0, .5, 0)).tag("a"), m.line((x[0], 0, 0), (x[1], 0, 0)).extrude((0, .5, 0)).tag("b")
        s = si.Structure.from_shape(m.fragment([a, b]), si.isotropic(70e9, .3, .002), size=.1)
        s.fix(lambda e: abs(e.midpoint[1] - .5) < 1e-9, "x")
        return s
    where = (lambda e: abs(e.midpoint[0] - .4) < 1e-9) if word != "face" else ["a", "b"]
    s = make(False)
    s.fix(lambda e: abs(e.midpoint[1] - .5) < 1e-9, "y"), s.fix(lambda e: abs(e.midpoint[0]) < 1e-9, "z", value=1e-3)
    s.fix(where, "normal" if word == "face" else word, value=1e-3)
    if word in ("normal", "face"):
        d = s.static().d
        assert np.allclose([s.displacement(d, (.4, .1, 0), shell=i)[0][2] for i in (0, 1)], 1e-3, rtol=1e-6)
    s = make(True)
    if word == "along":
        s.fix(where, word, value=1e-3)                         # the edge runs in the same direction on both
        return
    with pytest.raises(ValueError, match="opposite directions"):
        s.fix(where, "normal" if word == "face" else word, value=1e-3)
    make(True).fix(where, "normal" if word == "face" else word)     # without a displacement the sign does not matter


def test_springs_do_not_damp_in_flutter():
    """Beck's column with a spring at half its length and a damping by the stiffness: flutter damped the spring as well, unlike transient and harmonic, and found 24.5 instead of 19.1."""
    def column(k=20., h=.01):
        s = si.Shell(si.Patch([[(0, 0, 0), (0, .1, 0)], [(1, 0, 0), (1, .1, 0)]], 1).refine(4, (8, 1)), si.isotropic(12 / h**3, 0., si.Value(h, {"h": 1}), 1 / h))
        s.clamp("u0"), s.add_spring((.5, .5), si.Value(k, {"k": 1}), "z"), s.add_edge_force("u1", (-1, 0, 0), True)
        return s
    s, damping = column(), (0., .05)
    r = s.flutter(damping, modes=12)
    # the same from the matrices, with the damping that the vibrations have
    T, one = s.reduction[0], np.zeros(s.n)
    w = Point((1., .5), "z")
    load = s.without_loads()
    load.add_point_force((1., .5), (0, 0, 1.))
    K, M, A, C = ((T.T @ x @ T).toarray() for x in (s.calc_K0(), s.calc_M(), s.calc_KL() - s.calc_KG(s.static().d), column(1e-9).calc_K0()))
    q, n = T.T @ load.calc_fext(), len(K)
    assert np.isclose(abs(q @ np.linalg.solve(K + 1j * 9. * .05 * C - 81. * M, q)), s.harmonic([9.], loads=[(load, 1.)], damping=damping).value(w, 9.), rtol=1e-8)
    grows = lambda f: la.eigvals(np.block([[np.zeros((n, n)), np.eye(n)], [-np.linalg.solve(M, K - f * A), -np.linalg.solve(M, .05 * C)]])).real.max()
    assert r.kind == "flutter" and grows(r.load_factor * .999) < 1e-3 * abs(grows(1.1 * r.load_factor)) < grows(r.load_factor * 1.001)
    g = r.gradient().parameters["k"]
    assert np.isclose((column(20.02).flutter(damping, modes=12).load_factor - column(19.98).flutter(damping, modes=12).load_factor) / .04, g, rtol=1e-5)


def test_energy_of_a_shell_with_springs_and_contact():
    """The energy of a single shell had no springs and contacts: the energies of a vibration with a spring rose to the 27fold and fell again."""
    s = si.Shell(si.Patch([[(0, 0, 0), (0, .1, 0)], [(1, 0, 0), (1, .1, 0)]], 1).refine(3, (4, 1)), si.isotropic(70e9, .3, .004, 2700))
    s.clamp("u0"), s.add_spring((1., .5), 3e3, "z"), s.add_mass((1., .5), .4)
    load = s.without_loads()
    load.add_point_force((1., .5), (0, 0, 60.))
    start = load.nonlinear(initialInc=.5, absTOL=1e-10).d[-1]
    e = s.transient([0, .02, .04], step=1e-3, start=start, dissipation=1.).energies()
    assert np.allclose(e["total"], e["total"][0], rtol=1e-3) and e["strain"][0] > .5 * 3e3 * s.displacement(start, (1., .5))[0, 2]**2
    s.add_contact(si.contact.Plane((0, 0, -.004)))
    s.add_pressure(-400.)
    d = s.nonlinear(initialInc=.5).d[-1]
    a = 1e-7 * np.random.default_rng(0).standard_normal(s.n)
    assert np.sum(s.contact_results(d)[0]["pressure"]) > 0 and np.isclose((s.energy(d + a) - s.energy(d - a)) / 2, s.calc_fint(d) @ a, rtol=1e-3)

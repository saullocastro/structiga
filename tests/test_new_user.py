"""What a new user types first: places as points in space, lists of edges, loads that depend on the design, and guesses that are refused with the remedy."""
import warnings

import numpy as np
import pytest

from shapes import si

sc = pytest.importorskip("structcad")
ISO = si.isotropic(70e9, .3, .005, 2700, limit=300e6)
EDGES = ["u0", "u1", "v0", "v1"]
x_is = lambda x: lambda e: abs(e.midpoint[0] - x) < 1e-9


def plate(theory="thin"):
    return si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(2, 0, 0), (2, 1, .1)]], 1).refine(3, (6, 4)), ISO, theory=theory)


def panel(**k):
    m = sc.Model(L=1., b=.4)
    skin = (m.rect(m["L"], m["b"]) - m.disk(.05, (.5, .1, 0))).tag("skin")
    blade = m.line((0, .2, 0), (m["L"], .2, 0)).extrude((0, 0, .04)).tag("blade")
    return si.Structure.from_shape(m.fragment([skin, blade]), ISO, size=.1, **k)


def test_points_in_space():
    """A point (x, y, z) gives what its parameters give, for all functions that take a place."""
    from structiga import measures, refinement as rf
    from structiga.dynamics import Point
    s = plate()
    s.clamp("u0"), s.add_pressure(1e3)
    r, uv = s.static(), (.3, .6)
    X = s.patch.evaluate(uv)[0]
    assert np.allclose(s.locate(X)[1], uv, atol=1e-10)
    for f in (lambda x: s.displacement(r.d, x), lambda x: s.stresses(r.d, x)[..., :3], lambda x: s.resultants(r.d, x)[0], lambda x: r.displacement_gradient(x, "z").value, lambda x: r.measure_value(measures.von_mises(1.), x),
              lambda x: rf.estimate(s, rf.Displacement(x, "z")).value, lambda x: rf.estimate(s, rf.PointResult(measures.von_mises(1.), x)).error, lambda x: abs(s.harmonic([20.], structural=.02).amplitude(Point(x, "z")))):
        assert np.allclose(f(X), f(uv), rtol=1e-7)


def test_points_of_a_cad_shape():
    s = panel()
    s.clamp(x_is(0)), s.add_pressure("skin", 1e3)
    d = s.static().d
    X = np.array([(.3, .1, 0), (.3, .35, 0), (.7, .2, .03)])
    n, uv = s.locate(X)
    assert {i in s.shells_at("skin") for i in n[:2]} == {True} and n[2] in s.shells_at("blade")
    assert np.allclose(s.displacement(d, X), [s.displacement(d, p, shell=i)[0] for p, i in zip(uv, n)], atol=1e-15)
    on_joint = (.3, .2, 0)
    assert s.displacement(d, on_joint).shape == (1, 3)                   # one displacement, but several stresses
    with pytest.raises(ValueError, match="belongs to the shells"):
        s.stresses(d, on_joint)
    assert s.stresses(d, on_joint, shell="blade").shape == (1, 1, 3, 5)
    with pytest.raises(ValueError, match="cutout"):
        s.displacement(d, (.5, .1, 0))
    with pytest.raises(ValueError, match="0.01 away"):
        s.displacement(d, (.3, .1, .01))
    i = s.locate((.3, .1, 0))[0][0]
    with pytest.warns(UserWarning, match="cutout"):                      # the parameters of the middle of the hole
        s.displacement(d, s.shells[i].patch._closest(np.array([[.5, .1, 0]]))[0], shell=i)


def test_point_on_a_round_outline():
    """Points on a circle lie outside the polygon that stands for it."""
    m, f = sc.Model(), np.linspace(0, 6.28, 101)
    s = si.Structure.from_shape(m.disk(1.), ISO, size=.3)
    assert len(s.locate(np.c_[np.cos(f), np.sin(f), 0 * f])[1]) == 101


def test_support_and_force_inside_a_face():
    """A position that is no vertex: against a shell whose patch has the point (u, v)."""
    m = sc.Model()
    s = si.Structure.from_shape(m.rect(2, 1), ISO, elements=(12, 6))
    q = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(2, 0, 0), (2, 1, 0)]], 1).refine(3, (12, 6)), ISO)
    s.clamp(x_is(0)), s.add_point_force((1.3, .4, 0), (0, 0, 100.))
    q.clamp("u0"), q.add_point_force((1.3, .4, 0), (0, 0, 100.))
    assert np.allclose(s.displacement(s.static().d, (2, 1, 0)), q.displacement(q.static().d, (2, 1, 0)), rtol=1e-3)          # two kinds of clamp
    s.fix((1.3, .4, 0), "z")
    assert abs(s.displacement(s.static().d, (1.3, .4, 0))[0, 2]) < 1e-4 * abs(q.displacement(q.static().d, (1.3, .4, 0))[0, 2])


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_lists_of_edges(theory):
    a, b = plate(theory), plate(theory)
    a.clamp(["u0", "v0"]), a.fix(["u1", "v1"], "z"), a.add_edge_force(["u1", "v1"], (1., 0, 0))
    for e in ("u0", "v0"):
        b.clamp(e)
    for e in ("u1", "v1"):
        b.fix(e, "z"), b.add_edge_force(e, (1., 0, 0))
    if theory == "shear":
        a.fix_shear(["u1", "v1"], "along"), b.fix_shear("u1", "v"), b.fix_shear("v1", "u")
    assert np.array_equal(a.static().d, b.static().d)
    assert a.refined("supports").n > a.n                                 # lists are repeated on other meshes


LOADS = {"edge": lambda s, q: s.add_edge_force("u1", (0, q, q)), "turned edge": lambda s, q: s.add_edge_force("u1", (0, 0, q), follower=True), "point": lambda s, q: s.add_point_force((1, 1), (q, 0, q)), "pressure": lambda s, q: s.add_pressure(q),
         "follower": lambda s, q: s.add_pressure(q, follower=True), "gravity": lambda s, q: s.add_gravity((0, 0, q)), "turned": lambda s, q: s.add_surface_force((0, q, q), follower=True), "moment": lambda s, q: s.add_edge_moment("u1", q)}


@pytest.mark.parametrize("kind", LOADS)
def test_loads_that_depend_on_the_design(kind):
    """A Value as a load: linear and nonlinear displacement against differences."""
    def solve(x):
        s = plate()
        s.clamp("u0"), LOADS[kind](s, si.Value(100 * x**2, {"x": 200 * x}))
        return s, s.static(), s.nonlinear(initialInc=1., relTOL=1e-10)
    s, a, b = solve(1.)
    value = lambda x: np.array([(lambda s, a, b: (s.displacement(a.d, (1, 1))[0, 2], s.displacement(b.d[-1], (1, 1))[0, 2]))(*solve(x))])[0]
    for h in (1e-3, 1e-4):
        d = (value(1 + h) - value(1 - h)) / 2 / h
        assert np.allclose([r.displacement_gradient((1, 1), "z").parameters["x"] for r in (a, b)], d, rtol=30 * h**2 + 1e-7)


def test_force_per_length_of_a_changing_edge():
    """A total force F on an edge of the length b is F / b, whose derivative belongs to the gradient."""
    def solve(b, like=None):
        m = sc.Model(b=b)
        s = si.Structure.from_shape(m.rect(1, m["b"]) - m.disk(.05, (.5, .15, 0)), ISO, **(dict(size=.1) if like is None else dict(elements=like.elements)))
        s.clamp(x_is(0)), s.add_edge_force(x_is(1), (0, 0, si.cad.value(m, 300 / m["b"])))
        return s
    s = solve(.3)
    g = s.static().compliance_gradient().parameters["b"]
    for h in (1e-3, 1e-4):
        assert g == pytest.approx((solve(.3 + h, s).static().compliance - solve(.3 - h, s).static().compliance) / 2 / h, rel=20 * h**2 + 1e-6)
    b = solve(.3)
    b = b.without_loads()
    b.add_edge_force(x_is(1), (-1000., 0, 0))
    v = b.without_loads()
    v.add_edge_force(x_is(1), (si.Value(-1000., {"P": -1.}), 0, 0))
    assert v.buckling(1).gradient(0).parameters["P"] == pytest.approx(-b.buckling(1).values[0] / 1000., rel=1e-8)


def test_gradients_of_a_second_load_case():
    """The curves of a load case from without_loads have other numbers in the kernel than in the model: this failed, or would have taken another edge."""
    s = panel()
    s.clamp(x_is(0)), s.add_edge_force(x_is(1), (1., 0, 0)), s.add_edge_force(lambda e: abs(e.midpoint[1]) < 1e-9, (0, 0, 1.))
    a, b = s.without_loads(), panel()
    b.clamp(x_is(0))
    for q in (a, b):
        q.add_edge_force(x_is(1), (0, 0, 1.))
    a, b = (q.static().compliance_gradient().parameters for q in (a, b))
    assert a["L"] == pytest.approx(b["L"], rel=1e-9) and a["b"] == pytest.approx(b["b"], rel=1e-9)


def test_solid_and_numbers_of_elements():
    m = sc.Model()
    with pytest.warns(UserWarning, match="midsurface"):                  # the skin of a box in the place of a plate
        si.Structure.from_shape(m.box(1, 1, .005), ISO, size=.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        si.Structure.from_shape(m.box(1, 1, .5), ISO, size=.5)
    with pytest.raises(ValueError, match="size="):                       # was taken for less than one element
        si.Structure.from_shape(m.rect(1, 1), ISO, .2)


def test_temperature_of_faces():
    hot = si.isotropic(70e9, .3, .005, alpha=2e-5)
    m = sc.Model()
    s = si.Structure.from_shape(m.rect(1, 1), hot, elements=6)
    s.fix(x_is(0), "x"), s.fix((0, 0, 0), "xyz"), s.fix((0, 1, 0), "z"), s.fix((1, 0, 0), "z")
    s.add_temperature(lambda f: True, 50.)
    assert s.displacement(s.static().d, (1, .5, 0))[0, 0] == pytest.approx(2e-5 * 50, rel=1e-5)


def test_temperature_without_expansion():
    with pytest.warns(UserWarning, match="alpha"):
        plate().add_temperature(10.)


def clamped():
    s = plate()
    s.clamp("u0"), s.add_pressure(1.)
    return s


@pytest.mark.parametrize("error, call, text", [
    (TypeError, lambda s: si.isotropic(70e9, .3, t=.1), "the thickness is h"),
    (TypeError, lambda s: si.Structure.from_shape(sc.Model().rect(1, 1), ISO, mesh_size=.1), "is size"),
    (TypeError, lambda s: si.Structure.from_shape([sc.Model().rect(1, 1)], ISO), "fragment"),
    (TypeError, lambda s: si.FunctionField(lambda X, a: a, dict(a=1.)), "by name"),
    (TypeError, lambda s: si.FunctionField(lambda X, a: a), "'a'"),
    (TypeError, lambda s: s.static().strength("tsai_wu"), "with parentheses"),
    (TypeError, lambda s: si.refinement.estimate(s, "displacement"), "Displacement"),
    (AttributeError, lambda s: s.static().stresses, "model.stresses"),
    (AttributeError, lambda s: s.frequencies(1).hertz, "2 pi"),
    (KeyError, lambda s: s.static().compliance_gradient().parameters["h"], "h_name"),
    (ValueError, lambda s: s.clamp("u0", "u1"), "one list"),
    (ValueError, lambda s: s.add_edge_moment("u1", lambda X: X[:, 0]), "can be functions"),
    (ValueError, lambda s: s.add_edge_force("u1", lambda X: X), "write .0, 0, function"),
    (ValueError, lambda s: s.nonlinear(steps=10), "initialInc"),
    (ValueError, lambda s: s.add_edge_force("u1", (0, si.Value(1., {"a": 1.}), 1.), follower=True), "direction"),
    (ValueError, lambda s: panel().add_pressure(5.), "faces come first"),
    (ValueError, lambda s: panel().clamp(x_is(7)), "midpoints"),
    (ValueError, lambda s: panel().stresses(np.zeros(panel().n), (.5, .5), shell="skin"), "belong to one")])
def test_refused_with_the_remedy(error, call, text):
    with pytest.raises(error, match=text):
        call(clamped())

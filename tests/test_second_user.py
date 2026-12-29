"""What the second test with the eyes of a new user brought to light: results that were wrong without a word."""
import warnings

import numpy as np
import pytest

import shapes  # noqa: F401  sets the paths
import structiga as si
from structiga.model import LinearState

at = lambda i, x: lambda e: abs(e.midpoint[i] - x) < 1e-9


def flat(a, b, p, n):
    return si.Patch([[(0, 0, 0), (0, b, 0)], [(a, 0, 0), (a, b, 0)]], degree=1).refine(p, n)


def test_section_forces_of_a_bent_panel_balance_the_load():
    """The load acts beside the axis of the panel, which bends: the terms of second order of its slope showed 5 % more force than there is."""
    sc = pytest.importorskip("structcad")
    m = sc.Model()
    skin, blade = m.rect(1, 0.6).tag("skin"), m.line((0, 0.1, 0), (1, 0.1, 0)).extrude((0, 0, 0.04)).tag("blade")
    s = si.Structure.from_shape(m.fragment([skin, blade]), {t: si.isotropic(70e9, 0.3, h, direction=(1, 0, 0)) for t, h in (("skin", 0.002), ("blade", 0.003))}, size=0.05)
    s.clamp(at(0, 0))
    s.add_edge_force(lambda e: at(0, 1)(e) and at(2, 0)(e), (1e4, 0, 0))
    d = s.static().d
    x, w = np.polynomial.legendre.leggauss(8)

    def force(d, **options):
        r = 0.0
        for p, q, tag in (((0.7, 0, 0), (0.7, 0.1, 0), "skin"), ((0.7, 0.1, 0), (0.7, 0.6, 0), "skin"), ((0.7, 0.1, 0), (0.7, 0.1, 0.04), "blade")):
            p, q = np.array(p), np.array(q)
            r += s.resultants(d, (p + q) / 2 + x[:, None] * (q - p) / 2, shell=tag, **options)[0][:, 0] @ w * np.linalg.norm(q - p) / 2
        return r

    assert abs(force(d) / 6000 - 1) < 2e-4
    assert force(np.array(d)) > 6100 and force(d, linear=False) == force(np.array(d))


def test_linear_states_are_remembered():
    s = si.Shell(flat(1, 1, 3, 4), si.isotropic(70e9, 0.3, 0.01, 2700))
    s.clamp("u0"), s.add_edge_force("u1", (0, 0, 2e3))
    d, mode, path = s.static().d, s.frequencies(1).modes[:, 0], s.nonlinear(initialInc=0.5).d[-1]
    twice, mixed = d.copy(), d.copy()
    twice *= 2
    mixed += path
    for x in (d, mode, 2 * d, d / 3, -d, d + mode, d[3:9], twice):
        assert isinstance(x, LinearState)
    for x in (path, d + path, path - d, np.array(d), np.concatenate([d, path]), d * d, np.sin(d), mixed):
        assert not isinstance(x, LinearState)
    uv = (0.4, 0.3)
    for f in (s.strains, s.resultants, s.stresses, s.interlaminar):
        first = lambda r: np.asarray(r[0] if isinstance(r, tuple) else r)
        assert np.array_equal(first(f(d, uv)), first(f(np.array(d), uv, linear=True)), equal_nan=True)
        assert np.array_equal(first(f(path, uv)), first(f(path, uv, linear=False)), equal_nan=True)
        assert not np.array_equal(first(f(d, uv)), first(f(d, uv, linear=False)), equal_nan=True)
    assert s.energy(d) == s.energy(np.array(d))                 # always the energy of the exact strains
    assert abs(si.measures.resultant("N11").values(s, d, [uv]).item()) < 1e-6 * si.measures.resultant("N11").values(s, np.array(d), [uv]).item()


def test_numbers_of_another_design_are_refused():
    """The best A-frame of a given volume under a load at its ridge stands at 45 degrees; with the thickness of the first design the optimum was 41 % too high."""
    sc = pytest.importorskip("structcad")
    m = sc.Model(H=0.3)
    first = m.polyline([(-0.5, 0, 0), (0, 0, m["H"]), (0.5, 0, 0)]).extrude((0, 0.2, 0))
    t = 1e-3 / (0.25 + m["H"]**2)**0.5

    def frame(H, thickness):
        shape = first.rebuild(H=H)
        s = si.Structure.from_shape(shape, si.isotropic(70e9, 0.0, thickness(shape)), size=0.1)
        s.fix(at(2, 0)), s.add_edge_force(at(0, 0), (0, 0, -1e3), total=True)
        return s

    old, new = lambda shape: si.cad.value(m, t), lambda shape: si.cad.value(shape.model, t)
    with pytest.raises(ValueError, match="H = 0.3, but the shape has H = 0.5.*shape.model"):
        frame(0.5, old)
    s = frame(0.3, old)                                          # the same design: nothing to refuse
    with pytest.raises(ValueError, match="add_edge_force: a number"):
        frame(0.5, new).add_edge_force(at(2, 0), (0, 0, 2 * si.cad.value(m, m["H"])))
    g, C = frame(0.5, new).static().compliance_gradient().parameters["H"], frame(0.5, new).static().compliance
    assert abs(g) < 1e-4 * C                                     # the optimum
    dC = (frame(0.401, new).static().compliance - frame(0.399, new).static().compliance) / 2e-3
    assert abs(frame(0.4, new).static().compliance_gradient().parameters["H"] / dC - 1) < 1e-4
    assert s.static().compliance > C


def _two_halves(turned=True):
    """A plate of two halves; the normals of extruded lines are opposite if they are drawn from opposite edges."""
    sc = pytest.importorskip("structcad")
    m = sc.Model()
    left = m.line((0, 0, 0), (0, 1, 0)).extrude((0.5, 0, 0)).tag("left")
    right = (m.line((1, 0, 0), (1, 1, 0)).extrude((-0.5, 0, 0)) if turned else m.line((0.5, 0, 0), (0.5, 1, 0)).extrude((0.5, 0, 0))).tag("right")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "fragment: sheets with their normals")                    # structCAD says it too; here it is meant
        plate = m.fragment([left, right])
    s = si.Structure.from_shape(plate, si.isotropic(70e9, 0.3, 0.01, alpha=1e-5), size=0.12)
    s.fix(lambda e: min(abs(e.midpoint[0]), abs(e.midpoint[0] - 1), abs(e.midpoint[1]), abs(e.midpoint[1] - 1)) < 1e-9)
    return s


def _middle(s):
    return s.displacement(s.static().d, (0.5, 0.5, 0), shell="left")[0, 2]


def test_pressures_that_push_against_each_other(recwarn):
    exact = 0.00406235 * 1e3 / (70e9 * 1e-6 / 12 / 0.91)         # Timoshenko
    one = _two_halves(False)
    one.add_pressure(lambda f: True, 1e3)
    assert not recwarn.list and abs(abs(_middle(one)) / exact - 1) < 1e-3
    with pytest.warns(UserWarning, match="opposite to those.*along="):
        s = _two_halves()
        s.add_pressure(lambda f: True, 1e3)
    assert abs(_middle(s)) < 1e-4 * exact
    recwarn.clear()
    for p in (1e3, lambda x: 1e3 + 0 * x[:, 0], si.Value(1e3, {"p": 1}), si.FunctionField(lambda x, p: p + 0 * x[:, 0], p=1e3)):
        s = _two_halves()
        s.add_pressure(lambda f: True, p, along=(0.1, 0, -1))
        assert abs(_middle(s) / -exact - 1) < 1e-3
    s = _two_halves()
    s.add_pressure("left", 1e3)                                  # one face alone has nothing against it
    assert not recwarn.list
    with pytest.raises(ValueError, match="a vector"):
        s.add_pressure("left", 1.0, along=2)
    with pytest.warns(UserWarning, match="slope of the temperature"):
        s.add_temperature(lambda f: True, 0.0, 10.0)
    with pytest.warns(UserWarning, match="transferred pressure"):
        s.add_transfer(si.transfer.PressurePoints([(0, 0, 0), (1, 0, 0), (0, 1, 0)]), [1e3] * 3)
    with pytest.warns(UserWarning, match="plies and the offset"):
        si.Structure.from_shape(s.shape, si.isotropic(70e9, 0.3, 0.01, offset=0.005), size=0.2)


def test_pressure_follows_the_normals_of_a_solid(recwarn):
    """Three pairs of sides of a cube under inner pressure move alike, outwards; the shell of the bottom has its normal inside."""
    sc = pytest.importorskip("structcad")
    s = si.Structure.from_shape(sc.Model().box(1, 1, 1), si.isotropic(70e9, 0.3, 0.01), size=0.25)
    s.fix((0, 0, 0)), s.fix((1, 0, 0), "yz"), s.fix((0, 1, 0), "z")
    s.add_pressure(lambda f: True, 1e3)
    assert not recwarn.list
    r = s.static()
    u = [np.dot(s.displacement(r.d, np.array(X, float))[0] - 0.0, n) for X, n in (((.5, .5, 0), (0, 0, -1)), ((.5, .5, 1), (0, 0, 1)), ((.5, 0, .5), (0, -1, 0)), ((0, .5, .5), (-1, 0, 0)))]
    assert min(u) > 0 and np.ptp(u) < 2e-2 * max(u)
    with pytest.raises(ValueError, match="one side of this vector"):
        t = si.Structure.from_shape(sc.Model().cylinder(1, 1), si.isotropic(70e9, 0.3, 0.01), size=0.5)
        t.add_pressure(lambda f: True, 1.0, along=(1, 0, 0))


def _skin(order, n, blade, place=None):
    quad = lambda a, b, c, d, k: si.Patch([[a, b], [c, d]], degree=1).refine(3, k)
    p = [quad((0, 0, 0), (0, .4, 0), (1, 0, 0), (1, .4, 0), (2 * n, n)), quad((0, .4, 0), (0, 1, 0), (1, .4, 0), (1, 1, 0), (2 * n, n + 1)), quad((0, .4, 0), (0, .4, .15), (1, .4, 0), (1, .4, .15), (2 * n, 2))]
    s = [si.Shell(q, si.isotropic(70e9, 0.3, h)) for q, h in zip(p, (0.01, 0.02, 0.005))][:3 if blade else 2]
    for x in s:
        x.clamp("u0")
    for x in s[:2]:
        x.add_pressure(1e3)
    s = si.Structure([s[i] for i in order])
    if place:
        s.add_spring(place, 1e6, "z")
    return s


@pytest.mark.parametrize("place", [(0.5, 0.4, 0), (1, 0.4, 0)])
def test_springs_at_joints_do_not_depend_on_the_order(place):
    a, b = (_skin(o, 3, False, place).static().compliance for o in ((0, 1), (1, 0)))
    assert abs(a / b - 1) < 1e-9
    free = [_skin(o, 4, True).static().compliance for o in ((0, 1, 2), (2, 0, 1))]
    held = []
    for o in ((0, 1, 2), (2, 0, 1)):
        s = _skin(o, 4, True, place)
        assert all(j[3] is not None for j in s.nitsche_joints())     # no joint is left to its penalty
        held.append(s.static().compliance)
    assert abs(held[0] / held[1] - 1) < 2 * abs(free[0] / free[1] - 1) + 1e-6


def test_forces_of_joints_belong_to_the_linear_solution():
    sc = pytest.importorskip("structcad")
    m = sc.Model()
    skin, blade = m.rect(1, 0.6).tag("skin"), m.line((0, 0.1, 0), (1, 0.1, 0)).extrude((0, 0, 0.04)).tag("blade")
    s = si.Structure.from_shape(m.fragment([skin, blade]), {t: si.isotropic(70e9, 0.3, h, alpha=1e-5, direction=(1, 0, 0)) for t, h in (("skin", 0.002), ("blade", 0.003))}, size=0.08)
    s.fix(at(0, 0), "xyz", rotation=True, exact=False)
    s.add_edge_force(lambda e: at(0, 1)(e) and at(2, 0)(e), (1e4, 0, 0)), s.add_temperature("skin", 5.0)
    d, small = s.static().d, 1e-3
    for of in (s.joint_results, lambda d, load_factor=1.0: s.support_results(d, load_factor)[0]):
        a, b, c = of(d), of(small * np.array(d), load_factor=small), of(np.array(d))
        for k, tol in (("force", 1e-3), ("moment", 1e-3), ("energy", 2e-3)):
            exact = b[k] / small**(2 if k == "energy" else 1)
            assert np.abs(a[k] - exact).max() < tol * np.abs(exact).max(), k
        assert np.array_equal(a["x"], c["x"]) and np.array_equal(a["length"], c["length"])
    assert np.abs(s.joint_results(d)["force"] - s.joint_results(np.array(d))["force"]).max() > 1e-2 * np.abs(s.joint_results(d)["force"]).max()
    assert s.energy(d) == s.energy(np.array(d))


def test_moments_on_edges_that_were_drawn_from_both_ends(recwarn):
    sc = pytest.importorskip("structcad")
    m, M = sc.Model(), 100.0
    a, b = m.line((0, 0, 0), (0, 0.1, 0)).extrude((1, 0, 0)), m.line((1, 0.2, 0), (1, 0.1, 0)).extrude((-1, 0, 0))
    shape, w = m.fragment([a, b]), M / 2 / (70e9 * 1e-6 / 12)

    def tip(**options):
        s = si.Structure.from_shape(shape, si.isotropic(70e9, 0.0, 0.01), size=0.1)
        s.clamp(at(0, 0)), s.add_edge_moment(at(0, 1), M, **options)
        return s.displacement(s.static().d, (1, 0.03, 0))[0, 2]

    with pytest.warns(UserWarning, match="opposite directions.*about="):
        assert abs(tip()) < 0.02 * w
    recwarn.clear()
    assert abs(tip(about=(0, -1, 0)) / w - 1) < 1e-3 and abs(tip(about=(0, 1, 0)) / w + 1) < 1e-3
    s = si.Structure.from_shape(m.circle(1).extrude((0, 0, 1)), si.isotropic(70e9, 0.0, 0.01), size=0.5)
    s.add_edge_moment(at(2, 1), 1.0)                             # two arcs one after the other
    assert not recwarn.list
    with pytest.raises(ValueError, match="turns against this vector"):
        s.add_edge_moment(at(2, 1), 1.0, about=(0, 1, 0))

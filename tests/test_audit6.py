"""Wrong numbers without a word that the last review before the first release found."""
import warnings

import numpy as np
import pytest

import shapes  # noqa: F401  sets the paths
import structiga as si
from structiga import checks

ALU = dict(E=70e9, nu=0.3, rho=2700)


def told(f):
    """A result and the warnings about its accuracy."""
    checks._seen.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = f()
    return r, [str(x.message) for x in w if issubclass(x.category, (si.AccuracyWarning, RuntimeWarning))]


def flat(O, a, b, degree, elements):
    O, a, b = (np.array(x, float) for x in (O, a, b))
    return si.Patch([[O, O + b], [O + a, O + a + b]], degree=1).refine(degree, elements)


def beam(degree, elements, b=0.1, L=1.0):
    """A clamped box beam of four plates under a force at its end."""
    O, D = [(0, 0, 0), (0, b, 0), (0, b, b), (0, 0, b)], b * np.array([(0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1)])
    s = si.Structure([si.Shell(flat(O[k], (L, 0, 0), D[k], degree, elements), si.isotropic(h=0.002, **ALU)) for k in range(4)])
    for k, x in enumerate(s.shells):
        x.clamp("u0")
        if k % 2:
            x.add_edge_force("u1", (0, 0, 100.0))
    return s


def test_one_element_for_a_web():
    tip = lambda r: r.shell.displacement(np.array(r.d), (1.0, 0.5), shell=1)[0, 2]
    coarse, said = told(beam(2, (1, 1)).static)
    fine, quiet = told(beam(3, (12, 2)).static)
    assert tip(coarse) < 0.8 * tip(fine)                        # a cubic line by a parabola: 3/4
    assert checks.roughness(coarse.shell, coarse.d)[0] < 0.015  # and smooth strains
    assert len(said) == 1 and not quiet                         # the peaks of the moments at the corners of the fine one, once a false alarm, harm nothing
    assert checks.mesh_error(coarse)[0] > 0.15
    for f, name in ((lambda s: s.frequencies(2), "frequency"), (lambda s: s.buckling(1), "load factor")):
        r, said = told(lambda: f(beam(2, (1, 1))))
        assert len(said) == 1 and name in said[0]
    plate = si.Shell(flat((0, 0, 0), (1, 0, 0), (0, 1, 0), 3, 2), si.isotropic(h=0.01, **ALU))
    plate.clamp(["u0", "u1", "v0", "v1"]), plate.add_pressure(1e3)
    assert any("near (" in x for x in told(plate.static)[1])    # 10 % of the largest displacement
    with checks.quiet():
        assert not told(plate.static)[1]


def test_stresses_on_the_edges_of_elements(tmp_path):
    """The file for ParaView shows the edges, where the stress is largest; the index looked at points inside the elements only and was 16 % lower."""
    sc = pytest.importorskip("structcad")
    from structiga import measures, strength, view
    m = sc.Model()
    ribs = [m.line((0, y, 0), (0.3, y, 0)).extrude((0, 0, -0.05)) for y in (0.2, 0.6)]
    s = si.Structure.from_shape(m.fragment([m.rect(0.3, 0.8), *ribs]), si.isotropic(h=0.004, direction=(1, 0, 0), limit=100e6, **ALU), size=0.1)
    s.clamp(lambda e: abs(e.midpoint[0]) < 1e-9), [x.add_surface_force((0, 0, -2e3)) for x in s.shells]
    with checks.quiet():
        r = s.static()
    x, said = told(lambda: r.strength(measures.von_mises()))
    f = view.Grid(s).fields(r.d)
    top = max(f["von_mises_top"].max(), f["von_mises_bottom"].max()) / 100e6
    e = x.at_edges()
    assert top > 1.15 * x.index and np.isclose(e["index"], top, rtol=1e-6) and np.isclose(e["reserve_factor"], 1 / top, rtol=1e-6)
    assert np.allclose(e["X"][[0, 2]], (0, -0.05), atol=1e-6) and any("at_edges" in t for t in said)
    away = r.strength(measures.von_mises().away_from("supports", distance=0.05))
    assert away.at_edges()["index"] < 0.9 * top and away.at_edges()["X"][0] > 0.049
    # against the formula, for all layers and a criterion with strengths
    strip = si.Shell(flat((0, 0, 0), (1, 0, 0), (0, 0.1, 0), 3, (4, 1)), si.isotropic(70e9, 0.0, 0.01))
    strip.clamp("u0"), strip.add_pressure(1e3)
    with checks.quiet():
        r = strip.static()
        for c in (measures.von_mises(1.0), strength.max_stress(dict(Xt=1.0, Xc=1.0, Yt=1.0, Yc=1.0, S12=1.0))):
            q = r.strength(c)
            assert abs(q.at_edges()["index"] / 3e7 - 1) < 0.012 < 0.03 < 1 - q.index / 3e7


@pytest.mark.parametrize("kind", ["axes", "plies"])
def test_lines_of_points_do_not_mix_axes(kind):
    """Shells whose axes differed by up to 25 degrees, and plies of other angles, were put in one array without a word: N11 beside a force across it."""
    sc = pytest.importorskip("structcad")
    m = sc.Model()
    parts = [m.line((x, 0, 0), (x + 0.5, 0, 0)).extrude((0, 1, 0)).tag(n) for x, n in ((0, "a"), (0.5, "b"))]
    iso = lambda a: si.isotropic(h=0.01, direction=(np.cos(np.radians(a)), np.sin(np.radians(a)), 0), **ALU)
    layup = lambda *a: si.Laminate([si.Ply(h=0.001, angle=x, E1=140e9, E2=10e9, nu12=0.3, G12=5e9, G13=5e9, G23=3e9) for x in a], direction=(1, 0, 0))
    X = [(0.2, 0.5, 0), (0.45, 0.5, 0), (0.55, 0.5, 0)]
    shape = m.fragment(parts)

    def model(a, b):
        s = si.Structure.from_shape(shape, {"a": a, "b": b}, size=0.5)
        return s, np.zeros(s.n)
    if kind == "axes":
        s, d = model(iso(0), iso(0.5))
        assert len(s.resultants(d, X)[0]) == 3
        s, d = model(iso(0), iso(20))
        with pytest.raises(ValueError, match="material axes"):
            s.resultants(d, X)
    else:
        s, d = model(layup(0, 90, 90, 0), layup(0, 90, 90, 180))
        assert len(s.stresses(d, X)) == 3
        s, d = model(layup(0, 90, 90, 0), layup(90, 0, 0, 90))
        assert len(s.resultants(d, X)[0]) == 3                  # these are of the whole section
        with pytest.raises(ValueError, match="the angle 0 in the shell 0 and 90"):
            s.stresses(d, X)


@pytest.mark.parametrize("kind", ["shell", "shear", "spring", "prescribed", "trimmed", "penalty", "path"])
def test_support_forces_balance_the_loads(kind):
    """Force and moment of all supports against the loads, and of a part of them against statics."""
    load, at = np.array([30.0, -20.0, 50.0]), np.array([1.0, 0.25, 0.0])
    if kind in ("trimmed", "penalty"):
        sc = pytest.importorskip("structcad")
        m = sc.Model()
        s = si.Structure.from_shape(m.rect(1, 0.5) - m.disk(0.1, (0.0, 0.25, 0)), si.isotropic(h=0.01, **ALU), size=0.25)
        end = lambda x: lambda e: abs(e.midpoint[0] - x) < 1e-9 and e.length < 0.6
        s.clamp(end(0), **({} if kind == "trimmed" else dict(exact=False)))
        s.add_edge_force(end(1), tuple(load), total=True)
    else:
        s = si.Shell(flat((0, 0, 0), (1, 0, 0), (0, 0.5, 0), 3, (6, 3)), si.isotropic(h=0.01, **ALU), theory="shear" if kind == "shear" else "thin")
        s.clamp("u0"), s.add_edge_force("u1", tuple(load), total=True)
    if kind == "spring":
        s.add_spring((1, 0.25, 0), 2e4)
    if kind == "prescribed":
        s.fix("u1", "z", value=1e-3)
    with checks.quiet():
        r = s.nonlinear(initialInc=0.5) if kind == "path" else s.static()
    x = r.support_force()
    assert np.allclose(x["force"], -load, atol=1e-7)
    if kind == "path":                                          # the force moves with the shell
        at = at + s.displacement(r.d[-1], (1, 0.5))[0]
        assert np.allclose(x["moment"], -np.cross(at, load), atol=2e-2) and np.linalg.norm(at - (1, 0.25, 0)) > 1e-3
        return
    assert np.allclose(x["moment"], -np.cross(at, load), atol=1e-6)
    assert np.allclose(r.support_force(about=at)["moment"], 0, atol=1e-6)
    if kind in ("spring", "prescribed"):
        a, b = (r.support_force(f)["force"] for f in (lambda x: x[:, 0] < 0.5, lambda x: x[:, 0] > 0.5))
        assert np.allclose(a + b, -load, atol=1e-7) and abs(b[2]) > 1
        if kind == "spring":
            assert np.allclose(b, -2e4 * s.displacement(r.d, (1, 0.5))[0], rtol=1e-9)
    with pytest.raises(ValueError, match="chooses no place"):
        r.support_force(lambda x: x[:, 0] > 5)
    with pytest.raises(ValueError, match="True or False"):
        r.support_force(lambda x: x[:, 0])


@pytest.mark.parametrize("held", ["rim", "left", "right", "low", "slope"])
def test_moments_of_supports_along_curves(held):
    sc = pytest.importorskip("structcad")
    m = sc.Model()
    shape = m.polygon([(0, 0, 0), (1, 0, 0), (1, 0.5, 0), (0.3, 0.6, 0), (0, 0.4, 0)]) - m.disk(0.1, (0.5, 0.25, 0))
    s = si.Structure.from_shape(shape, si.isotropic(h=0.01, **ALU), size=0.2)
    rim = lambda e: np.linalg.norm(np.array(e.point_at(0.3)) - (0.5, 0.25, 0)) < 0.11
    on = dict(rim=rim, left=lambda e: abs(e.midpoint[0]) < 1e-9, right=lambda e: abs(e.midpoint[0] - 1) < 1e-9, low=lambda e: abs(e.midpoint[1]) < 1e-9, slope=lambda e: abs(e.midpoint[1] - 0.5) < 0.01 and e.midpoint[0] < 0.2)[held]
    s.clamp(on, exact=False)
    at, load = np.array([0.7, 0.4, 0]), np.array([30.0, -20.0, 50.0])
    s.add_point_force(tuple(at), tuple(load))
    with checks.quiet():
        x = s.static().support_force()
    assert np.allclose(x["force"], -load, atol=1e-6) and np.allclose(x["moment"], -np.cross(at, load), atol=1e-4)


def test_crimping_on_paths_with_states_and_temperature():
    """Short waves take the shear stiffness S away at S = N, whatever led to the forces N; only linear buckling said so, and not with constant loads and a temperature."""
    face, core = dict(E1=70e9, E2=70e9, nu12=0.3, G12=27e9, G13=27e9, G23=27e9), dict(E1=1e6, E2=1e6, nu12=0.3, G12=4e5, G13=1e7, G23=4e7)
    faces, inside = si.Ply(h=0.001, alpha1=23e-6, alpha2=23e-6, **face), si.Ply(h=0.02, **core)
    S = si.Laminate([faces, inside, faces])

    def strip(*loads, held=None, heat=None, hot=None):
        s = si.Shell(flat((0, 0, 0), (1, 0, 0), (0, 0.1, 0), 3, (8, 4)), S, theory="shear")
        s.fix(["u0", "u1", "v0", "v1"], "z", hard=True), s.fix("u0", "x"), s.fix("u0v0", "y")
        if hot is not None:                                     # between rigid ends: the force is that of the held strain
            s.fix("u1", "x")
        if held:
            s.add_edge_force("u1", (held, 0, 0))
        if heat:
            s.add_temperature(heat)
        if held or heat:
            s.hold_loads()
        if hot:
            s.add_temperature(hot)
        for x in loads:
            s.add_edge_force("u1", (x, 0, 0))
        return s
    limit = S.shear[0, 0]
    crimps = lambda said: [x for x in said if "shear crimping" in x]
    s = strip(-1e5)
    path, said = told(lambda: s.nonlinear(initialInc=0.5, maxInc=0.5))
    assert not crimps(said) and checks.crimping(path) is None
    b, said = told(lambda: s.buckling(1, state=path))
    assert len(crimps(said)) == 1 and np.isclose(checks.crimping(b)["factor"], limit / 1e5, rtol=5e-3) and b.values[0] > 1.2 * limit / 1e5
    path, said = told(lambda: strip(-1.2 * limit).nonlinear(initialInc=0.5, maxInc=0.5))
    assert len(crimps(said)) == 1 and np.isclose(checks.crimping(path)["factor"], 1 / 1.2, rtol=5e-3)
    N = -strip(hot=1.0).static().shell.resultants(strip(hot=1.0).static().d, (0.5, 0.5))[0][0, 0]
    assert np.isclose(checks.crimping(strip(hot=1.0).buckling(1))["factor"], limit / N, rtol=0.01)
    b, said = told(lambda: strip(held=-0.3 * limit, hot=1.0, heat=0.2 * limit / N).buckling(1))
    assert np.isclose(checks.crimping(b)["factor"], 0.8 * limit / N, rtol=0.01) and len(crimps(said)) == 1         # the ends are held: the force on them does nothing

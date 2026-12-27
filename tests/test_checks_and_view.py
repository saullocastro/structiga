"""Warnings that a user gets without asking, files for ParaView, pictures, and a mean of the stress as the goal at a rim that moves."""
import base64
import re
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import shapes  # noqa: F401  (sets the paths)

import structiga as si
from structiga import checks, measures

PLATE = [[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]]
EDGES = ["u0", "u1", "v0", "v1"]


@pytest.fixture(autouse=True)
def fresh():
    checks._seen.clear()
    yield
    checks._seen.clear()


def sandwich(hard, n=8, h=0.02):
    face = dict(E1=70e9, E2=70e9, nu12=.3, G12=27e9, G13=27e9, G23=27e9, rho=2700)
    core = dict(E1=1e6, E2=1e6, nu12=.3, G12=30e6, G13=30e6, G23=30e6, rho=50)
    s = si.Shell(si.Patch(PLATE, 1).refine(3, n), si.Laminate([si.Ply(5e-4, **face), si.Ply(h, **core), si.Ply(5e-4, **face)], direction=(1, 0, 0)), theory="shear")
    s.fix(EDGES, "z", hard=hard), s.fix("u0", "x"), s.fix("v0", "y")
    s.add_pressure(1e3)
    return s


def said(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f()
    return [str(x.message) for x in w if issubclass(x.category, si.AccuracyWarning)]


def test_soft_support_is_told_with_its_size():
    """The estimate lies within a third of the true effect; the hard support is that of Navier, w = 16 p a^4 / pi^6 sum (...) with shear."""
    soft, hard = sandwich(None), sandwich(True)
    text = said(soft.static)
    assert len(text) == 1 and "hard=True" in text[0]
    told = float(re.search(r"about (\d+) %", text[0])[1])
    work = [x.d @ x.f for x in (soft.static(), hard.static())]
    assert told == pytest.approx(100 * (work[0] / work[1] - 1), rel=0.34) and told > 8
    assert not said(lambda: sandwich(None).static())                    # once
    checks._seen.clear()
    assert not said(sandwich(True).static) and not said(sandwich(False).static)
    c = hard.section
    m = np.arange(1, 60, 2)[:, None]
    n = m.T
    k = np.pi**2 * (m**2 + n**2)
    D, S = c.C[3, 3], np.trace(c.shear) / 2
    want = np.sum(16e3 / np.pi**2 / (m * n) * np.sin(m * np.pi / 2) * np.sin(n * np.pi / 2) * (1 / (D * k**2) + 1 / (S * k)))
    assert hard.displacement(hard.static().d, (.5, .5))[0, 2] == pytest.approx(want, rel=5e-3)


def test_thin_plates_and_clamps_are_not_told():
    for h in (0.01, 0.002):
        for hold in (lambda s: s.fix(EDGES), lambda s: s.clamp(EDGES)):
            s = si.Shell(si.Patch(PLATE, 1).refine(3, 8), si.isotropic(70e9, .3, h, 2700), theory="shear")
            hold(s), s.add_pressure(1e3)
            assert not said(s.static) and not said(s.frequencies)
    with pytest.raises(ValueError, match="always hard"):
        si.Shell(si.Patch(PLATE, 1).refine(3, 8), si.isotropic(70e9, .3, .01)).fix("u0", "z", hard=False)


def test_coarse_mesh_is_told():
    """A cylinder under axial load, whose waves are short: error of the buckling load 44 % with 4 elements on a quarter, 0.4 % with 16."""
    c = .5**.5
    told = []
    for n in (4, 16):
        s = si.Shell(si.Patch([[(1, 0, 0), (1, 0, 1)], [(1, 1, 0), (1, 1, 1)], [(0, 1, 0), (0, 1, 1)]], (2, 1), weights=[[1, 1], [c, c], [1, 1]]).refine(3, n), si.isotropic(70e9, .3, .005))
        s.fix("v0", "xyz"), s.fix("v1", "xy"), s.symmetry(["u0", "u1"]), s.add_edge_force("v1", (0, 0, -1.))
        told.append(said(s.buckling))
    assert len(told[0]) == 1 and "load factor is too large" in told[0][0] and not told[1]
    checks._seen.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", si.AccuracyWarning)
        s.static()
        assert not checks._seen                                         # nothing is computed


# ---- files and pictures ----
def arrays(path):
    """The arrays of a file, read by the definition of the format."""
    kind = {"Float64": "<f8", "Int64": "<i8", "UInt8": "u1"}
    r = {}
    for a in ET.parse(path).getroot().iter("DataArray"):
        raw = base64.b64decode(a.text)
        assert np.frombuffer(raw[:8], "<u8")[0] == len(raw) - 8
        v = np.frombuffer(raw[8:], kind[a.get("type")])
        r[a.get("Name")] = v.reshape(-1, int(a.get("NumberOfComponents"))) if int(a.get("NumberOfComponents")) > 1 else v
    return r


def test_file_has_the_surface_and_the_results(tmp_path):
    s = si.Shell(si.Patch(PLATE, 1).refine(3, 5), si.isotropic(70e9, .3, .01, 2700))
    s.clamp("u0"), s.add_pressure(1e3)
    r = s.static()
    a = arrays(r.save(str(tmp_path / "a.vtu")))
    k = 137
    assert np.allclose(a["displacement"][k], s.displacement(r.d, a["Points"][k])[0], atol=1e-15)
    S = s.stresses(r.d, a["Points"][k], linear=True)[0]
    assert np.allclose(a["stress_bottom"][k], S[0, 0, :3], rtol=1e-6) and np.allclose(a["stress_top"][k], S[-1, 2, :3], rtol=1e-6) and np.allclose(a["M"][k], s.resultants(r.d, a["Points"][k], linear=True)[1][0], rtol=1e-6)
    q = a["Points"][a["connectivity"].reshape(-1, 4)]
    assert np.all(a["types"] == 9) and np.sum(np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1)) / 2 == pytest.approx(1.0, rel=1e-12)
    f = s.frequencies(2)
    a = arrays(f.save(str(tmp_path / "f.vtu")))
    assert np.allclose(a["values"], f.values) and a["mode_2"].shape == a["Points"].shape
    n = s.nonlinear(initialInc=.5)
    n.save(str(tmp_path / "n.pvd"))
    files = [(float(x.get("timestep")), x.get("file")) for x in ET.parse(tmp_path / "n.pvd").getroot().iter("DataSet")]
    assert np.allclose([t for t, _ in files], n.load_factors) and np.allclose(arrays(tmp_path / files[-1][1])["displacement"][k], s.displacement(n.d[-1], arrays(tmp_path / files[-1][1])["Points"][k])[0], atol=1e-14)
    assert s.transient([0, 1e-3]).save(str(tmp_path / "t.pvd"))
    with pytest.raises(ValueError, match=".pvd for a path"):
        n.save(str(tmp_path / "n.vtu"))


def test_pictures_of_cad_structures(tmp_path):
    """Area of the drawn faces, stresses on both sides of a joint, imperfect and refined models."""
    sc = pytest.importorskip("structcad")
    m = sc.Model()
    s = si.Structure.from_shape(m.fragment([m.rect(1, .5) - m.disk(.1, (.4, .3, 0)), m.line((0, .1, 0), (1, .1, 0)).extrude((0, 0, .05))]), si.isotropic(70e9, .3, .004, 2700, direction=(1, 0, 0)), size=.12)
    s.clamp(lambda e: abs(float(e.midpoint[0])) < 1e-9), s.add_edge_force(lambda e: abs(float(e.midpoint[0]) - 1) < 1e-9, (0, 0, 5.))
    for t in (s, s.refined("holes"), s.imperfect(lambda x: 1e-3 * x[:, 0], 1.0)):
        r = t.static()
        a = arrays(r.save(str(tmp_path / "a.vtu")))
        P, c, e = a["Points"], a["connectivity"], np.r_[0, a["offsets"]]
        area = sum(np.linalg.norm(np.cross(P[c[i + 1]] - P[c[i]], P[c[j - 1]] - P[c[i]])) / 2 + (np.linalg.norm(np.cross(P[c[i + 2]] - P[c[i + 1]], P[c[j - 1]] - P[c[i + 1]])) / 2 if j - i == 4 else 0) for i, j in zip(e[:-1], e[1:]))
        assert area == pytest.approx(.55 - np.pi * .01, rel=2e-3) and np.all(np.isfinite(a["stress_top"]))
        picture = r.scene("von_mises_top", legend="", size=.05).render(width=160)
        assert np.ptp(np.asarray(picture.pixels)) > 0
    assert s.buckling(1).scene(state=0, size=.05, legend="") and s.static().show("N11", size=.05)
    with pytest.raises(ValueError, match="no field"):
        s.static().scene("mises")
    with pytest.raises(ValueError, match="a mode has no size"):
        s.frequencies(1).scene("N11")


# ---- the mean of a stress at a rim that moves ----
def test_mean_stress_at_a_moving_rim():
    """Elliptic hole under tension 2 : 1 in a locally refined plate: the mean of order 20 has the exact derivative, is quick, and leads two starts to the same shape near a / b = 2, the best in a large plate."""
    sc = pytest.importorskip("structcad")
    from scipy.optimize import minimize
    A = np.pi * .05**2
    m = sc.Model(a=.05)
    shape = m.rect(1, 1) - m.face(m.ellipse(m["a"], A / np.pi / m["a"], center=(.5, .5, 0)))

    def plate(a, like=None):
        s = si.Structure.from_shape(shape.rebuild(a=a), si.isotropic(70e9, .3, .002, direction=(1, 0, 0)), size=.1)
        x = lambda i, v: lambda e: abs(float(e.midpoint[i]) - v) < 1e-9
        s.fix(x(0, 0), "xz"), s.fix(x(1, 0), "y"), s.fix(x(0, 1), "z")
        s.add_edge_force(x(0, 1), (2 * .002, 0, 0)), s.add_edge_force(x(1, 1), (0, .002, 0))
        return s.refined("holes", distance=.03, levels=3) if like is None else s.refined(like=like)
    like = plate(.055)

    def goal(y):
        g = plate(.05 * y[0], like).static().measure_gradient(measures.von_mises(1.), how="integral", parameter=20)
        return g.value, [.05 * g.parameters["a"]]
    h, v = 8e-3, [goal([1.2 + k * 8e-3])[0] for k in (-2, -1, 1, 2)]
    assert goal([1.2])[1][0] == pytest.approx((v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * h), rel=3e-5)
    a = [.05 * minimize(goal, [y], jac=True, method="L-BFGS-B", bounds=[(.8, 1.5)], options=dict(ftol=1e-6)).x[0] for y in (.85, 1.48)]
    assert a[0] == pytest.approx(a[1], rel=3e-3) and np.pi * a[0]**2 / A == pytest.approx(2.1, abs=.12)


@pytest.mark.parametrize("kind", ["linear", "large", "history", "state"])
def test_stresses_in_files_of_responses_in_time(kind, tmp_path):
    """They are those of the measures: with the temperature that a load case has at that time, and with the state about which a small vibration goes on. A held strip that is heated has -E alpha T; the file had the stresses without a temperature."""
    from structiga import measures
    from structiga.dynamics import Bound
    s = si.Shell(si.Patch([[(0, 0, 0), (0, .1, 0)], [(1, 0, 0), (1, .1, 0)]], 1).refine(3, (6, 1)), si.isotropic(70e9, 0.0, .01, 2700, alpha=2e-5))
    s.clamp(["u0", "u1"])
    hot, push = s.without_loads(), s.without_loads()
    hot.add_temperature(100.0), push.add_pressure(1e4)
    loads = [(hot, lambda t: t)]
    if kind == "history":
        r = s.quasistatic([0, 0.5, 1.0], loads=loads)
    elif kind == "state":
        r = push.transient([0, 5e-4, 1e-3], step=5e-4, linear=push.static(), loads=[(push, 0.1)])
    else:
        r = s.transient([0, 0.5, 1.0], step=0.1, loads=loads, linear=kind == "linear", damping=(500.0, 0))
    r.save(tmp_path / "r.pvd")
    want = r.history(Bound(measures.stress("11"), (1 / 6, 0.0)))[[np.abs(r.steps - t).argmin() for t in r.times]]
    f = [arrays(tmp_path / f"r_{k:04d}.vtu") for k in range(3)]
    k = np.linalg.norm(f[0]["Points"] - (1 / 6, 0, 0), axis=1).argmin()
    have = [x["stress_top"][k, 0] for x in f]
    assert np.allclose(have, want, rtol=1e-5, atol=1e-6 * np.abs(want).max()), (have, want)
    if kind == "state":
        assert abs(want[0]) > 1e6                               # that of the state alone
    else:
        assert want[2] == pytest.approx(-70e9 * 2e-5 * 100, rel=0.07)        # near the clamp, which holds the width as well


def test_picture_of_given_values_and_short_titles():
    """Values at the points of a grid are drawn as they are; the titles fit into the legend, which is as wide as the word displacement."""
    from structiga.view import Grid
    s = si.Shell(si.Patch(PLATE, 1).refine(3, 2), si.isotropic(70e9, .3, .01))
    s.clamp("u0"), s.add_pressure(1e3)
    r = s.static()
    grid = Grid(s)
    v = 1e-6 * grid.fields(r.d)["von_mises_top"]
    parts = r.scene(v, legend="MPa")
    assert parts._legend[1:3] == pytest.approx((v.min(), v.max()))
    with pytest.raises(ValueError, match="one number for each"):
        r.scene(v[:-1])
    for field in ("z", "von_mises_bottom", None):
        assert max(map(len, r._field(grid, field, None)[1].split("\n"))) <= len("displacement")

"""Moments that are read on clamped edges: their error from the reactions of the clamps, against closed solutions and fine meshes, and who hears of it."""
import warnings

import numpy as np
import pytest
from shapes import si

from structiga import checks

SQUARE = [[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]]
EDGES = ["u0", "u1", "v0", "v1"]
METAL = si.isotropic(70e9, .3, .01)


def plate(n, p=3, X=SQUARE, section=METAL, **k):
    return si.Shell(si.Patch(X, 1).refine(p, n), section, **k)


def said(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f()
    return [str(x.message) for x in w if issubclass(x.category, si.AccuracyWarning)]


@pytest.fixture(autouse=True)
def fresh():
    checks._seen.clear()
    yield
    checks._seen.clear()


def test_tank_whose_deflection_is_good_and_whose_moment_is_not():
    """Open tank full of water, clamped at the base: M = p R h / sqrt(12 (1 - nu^2)) (1 - 1 / (beta H)), Timoshenko and Woinowsky-Krieger, article 118 (not opened; it follows from D w'''' + E h w / R^2 = p for a long wall)."""
    sc = pytest.importorskip("structcad")
    R, H, h, E, nu, g = 3., 4., .02, 200e9, .3, 9810.
    s = si.Structure.from_shape(sc.Model().circle(R).extrude((0, 0, H)), si.isotropic(E, nu, h, direction=(0, 0, 1)), size=.25, degree=4)
    s.clamp(lambda e: abs(e.midpoint[2]) < 1e-6), s.add_pressure(lambda f: True, lambda x: g * (H - x[:, 2]))
    base, wall = (R * np.cos(1), R * np.sin(1), 0), (R * np.cos(1), R * np.sin(1), 2.)
    got = []
    assert not said(lambda: got.append(s.static()))                     # the work of the loads is good
    r = got[0]
    assert not said(lambda: s.resultants(r.d, wall))
    text = said(lambda: got.append(s.resultants(r.d, base)))
    assert len(text) == 1 and "too small by about 4 %" in text[0]
    assert not said(lambda: s.resultants(r.d, base))                    # once
    M, b = abs(got[1][1][0, 0]), (3 * (1 - nu**2))**.25 / np.sqrt(R * h)
    want = g * H * R * h / np.sqrt(12 * (1 - nu**2)) * (1 - 1 / (b * H))
    assert M / want - 1 < -.035
    for x in checks.support_moments(r):
        assert M * (1 + x["error"]) == pytest.approx(want, rel=4e-3) and x["size"] == pytest.approx(1, abs=.05)


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_clamped_plate(theory):
    """The fourfold division of the elements leaves a tenth of the error, so the difference to that mesh is the error."""
    models = [plate(n, theory=theory) for n in (4, 8, 32)]
    for s in models:
        s.clamp(EDGES), s.add_pressure(1e3)
    r = [s.static() for s in models]
    t = np.linspace(.02, .98, 97)
    for edge, at, k in (("u0", np.c_[0 * t, t], 0), ("v1", np.c_[t, 0 * t + 1], 1)):
        M = [s.resultants(np.array(q.d), at, True)[1][:, k] for s, q in zip(models, r)]
        for i, n in enumerate((4, 8)):
            x = {x["edge"]: x for x in checks.support_moments(r[i])}[edge]
            true = M[2] @ M[i] / (M[i] @ M[i]) - 1
            assert true > .04 and x["error"] == pytest.approx(true, rel=.15)
    assert said(lambda: models[0].resultants(r[0].d, (0, .5))) and said(lambda: models[1].stresses(r[1].d, (.5, 1)))
    assert not said(lambda: models[2].resultants(r[2].d, (0, .5)))      # fine enough
    checks._seen.clear()
    for d in (2 * r[1].d, np.array(r[1].d)):                            # whose reactions are not known
        assert not said(lambda: models[1].resultants(d, (0, .5)))


def test_joints_turned_normals_and_other_supports():
    """The estimate does not depend on the direction of the normal or on the end of the patch, and the forces of joints and of supports beside the edge are not taken for the clamp's."""
    def strips(turn, n):
        X = np.array([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], float)
        a, b = plate(n, X=X[::-1] if turn else X), plate(n, X=X + (1, 0, 0))
        a.clamp("u1" if turn else "u0"), a.fix("v0", "z"), b.fix(["v0", "u1"], "z")
        for q, f in ((a, -1 if turn else 1), (b, 1)):
            q.add_pressure(1e3 * f)
        return si.Structure([a, b])
    x, y, fine = [checks.support_moments(strips(*c).static()) for c in ((False, 6), (True, 6), (False, 24))]
    assert len(x) == len(y) == 1 and x[0]["edge"] == "u0" and y[0]["edge"] == "u1"
    assert x[0]["error"] == pytest.approx(y[0]["error"], rel=1e-5) and x[0]["error"] > .01
    assert abs(fine[0]["error"]) < x[0]["error"] / 3                     # only of the first order: the moment has a peak at the corner with the free edge
    s = strips(False, 6), strips(False, 24)
    r = [q.static() for q in s]
    t = np.linspace(.02, .98, 97)
    M = [q.resultants(np.array(z.d), np.c_[0 * t, t], 0, True)[1][:, 0] for q, z in zip(s, r)]
    assert x[0]["error"] == pytest.approx(M[1] @ M[0] / (M[0] @ M[0]) - 1, abs=.015)


def test_who_has_no_moment_hears_nothing():
    s = plate(4)
    s.clamp("u0"), s.add_edge_force("u1", (1e3, 0, 0))                  # pulled in its plane
    r = s.static()
    assert not checks.support_moments(r) and not said(lambda: s.resultants(r.d, (0, .5)))
    s = plate(4)
    s.fix(EDGES), s.add_pressure(1e3)                                   # free to turn
    r = s.static()
    assert not checks.support_moments(r) and not said(lambda: s.resultants(r.d, (0, .5)))


def test_strength_that_is_governed_by_a_clamp():
    from structiga import measures
    told = []
    for p in (3, 4):
        s = plate(8, p)
        s.clamp(EDGES), s.add_pressure(1e3)
        r = s.static()
        told.append(said(lambda: r.strength(measures.von_mises(1.))))
        checks._seen.clear()
    assert len(told[0]) == 1 and "the strength may be judged" in told[0][0] and not told[1]

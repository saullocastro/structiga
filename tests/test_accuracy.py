"""Orders of convergence at joints against exact solutions, the error by the penalty, and estimates for all results (verification/strips.py, corner_panel.py, estimates.py)."""
import os
import sys

import numpy as np
import pytest
from shapes import flat, si

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verification"))
import estimates  # noqa: E402
import strips  # noqa: E402
from structiga import measures, refinement as rf  # noqa: E402


@pytest.mark.parametrize("case", ["fold30", "fold90"])
def test_order_at_joints(case):
    """With the correction for the penalty the order 2 (p - 1) = 4 of cubic elements at joints of any angle; without it the first order. The exact values by polynomials and by the exact stiffness of the strips agree."""
    x = strips.exact(case, n=12, ms=(2,)) | {k: v for k, v in strips.exact(case, n=12, ms=(1,)).items() if k in ("frequency", "compliance")}
    x.pop("waves")
    f = [strips.stiffness(case, 2, lam=x["buckling"] * s) for s in (1 - 1e-6, 1 + 1e-6)]
    assert f[0] * f[1] < 0 and strips.stiffness(case, 1, w2=x["frequency"]**2 * (1 - 1e-6)) * strips.stiffness(case, 1, w2=x["frequency"]**2 * (1 + 1e-6)) < 0
    e, raw = ([strips.results(case, strips.model(case, 3, n, coupling="penalty"), 2, c) for n in (4, 8, 16)] for c in (True, False))
    for k in x:
        r = np.array([y[k] / x[k] - 1 for y in e])
        assert np.all(np.log2(np.abs(r[:-1] / r[1:])) > 3.7) and abs(r[2]) < 1e-6
        assert abs(raw[2][k] / x[k] - 1) > 1e-5


def test_joint_that_runs_into_a_support():
    """Blades that end at the supported edge of the skin hand their reaction over there: quadratic elements were 17 percent too soft by the soft spring of the joint; reference by degree 4, graded."""
    m, _ = estimates.panel(2, 8)
    assert -.07 < m.static().compliance / 1.47055e-8 - 1 < 0


def test_lowest_mode_of_the_finer_model():
    """A coarse mesh is too stiff for the lowest buckle of the tube; the estimate must not follow its higher mode."""
    m, _ = estimates.tube(3, 5)
    e = rf.estimate(m, rf.BucklingLoad())
    assert .8 < e.error / (3279.02 - e.value) < 1.1 and np.isclose(e.finer.buckling(1).values[0], e.corrected, rtol=1e-3)


def test_point_result():
    """Stress in the middle of a supported plate under a pressure: the estimate against a fine mesh; the penalty of a joint is contained."""
    def make(n, p=3):
        t = si.Structure([si.Shell(flat((0, y, 0), (1, 0, 0), (0, b, 0), p, n, k), si.isotropic(70e9, .3, .01)) for y, b, k in ((0, .6, n), (.6, .4, n + 1))], penalty=30.)
        for s, e in zip(t.shells, ("v0", "v1")):
            for x in ("u0", "u1", e):
                s.fix(x, "z")
            s.fix("u0", "x"), s.add_pressure(1.)
        t.shells[0].fix("v0", "y")
        return t
    g = rf.PointResult(measures.stress("11"), (.5, .5), 0)
    f = make(24, 4)
    s = f.static()
    g._start(s)
    exact = g._value(s) + rf.joint_error(f, g, s)
    e = rf.estimate(make(6), rf.PointResult(measures.stress("11"), (.5, .5), 0))
    assert .6 < e.error / (exact - e.value) < 1.3 and abs(e.joints) > 1e-4 * abs(exact) and abs(exact - e.value) < e.margin < 5 * abs(exact - e.value)


def test_levels_run_out(monkeypatch):
    """At a singular place the levels run out before the tolerance is met: a warning and the last model, no error."""
    monkeypatch.setattr(si.hierarchy, "MOST", 2**11)
    m = si.Shell(flat((0, 0, 0), (1, 0, 0), (0, .5, 0), 3, 4, 2), si.isotropic(70e9, .3, .01))
    m.clamp("u0"), m.add_edge_force("u1", (-1., 0, 0))
    with pytest.warns(RuntimeWarning, match="not reached"):
        a = rf.adapt(m, rf.Compliance(), 1e-13, share=.1, most=12)
    assert not a.reached


def test_free_along_one_direction():
    """A structure that can slide, with stiff joints: the fast eigenvalue solver meets numbers that are not finite and hands over instead of failing."""
    f = strips.model("fold0", 2, 8, penalty=1e7).frequencies(2).values
    assert f[0] < 1e-3 * f[1] and np.isclose(f[1], 1023.9031427, rtol=1e-2)

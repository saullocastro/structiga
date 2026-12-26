"""Trimmed shells with laminates that vary, and local refinement: what the audit before the first release found."""
import numpy as np
import pytest

import shapes  # noqa: F401  sets the paths

sc = pytest.importorskip("structcad")
import structiga as si  # noqa: E402

PLY = dict(E1=140e9, E2=10e9, nu12=.3, G12=5e9, G13=5e9, G23=3e9, rho=1600.)


def plate(degree, x=.39, r=.06, refined=False, knots=5):
    """Plate with a hole in 5 x 5 elements; the lines of the field of the angle fall inside the elements."""
    m = sc.Model(x=x, r=r)
    values = np.random.default_rng(1).uniform(-50, 50, (knots - 1, knots - 1))
    s = si.Structure.from_shape(m.rect(.6, .4) - m.disk(m["r"], (m["x"], .164, 0)), si.Laminate([si.Ply(.003, angle=si.SplineField("angle", values, degree=degree), **PLY), si.Ply(.002, angle=40., **PLY)], direction=(1, 0, 0)), elements=5)
    at = lambda v: lambda e: abs(e.midpoint[0] - v) < 1e-9
    s.clamp(at(0.)), s.add_edge_force(at(.6), (-8e3, 1e3, 700.))
    return s.refined("holes", distance=.01) if refined else s


@pytest.mark.parametrize("degree, refined", [(1, False), (2, False), (1, True)])
def test_moving_hole_over_the_knots_of_a_field(degree, refined):
    """The flow over a moving outline is that of the exact integral. Without the lines of the field in the rule of the cut elements the derivatives for degree 1 were wrong by 5e-3 here and by up to 4e-2 elsewhere."""
    f = lambda **k: (lambda s: s.static().d @ s.calc_fext())(plate(degree, refined=refined, **k))
    g = plate(degree, refined=refined).static().compliance_gradient().parameters
    for k, x in (("x", .39), ("r", .06)):
        e = [(f(**{k: x * (1 + h)}) - f(**{k: x * (1 - h)})) / 2 / h / x for h in (4e-4, 2e-4)]
        assert min(abs(np.array(e) / g[k] - 1)) < 2e-5, (k, g[k], e)

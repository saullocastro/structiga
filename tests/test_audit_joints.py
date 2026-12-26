"""Joints: factors that are one at one point only, and edges that miss each other by little."""
import warnings

import numpy as np
import pytest

from shapes import si


def strip(p, b, n=(3, 2)):
    return si.Patch([[p, np.add(p, b)], [np.add(p, (1, 0, 0)), np.add(np.add(p, b), (1, 0, 0))]], 1).refine(3, n)


def test_factor_that_is_one_at_the_first_point():
    """The recorded operations of a joint left out factors that were one at its first point, also where they vary along the joint: with a shear stiffness of exactly 1 there the forces were wrong by 2 %."""
    def model(E):
        h = si.SplineField("h", [[.1, .1], [.5, .5]], degree=1)
        section = si.Laminate([si.Ply(h, E, E, .3, E / 2.6, E / 2.6, E / 2.6)], direction=(1, 0, .2))
        return si.Structure([si.Shell(p, section, theory="shear") for p in (strip((0, 0, 0), (0, .4, 0)), strip((0, .4, 0), (0, .3, .2)))], coupling="penalty")
    first = lambda E: model(E)._links[0]["laws"][0]._means()[0, 2]
    E0 = 1 / first(1.0)
    E = next((e for k in range(60) for e in (E0 * (1 + k * 1.11e-16), E0 * (1 - k * 1.11e-16)) if first(e) == 1), None)
    if E is None:
        pytest.skip("no modulus gives exactly 1 with this rounding")
    a, b = model(E), model(E * (1 + 1e-12))
    d = 1e-3 * np.sin(np.arange(a.n))
    assert np.linalg.norm(a.calc_fint(d) - b.calc_fint(d)) < 1e-9 * np.linalg.norm(b.calc_fint(d))
    assert abs(a.calc_KT(d) - b.calc_KT(d)).max() < 1e-9 * abs(b.calc_KT(d)).max()


@pytest.mark.parametrize("gap, joined, told", [(0, 1, False), (5e-7, 1, False), (5e-6, 0, True), (5e-5, 0, True), (1e-3, 0, False)])
def test_edges_that_nearly_meet_are_told(gap, joined, told):
    """Shells that miss each other by a little more than the tolerance were left apart without a word."""
    shells = [si.Shell(p, si.isotropic(1., .3, .01)) for p in (strip((0, 0, 0), (0, .4, 0)), strip((0, .4 + gap, 0), (0, .4, 0)))]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert len(si.Structure(shells).joints) == joined
    assert [("is not joined to it there" in str(x.message)) for x in w] == [True] * told
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(si.Structure(shells, tol=2 * gap + 1e-9).joints) == 1 and not si.Structure(shells, "none").joints

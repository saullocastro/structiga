"""Wrong numbers without a word that the last review before the first release found."""
import warnings

import numpy as np
import pytest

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

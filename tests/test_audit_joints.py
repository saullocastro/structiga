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


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_clamp_leaves_the_strain_across_the_edge(theory):
    """Closed solutions that hold for any mesh: a pulled strip, F L / (E A), and a strip whose surface lies on its lower face, F L^3 / (3 E I) and without shear. The default of thin shells held the second row of control
    points as well: 3.7 % and 12 % too stiff."""
    E, h = 70e9, .01
    for offset, force, k, exact in ((0., (1e3, 0, 0), 0, 1e3 / (E * h)), (h / 2, (0, 0, 1.), 2, 4 / (E * h**3))):
        ply = si.Ply(h, E, E, 0., E / 2, E / 2, E / 2)
        s = si.Shell(si.Patch([[(0, 0, 0), (0, .2, 0)], [(1, 0, 0), (1, .2, 0)]], 1).refine(3, (4, 2)), si.Laminate([ply], direction=(1, 0, 0), offset=offset), theory=theory)
        s.clamp("u0"), s.add_edge_force("u1", force)
        w = s.displacement(s.static().d, (1, .5))[0, k]
        assert abs(w / exact - 1) < (1e-9 if theory == "thin" else 2e-3)


def test_clamp_across_the_end_of_a_joint():
    """Whether the forces of a side act on a joint must not depend on coefficients of a clamp that are zero but for rounding: a change of 1e-6 in the shape changed the kind of the joint."""
    from test_structure_gradients import stiffened
    kinds = {tuple(x is None for *_, x in stiffened(position=.4 * (1 + e)).nitsche_joints()) for e in (0, 1e-9, 1e-6, -1e-6, 1e-4)}
    assert kinds == {(False, False)}


def test_contact_and_transfer_of_a_member():
    """A contact given to a shell of a structure was ignored, and the plate went through its support."""
    def shells():
        return [si.Shell(p, si.isotropic(70e9, .3, .01)) for p in (strip((0, 0, 0), (0, .4, 0)), strip((0, .4, 0), (0, .4, 0)))]
    plane = si.contact.Plane((0, 0, -.01), (0, 0, 1))
    s = si.Structure(shells())
    with pytest.raises(ValueError, match=r"shell 1 of a structure.*add_contact\(1, body\)"):
        s.shells[1].add_contact(plane)
    a, b = shells()
    b.add_contact(plane)
    with pytest.raises(ValueError, match="shell 1 has a contact"):
        si.Structure([a, b])

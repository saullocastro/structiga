"""Warnings about forces that are wrong while the displacements are right, their price, and how often they come."""
import os
import warnings

import numpy as np
import pytest
from shapes import cylinder, flat

import structiga as si
from structiga import checks

EDGES = ["u0", "u1", "v0", "v1"]
ALU = dict(E=70e9, nu=0.3, rho=2700)


@pytest.fixture(autouse=True)
def fresh():
    checks._seen.clear()
    yield
    checks._seen.clear()


def said(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f()
    return [str(x.message) for x in w if issubclass(x.category, si.AccuracyWarning)]


def tube(along, h=0.05, R=1.0, load=(0, 0, 1e3), p=3, L=4.0):
    """Quarter of a tube with the axis y, clamped at its foot, under a side load along z, against which the other half moves alike."""
    s = si.Shell(cylinder(R, 0, np.pi / 2, 0, L, p, 6, along), si.isotropic(h=h, **ALU))
    s.clamp("v0"), s.symmetry("u0"), s.fix("u1", "xy"), s.add_surface_force(load)
    return s


def plate(n, p=3, load=None, h=0.01):
    s = si.Shell(flat((0, 0, 0), (1, 0, 0), (0, 1, 0), p, n, n), si.isotropic(h=h, **ALU))
    s.clamp(EDGES)
    s.add_pressure(1e3) if load is None else s.add_point_force((0.5, 0.5), load)
    return s


def test_wrong_forces_with_right_displacements():
    """Beside the clamp of a tube N11 was twice the true one while halved elements moved the displacements by 1.6 %: nothing was said."""
    s, fine = tube(14, h=0.02), tube(80, h=0.02)
    with checks.quiet():
        r, f = s.static(), fine.static()
        assert checks.mesh_error(r)[0] < 0.02
        at = np.stack([np.full(20, 0.02), np.full(20, 0.035)], 1) * [s.patch.U[-1], s.patch.V[-1]]
        a, b = s.resultants(r.d, at)[0], fine.resultants(f.d, at)[0]
    assert a[0, 0] / b[0, 0] > 1.9
    told = said(s.static)
    assert len(told) == 1 and "near (" in told[0] and "of the largest ones" in told[0] and "displacements are right" in told[0]
    assert not said(tube(20, h=0.05).static)
    told = said(plate(6, 2).static)                             # moments of degree 2, whose deflection is not bad
    assert len(told) == 1


def test_no_alarm_where_stresses_have_no_limit():
    """The moment below a point force and in corners grows with every finer mesh."""
    s = plate(12, load=(0, 0, 100.0))
    with checks.quiet():
        r = s.static()
        M = [np.abs(m.resultants(m.static().d, (0.499, 0.499))[1]).max() for m in (s, s.divided((2, 2)))]
    assert M[1] > 1.15 * M[0]
    assert not said(s.static)
    F = checks._Fields(s)                                       # and halved elements were not kept from saying it
    fine = checks._halves(s)
    with checks.quiet():
        assert F.change(F.of(s, r.d), F.of(fine, fine.static().d))[2][0] < 0.05
    pulled = si.Shell(flat((0, 0, 0), (1, 0, 0), (0, 0.4, 0), 3, 10, 6), si.isotropic(h=0.01, **ALU))
    pulled.clamp("u0"), pulled.add_edge_force("u1", (1e4, 0, 0))
    assert not said(pulled.static)


def test_rounding_is_no_coarse_mesh():
    """A heated plate between rigid walls does not move, and halved elements changed its displacements of 1e-19 by 100 %."""
    s = si.Shell(flat((0, 0, 0), (1, 0, 0), (0, 1, 0), 3, 8, 8), si.isotropic(h=0.01, alpha=23e-6, **ALU))
    s.fix(EDGES, "xyz"), s.add_temperature(50.0)
    assert not said(s.static)


@pytest.mark.parametrize("kind", ["plate", "beam"])
def test_clear_cases_need_no_finer_mesh(kind, monkeypatch):
    """The first static() of a small model took five times as long as before: now a mesh of larger elements, which needs no stiffness of its own, settles what is clear."""
    if kind == "plate":
        s = plate(20)
    else:
        s = si.Structure([si.Shell(flat(O, (1, 0, 0), d, 3, 12, 3), si.isotropic(h=0.002, **ALU)) for O, d in (((0, 0, 0), (0, 0.1, 0)), ((0, 0, 0), (0, 0, 0.1)))])
        [x.clamp("u0") for x in s.shells], s.shells[1].add_edge_force("u1", (0, 0, 100.0))
    monkeypatch.setattr(checks, "_halves", lambda model: pytest.fail("the finer model was built"))
    assert not said(s.static)


def test_larger_elements_are_a_part_of_the_mesh():
    """The solution with the functions of larger elements is that of the coarse mesh itself; the energy of a cut plate falls a little."""
    s, coarse = plate(12), plate(6)
    with checks.quiet():
        r, c = s.static(), coarse.static()
    x = np.random.default_rng(1).random((30, 2))
    assert np.allclose(s.displacement(checks._doubled(r), x), coarse.displacement(c.d, x), atol=1e-9 * np.abs(c.d).max())
    sc = pytest.importorskip("structcad")
    m = sc.Model()
    s = si.Structure.from_shape(m.rect(1, 1) - m.disk(0.2, (0.5, 0.5, 0)), si.isotropic(h=0.01, **ALU), size=0.05)
    s.clamp(lambda e: abs(e.midpoint[0]) < 1e-9), s.add_edge_force(lambda e: abs(e.midpoint[0] - 1) < 1e-9, (1e4, 0, 0))
    with checks.quiet():
        r = s.static()
    assert 0.98 < r.f @ checks._doubled(r) / (r.f @ r.d) < 1


# ---- how often ----
def test_each_model_is_told_once():
    """The second model with the same number of unknowns heard nothing."""
    first = tube(5)
    assert len(said(first.static)) == 1 and not said(first.static) and not said(tube(5).static)
    assert len(said(tube(5, R=1.5).static)) == 1                # another shape
    assert len(said(tube(5, load=(0, 1e3, 1e3)).static)) == 1   # another load
    assert not said(tube(5, load=(0, 0, 5e3)).static)           # five times the same
    assert len(said(tube(5, h=0.03).static)) == 1               # another thickness
    first.add_pressure(1e5)                                     # the same model with one more load
    assert len(said(first.static)) == 1


def test_an_optimiser_hears_it_once():
    """Shape, thickness and load change a little at each step and much in the end."""
    told = [said(tube(5, h=0.05 * 1.03**k, R=1 + 0.01 * k, load=(0, 0, 1e3 + 10 * k)).static) for k in range(30)]
    assert len(told[0]) == 1 and not any(told[1:])
    laminate = lambda a: si.Laminate([si.Ply(h=0.025, angle=x, E1=140e9, E2=10e9, nu12=0.3, G12=5e9, G13=5e9, G23=3e9) for x in (a, -a)], direction=(0, 1, 0))
    checks._seen.clear()
    count = 0
    for a in np.linspace(0, 60, 25):
        s = tube(5)
        t = si.Shell(s.patch, laminate(a))
        t.clamp("v0"), t.symmetry("u0"), t.fix("u1", "xy"), t.add_surface_force((0, 0, 1e3))
        count += len(said(t.static))
    assert count <= 1


def test_the_limit_of_stresses_at_edges_is_the_same_everywhere():
    """A message of a commit said 5 %, the code 10 %."""
    import re
    from structiga import strength
    limit = f"{100 * checks.RIM:.0f} %"
    assert limit == "10 %"
    for text in (strength.Strength.at_edges.__doc__, checks.__doc__):
        assert re.search(r"more than " + limit + r" above", text)
    page = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "doc", "source", "strength.md")
    if os.path.exists(page):
        with open(page, encoding="utf-8") as f:
            assert f"more than {limit} above `index`" in f.read()

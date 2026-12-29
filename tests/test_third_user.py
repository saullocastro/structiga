"""What a third new user met, with whole tasks from the CAD model to the decision."""
import warnings

import numpy as np
import pytest
import structcad as sc

import structiga as si
from structiga import checks, strength

ALU = dict(E=70e9, nu=0.3, rho=2700)


def tank(size, h=8e-3, R=4.0, H=8.0, directions=(0, 0, 1), sections=None):
    """A quarter of an open tank of two courses, full of water, clamped at its base."""
    m, c = sc.Model(), np.sqrt(0.5)
    course = lambda a, b: m.wire(m.arc3((R, 0, a), (R * c, R * c, a), (0, R, a))).extrude((0, 0, b - a))
    shape = m.fragment([course(0, H / 2).tag("low"), course(H / 2, H).tag("up")])
    s = si.Structure.from_shape(shape, sections or si.isotropic(200e9, 0.3, h, 7850, direction=directions), size=size)
    s.clamp(lambda e: abs(e.midpoint[2]) < 1e-9)
    s.symmetry(lambda e: abs(e.midpoint[0]) < 1e-9, (1, 0, 0)), s.symmetry(lambda e: abs(e.midpoint[1]) < 1e-9, (0, 1, 0))
    s.add_pressure(["low", "up"], lambda x: 9810 * (H - x[:, 2]), along=(1, 1, 0))
    return s


def said(f):
    checks._seen.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = f()
    return r, [str(x.message) for x in w if issubclass(x.category, (si.AccuracyWarning, RuntimeWarning))]


def test_layer_that_the_elements_do_not_see():
    c = 4 * np.sqrt(0.5)
    z = [(c, c, x) for x in np.linspace(0.05, 3.95, 60)]
    fine, quiet = said(lambda: tank(1.6, h=0.032).refined("supports", distance=0.8, levels=3).static())
    coarse, told = said(lambda: tank(1.0, h=0.032).static())
    hoop = lambda r: r.shell.resultants(np.array(r.d), z, linear=True)[0][:, 1].max()
    assert hoop(coarse) / hoop(fine) - 1 > 0.03                 # several percent, although the work of the loads is right to 2 %
    assert not quiet and len(told) == 1 and "too large for the bending beside" in told[0]
    plate = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], degree=1).refine(3, 6), si.isotropic(h=0.01, **ALU))
    plate.clamp(["u0", "u1", "v0", "v1"]), plate.add_pressure(1e3)
    assert not said(plate.static)[1]                            # an ordinary mesh


def test_points_on_several_shells():
    s = tank(0.8)
    d, c = np.array(s.static().d), 4 * np.sqrt(0.5)
    z = np.array([1.0, 6.0, 3.0, 5.0])                          # not in the order of the shells
    X = [(c, c, x) for x in z]
    N, M = s.resultants(d, X)
    e, axes = s.strains(d, X)
    S = s.stresses(d, X)
    same = lambda one, all_: np.allclose(one, all_, rtol=0, atol=1e-9 * np.nanmax(np.abs(all_)), equal_nan=True)
    for k, x in enumerate(X):
        assert same(s.resultants(d, x)[0], N[[k]]) and same(s.resultants(d, x)[1], M[[k]]) and same(s.stresses(d, x), S[[k]])
        assert same(s.strains(d, x)[0], e[[k]]) and same(s.strains(d, x)[1], axes[[k]])
    with pytest.raises(ValueError, match="where the shells .* meet"):
        s.resultants(d, [(c, c, 1.0), (c, c, 4.0), (c, c, 5.0)])
    steel = lambda v: si.isotropic(200e9, 0.3, 8e-3, 7850, direction=v)
    s = tank(0.8, sections={"low": steel((0, 0, 1)), "up": steel((1, -1, 0))})
    with pytest.raises(ValueError, match="material axes of the shells"):
        s.resultants(d, X)
    ply = lambda n: si.Laminate([si.Ply(h=8e-3 / n, E1=200e9, E2=200e9, nu12=0.3, G12=77e9, G13=77e9, G23=77e9)] * n, direction=(0, 0, 1))
    s = tank(0.8, sections={"low": ply(1), "up": ply(2)})
    with pytest.raises(ValueError, match="numbers of plies"):
        s.stresses(d, X)
    m = sc.Model()
    s = si.Structure.from_shape(m.fragment([m.rect(1, 1), m.line((0, 1, 0), (1, 1, 0)).extrude((0, 0, 1))]), si.isotropic(h=0.01, **ALU), size=0.5)
    with pytest.raises(ValueError, match="normals of the shells|material axes of the shells"):
        s.resultants(np.zeros(s.n), [(0.5, 0.5, 0), (0.5, 1, 0.5)])


def test_moving_body_is_the_only_load():
    s = si.Shell(si.Patch([[(0, 0, 0), (0, 0.1, 0)], [(1, 0, 0), (1, 0.1, 0)]], degree=1).refine(3, (8, 1)), si.isotropic(200e9, 0.0, 0.002))
    s.clamp("u0")
    s.add_contact(si.contact.Cylinder(0.05, origin=(0.9, 0, 0.051), axis=(0, 1, 0)).moving(lambda t: (0, 0, -0.02 * t)))
    path, told = said(lambda: s.nonlinear(initialInc=0.5))
    force = abs(path.contact_results()[0]["force"][2])
    assert abs(force / (3 * 200e9 * 0.1 * 0.002**3 / 12 * 0.02 / 0.9**3) - 1) < 0.02
    assert path.residual() < 1e-4 and not any("residual" in x for x in told)       # it was 1, since the forces of the body and the strip cancel


def test_strengths_of_the_material_that_thin_shells_do_not_need():
    known = dict(Xt=1500e6, Xc=1200e6, Yt=50e6, Yc=200e6, S12=80e6)

    def state(extra, theory="thin"):
        ply = lambda a: si.Ply(h=1e-3, E1=140e9, E2=9e9, nu12=0.3, G12=5e9, angle=a, G13=5e9, G23=3e9, strengths=dict(known, **extra))
        s = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], degree=1).refine(3, 4), si.Laminate([ply(0), ply(90), ply(90), ply(0)], direction=(1, 0, 0)), theory=theory)
        s.clamp(["u0", "u1", "v0", "v1"]), s.add_pressure(1e3)
        return s.static()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", si.AccuracyWarning)
        plain, full = state({}), state(dict(S13=70e6, S23=60e6))
        assert full.strength(strength.tsai_wu()).reserve_factor == plain.strength(strength.tsai_wu()).reserve_factor
        thick = lambda extra: state(extra, "shear").strength(strength.tsai_wu()).reserve_factor
        assert thick(dict(S13=1e5, S23=1e5)) < 0.9 * thick({})  # there they count
        assert full.strength(strength.hashin()).reserve_factor > 0
        with pytest.raises(ValueError, match="theory='shear'"):
            full.strength(strength.tsai_wu(dict(known, S23=60e6)))
        with pytest.raises(ValueError, match="S23 = Yc / 2"):
            plain.strength(strength.hashin())

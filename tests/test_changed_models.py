"""Models that are changed after an analysis give what a model gives that was so from the start; changes that would have no effect are refused."""
import numpy as np
import pytest

from shapes import si

ANGLES = np.array([[10., 40.], [30., 60.]])


def laminate(angles=ANGLES):
    ply = lambda t: si.Ply(.0025, 140e9, 10e9, .3, 5e9, 5e9, 3e9, angle=t, alpha1=1e-6, alpha2=3e-5, rho=1600)
    return si.Laminate([ply(si.SplineField("a", angles, degree=1)), ply(-20.), ply(70.)], direction=(1, 0, .2))


def nets():
    strip = lambda p, b, n: si.Patch([[p, np.add(p, b)], [np.add(p, (1, 0, 0)), np.add(np.add(p, b), (1, 0, 0))]], 1).refine(3, n)
    return [strip((0, 0, 0), (0, .4, 0), (4, 2)), strip((0, .4, 0), (0, .1, .3), (5, 2))]


def angle_section(section, theory="thin", patches=None, **options):
    """Two strips at an angle, with other meshes."""
    s = si.Structure([si.Shell(p, section, theory=theory) for p in patches or nets()], **options)
    for x in s.shells:
        x.clamp("u0")
    s.shells[0].add_edge_force("u1", (0, 0, 100.))
    return s


def same(a, b, tol=1e-9):
    d = 1e-3 * np.sin(np.arange(a.n))
    for x, y in ((a.calc_KT(d).toarray(), b.calc_KT(d).toarray()), (a.calc_fint(d), b.calc_fint(d)), (a.static().d, b.static().d)):
        assert np.linalg.norm(x - y) <= tol * np.linalg.norm(y)


@pytest.mark.parametrize("coupling", ["nitsche", "penalty"])
@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_other_fields_after_an_analysis(theory, coupling):
    """The laminates at the joints kept the old angles: the stiffness was wrong by 86 %, the displacements by 0.6 %."""
    s = angle_section(laminate(), theory, coupling=coupling)
    s.static()
    new = np.array([[0., 10.], [80., 20.]])
    same(s.with_fields(a=new), angle_section(laminate(new), theory, coupling=coupling))


@pytest.mark.parametrize("theory", ["thin", "shear"])
@pytest.mark.parametrize("section", ["laminate", "metal"])
def test_imperfection_after_an_analysis(theory, section):
    """The factors of the joints belonged to the perfect shape. Modes come from an analysis, so this is the usual order: the stiffness was wrong by up to 85 % for large imperfections."""
    sec = laminate() if section == "laminate" else si.isotropic(70e9, .3, .01, 2700.)
    s = angle_section(sec, theory)
    s.static()
    r = s.imperfect(lambda X: np.stack([0 * X[:, 0], .05 * X[:, 0]**2, .1 * X[:, 0] * X[:, 1]], 1))      # both nets have this shape exactly, so the joint of the new model is the same line
    X = [x.patch.P for x in r.shells]
    same(r, angle_section(sec, theory, [si.Patch(x, (3, 3), (p.U, p.V)) for x, p in zip(X, nets())]), 1e-6)      # points of the joint to about 1e-9


@pytest.mark.parametrize("coupling", ["nitsche", "penalty"])
def test_second_temperature_after_an_analysis(coupling):
    """The forces of the temperature at the joints stayed those of the first one."""
    s, t = (angle_section(laminate(), coupling=coupling) for _ in range(2))
    for x in (s, t):
        x.shells[0].add_temperature(10.)
        if x is s:
            x.static()
        x.shells[0].add_temperature(30., 200.)
    same(s, t)


def test_numbers_that_were_handed_on_cannot_change():
    s = angle_section(laminate())
    metal = si.isotropic(70e9, .3, .01, 2700.)
    shell, ply = si.Shell(nets()[0], metal), s.shells[0].section.plies[1]
    for x in (shell.patch.P, shell.patch.w, shell.patch.U, metal.C, metal.mass, s.shells[0].section.fields["a"].values):
        with pytest.raises(ValueError, match="read-only"):
            x[...] = 1
    for x, name in ((shell, "section"), (shell, "patch"), (shell, "theory"), (shell.patch, "P"), (metal, "C"), (s, "penalty"), (s, "coupling"), (ply, "h"), (s.shells[0].section.fields["a"], "values")):
        with pytest.raises(AttributeError, match=f"{name} cannot be changed"):
            setattr(x, name, getattr(x, name))

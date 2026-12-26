"""The public interface as a first user meets it: order of arguments, defaults, texts, and refusals that name what is wrong."""
import numpy as np
import pytest

from shapes import si

NET = [[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]]


def plate():
    return si.Shell(si.Patch(NET, 1).refine(3, 4), si.isotropic(70e9, .3, .01, 2700))


def test_patch_defaults():
    """Knots left out are equal divisions; one number stands for both directions."""
    P = np.random.default_rng(1).random((5, 4, 3))
    a, b = si.Patch(P, (3, 2)), si.Patch(P, (3, 2), ([0, 0, 0, 0, .5, 1, 1, 1, 1], [0, 0, 0, .5, 1, 1, 1]), np.ones((5, 4)))
    assert np.array_equal(a.U, b.U) and np.array_equal(a.V, b.V) and np.array_equal(a.w, b.w)
    assert si.Patch(NET, 1).refine(3, 2).shape == si.Patch(NET, 1).refine((3, 3), (2, 2)).shape == (5, 5)
    with pytest.raises(ValueError, match="at least 4"):
        si.Patch(NET, 3)
    with pytest.raises(ValueError, match=r"\(5, 4\) is needed"):         # transposed weights would be taken for others without a message
        si.Patch(P, (3, 2), weights=np.ones((4, 5)))


@pytest.mark.parametrize("call, text", [
    (lambda s: s.add_pressure((0, 0, 5.)), "one number"),               # was taken for the pressure 0
    (lambda s: s.add_edge_moment("u1", (0, 5., 0)), "one number"),
    (lambda s: s.add_edge_force("u1", 5.), "three numbers"),
    (lambda s: s.add_point_force((1, 1), (1, 2)), "force"),
    (lambda s: s.fix((1, 1), "z"), "of a corner"),                      # parameters of a point were taken for numbers of control points
    (lambda s: s.frequencies(0), "at least 1"),
    (lambda s: si.contact.Sphere((1, 1, 1), 5.), "the radius"),         # the order of other programs
    (lambda s: si.contact.Cylinder(1., 2., (0, 0, 1)), "the origin")])
def test_refused(call, text):
    s = plate()
    s.clamp("u0")
    with pytest.raises(ValueError, match=text):
        call(s)


def test_wrong_types_and_names():
    s = plate()
    s.clamp("u0"), s.add_pressure(1.)
    r = s.static()
    with pytest.raises(TypeError, match="attribute d"):
        s.displacement(r, (1, 1))
    with pytest.raises(TypeError, match="a Patch and a Section"):
        si.Shell(s.section, s.patch)
    with pytest.raises(AttributeError, match="add_edge_force"):
        s.add_load("u1", 1.)
    with pytest.raises(AttributeError, match="frequencies"):
        s.frequency(1)


def test_repr():
    """One line that says what the object is and how large."""
    s = plate()
    s.clamp("u0"), s.add_edge_force("u1", (-1., 0, 0))
    b = s.buckling(2)
    for x, text in ((s, "16 elements, 147 unknowns"), (s.section, "1 ply"), (s.static(), "largest displacement"), (b, "load factors ["), (b.gradient(0), "value"), (s.frequencies(1), "rad"),
                    (s.nonlinear(initialInc=1.), "states"), (si.Structure([s]), "1 shell"), (si.contact.Sphere(2.), "Sphere"), (si.dynamics.Point((0, 1), (0, 0, 1)), "displacement")):
        assert text in repr(x) and "\n" not in repr(x) and "object at" not in repr(x), repr(x)


def test_results_of_a_structure():
    """The results at points of a structure are those of its shells."""
    a = plate()
    b = si.Shell(si.Patch(np.add(NET, (1, 0, 0)), 1).refine(3, 3), a.section)
    s = si.Structure([a, b])
    a.clamp("u0"), b.add_pressure(1e3)
    d = s.static().d
    for n in "strains", "resultants", "stresses":
        one, other = getattr(s, n)(d, (.3, .5), shell=1), getattr(b, n)(s.split(d)[1], (.3, .5))
        assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(one, other))
    with pytest.raises(ValueError, match="0 to 1"):
        s.stresses(d, (.3, .5), shell=2)


def test_direction_from_cad():
    """The parameters of a CAD face run as the CAD model has them: fibres need a direction in space, isotropic sections do not."""
    sc = pytest.importorskip("structcad")
    f = sc.Model().rect(1, 1)
    ply = dict(h=1e-3, E1=1e11, E2=1e10, nu12=.3, G12=5e9, G13=5e9, G23=3e9)
    with pytest.warns(UserWarning, match="Give the section a direction"):
        si.Structure.from_shape(f, si.Laminate([si.Ply(**ply)]))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = si.Structure.from_shape(f, si.Laminate([si.Ply(**ply)], direction=(1, 0, 0)))
        t = si.Structure.from_shape(f, si.isotropic(1e10, .3, 1e-3, direction=(1, 0, 0)))
    for x in s, t:                                                      # stretched along x
        d = np.zeros((x.shells[0].patch.n, 3))
        d[:, 0] = 1e-6 * x.shells[0].patch.P[..., 0].ravel()
        assert np.allclose(x.strains(d.ravel(), (.3, .6), linear=True)[0][0, :3], (1e-6, 0, 0), atol=1e-14)


def test_limit_of_the_section():
    """von_mises() takes the limit of the section; it was 1 whatever the section said."""
    from structiga import measures
    p = si.Patch(NET, 1).refine(3, 4)
    s, t = (si.Shell(p, si.isotropic(70e9, .3, .01, limit=k)) for k in (300e6, None))
    for x in s, t:
        x.clamp("u0"), x.add_pressure(1e3)
    r = s.static()
    assert np.isclose(r.strength(measures.von_mises()).reserve_factor, 300e6 * r.strength(measures.von_mises(1.)).reserve_factor)
    assert np.isclose(r.measure_value(measures.von_mises(), (.5, .5)), r.measure_value(measures.von_mises(1.), (.5, .5)) / 300e6)
    with pytest.raises(ValueError, match="no ply has a limit"):
        t.static().strength(measures.von_mises())


def test_sign_of_modes(monkeypatch):
    """The sign of a mode does not depend on the solver: it decides which imperfection `knockdown` applies."""
    from structiga import analyses
    s = plate()
    s.clamp("u0"), s.add_edge_force("u1", (-1., 0, 0))
    solve = analyses.buckling, analyses.frequencies
    one = s.buckling(3).modes, s.frequencies(3).modes
    for name, f in zip(("buckling", "frequencies"), solve):
        monkeypatch.setattr(analyses, name, lambda *a, f=f, **k: (lambda v, x, *r: (v, -x, *r))(*f(*a, **k)))
    assert all(np.array_equal(a, b) for a, b in zip(one, (s.buckling(3).modes, s.frequencies(3).modes)))
    for x in one:
        assert all(v[np.argmax(np.abs(v) > .5 * np.abs(v).max())] > 0 for v in x.T)


def test_corners():
    """A corner is one control point, also of a refined model."""
    s = plate()
    s.fix("u1v0", "xy")
    n = s.patch.shape
    assert np.flatnonzero(np.asarray(s.reduction[0].sum(1)).ravel() == 0).tolist() == [3 * (n[0] - 1) * n[1], 3 * (n[0] - 1) * n[1] + 1]
    s.fix("u0", "xz"), s.fix("u1", "z"), s.add_edge_force("u1", (1e3, 0, 0))
    f = s.refined((.1, .9, 0), distance=.1)
    assert np.isclose(f.displacement(f.static().d, (1, 0))[0, 0], 0, atol=1e-15)

"""Patches: refinement, chain rule, faces of structCAD."""
import numpy as np
import pytest
from shapes import annulus, flat, hemisphere, rect, roof, si


def curved(seed=0):
    """Rational patch without any symmetry, with knots inside and one parameter."""
    r = np.random.default_rng(seed)
    P = np.array([[[i, j, 0.3 * np.sin(i) * j] for j in range(4)] for i in range(6)]) + 0.1 * r.standard_normal((6, 4, 3))
    return si.Patch(P, (3, 2), ([0, 0, 0, 0, .3, .6, 1, 1, 1, 1], [0, 0, 0, .5, 1, 1, 1]), 1 + .4 * r.random((6, 4)), dP=r.standard_normal((1, 6, 4, 3)), dw=0.3 * r.standard_normal((1, 6, 4)), names=["a"])


def test_refinement_keeps_surface_and_functions():
    """Degree elevation with knot insertion leaves the surface unchanged at random points, also in two steps and with double knots."""
    s = curved()
    uv = np.random.default_rng(1).random((40, 2))
    for f in (s.refine((5, 4), (3, 2)), s.refine((4, 2)).refine(elements=(2, 3)), s.refine(knots=([.3, .45, .45], [.1]))):
        assert np.abs(f.evaluate(uv) - s.evaluate(uv)).max() < 1e-13
        assert f.base is s and f.T.shape == (f.n, s.n)
        assert np.abs(f.T @ np.ones(s.n) - 1).max() < 1e-13                     # the functions add up to one
        # derivative of the refined control points against differences of the refinement
        h = 1e-5
        g = [si.Patch(s.P + e * s.dP[0], (3, 2), (s.U, s.V), s.w + e * s.dw[0]).refine((f.p, f.q), knots=[_extra(f, s, k) for k in (0, 1)]) for e in (h, -h)]
        assert np.abs((g[0].P - g[1].P) / 2 / h - f.dP[0]).max() < 1e-8
        assert np.abs((g[0].w - g[1].w) / 2 / h - f.dw[0]).max() < 1e-8


def _extra(f, s, k):
    """Knots of f that s does not have after the elevation."""
    U, V = (f.U, s.U) if k == 0 else (f.V, s.V)
    t = (f.p - s.p, f.q - s.q)[k]
    x, m = np.unique(U, return_counts=True)
    y, n = np.unique(V, return_counts=True)
    have = dict(zip(y, n + t))
    r = np.concatenate([np.repeat(a, c - have.get(a, 0)) for a, c in zip(x, m)])
    return r


def test_pull_back_is_the_transpose():
    """Gradient times direction is the same before and after the refinement."""
    s = curved()
    f = s.refine((4, 4), (2, 2))
    r = np.random.default_rng(2)
    gP, gw = r.standard_normal(f.P.shape), r.standard_normal(f.w.shape)
    bP, bw = f.pull_back(gP, gw)
    assert np.isclose(np.sum(bP * s.dP[0]) + np.sum(bw * s.dw[0]), f.chain(gP, gw)[0], rtol=1e-12)


def test_areas():
    """Areas of exact conics: half cylinder strip, zone of the sphere, complete ring."""
    assert np.isclose(roof(2, .7, 3, 5, 6, 1).area(), 2 * 1.4 * 3, rtol=1e-12)
    assert np.isclose(hemisphere(2, 1.1, 6, 6, 6).area(), np.pi / 2 * 4 * np.sin(1.1), rtol=1e-12)
    assert np.isclose(annulus(6, 10, 4, 24, 1).area(), np.pi * 64, rtol=1e-12)


def test_refusals():
    P = np.zeros((3, 3, 3))
    for args, text in (((2, 2, [0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1], P), "5 knots in u"), ((2, 2, [0, 0, 0, 1, 1, 1], [0, 0, .5, 1, 1, 1], P), "clamped"),
                       ((2, 2, [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], P, -np.ones((3, 3))), "smallest is -1"), ((1, 2, [0, 0, .5, .5, 1, 1], [0, 0, 0, 1, 1, 1], np.zeros((4, 3, 3))), "torn at u = 0.5")):
        with pytest.raises(ValueError, match=text):
            si.Patch(args[4], args[:2], args[2:4], *args[5:])
    s = curved()
    with pytest.raises(ValueError, match="below the present degree 3"):
        s.refine((2, 2))
    with pytest.raises(ValueError, match="outside the patch"):
        s.evaluate((1.2, 0))


VALUES = dict(r=1.0, h=2.0, a=3.0, t=70.0)


def cad(which, **change):
    sc = pytest.importorskip("structcad")
    m = sc.Model(**{**VALUES, **change})
    r, h, a, t = (m[k] for k in "rhat")
    part = lambda s, k=0: si.Patch.from_face(s.faces[k])
    if which == "plane":
        return part(m.rect(a, h))
    if which == "half cylinder":
        return part(m.cylinder(r, h), 2)
    if which == "cylinder":
        return part(m.extrude(m.arc(r, sc.rad(50), sc.rad(t), (0, 0, 0)), (0, 0, h)))
    if which == "cone":
        return part(m.cone(r, a, h), 1)
    if which == "sphere":
        return part(m.revolve(m.arc(r, 0.0, sc.rad(t), (0, 0, 0), normal=(0, -1, 0)), angle=sc.rad(90)))
    if which == "torus":
        return part(m.revolve(m.arc(r, sc.rad(10), sc.rad(t), (a, 0, 0), normal=(0, -1, 0)), angle=sc.rad(t * 2)))
    s = m.nurbs_face([[(i * a, j * h, r * i * j) for j in range(4)] for i in range(4)], weights=[[1 + .1 * r * i * j for j in range(4)] for i in range(4)])
    return si.Patch.from_face(s.faces[0], s)


AREA = {"plane": 6.0, "half cylinder": 2 * np.pi, "cylinder": 2 * np.radians(20), "cone": np.pi * 2 * np.sqrt(8), "sphere": np.pi / 2 * np.sin(np.radians(70))}


@pytest.mark.parametrize("which", ["plane", "half cylinder", "cylinder", "cone", "sphere", "torus", "nurbs"])
def test_from_face(which):
    """Area by formula, and dP/dp, dw/dp against differences of rebuilt models with two step sizes."""
    s = cad(which)
    assert s.names == ("r", "h", "a", "t")
    if which in AREA:
        assert np.isclose(s.refine((6, 6), (4, 4)).area(), AREA[which], rtol=1e-9)
    for i, n in enumerate(s.names):
        for e in (1e-2, 1e-3):
            g = {k: cad(which, **{n: VALUES[n] + k * e}) for k in (-2, -1, 1, 2)}
            for x, d in (("P", s.dP), ("w", s.dw)):
                v = {k: getattr(q, x) for k, q in g.items()}
                assert np.abs((8 * (v[1] - v[-1]) - v[2] + v[-2]) / 12 / e - d[i]).max() < 1e-7


def test_spline_face_needs_no_shape():
    """The derivatives of a spline face were refused without its shape; structCAD now gives them."""
    sc = pytest.importorskip("structcad")
    make = lambda r: si.Patch.from_face(sc_face(sc, r))
    p, a, b = make(1.0), make(1.01), make(.99)
    assert p.names == ("r",) and np.abs((a.P - b.P) / .02 - p.dP[0]).max() < 1e-12 and np.abs(p.dP).max() > 1


def sc_face(sc, r):
    m = sc.Model(r=r)
    return m.nurbs_face([[(i, j * m["r"], 0) for j in range(4)] for i in range(4)]).faces[0]


def test_from_face_refusals():
    sc = pytest.importorskip("structcad")
    m = sc.Model(r=1.0)
    with pytest.raises(ValueError, match="2 edges"):
        si.Patch.from_face(m.sphere(1).faces[0])
    with pytest.raises(ValueError, match="1 holes"):
        si.Patch.from_face((m.rect(4, 4) - m.disk(m["r"], (2, 2, 0))).faces[0])
    m = sc.Model(w=0.0)                                                      # a side that turns with a parameter
    t = m.cylinder(1, 5, origin=(0, 0, -2)) - m.box(9, 9, 9, origin=(-4, -4, 0)).rotate(m["w"], axis=(1, 0, 0))
    turning = [f for f in t.faces if f.type == "cylinder" and f.spline().leaving]
    with pytest.raises(ValueError, match="only at the present values"):
        si.Patch.from_face(turning[0])
    n = sc.Model()
    whole = n.nurbs_face([[(i, j, .1 * i * j) for j in range(4)] for i in range(4)])
    cut = (whole - n.box(1.5, 9, 9, origin=(-.5, -.5, -1))).faces[0]         # along a parameter line: structCAD cuts the patch as well
    assert np.isclose(si.Patch.from_face(cut).refine((6, 6), (4, 4)).area(), cut.area, rtol=1e-7)
    with pytest.raises(ValueError, match="trimmed"):
        si.Patch.from_face((whole - n.box(2, 9, 9, origin=(-1, -4, -1)).rotate(.2)).faces[0])


def test_deformed_surface_returns_to_structcad():
    """A deformed shell becomes a face of structCAD with the same area."""
    sc = pytest.importorskip("structcad")
    shell = si.Shell(roof(2, .7, 3, 3, 4, 3), si.isotropic(1, .3, .01))
    d = 0.1 * np.random.default_rng(0).standard_normal(shell.n)
    q = shell.deformed(d)
    face = q.to_structcad(sc.Model()).faces[0]
    assert np.isclose(face.area, q.refine((6, 6), (4, 4)).area(), rtol=1e-6)
    uv = [(.2, .3), (.9, .5)]
    assert np.allclose(q.evaluate(uv), shell.patch.evaluate(uv) + shell.displacement(d, uv), atol=1e-14)


def test_points_with_rounding():
    """A corner that is off by the rounding of a CAD kernel is the corner; anything farther is refused."""
    p = flat((0, 0, 0), (1, 0, 0), (0, 1, 0))
    assert np.array_equal(p.evaluate([[-5e-17, 1 + 2e-16]]), p.evaluate([[0., 1.]]))
    with pytest.raises(ValueError, match="outside the patch"):
        p.evaluate([[-1e-9, .5]])

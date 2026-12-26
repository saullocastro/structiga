"""Shells from CAD shapes with trimmed faces: closed solutions, untrimmed models, slivers, joints, supports, refusals."""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import iv, ivp, jv, jvp

import shapes  # noqa: F401  sets the paths

sc = pytest.importorskip("structcad")
import cad_shapes as cs  # noqa: E402
import structiga as si  # noqa: E402
from cad_shapes import E, NU, RHO  # noqa: E402
from structcad.structural import section_properties, stiffened_panel  # noqa: E402
from structiga import gradients as gr  # noqa: E402
from structiga.supports import Extension  # noqa: E402

near = lambda k, x: (lambda e: all(abs(e.point_at(t)[k] - x) < 1e-9 for t in (0., .5, 1.)))
H = .01
D = E * H**3 / 12 / (1 - NU**2)
SEC = si.isotropic(E, NU, H, RHO)
every = lambda e: True


# ---- closed solutions
@pytest.mark.parametrize("p, n, tol", [(3, 16, 1e-3), (4, 12, 1e-3)])
def test_clamped_circular_plate(p, n, tol):
    """w = q R^4 / (64 D). Frequencies omega R^2 sqrt(rho h / D) = k^2 from w = J_n(k r) I_n(k) - I_n(k r) J_n(k) and w' = 0 at r = 1. The disk is a trimmed square, held by the penalty alone."""
    m = sc.Model()
    s = si.Structure.from_shape(m.disk(1.), SEC, elements=n, degree=p)
    s.clamp(every)
    s.add_pressure(lambda f: True, 1.)
    assert np.isclose(s.mass(), np.pi * RHO * H, rtol=1e-9)
    assert np.isclose(s.shells[0].displacement(s.static().d, [(.5, .5)])[0, 2], 1 / 64 / D, rtol=tol)
    f = s.frequencies(3).values * np.sqrt(RHO * H / D)
    k = [brentq(lambda k: jvp(n, k) * iv(n, k) - ivp(n, k) * jv(n, k), a, a + 1) for n, a in ((0, 2.7), (1, 4.1), (1, 4.1))]
    assert np.allclose(f, np.square(k), rtol=1e-3)


def kirsch(x, y, a):
    q, t = a * a / (x * x + y * y), np.arctan2(y, x)
    return np.stack([1 - q * (1.5 * np.cos(2 * t) + np.cos(4 * t)) + 1.5 * q * q * np.cos(4 * t), -q * (.5 * np.cos(2 * t) - np.cos(4 * t)) - 1.5 * q * q * np.cos(4 * t),
                     -q * (.5 * np.sin(2 * t) + np.sin(4 * t)) + 1.5 * q * q * np.sin(4 * t)], 1)


def plate_with_hole(n, p, a=.25):
    """Square 2 x 2 with the tractions of the infinite plate on its sides: error of the stresses in the norm of the energy, and the largest stress at the hole."""
    m = sc.Model()
    s = si.Structure.from_shape(m.rect(2, 2, origin=(-1, -1, 0)) - m.disk(a), SEC, elements=n, degree=p)
    shell, f = s.shells[0], np.zeros(3 * s.shells[0].patch.n)
    for q, sides in s._edges.values():
        x, y, _ = q.points.T
        if np.hypot(x, y).max() > a + 1e-6:
            nx, ny = (np.where(abs(abs(c) - 1) < 1e-9, np.sign(c), 0) for c in (x, y))
            S = kirsch(x, y, a) * q.weights[:, None]
            f += (shell.patch.functions(sides[0].uv)[0].T @ np.stack([S[:, 0] * nx + S[:, 2] * ny, S[:, 2] * nx + S[:, 1] * ny, 0 * x], 1)).ravel()
    shell.add_load_vector(f)
    shell.fix(np.arange(shell.patch.n), "z")
    s.fix((-1., -1., 0.), "xy"), s.fix((1., -1., 0.), "y")
    d, (uv, w) = s.static().d, shell.points
    N = kirsch(*shell.patch.evaluate(uv)[:, :2].T, a)
    e, C = shell.resultants(d, uv, True)[0] - N, np.linalg.inv(SEC.C[:3, :3])
    norm = lambda e: np.sqrt(np.einsum("m,mi,ij,mj->", w, e, C, e))
    return norm(e) / norm(N), shell.resultants(d, [(.5, .5 + (a + 1e-9) / 2)], True)[0][0, 0]


def test_plate_with_a_hole():
    """Kirsch: convergence of the stresses, and three times the far stress at the hole."""
    e = [plate_with_hole(n, 3) for n in (16, 32)]
    assert e[1][0] < 2.5e-3 and e[0][0] / e[1][0] > 8
    e, peak = plate_with_hole(32, 4)
    assert e < 1e-3 and np.isclose(peak, 3, rtol=.01)


def oblique_square(n, p=3, penalty=1e3):
    """Simply supported square of side 1 cut from a patch 2 x 2 at 0.3 rad, under a pressure and a compressive load."""
    c, s_, m = np.cos(.3), np.sin(.3), sc.Model()
    X = lambda x, y: (c * x - s_ * y, s_ * x + c * y, 0)
    cut = m.polygon([X(-.5, -.5), X(.5, -.5), X(.5, .5), X(-.5, .5)]).translate(0, 0, -.5).extrude((0, 0, 1))
    s = si.Structure.from_shape(m.nurbs_face([[(-1, -1, 0), (-1, 1, 0)], [(1, -1, 0), (1, 1, 0)]], 1).common(cut), SEC, elements=n, degree=p, penalty=penalty)
    s.fix(every, "z"), s.fix(X(-.5, -.5), "xy"), s.fix(X(.5, -.5), (-s_, c, 0))
    on = lambda v: lambda e: abs(np.array(e.midpoint)[:2] @ (c, s_) - v) < 1e-9
    s.add_edge_force(on(.5), (-c, -s_, 0)), s.add_edge_force(on(-.5), (c, s_, 0)), s.add_surface_force(every, (0, 0, 1.))
    return s


def test_square_cut_from_a_larger_patch():
    """The exact values of the simply supported plate, as those of the untrimmed one."""
    s = oblique_square(32)
    assert (s.status[0] == 2).sum() > 40 and np.isclose(s.mass(), RHO * H, rtol=1e-12)
    f = np.sort(s.frequencies(3).values) * np.sqrt(RHO * H / D) / np.pi**2
    assert np.allclose(f, (2, 5, 5), rtol=3e-4)
    assert np.isclose(s.buckling(1).values[0], 4 * np.pi**2 * D, rtol=5e-4)
    assert np.isclose(s.shells[0].displacement(s.static().d, [(.5, .5)])[0, 2] * D, .00406235, rtol=5e-4)


# ---- slivers
def cut_plate(c, p, theory="thin", slope=None, load=(-100., 0, 1.)):
    """Clamped plate whose loaded side x = c wanders through the elements of a patch that stays: parallel to the knot lines, held by a tab, or oblique."""
    m = sc.Model(c=c)
    if slope is None:
        shape = m.rect(1, 1) - m.rect(1, .75, origin=(m["c"], 0, 0))
    else:
        shape = m.nurbs_face([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], 1) - m.polygon([(m["c"], 0, 0), (2, 0, 0), (2, 1, 0), (m["c"] + slope, 1, 0)])
    s = si.Structure.from_shape(shape, SEC, elements=8, degree=p, theory=theory)
    s.clamp(near(0, 0.))
    s.add_edge_force(lambda e: c - 1e-9 < e.midpoint[0] < c + .1 and .3 < e.midpoint[1] < .6, load)
    return s


@pytest.mark.parametrize("p, theory, slope", [(2, "thin", None), (3, "thin", None), (3, "shear", None), (4, "thin", None), (3, "thin", .13), (3, "shear", .13)])
def test_cut_line_wanders_through_the_elements(p, theory, slope):
    """For slivers down to 1e-7 of an element the equations stay well conditioned, and deflection, frequencies and buckling loads continue those of the next whole element: no spurious modes."""
    r = []
    for cut in (0.0, 1e-7, 1e-4, 1e-2):
        s = cut_plate((5 + cut) / 8 if cut or slope else .625, p, theory, slope)
        Z = s.reduction[0]
        w = np.linalg.eigvalsh((Z.T @ s.calc_K0() @ Z).toarray())
        assert w[-1] / w[0] < (2e6 if theory == "shear" else 2e5)
        r.append(np.r_[s.static().compliance, s.frequencies(4).values, s.buckling(2).values])
    assert np.allclose(r[1], r[0], rtol=2e-5) and np.allclose(r[2], r[0], rtol=2e-3) and np.allclose(r[3], r[0], rtol=.05)


def test_without_extension_buckling_has_false_modes(monkeypatch):
    """Why diagonal scaling alone is not enough: the moment left in a sliver, times the second derivative of a displacement in the plane that costs no energy there."""
    make = lambda: cut_plate((5 + 1e-6) / 8, 3, load=(-1., 0, 100.))
    good = make()
    assert good._extensions()
    monkeypatch.setattr(Extension.__init__, "__defaults__", (0.0,))
    bad = make()
    assert not bad._extensions() and bad.buckling(1).values[0] < .1 * good.buckling(1).values[0]
    assert np.isclose(bad.static().compliance, good.static().compliance, rtol=1e-6)


def rational(cut, a=1.2, theory="thin"):
    m = sc.Model(a=a)
    arc = m.arc(.5, np.pi / 2 - m["a"] / 2, np.pi / 2 + m["a"] / 2, (0, 0, 0), normal=(0, -1, 0), xdir=(1, 0, 0))
    return si.Structure.from_shape(arc.extrude((0, .5, 0)) - m.box(1, cut, 1, origin=(-.5, -.5, 0)).rotate(.1), SEC, elements=6, theory=theory)


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_extension_keeps_rigid_motions(theory):
    """Rotations of any size satisfy the extended functions of a rational patch exactly; the weights enter their derivative."""
    for cut in (.71, .72, .73):
        s = rational(cut, theory=theory)
        if s._extensions():
            break
    (i, e), = s._extensions()
    P, R = s.shells[0].patch.P.reshape(-1, 3), np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    d = np.r_[(P @ (R * np.linalg.det(R)).T - P + 1).ravel(), np.zeros(s.n - 3 * len(P))]
    assert np.abs(e.matrix @ d).max() < 1e-13 * np.abs(d).max() * abs(e.matrix).max()
    rng = np.random.default_rng(1)
    d, mu, dw = rng.normal(size=s.n), rng.normal(size=e.matrix.shape[0]), rng.normal(size=len(P))
    N = e.matrix.toarray()
    pick, w = np.arange(len(P)), s.shells[0].patch.w.ravel()
    scale = lambda h: np.r_[np.repeat(w + h * dw, 3), np.repeat(w + h * dw, 2 if theory == "shear" else 0)] / np.r_[np.repeat(w, 3), np.repeat(w, 2 if theory == "shear" else 0)]
    own = np.concatenate([at[f] for at, _, f in e._parts])
    form = lambda h: mu @ ((N * scale(h)) @ d / scale(h)[own])
    free = d - N.T @ np.linalg.solve(N @ N.T, N @ d)                       # the formula holds for displacements that satisfy the rows
    d = free
    assert np.isclose(e.gradient(mu, d)[1] @ dw, (form(1e-5) - form(-1e-5)) / 2e-5, rtol=1e-7) and pick.size == len(P)


# ---- joints
def test_blade_on_the_face_of_a_skin():
    """A blade tied at half the thickness of the skin by a rigid arm, against a skin whose surface is its upper face and whose material lies below, with a common edge. Both are the same mechanical model."""
    def make(arm, t=.01, N=12):
        m = sc.Model(y=.17, t=t)
        z = m["t"] / 2 if arm else 0 * m["t"]
        skin, blade = m.rect(.6, .4).tag("skin"), m.line((0, m["y"], z), (.6, m["y"] + .02, z)).extrude((0, 0, .05)).tag("blade")
        s = si.Structure.from_shape(m.collect([skin, blade]) if arm else m.fragment([skin, blade]), {"skin": si.isotropic(E, NU, t, RHO, offset=0 if arm else -t / 2), "blade": si.isotropic(E, NU, .004, RHO)}, elements=N)
        if arm:
            s.tie(lambda e: near(2, t / 2)(e) and abs(e.midpoint[0] - .3) < 1e-9, "skin")
        s.clamp(near(0, 0.))
        s.add_edge_force(lambda e: near(0, .6)(e) and e.midpoint[2] > .02, (-1e4, 300., 100.))
        return s
    a, b = make(True), make(False)
    assert np.allclose(a.joints[0].arms, (0, .005)) and np.isclose(a.mass(), b.mass(), rtol=1e-12)
    assert np.isclose(a.static().compliance, b.static().compliance, rtol=3e-3)
    assert np.allclose(a.frequencies(3).values, b.frequencies(3).values, rtol=3e-3) and np.isclose(a.buckling(1).values[0], b.buckling(1).values[0], rtol=.015)
    middle = si.Structure.from_shape(a.shape, SEC, elements=2)                 # without the tie the parts are not connected
    assert not middle.joints


def test_large_rotation_with_arms_and_offsets():
    """A rigid motion with a large rotation opens no joint and strains nothing, also with arms, kinks, cutouts and transverse shear."""
    for theory in ("thin", "shear"):
        m = sc.Model()
        skin, blade = (m.rect(.6, .4) - m.disk(.04, (.3, .31, 0))).tag("skin"), m.line((0, .17, .005), (.6, .19, .005)).extrude((0, .02, .05)).tag("blade")
        s = si.Structure.from_shape(m.collect([skin, blade]), si.isotropic(E, NU, .01, offset=.002), elements=3, theory=theory)
        s.tie(near(2, .005), "skin")
        R = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
        R = R * np.linalg.det(R)
        d = np.zeros(s.n)
        d[:3 * s._first[-1]] = np.concatenate([(x.patch.P.reshape(-1, 3) @ R.T - x.patch.P.reshape(-1, 3) + 1).ravel() for x in s.shells])
        r = s.joint_results(d)
        assert np.abs(r["jump"]).max() < 1e-13 and np.abs(r["angle"]).max() < 1e-12 and np.abs(s.calc_fint(d)).max() < 1e-6 * abs(s.calc_K0()).max() * 1e-6


def test_crease_line():
    """A knot of the multiplicity of the degree would be a hinge; the joint of the face with itself keeps the plate stiff, also where a cutout ends the line."""
    def make(knots, n, hole):
        m = sc.Model()
        f = m.nurbs_face([[(x, y, 0) for y in (0, 1)] for x in np.linspace(0, 1, n)], (2, 1), knots=(knots, None))
        s = si.Structure.from_shape(f - m.disk(.15, (.5, .3, 0)) if hole else f, SEC, elements=(4, 8))
        s.clamp(near(0, 0.)), s.add_edge_force(near(0, 1.), (0, 0, 1.))
        return s
    for hole in (False, True):
        a, b = make([0, 0, 0, .5, .5, 1, 1, 1], 5, hole), make([0, 0, 0, .5, 1, 1, 1], 4, hole)
        assert [j.patches for j in a.joints] == [(0, 0)] and np.isclose(a.joints[0].weights.sum(), .7 if hole else 1, rtol=1e-9)
        assert np.isclose(a.static().compliance, b.static().compliance, rtol=5e-3)


def test_pole():
    """A cone up to its tip under a load q along the axis per area of the surface: both membrane forces are -q s / sqrt(2) at the distance s from the tip, half angle 45 degrees."""
    m, sec, half = sc.Model(), si.isotropic(E, NU, .001, RHO), (np.cos(1.), np.sin(1.))
    shape = m.revolve(m.line((1, 0, 0), (0, 0, 1)), angle=2.0)
    s = si.Structure.from_shape(shape, sec, elements=24)
    assert s.splines[0].poles
    s.clamp(near(2, 0.))
    s.symmetry(lambda e: abs(e.midpoint[2] - .5) < 1e-6 and abs(e.midpoint[1]) < 1e-9, "y")
    s.symmetry(lambda e: abs(e.midpoint[2] - .5) < 1e-6 and e.midpoint[1] > .1, (-np.sin(2.), np.cos(2.), 0))
    s.add_surface_force(lambda f: True, (0, 0, -1.))
    shell, uv = s.shells[0], np.full((1, 2), .5)
    x = shell.patch.evaluate(uv)[0]
    assert np.allclose(x[:2] / np.hypot(*x[:2]), half)
    N = shell.resultants(s.static().d, uv, True)[0][0]
    assert np.allclose(N, np.array([-1, -1, 0]) * np.linalg.norm(x - (0, 0, 1)) / np.sqrt(2), atol=1e-4)
    with pytest.raises(ValueError, match="pole"):
        si.Structure.from_shape(shape, sec, elements=2, theory="shear")


# ---- options, loads, refusals
def test_buckling_where_the_shell_bends_before():
    """Classical linear buckling keeps the effect of the stresses only. Together with that of the displacements, the load of a stiffened panel would be a fraction of the one of finite elements, 2.389."""
    shape, t = cs.panel()
    s = si.Structure.from_shape(shape, {k: si.isotropic(E, NU, float(getattr(x, "value", x)), RHO) for k, x in t.items()}, size=.05)
    s.clamp(near(0, 0.)), s.add_edge_force(near(0, .6), (-1e4, 0, 0))
    assert s.buckling(1, displacements=True).values[0] < .5 * s.buckling(1).values[0]


def test_loads_and_supports_by_place():
    """Forces at vertices, along edges and on faces add up to the reactions; prescribed displacements are reached; elements by size, tag and from another structure."""
    m = sc.Model()
    skin, rib = (m.rect(2, 1) - m.disk(.2, (1.5, .5, 0))).tag("skin"), m.line((.7, 0, 0), (.7, 1, 0)).extrude((0, 0, .3)).tag("rib")
    shape = m.fragment([skin, rib])
    s = si.Structure.from_shape(shape, {"rib": SEC, "skin": lambda f: SEC}, size=.2)
    assert s.shells_at("rib") == [i for i, f in enumerate(s.faces) if "rib" in f.tags] and len(s.edges_at(("skin", "rib"))) == 1 and len(s.shells_at(["skin", "rib"])) == len(s.shells)
    assert all(np.array_equal(a, b) for x, y in zip(si.Structure.from_shape(shape, SEC, elements=s.elements).elements, s.elements) for a, b in zip(x, y))
    with_tags = si.Structure.from_shape(shape, SEC, elements={"rib": (2, 3), "skin": 4})
    assert with_tags.elements[with_tags.shells_at("rib")[0]][0].size == 3
    s.clamp(near(0, 0.))
    s.add_point_force((2, 1, 0), (0, 0, 3.)), s.add_edge_force(near(2, .3), (0, 2., 0)), s.add_surface_force("skin", (1., 0, 0)), s.add_pressure("skin", 5.), s.add_gravity((0, 0, -10.))
    up = np.sign(s.faces[s.shells_at("skin")[0]].normal[2])
    area = 2 - np.pi * .04
    total = np.array([area, 2., 3 + 5 * area * up - 10 * s.mass()])
    f = s.calc_fext()[:3 * s._first[-1]].reshape(-1, 3).sum(0)
    assert np.allclose(f, total, rtol=1e-9)
    p = si.Structure.from_shape(shape, SEC, size=.25)
    p.clamp(near(0, 0.)), p.fix(near(0, 2.), "z", .01)
    side = p._edges[p.edges_at(near(0, 2.))[0].index][1][0]
    assert np.allclose(p.shells[side.n].displacement(p.static().d[p._places(side.n)], side.uv)[:, 2], .01, rtol=1e-12)


@pytest.mark.parametrize("kind, dims", [("blade", dict(tw=.004)), ("T", dict(tw=.004, b=.04, tb=.003)), ("hat", dict(tw=.003, b=.03, tb=.003, f=.02, tf=.003, c=.05))])
def test_stiffened_panel_of_structcad(kind, dims):
    """Shell model with the offsets of structCAD as a slender cantilever, against q L^4 / (8 E I) with the section of skin and stiffener. The web overlaps with half the skin, which the solid does not."""
    m, L, b, h = sc.Model(), 1.2, .1, .004
    p, q = (stiffened_panel(m, L, b, h, [.05], kind=kind, idealization=i, h=.05, **dims) for i in ("shell", "beam"))
    s = si.Structure.from_shape(p["shape"], si.cad.panel_sections(m, p, E, 0., RHO), size=.1)
    s.clamp(near(0, 0.)), s.add_surface_force("skin", (0, 0, -1.))
    g = section_properties(q["section"], warping=False)
    A, z, I = (np.array([b * h, float(g["area"])]), np.array([-h / 2, float(g["centroid"][2])]), np.array([b * h**3 / 12, float(g["Iyy"])]))
    I = np.sum(I + A * (z - A @ z / A.sum())**2)
    assert np.isclose(s.mass(), RHO * L * A.sum(), rtol=.02)
    w = [s.shells[side.n].displacement(s.static().d[s._places(side.n)], side.uv)[:, 2] for e in s.edges_at(lambda e: near(0, L)(e) and near(2, -h / 2)(e)) for side in s._edges[e.index][1]]
    assert np.isclose(np.mean(np.concatenate(w)), -b * L**4 / (8 * E * I), rtol=.03)


@pytest.mark.parametrize("call, message", [
    (lambda m, r: si.Structure.from_shape(r, {"spar": SEC}), "no section: the dict has"), (lambda m, r: si.Structure.from_shape(r, SEC, elements=2, size=.1), "not both"),
    (lambda m, r: si.Structure.from_shape(r, SEC, size=-1.), "size -1.0"), (lambda m, r: si.Structure.from_shape(r, SEC, elements=2).clamp("root"), "no edge for 'root'"),
    (lambda m, r: si.Structure.from_shape(r, SEC, elements=2).add_pressure("root", 1.), "no face for 'root'"),
    (lambda m, r: si.Structure.from_shape(r, SEC, elements=2).add_point_force((.3, .4, .1), (0, 0, 1.)), "no vertex at .0.3, 0.4, 0.1.*0.1 away"),       # a point inside the face is a place for a force, one beside it is not
    (lambda m, r: si.Structure.from_shape(r, SEC, elements=[(np.linspace(0, 1, 3),) * 2] * 3), "knot lines for 3 faces, the shape has 1"),
    (lambda m, r: si.Structure.from_shape(m.collect([r, m.line((.2, .2, .1), (1.4, .2, .1)).extrude((0, 0, .1)).tag("b")]), SEC, elements=2).tie(near(2, .1), "plate"), "has no point of the faces 'plate' below it"),
    (lambda m, r: si.Structure.from_shape(m.collect([r, m.line((.2, .2, .1), (.4, .2, .2)).extrude((0, 0, .1)).tag("b")]), SEC, elements=2).tie(lambda e: abs(e.midpoint[2] - .15) < 1e-9, "plate"), "an arm has one length")])
def test_refusals(call, message):
    m = sc.Model()
    with pytest.raises(ValueError, match=message):
        call(m, m.rect(1, 1).tag("plate"))


def test_largest_value_of_a_trimmed_shell():
    """The largest value over quadrature points that appear and vanish has no derivative."""
    m = sc.Model(r=.2)
    s = si.Structure.from_shape(m.rect(1, 1) - m.disk(m["r"], (.5, .5, 0)), SEC, elements=4)
    s.clamp(near(0, 0.)), s.add_edge_force(near(0, 1.), (1., 0, 0))
    with pytest.raises(ValueError, match="integral"):
        s.static().measure_gradient(si.measures.von_mises(1e6))

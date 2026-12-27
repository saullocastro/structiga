"""Joints and supports by penalty on coarse meshes: no locking of low degrees at oblique lines, energy without rigid motions, exact derivatives with separate factors along and across the shell."""
import numpy as np
import pytest

from shapes import si

sc = pytest.importorskip("structcad")
from cad_shapes import E, NU, RHO  # noqa: E402
from structiga import gradients as gr  # noqa: E402

H = .01
D = E * H**3 / 12 / (1 - NU**2)
SEC = si.isotropic(E, NU, H, RHO)
every = lambda e: True
side = lambda k, x: (lambda e: all(abs(e.point_at(t)[k] - x) < 1e-9 for t in (0., .5, 1.)))
outer = lambda e: any(side(k, x)(e) for k in (0, 1) for x in (0., 1.))


def finish(s, clamped):
    """Bending alone: relative errors of the deflection of the middle and of the first two frequencies. Supported: series of Navier; clamped: 0.00126532 (Taylor and Govindjee 2004), frequencies 35.9852, 73.394 (own Ritz solution, verification/problems/ritz.py; Leissa's table has 35.992, 73.413)."""
    for x in s.shells:
        x.fix(np.arange(x.patch.n), "xy")
        x.add_surface_force((0, 0, 1.))
    exact = (.00126532, 35.9852, 73.394) if clamped else (.00406235, 2 * np.pi**2, 5 * np.pi**2)
    w = s.displacement(s.static().d, (.5, .5))[0, 2] * D
    return np.abs(np.r_[w, np.sort(s.frequencies(2).values) * np.sqrt(RHO * H / D)] / exact - 1)


def untrimmed(n, p, clamped):
    s = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], 1).refine((p, p), (n, n)), SEC)
    for e in ("u0", "u1", "v0", "v1"):
        s.clamp(e) if clamped else s.fix(e, "z")
    return finish(s, clamped)


def cut(n, p, clamped, angle=.3):
    """The same square cut at an angle from a patch 2 x 2 with elements of the same size: all its sides are held by the penalty."""
    c, s_, m = np.cos(angle), np.sin(angle), sc.Model()
    X = lambda x, y: (c * x - s_ * y, s_ * x + c * y, 0)
    tool = m.polygon([X(-.5, -.5), X(.5, -.5), X(.5, .5), X(-.5, .5)]).translate(0, 0, -.5).extrude((0, 0, 1))
    s = si.Structure.from_shape(m.nurbs_face([[(-1, -1, 0), (-1, 1, 0)], [(1, -1, 0), (1, 1, 0)]], 1).common(tool), SEC, elements=2 * n, degree=p)
    s.clamp(every) if clamped else s.fix(every, "z")
    return finish(s, clamped)


@pytest.mark.parametrize("clamped", [False, True])
@pytest.mark.parametrize("n", [8, 16])
def test_quadratic_functions_at_oblique_supports(n, clamped):
    """No more than twice the error of the untrimmed mesh. With the membrane stiffness across the shell the deflection was 34 % too small for 8 elements."""
    assert np.all(cut(n, 2, clamped) < 2 * untrimmed(n, 2, clamped))


@pytest.mark.parametrize("p, clamped, angle, most", [(2, False, .1, 1.15), (2, False, np.pi / 4, 1.1), (2, True, .5, 1.1), (2, True, np.pi / 4, 1.35), (3, False, .5, 1.2), (3, True, .65, 1.25)])
def test_supports_cost_little_of_the_best_approximation(p, clamped, angle, most):
    """Error in the norm of the energy against that of the best approximation of the same trimmed mesh without any support, thus without locking. Given deflections w and their loads D (w_xxxx + 2 w_xxyy + w_yyyy):
    sin(pi x) sin(pi y), and its square for clamped edges. The direction of the mesh changes the best approximation itself: for the first one its energy error at 45 degrees is four times that at 0."""
    c, s_, m, P = np.cos(angle), np.sin(angle), sc.Model(), np.pi
    X = lambda x, y: (c * x - s_ * y, s_ * x + c * y, 0)
    tool = m.polygon([X(-.5, -.5), X(.5, -.5), X(.5, .5), X(-.5, .5)]).translate(0, 0, -.5).extrude((0, 0, 1))
    s = si.Structure.from_shape(m.nurbs_face([[(-1, -1, 0), (-1, 1, 0)], [(1, -1, 0), (1, 1, 0)]], 1).common(tool), SEC, elements=16, degree=p)
    s.clamp(every) if clamped else s.fix(every, "z")
    shell = s.shells[0]
    uv, w = shell.points
    R, T = shell.patch.functions(uv), np.array([[c, s_], [-s_, c]])
    x, y = (shell.patch.evaluate(uv)[:, :2] @ T.T + .5).T
    f = (lambda t: (np.sin(P * t)**2, P * np.sin(2 * P * t), 2 * P**2 * np.cos(2 * P * t), -8 * P**4 * np.cos(2 * P * t))) if clamped else (lambda t: (np.sin(P * t), P * np.cos(P * t), -P**2 * np.sin(P * t), P**4 * np.sin(P * t)))
    F, G = f(x), f(y)
    k = np.einsum("ai,mab,bj->mij", T, np.array([[F[2] * G[0], F[1] * G[1]], [F[1] * G[1], F[0] * G[2]]]).transpose(2, 0, 1), T)
    k = np.stack([k[:, 0, 0], k[:, 1, 1], 2 * k[:, 0, 1]], 1)
    B, L = (R[3] / 4, R[4] / 4, R[5] / 2), np.linalg.cholesky(SEC.C[3:, 3:]).T        # the patch is 2 x 2: one unit of u is 2 of x
    root = np.sqrt(4 * w)[:, None]
    flat = lambda q: (root * (q @ L.T)).ravel()
    A = np.stack([flat(np.stack([b[:, i].toarray().ravel() for b in B], 1)) for i in np.flatnonzero(abs(B[0]).sum(0) + abs(B[1]).sum(0))], 1)
    best = np.linalg.norm(A @ np.linalg.lstsq(A, flat(k), rcond=1e-12)[0] - flat(k))
    load = np.zeros(s.n)
    load[2::3] = R[0].T @ (4 * w * D * (F[3] * G[0] + 2 * F[2] * G[2] + F[0] * G[3]))
    shell.fix(np.arange(shell.patch.n), "xy"), shell.add_load_vector(load)
    d = s.static().d[2::3]
    assert np.linalg.norm(flat(np.stack([b @ d for b in B], 1) - k)) < most * best


def divided(n, p, oblique=True, section=SEC, height=0., **kw):
    """Square of two patches with different meshes that meet at an oblique line."""
    m = sc.Model()
    a, b = (m.nurbs_face([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], 1) for _ in range(2))
    k = m.polygon([(-1, -1, 0), (.35, -1, 0), (.35, 0, 0), (.6, 1, 0), (.6, 2, 0), (-1, 2, 0)]).translate(0, 0, -.5).extrude((0, 0, 1))
    return si.Structure.from_shape(m.fragment([a.common(k), b - k]), section, elements=[(np.linspace(0, 1, n + 1),) * 2, (np.linspace(0, 1, n + 2),) * 2], degree=p, **kw)


@pytest.mark.parametrize("n", [8, 16])
def test_quadratic_functions_at_an_oblique_joint(n):
    """The compliance of a supported plate and of a cantilever under a transverse force, against one patch: no more than twice its error."""
    for held in (outer, side(0, 0.)):
        r = []
        for s in (divided(n, 2), si.Structure.from_shape(sc.Model().rect(1, 1), SEC, elements=n, degree=2), si.Structure.from_shape(sc.Model().rect(1, 1), SEC, elements=16, degree=5)):
            s.fix(held, "z") if held is outer else s.clamp(held)
            for x in s.shells if held is outer else []:
                x.fix(np.arange(x.patch.n), "xy")
            s.add_surface_force(every, (0, 0, 1.)) if held is outer else s.add_edge_force(side(0, 1.), (0, 0, 1.))
            r.append(s.static().compliance)
        assert abs(r[0] - r[2]) < 2 * abs(r[1] - r[2])


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_energy_of_an_open_joint(theory):
    """An open joint keeps its energy in a rotation of any size, and force, tangent and derivatives for control points, weights and all parts of the section agree with differences."""
    s, rng = divided(2, 2, theory=theory, coupling="penalty"), np.random.default_rng(3)
    s.add_support(si.joints.Curve(0, [(.1, .2), (.2, .45)], [(1, 2.5), (1, 2.5)], [.05, .05]), "xz", rotation=True)
    joint = divided(2, 2, theory=theory, coupling="penalty")
    m = 3 * s._first[-1]
    X = np.concatenate([x.patch.P.reshape(-1, 3) for x in s.shells])
    d, v = rng.normal(size=s.n) * .003, rng.normal(size=s.n)
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    R = R * np.linalg.det(R)
    turned = np.r_[((X + d[:m].reshape(-1, 3)) @ R.T - X + 1).ravel(), d[m:]]
    share = joint.joint_results(d)
    assert np.sum(share["energy"] * share["length"]) > 1e-3 * joint.energy(d)
    assert np.isclose(joint.energy(turned), joint.energy(d), rtol=1e-11)
    f, K = s.calc_fint(d), s.calc_KT(d)
    e = [(abs((s.energy(d + h * v) - s.energy(d - h * v)) / (2 * h) / (f @ v) - 1), np.linalg.norm((s.calc_fint(d + h * v) - s.calc_fint(d - h * v)) / (2 * h) - K @ v) / np.linalg.norm(K @ v)) for h in (1e-5, 1e-6)]
    assert max(e[1]) < 1e-6 and e[0][0] > 30 * e[1][0] and e[0][1] > 30 * e[1][1]
    assert abs(K - K.T).max() < 1e-10 * abs(K).max()
    g = gr.d_KT(s, d, d, v)                                                 # d' K(d) v for other sections: the thickness enters membrane, bending and shear stiffness of the joint
    form = lambda t: d @ divided_with_support(theory, t).calc_KT(d) @ v
    part = si.isotropic(E, NU, H * 1.0001, RHO).C - si.isotropic(E, NU, H * .9999, RHO).C
    shear = si.isotropic(E, NU, H * 1.0001, RHO).shear - si.isotropic(E, NU, H * .9999, RHO).shear
    exact = sum(np.sum(x.A * part[:3, :3]) + np.sum(x.B * part[:3, 3:]) + np.sum(x.D * part[3:, 3:]) + np.sum(x.shear * shear) for x in g.shells)
    assert abs(form(H * 1.0001) - form(H * .9999) - exact) < 1e-8 * abs(form(H)) and abs(exact) > 1e-5 * abs(form(H))      # the factors along and across differ by 3e5, which costs digits


def divided_with_support(theory, t):
    s = divided(2, 2, theory=theory, coupling="penalty", section=si.isotropic(E, NU, t, RHO))
    s.add_support(si.joints.Curve(0, [(.1, .2), (.2, .45)], [(1, 2.5), (1, 2.5)], [.05, .05]), "xz", rotation=True)
    return s


def test_support_after_a_large_rotation():
    """A plate hinged at an oblique edge of its patch hangs down after a turn by 90 degrees and is pulled: the pull is then carried along the shell, and the support must not give way as a shell does across."""
    m = sc.Model()
    tool = m.polygon([(.1, -1, 0), (2, -1, 0), (2, 2, 0), (.4, 2, 0)]).translate(0, 0, -.5).extrude((0, 0, 1))
    s = si.Structure.from_shape(m.nurbs_face([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], 1).common(tool), SEC, elements=4, degree=2)
    s.fix(lambda e: e.midpoint[0] < .5 and .1 < e.midpoint[1] < .9, "xyz")
    P = s.shells[0].patch.P.reshape(-1, 3)
    a, t = np.array([.2, 0, 0]), np.array([.1, 1, 0]) / np.hypot(.1, 1)       # the edge
    r = P - a
    along = (r @ t)[:, None] * t
    d = (a + along + np.cross(t, r - along) - P).ravel()
    lift = np.tile([0, 0, 1e-6], len(P))
    slip = lambda q: s.support_results(q)[0]
    assert np.abs(slip(d)["slip"]).max() < 1e-12
    flat, hung = slip(lift), slip(d + lift)
    assert np.all(np.linalg.norm(hung["force"], axis=1) > 100 * np.linalg.norm(flat["force"], axis=1))      # 12 h^2 / (0.1 t^2) times stiffer along the shell than across


def crossing(n, p, case):
    """Cantilever along x with a plate at z = 0 and a web at y = 0.3, below the plate ("T") or through it ("X"), loaded or held at the common line."""
    m, up = sc.Model(), case[0] == "X"
    face = lambda o, a, b: m.nurbs_face([[tuple(np.add(o, 0)), tuple(np.add(o, b))], [tuple(np.add(o, a)), tuple(np.add(np.add(o, a), b))]], 1)
    s = si.Structure.from_shape(m.fragment([face((0, 0, 0), (1, 0, 0), (0, .6, 0)), face((0, .3, -.2), (1, 0, 0), (0, 0, .4 if up else .2))]), si.isotropic(E, NU, .002, RHO), elements=n, degree=p)
    line = lambda e: side(1, .3)(e) and side(2, 0.)(e)
    s.clamp(side(0, 0.))
    if case[1:] == " end":
        s.add_edge_force(lambda e: side(0, 1.)(e) and side(1, .3)(e), (0, 0, 1.))
    elif case[1:] == " line":
        s.add_edge_force(line, (0, 0, 1.))
    elif case[1:] == " oblique":                                # no shell carries it in its plane
        s.add_edge_force(line, (0, 1., 1.))
    else:
        for c in s._curves_at(line, True):                      # all shells there are held, or only the plate
            if case[1:] == " held" or np.ptp(s.shells[c.patch].patch.P[..., 2]) < 1e-9:
                s.add_support(c, "xyz")
        s.add_edge_force(side(2, -.2), (0, 0, 1.))
    return s


@pytest.mark.parametrize("case", ["T end", "X end", "T line", "X line", "T oblique", "T held", "X held", "T plate held"])
def test_shells_that_cross_on_coarse_meshes(case):
    """The soft springs along the normals must not lie in the way of forces that another shell carries in its plane. Three elements over the length, against 16 of degree 4."""
    exact = crossing(16, 4, case).static().compliance
    assert abs(crossing(3, 2, case).static().compliance / exact - 1) < .025
    assert abs(crossing(3, 3, case).static().compliance / exact - 1) < .012


def test_coarse_wing():
    """Skins, spars and ribs that divide each other: with a soft side in the load path the work of the coarse quadratic mesh was seven times too large. 0.7355 is the converged value of the thin theory."""
    from cad_shapes import wing
    shape, t = wing()
    s = si.Structure.from_shape(shape, {k: si.isotropic(E, NU, si.cad.value(shape.model, x), RHO) for k, x in t.items()}, size=.1, degree=2)
    s.fix(side(1, 0.)), s.add_edge_force(side(1, 2.), (0, 0, 300.)), s.add_pressure("rib", 800.)
    assert abs(s.static().compliance / .7359 - 1) < .01


def test_sides_that_give_way():
    """Two plates and a web: the plates are joined directly, each may bend at its side unless the web hangs behind it."""
    from structiga.joints import _soft, _tree
    flat = lambda a, b, c: si.Patch([[a, np.add(a, b)], [np.add(a, c), np.add(np.add(a, b), c)]], 1).refine((2, 2), (4, 3))
    left, right, web = flat((0, 0, 0), (0, -.3, 0), (1, 0, 0)), flat((0, 0, 0), (0, .3, 0), (1, 0, 0)), flat((0, 0, 0), (0, 0, -.2), (1, 0, 0))
    make = lambda *P: si.Structure([si.Shell(x, SEC) for x in P])
    n = np.array([[[0, 0, 1.]], [[0, 1., 0]], [[0, 1., 0]], [[0, 0, -1.]]])
    assert _tree(n[1:]) == [(0, 1), (0, 2)] and _tree(n[[1, 0, 3]]) == [(1, 2), (0, 1)] and _tree(n) == [(0, 3), (1, 2), (0, 1)]
    assert _soft(make(left, right, web)) == [(0., 1.), (1., 1.)]
    assert _soft(make(web, left, right)) == [(0., 1.), (0., 1.)]                     # both plates at the web: their stresses pass through it
    assert _soft(make(left, right)) == [(1., 1.)]
    t = make(left, web)
    assert _soft(t) == [(1., 1.)]
    t.shells[0].fix("v0", "xyz")                                # the web hangs at the plate alone: its load must pass
    assert _soft(t) == [(0., 1.)]
    t.shells[1].fix("v0", "xyz")
    assert _soft(t) == [(1., 1.)]
    t = si.Structure([si.Shell(x, SEC) for x in (left, web, right)], joints="none")
    t.join((0, "v0"), (1, "v0"), displacement="shared"), t.join((0, "v0"), (2, "v0"))
    assert _soft(t)[1] == (0., 1.)                              # the web moves with the first plate, without a penalty
    t = make(left, web)
    t.shells[0].add_edge_force("v0", (0, 0, 1.))                # the web carries this force of the plate in its plane
    assert _soft(t) == [(0., 1.)]

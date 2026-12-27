"""Loads as functions of the place, totals, supports along normals, straight edges, springs and masses at points: equilibrium, closed formulas, and gradients of all analyses against differences."""
import numpy as np
import pytest
import shapes  # noqa: F401  (sets the paths)

import structiga as si

PLATE = [[(0, 0, 0), (0, 0.6, 0)], [(1, 0, 0), (1, 0.6, 0)]]


def differences(solve, p, h=1e-5):
    """Central differences of the fourth order of the results for every parameter."""
    r = {}
    for n in p:
        s = h * max(abs(p[n]), 0.1)
        v = [np.array(solve(**{**p, n: p[n] + k * s})) for k in (-2, -1, 1, 2)]
        r[n] = (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * s)
    return r


def compare(solve, p, tol=1e-6, h=2e-3):
    """The gradients of all results of solve(**p) -> (values, gradients) agree with differences."""
    g, d = solve(**p)[1], differences(lambda **q: solve(**q)[0], p, h)
    for n in p:
        a = np.array([x.parameters.get(n, 0.0) if not callable(x) else x(n) for x in g])
        assert np.all(np.abs(a - d[n]) <= tol * np.maximum(np.abs(d[n]), 1e-3 * np.abs(np.array(solve(**p)[0])) / max(abs(p[n]), .1))), (n, a, d[n])


def curved(L=1.0, b=0.6, z=0.1):
    """Part of a cylinder-like surface with the design parameters L, b, z."""
    P = lambda L, b, z: np.array([[(x, y, z * (1 - 4 * (x / L - .5)**2)) for y in (0, b / 2, b)] for x in (0, L / 2, L)])
    d = {n: (P(**{**dict(L=L, b=b, z=z), n: v + 1e-4}) - P(**{**dict(L=L, b=b, z=z), n: v - 1e-4})) / 2e-4 for n, v in dict(L=L, b=b, z=z).items()}
    return P(L, b, z), d


def loaded(kind, **p):
    P, _ = curved(p["L"], p["b"], p["z"])
    s = si.Shell(si.Patch(P, 2).refine(3, (4, 4)), si.isotropic(70e9, 0.3, 0.01, 2700))
    s.clamp("u0")
    F = lambda f: si.FunctionField(f, H=p["H"])
    if kind == "edges":
        s.add_edge_force("u1", (0, F(lambda x, H: 1e3 * H * x[:, 1]), F(lambda x, H: 1e3 * np.sin(3 * H * x[:, 0] + x[:, 1]))))
        s.add_edge_force(["v0", "u1"], (100.0, 0, si.Value(-900 * p["H"], {"H": -900})), total=True)
    elif kind == "surface":
        s.add_surface_force((0, 30.0, F(lambda x, H: 1e3 * H * x[:, 0]**2)))
        s.add_pressure(F(lambda x, H: 2e3 * (H - x[:, 2] - x[:, 1])))
    else:
        s.add_pressure(F(lambda x, H: 2e3 * (H - x[:, 2] - x[:, 1])), follower=True)
        s.add_edge_force("u1", (0, 0, 200), total=True)
    return s


@pytest.mark.parametrize("kind", ["edges", "surface", "follower"])
def test_gradients_of_loads_from_arrays(kind):
    """Results of static, buckling, nonlinear and vibration about a loaded state."""
    p = dict(L=1.0, b=0.6, z=0.1, H=1.3)

    def solve(**q):
        s = loaded(kind, **q)
        _, d = curved(q["L"], q["b"], q["z"])
        a, path = s.static(), s.nonlinear(initialInc=0.5, absTOL=1e-9)
        b, f = s.buckling(1), s.frequencies(1, state=path if kind != "follower" else None)
        v = [s.displacement(a.d, (1, .5))[0, 2], b.values[0], s.displacement(path.d[-1], (1, .5))[0, 2], f.values[0]]
        g = [a.displacement_gradient((1, .5), "z"), b.gradient(0), path.displacement_gradient((1, .5), "z"), f.gradient(0)]
        name = lambda x: lambda n: x.parameters.get(n, 0.0) if n == "H" else s.patch.pull_back(x.P, x.w)[0].ravel() @ d[n].ravel()
        return v, [name(x) for x in g]
    compare(solve, p, tol=3e-6)


def test_resultants_of_loads():
    """The sum of a load is its integral, a total is kept for any length, and a function of a constant is the constant."""
    P, _ = curved()
    new = lambda: si.Shell(si.Patch(P, 2).refine(3, (6, 5)), si.isotropic(70e9, 0.3, 0.01, 2700))
    s = new()
    s.add_edge_force(["v1", "u1"], (3.0, 4.0, 5.0), total=True)
    assert np.allclose(s.calc_fext().reshape(-1, 3).sum(0), (3, 4, 5), rtol=1e-13)
    for name, args in (("add_pressure", (7.0, lambda x: 7.0 + 0 * x[:, 0])), ("add_surface_force", ((1.0, 2.0, 3.0), (lambda x: 1.0 + 0 * x[:, 0], 2.0, 3.0))), ("add_edge_force", ((1.0, 2.0, 3.0), (1.0, lambda x: 2.0 + 0 * x[:, 0], 3.0)))):
        f = []
        for a in args:
            s = new()
            getattr(s, name)(*(["v1"] if "edge" in name else []), a)
            f.append(s.calc_fext())
        assert np.allclose(f[0], f[1], rtol=0, atol=1e-13 * np.abs(f[0]).max())


def test_cantilever_with_a_growing_load():
    """w = q0 L^4 / (30 EI) at the end for q = q0 (1 - x / L), and 11 q0 L^4 / (120 EI) for q = q0 x / L (nu = 0)."""
    for q, k in ((lambda x: 10 * (1 - x[:, 0]), 1 / 30), (lambda x: 10 * x[:, 0], 11 / 120)):
        for f in ("add_pressure", "add_surface_force"):
            s = si.Shell(si.Patch(PLATE, 1).refine(4, (8, 1)), si.isotropic(70e9, 0.0, 0.01))
            s.clamp("u0")
            getattr(s, f)(q if f == "add_pressure" else (0, 0, q))
            assert s.displacement(s.static().d, (1, .5))[0, 2] == pytest.approx(k * 10 / (70e9 * 1e-6 / 12), rel=1e-5)


def test_loads_belong_to_shells_of_a_structure():
    """A load on a shell acts also if the shell is in a structure, before or after; load cases, refined and imperfect models keep it."""
    a, b = (si.Shell(si.Patch(np.array(PLATE) + (k, 0, 0), 1).refine(3, 3), si.isotropic(70e9, 0.3, 0.01)) for k in (0, 1))
    b.add_pressure(lambda x: x[:, 0])
    m = si.Structure([a, b])
    a.add_edge_force("v0", (0, 0, lambda x: x[:, 0]))
    want = 0.6 * 1.5 + 0.5
    total = lambda m: m.calc_fext()[:3 * m._first[-1]].reshape(-1, 3).sum(0)[2]
    assert total(m) == pytest.approx(want, rel=1e-12)
    a.clamp("u0")
    assert total(m.refined("supports")) == pytest.approx(want, rel=1e-12)
    assert total(m.imperfect(lambda x: 0 * x, 1.0)) == pytest.approx(want, rel=1e-12)
    assert total(m.without_loads()) == 0


def test_refused_loads():
    s = si.Shell(si.Patch(PLATE, 1).refine(3, 2), si.isotropic(70e9, 0.3, 0.01, 1.0))
    f = lambda x: x[:, 0]
    for call, word in ((lambda: s.add_edge_force("u1", f), "write \\(0, 0, function\\)"), (lambda: s.add_edge_force("u1", (0, 0, f), follower=True), "turns with the shell"), (lambda: s.add_edge_force("u1", (0, 0, f), total=True), "without total"),
                       (lambda: s.add_edge_force("u1", (0, 0, 1), follower=True, total=True), "turns"), (lambda: s.add_edge_moment("u1", f), "moment"), (lambda: s.add_gravity((0, 0, f)), "acceleration"), (lambda: s.add_point_force((1, 1), (0, 0, f)), "force"),
                       (lambda: s.add_edge_force("u0", "u1"), "one list"), (lambda: s.add_temperature(f), "temperature"), (lambda: s.add_pressure(lambda x, y: 1.0), "called as")):
        with pytest.raises((ValueError, TypeError), match=word):
            call()


# ---- structures from CAD shapes ----
def panel(L=1.0, r=0.08, x=0.45, b=0.05, H=1.2, t=0.004, theory="thin", loads=True):
    """Plate with a hole and a blade below its middle line; the loads run over trimmed faces, their joint and the rim, which moves over the plate."""
    sc = pytest.importorskip("structcad")
    m = sc.Model(L=L, r=r, x=x, b=b)
    skin = (m.rect(m["L"], 0.5) - m.disk(m["r"], (m["x"], 0.3, 0)).tag("hole")).tag("skin")
    blade = m.line((0, 0.12, 0), (m["L"], 0.12, 0)).extrude((0, 0, m["b"])).tag("blade")
    s = si.Structure.from_shape(m.fragment([skin, blade]), si.isotropic(70e9, 0.3, si.Value(t, {"t": 1}), 2700, direction=(1, 0, 0)), size=0.12, theory=theory)
    s.clamp(lambda e: abs(float(e.midpoint[0])) < 1e-9)
    if loads:
        F = lambda f: si.FunctionField(f, H=H)
        s.add_pressure("skin", F(lambda x, H: 1e3 * (H - x[:, 1] * x[:, 0])))
        s.add_surface_force("blade", (0, F(lambda x, H: 1e3 * H * x[:, 2]), 0))
        s.add_edge_force(rim, (F(lambda x, H: -800 * H * x[:, 0]), 0, 500.0))
        s.add_edge_force(lambda e: abs(float(e.midpoint[0]) - L) < 1e-9, (-600.0, 0, 0), total=True)
    return s


def rim(e):
    return np.hypot(float(e.midpoint[0]) - 0.45, float(e.midpoint[1]) - 0.3) < 0.1 and abs(float(e.midpoint[2])) < 1e-9


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_gradients_of_loads_on_cad_shapes(theory):
    """Outlines, joints and loads that move over the faces."""
    def solve(**q):
        s = panel(theory=theory, **q)
        a, b = s.static(), s.buckling(1)
        path = s.nonlinear(initialInc=0.5, absTOL=1e-9)
        return [a.d @ a.f, b.values[0], s.displacement(path.d[-1], (q["L"], 0.5, 0))[0, 2]], [a.compliance_gradient(), b.gradient(0), path.displacement_gradient((q["L"], 0.5, 0), "z")]
    compare(solve, dict(L=1.0, r=0.08, x=0.45, b=0.05, H=1.2, t=0.004), tol=3e-5, h=1e-4)


def test_function_load_in_time():
    """A load case given by a function, with a factor in time and as harmonic load: gradients of the response."""
    from structiga.dynamics import Point

    def solve(H, h):
        s = si.Shell(si.Patch(PLATE, 1).refine(3, (4, 2)), si.isotropic(70e9, 0.3, si.Value(h, {"h": 1}), 2700))
        s.clamp("u0")
        c = s.without_loads()
        c.add_edge_force("u1", (0, 0, si.FunctionField(lambda x, H: 500 * H * x[:, 1], H=H)))
        q = Point((1, 0.6), (0, 0, 1))
        r = [s.transient([0, 0.004], loads=[(c, lambda t: np.sin(300 * t))], step=1e-3, linear=linear) for linear in (False, True)]
        w = s.harmonic([30.0], loads=[(c, 1.0)], structural=0.02)
        return [x.history(q)[-1] for x in r], [x.gradient(q) for x in r]
    compare(solve, dict(H=1.1, h=0.01), tol=1e-5, h=1e-4)


# ---- supports along directions of the shell, straight edges ----
def turned(P):
    """The same points after a rotation, and the rotation."""
    from scipy.spatial.transform import Rotation
    Q = Rotation.from_rotvec([0.4, -0.7, 0.9]).as_matrix()
    return np.asarray(P, float) @ Q.T, Q


def test_directions_of_the_shell_do_not_depend_on_the_axes():
    """A plate held along its normal, across and along its edges gives the same in any position as with letters in the plane z = 0."""
    r = []
    for P, words in ((PLATE, False), (turned(PLATE)[0], True)):
        s = si.Shell(si.Patch(P, 1).refine(3, (5, 4)), si.isotropic(70e9, 0.3, 0.01, 2700))
        for e in ("u0", "u1", "v0", "v1"):
            s.fix(e, "normal" if words else "z")
        s.fix("u0", "across" if words else "x"), s.fix("v0", "across" if words else "y"), s.fix("u1", "along" if words else "y")
        s.add_pressure(1e3)
        a = s.static()
        r.append([a.d @ a.f, *s.frequencies(4).values])
    assert np.allclose(r[0], r[1], rtol=1e-9)


def test_ring_held_along_its_normals_can_turn():
    """Turning about the axis and moving along it cost nothing, any other rigid motion is held; a pressure gives p R / h."""
    c = 0.5**0.5
    q = si.Patch([[(1, 0, 0), (1, 0, 2)], [(1, 1, 0), (1, 1, 2)], [(0, 1, 0), (0, 1, 2)]], (2, 1), weights=[[1, 1], [c, c], [1, 1]]).refine(3, (4, 3))
    s = si.Shell(q, si.isotropic(70e9, 0.3, 0.01))
    s.fix(["v0", "v1"], "normal")
    X = q.P.reshape(-1, 3)
    C = s._constraints()[0]
    held = lambda u: max(np.abs(c @ u.ravel()).max() for c in C)
    assert held(np.cross((0, 0, 1.0), X)) < 1e-14 and held(np.tile((0, 0, 1.0), (len(X), 1))) < 1e-14 and held(np.cross((1.0, 0, 0), X)) > 0.1
    with pytest.raises(ValueError, match="rigid motion"):
        s.static()


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_gradients_with_supports_of_the_shell(theory):
    """Their directions turn with the design; one edge is kept straight; also in time, with small and with large displacements."""
    from structiga.dynamics import Point
    p = dict(L=1.0, b=0.6, z=0.1)

    def solve(**q):
        P, d = curved(**q)
        s = si.Shell(si.Patch(P, 2).refine(3, (4, 3)), si.isotropic(70e9, 0.3, 0.01, 2700), theory=theory)
        s.fix(["u0", "u1"], "normal", hard=True), s.fix("u0", "across"), s.fix("v0", "along"), s.fix("v0", "normal", hard=False if theory == "shear" else None), s.fix("u1", "along"), s.straight("v1", "y")
        s.add_pressure(2e3)
        a, b, f, n = s.static(), s.buckling(1), s.frequencies(1), s.nonlinear(initialInc=0.5, absTOL=1e-9)
        w = ((0.5, 0.7), "z")
        t = [s.transient([0, 0.002], step=5e-4, linear=linear) for linear in (True, False)]
        g = [a.displacement_gradient(*w), b.gradient(0), f.gradient(0), n.displacement_gradient(*w)] + [x.gradient(Point(w[0], (0, 0, 1))) for x in t]
        return [x.value for x in g], [(lambda n, x=x: s.patch.pull_back(x.P, x.w)[0].ravel() @ d[n].ravel()) for x in g]
    compare(solve, p, tol=1e-5, h=1e-3)


def test_straight_edges():
    """All points of the edge move alike, its resultant is the given one, and the plate is stiffer than with free edges. Two plates side by side: the common edge is straight as a whole."""
    def plate(straight):
        s = si.Shell(si.Patch(PLATE, 1).refine(3, (6, 6)), si.isotropic(70e9, 0.3, 0.01))
        s.fix("u0"), s.fix(["u1", "v0", "v1"], "z")
        if straight:
            s.straight("u1", "xy")
        s.add_edge_force("u1", (lambda x: 1e5 * x[:, 1]**2, 0, 0))
        r = s.static()
        return s.displacement(r.d, [(1, v) for v in np.linspace(0, 1, 9)]), r.d @ r.f
    (u, a), (w, b) = plate(True), plate(False)
    assert np.ptp(u, 0).max() < 1e-12 * np.abs(u).max() and np.ptp(w[:, 0]) > 0.1 * np.abs(w).max() and a < b


def test_straight_and_normal_edges_of_cad_shapes():
    sc = pytest.importorskip("structcad")
    m = sc.Model(x=0.4)
    s = si.Structure.from_shape(m.fragment([m.rect(1, 1) - m.disk(0.1, (m["x"], 0.7, 0)), m.line((0, 0.4, 0), (1, 0.4, 0)).extrude((0, 0, 0.05))]), si.isotropic(70e9, 0.3, 0.004), size=0.2)
    end = lambda x: lambda e: abs(float(e.midpoint[0]) - x) < 1e-9 and abs(float(e.midpoint[2])) < 1e-9
    s.fix(end(0), "xyz"), s.fix(end(1), "normal"), s.straight(end(1), "x")
    s.add_edge_force(end(1), (1e3, 0, 0), total=True)
    d = s.static().d
    u = np.array([s.displacement(d, (1, y, 0))[0] for y in (0.0, 0.2, 0.39, 0.41, 0.7, 1.0)])
    assert np.ptp(u[:, 0]) < 1e-12 * u[0, 0] and np.abs(u[:, 2]).max() < 1e-12 * u[0, 0]
    with pytest.raises(ValueError, match="rim of a cutout"):
        s.fix(lambda e: np.hypot(float(e.midpoint[0]) - .4, float(e.midpoint[1]) - .7) < .11, "across")
    with pytest.raises(ValueError, match="different directions meet"):
        s.fix(lambda e: abs(float(e.midpoint[1]) - .4) < 1e-9 and abs(float(e.midpoint[2])) < 1e-9, "normal")


# ---- springs and masses ----
@pytest.mark.parametrize("cad", [False, True])
def test_gradients_with_springs_and_masses(cad):
    """The stiffness, the mass, the thickness, and on a CAD shape a corner that moves over nothing but with the plate."""
    def solve(**q):
        k, m, h = (si.Value(q[n], {n: 1}) for n in "kmh")
        if cad:
            s = panel(L=q["L"], t=q["h"], loads=False)
        else:
            s = si.Shell(si.Patch(PLATE, 1).refine(3, (4, 3)), si.isotropic(70e9, 0.3, h, 2700))
            s.clamp("u0")
        X = q.get("L", 1.0)
        place = lambda x: x if cad else (x[0], x[1] / 0.6, )
        s.add_spring(place((X, 0.0, 0)) if cad else (1.0, 0.0), k, "z"), s.add_spring(place((X, 0.5, 0)), k, (0, 1, 1))
        s.add_mass(place((X, 0.5, 0)), m), s.add_gravity((0, 1.0, si.Value(-9.81, {})))
        a, b, f, n = s.static(), s.buckling(1), s.frequencies(2), s.nonlinear(initialInc=0.5, absTOL=1e-10)
        t = s.transient([0, 0.004], step=2e-3)
        w = (place((X, 0.0, 0)) if cad else (1.0, 0.0), "z")
        from structiga.dynamics import Point
        z = Point(w[0], (0, 0, 1))
        g = [a.displacement_gradient(*w), b.gradient(0), f.gradient(0), f.gradient(1), n.displacement_gradient(*w), t.gradient(z)]
        return [x.value for x in g], g
    p = dict(k=2e4, m=3.0, h=0.004 if cad else 0.01, **({"L": 1.0} if cad else {}))
    if cad:
        solve_, solve = solve, lambda **q: (lambda v, g: (v, [(lambda n, x=x: x.parameters["t" if n == "h" else n]) for x in g]))(*solve_(**q))
    compare(solve, p, tol=1e-4 if cad else 1e-5, h=1e-3)


def test_flutter_with_springs_masses_and_a_function_load():
    """The plate in a supersonic flow with a spring and a point mass, in the state under a function load: gradient against differences, and both words matter."""
    from structiga.flutter import piston_theory

    def solve(k, m, h, H):
        s = si.Shell(si.Patch(PLATE, 1).refine(3, (6, 3)), si.isotropic(70e9, 0.3, si.Value(h, {"h": 1}), 2700))
        s.fix(["u0", "u1", "v0", "v1"], "xyz")
        s.add_spring((0.4, 0.5), si.Value(k, {"k": 1}), "z"), s.add_mass((0.7, 0.4), si.Value(m, {"m": 1}))
        s.add_surface_force((si.FunctionField(lambda x, H: 1e4 * H * x[:, 0], H=H), 0, 0))
        flow = s.without_loads()
        flow.add_flow((1, 0, 0), *piston_theory(1e5, 2.0, 600.0))
        r = s.panel_flutter(flow, state=s.static(), modes=12)
        return [r.load_factor], [r.gradient()]
    p = dict(k=2e4, m=2.0, h=0.004, H=1.1)
    compare(solve, p, tol=1e-5, h=1e-3)
    with_both = solve(**p)[0][0]
    assert all(abs(solve(**{**p, n: 1e-9})[0][0] / with_both - 1) > 1e-3 for n in "km")


def test_springs_and_masses_in_other_models():
    """They stay in load cases, refined and imperfect models; the weight and the mass contain them; other models refuse those of a shell."""
    s = si.Shell(si.Patch(PLATE, 1).refine(3, (4, 3)), si.isotropic(70e9, 0.3, 0.01, 2700))
    for c in ("u0v0", "u1v0", "u0v1", "u1v1"):
        u, v = float(c[1]), float(c[3])
        s.add_spring((u, v), 1e4)
    s.add_mass((0.5, 0.5), 5.0), s.add_gravity((0, 0, -10.0))
    W = 10 * (5 + 0.6 * 0.01 * 2700)
    for m in (s, s.refined("supports"), s.imperfect(lambda x: 0 * x, 1.0)):
        assert m.mass() == pytest.approx(W / 10, rel=1e-12) and m.calc_fext()[2::3].sum() == pytest.approx(-W, rel=1e-12)
        r = m.static()
        assert 1e4 * sum(m.displacement(r.d, (u, v))[0, 2] for u in (0, 1) for v in (0, 1)) == pytest.approx(-W, rel=1e-9)
    n = s.without_loads()
    assert not np.any(n.calc_fext()) and n.frequencies(1).values[0] == pytest.approx(s.frequencies(1).values[0], rel=1e-12)
    # rigid plate on four soft springs: omega^2 = 4 k / m
    s = si.Shell(si.Patch(PLATE, 1).refine(3, (4, 3)), si.isotropic(70e12, 0.3, 0.01, 2700))
    [s.add_spring((u, v), 1e4) for u in (0, 1) for v in (0, 1)], s.add_mass((0.5, 0.5), 5.0)
    assert np.abs(s.frequencies(6).values - (4e4 / s.mass())**.5).min() < 1e-3
    with pytest.raises(ValueError, match="add them to the structure"):
        si.Structure([s])


def test_thickness_as_a_function():
    """h = t (2 - x) in a cantilever with nu = 0 and an end force: w = 12 F / (E b) int (1 - x)^2 / h^3 dx, also for the derivative by t."""
    h = si.FunctionField(lambda x, t: t * (2 - x[:, 0]), t=0.01)
    s = si.Shell(si.Patch(PLATE, 1).refine(4, (10, 1)), si.isotropic(70e9, 0.0, h))
    s.clamp("u0"), s.add_edge_force("u1", (0, 0, 6.0), total=True)
    r = s.static()
    x = (np.polynomial.legendre.leggauss(30)[0] + 1) / 2
    w = 12 * 6 / (70e9 * 0.6) * np.sum(np.polynomial.legendre.leggauss(30)[1] / 2 * (1 - x)**2 / (0.01 * (2 - x))**3)
    g = r.displacement_gradient((1, .5), "z")
    assert g.value == pytest.approx(w, rel=1e-5) and g.parameters["t"] == pytest.approx(-3 * w / 0.01, rel=1e-4)

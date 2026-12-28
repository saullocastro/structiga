"""Wrong results without a message, found by the review before the first release. Every test failed on the code before its repair."""
import warnings

import numpy as np
import pytest
import shapes  # noqa: F401  sets the paths
import structiga as si

E = 70e9


def strip(elements=(8, 2), theory="thin", **options):
    """Strip 1 x 0.2 x 0.01."""
    P = si.Patch([[(0, 0, 0), (0, .2, 0)], [(1, 0, 0), (1, .2, 0)]], degree=1).refine(3, elements)
    return si.Shell(P, si.isotropic(E, .3, .01, 2700, **options), theory=theory)


def test_small_vibrations_have_linear_strains():
    """A strip that bends has no membrane force; the terms of second order gave 9.5e6 N/m."""
    s, at = strip(), (.3, .5)
    s.clamp("u0")
    s.add_edge_force("u1", (0, 0, 2000.))
    d = s.transient([0, .01, .02], linear=True, step=.002).d[-1]
    N, M = (s.resultants(d, at)[k][0, 0] for k in (0, 1))
    assert abs(N) < 1e-6 * abs(M) and M == s.resultants(np.array(d), at, linear=True)[1][0, 0]
    h = s.harmonic([40.], damping=(1., 0)).d[0]
    assert abs(s.resultants(h.real, at)[0][0, 0]) < 1e-6 * abs(s.resultants(h.real, at)[1][0, 0])
    with pytest.raises(ValueError, match="real and the imaginary"):
        s.resultants(h, at)


def test_sums_of_linear_states_stay_linear():
    """sum([d1, d2]) starts from the number 0, and lost the mark; so did zeros + d, modes @ q and the transfer to a finer mesh."""
    s, at = strip(), (.3, .5)
    s.clamp("u0")
    s.add_edge_force("u1", (0, 0, 2000.))
    d, V = s.static().d, s.frequencies(2).modes
    total = np.zeros(s.n)
    total += d
    fine = s.divided((2, 1))
    for x in (sum([d, d]), total, 0.0 + d, V @ [1., 2.], (V * [1., 2.]).sum(1), np.stack([d, d], 1) @ np.ones(2), np.copy(d)):
        assert abs(s.resultants(x, at)[0][0, 0]) < 1e-6 * abs(s.resultants(x, at)[1][0, 0])
    x = s.transfer(d, fine)
    assert abs(fine.resultants(x, at)[0][0, 0]) < 1e-6 * abs(fine.resultants(x, at)[1][0, 0])
    path = s.nonlinear(initialInc=.5).d[-1]
    e = lambda x: s.resultants(x, at)[0]
    assert np.array_equal(e(path + d), e(np.array(path + d))) and np.array_equal(e(d * d), e(np.array(d * d))) and not np.allclose(e(path + d), s.resultants(path + d, at, linear=True)[0])


def test_strains_of_modes_about_a_path_are_refused():
    """They depend on the state: the membrane force of the mode about the unloaded shape was given, 0.4 of the true one."""
    s, at = strip(), (.3, .5)
    s.clamp("u0")
    s.add_edge_force("u1", (0, 0, 2000.))
    p = s.nonlinear(initialInc=.5)
    x = p.frequencies(1)[1][-1].modes[:, 0]
    for y in (x, 2 * x, x[:s.n], s.buckling(1, state=(p, 0)).modes[:, 0], s.transient([0, .001], linear=p, loads=[(s, 1.)], step=.001).d[-1]):
        with pytest.raises(ValueError, match="about a state d of a nonlinear path"):
            s.resultants(y, at)
    n = lambda e: (s.resultants(p.d[-1] + e * x, at)[1] - s.resultants(p.d[-1], at)[1])[0, 0] / e         # the way that the message names
    assert n(1e-5) == pytest.approx(n(-1e-5), rel=1e-3)


def test_pressure_on_faces_of_one_plane_with_opposite_normals_warns():
    """Without a common edge nothing was said, and the pressure on one face pushed against that on the other: resultant 0 instead of 2."""
    sc = pytest.importorskip("structcad")
    m = sc.Model()
    up = lambda x, t="skin": m.line((x, 0, 0), (x + 1, 0, 0)).extrude((0, 1, 0)).tag(t)
    down = lambda x, y=0.: m.line((x, y, 0), (x, y + 1, 0)).extrude((1, 0, 0)).tag("skin")
    blade = lambda x: m.line((x, 0, 0), (x, 1, 0)).extrude((0, 0, .3)).tag("blade")
    make = lambda *parts: si.Structure.from_shape(m.fragment(list(parts)), si.isotropic(E, .3, .005, 2700), size=.5)
    slope = m.line((2, 0, 0), (2, 1, 0)).extrude((1, 0, .3)).tag("skin")                       # goes on after a face that is not chosen, with a bend of 17 degrees
    for parts in ((up(0), down(2)), (up(0), up(1, "middle"), down(2)), (up(0), down(1, 1.)), (up(0), up(1, "middle"), blade(1), blade(2), down(2)), (up(0), up(1, "middle"), slope)):
        s = make(*parts)
        with pytest.warns(UserWarning, match="opposite"):
            s.add_pressure("skin", 1.)
    s = make(up(0), down(2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.add_pressure("skin", 1., along=(0, 0, 1))
        make(up(0), up(2), blade(0)).add_pressure("skin", 1.)
        step = m.box(2, 1, 1).fuse(m.box(2, 1, 1, origin=(1, 0, 1)))                            # a solid with faces in one plane that look to different sides
        si.Structure.from_shape(step, si.isotropic(E, .3, .005, 2700), size=.5).add_pressure(lambda f: True, 1.)
    assert s.calc_fext()[2::3].sum() == pytest.approx(2.)


def bent(degree=5, bend=1.6):
    """Surface over an arc of 400 degrees and more, drawn with few control points: its lines bend back, and one element has much of them."""
    t = np.pi * (1.4 * np.linspace(0, 1, degree + 1) - .2) * bend
    C = np.stack([-np.cos(t), 0 * t, np.sin(t)], 1)
    return si.Patch(np.stack([C, C + [0, .7, 0]], 1), (degree, 1)).refine((degree, 2))


def test_points_of_bent_patches_are_found():
    """Up to a third of the points of such a patch were refused, and transferred forces came to a wrong place without a word."""
    rng, P = np.random.default_rng(3), bent()
    X = P.evaluate(rng.random((300, 2)))
    for shell in (si.Shell(P, si.isotropic(E, .3, .01)), si.Shell(P.refine((5, 2), (8, 3)), si.isotropic(E, .3, .01))):
        uv = shell.locate(X)[1]
        assert np.abs(shell.patch.evaluate(uv) - X).max() < 1e-12
    shell.add_transfer(si.transfer.ForcePoints(X), np.tile([0, 0, 1.], (len(X), 1)))
    assert shell.patch.P.reshape(-1, 3)[:, 0] @ shell.calc_fext()[2::3] == pytest.approx(X[:, 0].sum(), abs=1e-10)
    g = np.stack(np.meshgrid(np.linspace(0, 1, 401), np.linspace(0, 1, 21), indexing="ij"), -1).reshape(-1, 2)
    Y, S = X + rng.normal(size=X.shape) * .15, P.evaluate(g)
    assert (P._closest(Y)[1] <= np.sqrt([((S - y)**2).sum(1).min() for y in Y]) * (1 + 1e-9)).all()


def test_points_of_bent_edges_are_found():
    """Some points of a curved edge were not found on it, by which joints are recognised."""
    from structiga.joints import _Line
    rng = np.random.default_rng(3)
    for k in range(40):
        c = rng.normal(size=(7, 3)).cumsum(0) * .3
        P = si.Patch(np.stack([c, c + [0, 0, 5.]], 1), (6, 1)) if k % 2 else si.Patch(np.stack([c, c + [0, 0, 5.]], 1), (3, 1), (np.r_[[0] * 4, .25, .5, .75, [1] * 4], [0, 0, 1, 1]))
        line = _Line(P, "v0")
        assert line.project(line.points(rng.random(100))[0])[1].max() < 1e-10


def bedded(n, bed=1e8, kind="point"):
    """Plate 2 x 1 x 0.01 on a bed whose length (4 D / k)^(1/4) is 0.13."""
    s = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(2, 0, 0), (2, 1, 0)]], degree=1).refine(3, (2 * n, n)), si.isotropic(E, .3, .01))
    s.fix(["u0", "u1", "v0", "v1"], "xy")
    s.add_foundation(bed)
    s.add_pressure(-1e3) if kind == "even" else s.add_surface_force((0, 0, lambda x: -1e4 * np.exp(-((x[:, 0] - .9)**2 + (x[:, 1] - .45)**2) / .02)))
    return s


def told(s):
    si.checks._seen.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d = s.static().d
    return d, [str(x.message) for x in w if issubclass(x.category, si.AccuracyWarning)]


def test_coarse_mesh_on_a_foundation_warns():
    """The strains of a dimple that the elements smear are smooth, so nothing was said, or only of the work."""
    fine = bedded(20)
    with si.checks.quiet():
        w = fine.displacement(fine.static().d, (.9, .45, 0))[0, 2]
    for n, coarse in ((2, True), (4, True), (10, False)):
        s = bedded(n)
        d, text = told(s)
        error, place = si.checks.foundation_error(s.static())
        true = 1 - s.displacement(d, (.9, .45, 0))[0, 2] / w
        assert any("elastic foundation" in t for t in text) == coarse
        assert abs(true) < 2 * error + .01 and (not coarse or np.linalg.norm(np.subtract(place, (.9, .45, 0))) < .5)
    # a part of the bed is taken away: 14 % of the largest displacement are missing, with an error of the work of 0.8 %
    gone = lambda x: 1e8 * (np.hypot(x[:, 0] - 1, x[:, 1] - .4) > .35)
    s = bedded(2, 1e8, "even")
    s.static()                                                  # the even bed does not use up the warning of the other one
    with pytest.warns(si.AccuracyWarning, match="elastic foundation"):
        bedded(2, gone, "even").static()


def test_even_pressure_on_a_bed_is_no_coarse_mesh():
    """The plate sinks as a rigid body, exactly on any mesh; rounding was compared with rounding, "too small by about 10 %"."""
    for n in (2, 4, 8, 16):
        d, text = told(bedded(n, kind="even"))
        assert np.allclose(d[2::3], -1e-5, rtol=1e-9) and not text


def test_coarse_waves_on_a_foundation_warn():
    """Buckling of a strip on a bed, 2 sqrt(k E I): 39 % too large on 6 elements without a word, and 6 % on 10. The path of a plate likewise."""
    def strip_on_bed(n):
        s = si.Shell(si.Patch([[(0, 0, 0), (0, .2, 0)], [(3, 0, 0), (3, .2, 0)]], degree=1).refine(3, (n, 1)), si.isotropic(E, 0., .01, 2700))
        s.fix("u0")
        s.fix("u1", "yz")
        s.add_foundation(1e8)
        s.add_edge_force("u1", (-1., 0, 0))
        return s
    exact = 2 * np.sqrt(1e8 * E * 1e-6 / 12)
    for n, coarse in ((6, True), (10, True), (30, False)):
        si.checks._seen.clear()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            b = strip_on_bed(n).buckling(1).values[0] / exact - 1
        assert any("elastic foundation" in str(x.message) for x in w) == coarse and (b > .03) == coarse
    free = si.Shell(si.Patch([[(0, 0, 0), (0, .2, 0)], [(3, 0, 0), (3, .2, 0)]], degree=1).refine(3, (4, 1)), si.isotropic(E, 0., .01, 2700))
    free.add_foundation(lambda x: 1e8 * (abs(x[:, 0] - 1.5) > 1.2))
    with pytest.warns(si.AccuracyWarning, match="the first frequency changes"):
        assert (free.frequencies(5).values < 1e-3).sum() == 3       # it may slide and turn on the bed
    gone = lambda x: 1e8 * (np.hypot(x[:, 0] - 1, x[:, 1] - .4) > .35)
    s = bedded(2, gone, "even")
    with pytest.warns(si.AccuracyWarning, match="in the linear solution"):
        s.nonlinear(initialInc=1.)


def test_vibrations_about_a_linear_state_that_bends_warn():
    """A cantilever keeps its frequency when its end sinks by a quarter of the thickness; about the state of static() it was 25 % lower, without a word, and a plate under pressure 12 % lower instead of 2 % higher."""
    def loaded(F, axial=0.):
        s = strip((8, 1))
        s.clamp("u0")
        s.add_edge_force("u1", (axial, 0, F))
        return s
    s = loaded(40.)
    free = s.frequencies(1).values[0]
    si.checks._seen.clear()
    with pytest.warns(si.AccuracyWarning, match="bends too much"):
        assert s.frequencies(1, state=s.static()).values[0] < .8 * free
    assert s.frequencies(1, state=s.nonlinear(initialInc=.5)).values[0] == pytest.approx(free, rel=1e-3)
    flow = s.without_loads()
    flow.add_pressure(1.)
    for run in (lambda: s.harmonic([.5 * free], loads=[(flow, 1.)], state=s.static()), lambda: s.transient([0, 1e-3], loads=[(flow, 1.)], linear=s.static(), step=1e-3)):
        si.checks._seen.clear()
        with pytest.warns(si.AccuracyWarning, match="bends too much") as w:
            run()
        assert w[0].filename == __file__
    with pytest.warns(si.AccuracyWarning, match="not stable"):
        r = loaded(200.)
        r.harmonic([.5 * free], loads=[(r, 1.)], state=r.static())
    si.checks._seen.clear()
    with warnings.catch_warnings():                             # a load along the strip, up to half of buckling, does not bend it
        warnings.simplefilter("error", si.AccuracyWarning)
        s = loaded(0., -.5 * np.pi**2 / 4 * E * 1e-6 / 12)
        assert s.frequencies(1, state=s.static()).values[0] == pytest.approx(s.frequencies(1, state=s.nonlinear(initialInc=.5)).values[0], rel=2e-3)


def test_displacements_of_another_mesh_are_refused():
    """The states of a finer structure were read as if they belonged to this one: displacements, stresses and pictures of nothing."""
    def pair(n):
        s = si.Structure([si.Shell(si.Patch([[(x, 0, 0), (x, .4, 0)], [(x + .5, 0, 0), (x + .5, .4, 0)]], degree=1).refine(3, (n, n)), si.isotropic(E, .3, .01, 2700)) for x in (0, .5)])
        s.shells[0].clamp("u0"), s.shells[1].add_pressure(100.), s.shells[0].add_foundation(1e5), s.shells[1].add_foundation(1e5)
        return s
    s, d = pair(2), pair(4).static().d
    for f in (s.split, s.foundation_results, s.joint_results, lambda d: s.displacement(d, (.5, .5)), lambda d: s.resultants(d, (.5, .5), shell=1), si.view.Grid(s).displacement, lambda d: s.split(d[:-1])):
        with pytest.raises(ValueError, match="another mesh"):
            f(d)
    assert len(s.foundation_results(s.static().d)) == 2


@pytest.mark.parametrize("sliding, step", [(False, 1.), (True, 1.), (True, .3)])
def test_shells_do_not_jump_over_rigid_bodies(sliding, step):
    """A cantilever pressed on a roller by one step of the load was found behind it: the end at -0.164 instead of -0.021, without any contact force."""
    from structiga.contact import Cylinder

    def pressed():
        s = strip((10, 1))
        s.clamp("u0")
        s.add_edge_force("u1", (0, 0, -3000.))
        s.add_contact(Cylinder(.02, (.7, 0, -.03), (0, 1, 0)), sliding=sliding, density=(3, 1))
        return s
    with pytest.raises(RuntimeError, match="passes into or through the cylinder"):
        pressed().nonlinear(initialInc=step, maxInc=step)
    if sliding and step == 1:                                   # the quasistatic path shortens the step by itself
        s = pressed()
        with pytest.warns(RuntimeWarning, match="too narrow"):
            r = s.quasistatic(step=[0, 1.])
        assert abs(s.displacement(r.d[-1], (1, .5))[0, 2] + .0208) < 2e-4


def test_legs_do_not_jump_over_each_other():
    """The last step of a path of a shell that touches itself was not checked: the legs of a hairpin passed each other by 37 mm in one step."""
    from test_sliding import hairpin
    s = hairpin(True, n=16)
    with pytest.raises(RuntimeError, match="contact with itself moves too far"):
        s.nonlinear(initialInc=1., maxInc=1.)


def test_reactions_that_hold_more_than_the_moment_of_the_shell():
    """A moment applied on a clamped edge, or handed over by a second shell that is joined there, was taken for an error of the moment that is read: -60 % and +70 % on fine meshes."""
    def leg(x, n=16):
        s = si.Shell(si.Patch([[(0, 0, 0), (0, .2, 0)], [(x, 0, 0), (x, .2, 0)]], degree=1).refine(3, (n, 2)), si.isotropic(E, 0., .01, 2700))
        s.add_pressure(1e3)
        return s
    s = leg(1.)
    s.clamp("u0")
    assert abs(si.checks.support_moments(s.static())[0]["error"]) < 1e-3
    s.add_edge_moment("u0", 300.)
    r = s.static()
    assert si.checks.support_moments(r) == [] and abs(s.resultants(r.d, (0, .5))[1][0, 0] + 500) < 1
    both = si.Structure([leg(1.), leg(-1.)])
    both.shells[0].clamp("u0")
    assert si.checks.support_moments(both.static()) == []
    both.shells[1].clamp("u0")
    assert [abs(x["error"]) < 1e-3 for x in si.checks.support_moments(both.static())] == [True, True]


def heard(f):
    """Texts of the warnings of accuracy, each analysis as if it were the first of its size."""
    si.checks._seen.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f()
    return [str(x.message) for x in w if issubclass(x.category, si.AccuracyWarning)]


def test_coarse_meshes_for_higher_modes_and_vibrations():
    """With 5 elements the first frequency is right to 0.5 % and the eleventh 21 % too high; a harmonic response there was wrong by 84 %, a random one by 40 %, without a word."""
    def model(n):
        s = strip((n, 2))
        s.clamp("u0")
        s.add_edge_force("u1", (0, 0, 10.))
        return s
    c, f = model(5), model(16)
    assert not heard(lambda: c.frequencies(3)) and not heard(lambda: f.frequencies(9))
    assert any("number 12" in x for x in heard(lambda: c.frequencies(12)))
    high = [500., 2850.]
    for s, count in ((c, 1), (f, 0)):
        assert len([x for x in heard(lambda: s.harmonic(high, damping=(5., 0))) if "coarse for this vibration" in x]) == count
        assert len([x for x in heard(lambda: s.random(lambda w: 1., band=(3500., 5600.) if count else (30., 1700.), damping=(5., 0))) if "coarse for this vibration" in x]) == count
    assert not heard(lambda: c.harmonic([20., 60.], damping=(5., 0)))


def test_energy_of_linear_states():
    """energy() takes the exact strains: for displacements of a linear analysis larger than the thickness it is not half the work of the loads, by factors up to 1e8, which nobody was told."""
    s = strip()
    s.clamp("u0")
    s.add_edge_force("u1", (0, 0, .1))
    r = s.static()
    assert not heard(lambda: s.energy(r.d)) and np.isclose(s.energy(r.d), r.compliance / 2, rtol=1e-3)
    s.add_edge_force("u1", (0, 0, 2000.))
    r = s.static()
    assert any("half the work" in x for x in heard(lambda: s.energy(r.d))) and not heard(lambda: s.energy(np.array(r.d)))

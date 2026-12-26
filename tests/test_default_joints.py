"""What other tests check with penalties, for the rounding or the order that belongs to them, with the joints of the default. Derivatives are compared with the slope of a cubic through six designs, not with one difference: joints by the
forces of one side leave rounding of up to 1e-9 of a result. The limits are at least ten times the errors that were measured, since the rounding depends on the computer."""
import functools
import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verification")]
import strips  # noqa: E402
import test_robust_joints as robust  # noqa: E402
import test_strength as strength  # noqa: E402
import test_structure_nonlinear as frames  # noqa: E402
import test_trimmed_gradients as trimmed  # noqa: E402
import test_varying as varying  # noqa: E402
from shapes import si  # noqa: E402
from structiga import gradients as gr, measures as me, strength as st  # noqa: E402


def slope(f, x, h):
    """Slope of f at x from the cubic through f(x + k h x), k = -3 .. 3 without 0, by least squares."""
    k = np.array([-3., -2, -1, 1, 2, 3])
    y = np.array([f(x * (1 + i * h)) for i in k])
    return np.tensordot(np.linalg.pinv(np.stack([k**0, k, k**2, k**3], 1))[1], y, 1) / (h * x)


@pytest.mark.parametrize("case", ["fold30", "fold90"])
def test_order_without_correction(case):
    """As test_order_at_joints: the order 4 of cubic elements in the results themselves, where penalties leave more than 1e-5."""
    x = strips.exact(case, n=12, ms=(2,)) | {k: v for k, v in strips.exact(case, n=12, ms=(1,)).items() if k in ("frequency", "compliance")}
    x.pop("waves")
    y = [strips.results(case, strips.model(case, 3, n), 2, False) for n in (4, 8, 16)]
    e = {k: np.abs([q[k] / x[k] - 1 for q in y]) for k in x}
    assert all(q[2] < LIMIT[0] and np.log2(q[0] / q[2]) / 2 > LIMIT[1] for q in e.values()), e


LIMIT = (5e-6, 3.3)


def test_newton():
    """As test_newton_is_quadratic, to 1e-5 of the unbalanced force."""
    end = []
    for mixed, steps in ((True, 20), (False, 20)):              # from the full load at once neither method converges, as both do with penalties
        t = frames.frame()
        assert t.nitsche_joints()[0][3] is not None
        t.shells[1].add_edge_force("u1", (0, 0, -1.0))
        Z, f, d, last = t.reduction[0], t.calc_fext(), np.zeros(t.n), []
        for l in np.arange(1, steps + 1) / steps:
            r = []
            while len(r) < 30 and (not r or r[-1] > 1e-5):
                g = Z.T @ (l * f - t.calc_fint(d))
                r.append(np.linalg.norm(g))
                K = t._csr(t._k.tangent(d, last if mixed else []))
                assert abs(K - K.T).max() < 1e-10 * abs(K).max()
                last, d = d, d + Z @ splu(sp.csc_matrix(Z.T @ K @ Z)).solve(g)
            assert r[-1] < 1e-5 and r[-1] < 1e-2 * r[-2], (mixed, l, r)
        end.append(d)
    assert np.allclose(*end, atol=1e-4), np.abs(end[0] - end[1]).max()


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_open_joint(theory):
    """As test_energy_of_an_open_joint, with the forces of one side."""
    s, rng = robust.divided(2, 2, theory=theory), np.random.default_rng(3)
    assert any(j[3] is not None for j in s.nitsche_joints())
    m = 3 * s._first[-1]
    X = np.concatenate([x.patch.P.reshape(-1, 3) for x in s.shells])
    d, v = rng.normal(size=s.n) * .003, rng.normal(size=s.n)
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    R = R * np.linalg.det(R)
    turned = np.r_[((X + d[:m].reshape(-1, 3)) @ R.T - X + 1).ravel(), d[m:]]
    assert np.isclose(s.energy(turned), s.energy(d), rtol=1e-9)
    f, K = s.calc_fint(d), s.calc_KT(d)
    fd = lambda g, h: (8 * (g(d + h * v) - g(d - h * v)) - g(d + 2 * h * v) + g(d - 2 * h * v)) / (12 * h)
    assert min(abs(fd(s.energy, h) / (f @ v) - 1) for h in (1e-4, 3e-5, 1e-5)) < 1e-6
    assert min(np.linalg.norm(fd(s.calc_fint, h) - K @ v) for h in (1e-4, 3e-5, 1e-5)) < 1e-6 * np.linalg.norm(K @ v)
    assert abs(K - K.T).max() < 1e-10 * abs(K).max()


def compare(values, start, g, name, x, h, tol):
    d, a = slope(values, x, h), np.array([q.parameters.get(name, 0.0) for q in g])
    size = np.maximum(np.abs(a), 1e-2 * np.abs(start / x))
    e = np.abs(d - a) / size
    assert np.all(e < tol), (name, e)


@functools.lru_cache(2)
def ribs(theory):
    s = varying.ribbed(theory, coupling=None)[0]
    r, f, b = s.static(), s.frequencies(1), s.buckling(1)
    m = me.von_mises(1e6)
    return s, np.array([r.compliance, r.measure_value(m, how="integral", parameter=6), f.values[0], b.values[0]]), [r.compliance_gradient(), r.measure_gradient(m, how="integral", parameter=6), f.gradient(0), b.gradient(0)]


@pytest.mark.parametrize("theory, name, x", [("thin", "y", .17), ("thin", "x", .42), ("thin", "a", .115), ("shear", "y", .17)])
def test_varying_ribs(theory, name, x):
    """As test_trimmed_structure: moving hole and blade over skins with fields."""
    s, v, g = ribs(theory)
    assert any(j[3] is not None for j in s.nitsche_joints())

    def values(y):
        q = varying.ribbed(theory, coupling=None, **{name: y})[0]
        r = q.static()
        return np.array([r.compliance, r.measure_value(me.von_mises(1e6), how="integral", parameter=6), q.frequencies(1).values[0], q.buckling(1).values[0]])
    compare(values, v, g, name, x, 1e-3, 2e-3)      # scatter of the buckling load 2e-8


@functools.lru_cache(1)
def wing():
    s = trimmed.wing(load=10.)
    assert any(j[3] is not None for j in s.nitsche_joints())
    r, n = s.static(), trimmed.wing_path(s)
    k = trimmed.HIGH[0]
    return s, n.d[-1], np.array([r.compliance, r.measure_value(trimmed.STRESS, **k), n.d[-1] @ s.calc_fext()]), [r.compliance_gradient(), r.measure_gradient(trimmed.STRESS, **k), n.gradient(s.calc_fext()) + gr.d_fext(s, n.d[-1])]


@pytest.mark.parametrize("name, x", [("xs", .4537), ("sw", .2), ("ch", 1.), ("r", .03)])
def test_wing(name, x):
    """As test_stress_means_of_high_order_on_a_coarse_mesh and test_nonlinear_wing."""
    s, d, v, g = wing()

    def values(y):
        q = trimmed.wing(s.elements, 10., **{name: y})
        r = q.static()
        return np.array([r.compliance, r.measure_value(trimmed.STRESS, **trimmed.HIGH[0]), trimmed.cs.state_next_to(q, d) @ q.calc_fext()])
    compare(values, v, g, name, x, 1e-3, 1e-2)      # 8e-4 measured, for the place of the spar


@pytest.mark.parametrize("name, x", [("y", .17), ("x", .42), ("c", .1), ("t", .002)])
def test_strength(name, x):
    """As the test of the bound of the failure index on a trimmed skin with a blade."""
    s = strength.ribbed(coupling=None)
    assert any(j[3] is not None for j in s.nitsche_joints())
    r = s.static().strength(st.tsai_wu(), shell=0)
    compare(lambda y: np.array([strength.ribbed(coupling=None, **{name: y}).static().strength(st.tsai_wu(), shell=0).bound]), np.array([r.bound]), [r.gradient()], name, x, 2e-4, 1e-3)


def test_path_goes_back_after_a_jump(monkeypatch):
    """A long step of the arc-length method that turns sharply is taken again with half the length: the path of a clamped arch does not jump, and the criterion of the user sees all accepted states."""
    from shapes import roof
    from structiga.analyses import Nonlinear
    s = si.Shell(roof(10., .4, 1., 3, 12, 1), si.isotropic(1e7, .0, .1))
    s.clamp("u0", "row"), s.clamp("u1", "row")
    s.add_surface_force((0, 0, -400.))
    seen = []
    stop = lambda an: seen.append(len(an.increments)) or len(an.increments) >= 12
    o = dict(initialInc=1., maxInc=1e30, maxArcLength=1e30, final_load_factor=None, stop_criterion=stop, line_search=True, relTOL=1e-6)
    r = s.nonlinear("arc_length_crisfield", **o)
    d = np.vstack([0 * r.d[:1], r.d])
    v = np.diff(d, axis=0)
    c = np.sum(v[1:] * v[:-1], 1) / np.linalg.norm(v[1:], axis=1) / np.linalg.norm(v[:-1], axis=1)
    assert r.returns > 0 and c.min() > .8 and seen == list(range(1, 13))
    assert max(r.residual(i) for i in range(12)) < 1e-4
    monkeypatch.setattr(Nonlinear, "BACK", 0)
    o["stop_criterion"] = lambda an: len(an.increments) >= 12
    q = s.nonlinear("arc_length_crisfield", **o)
    v = np.diff(np.vstack([0 * q.d[:1], q.d]), axis=0)
    assert (np.sum(v[1:] * v[:-1], 1) / np.linalg.norm(v[1:], axis=1) / np.linalg.norm(v[:-1], axis=1)).min() < .8


def test_first_step_and_bends_of_a_path(monkeypatch, recwarn):
    """A flat arch with exact clamps. Its first limit load is a third of the load; a first step as long as the whole load used to end on a far part of the path, without a word. From there a later step cuts a bend: the five halvings
    did not help, since the bend lies in the step before, and the warning of a jump was a false alarm. The energy was never asked, because a temperature of [0, 0] was taken for one."""
    from shapes import roof
    from structiga.analyses import Nonlinear
    s = si.Shell(roof(10., .4, 1., 3, 12, 1), si.isotropic(1e7, .0, .1))
    s.clamp("u0"), s.clamp("u1"), s.add_surface_force((0, 0, -400.))
    path = lambda n, first, most: s.nonlinear("arc_length_crisfield", initialInc=first, maxInc=most, maxArcLength=1e30, final_load_factor=None, stop_criterion=lambda an: len(an.increments) >= n, line_search=True, relTOL=1e-6)
    r, fine = path(12, 1., 1e30), path(12, .1, .2)
    assert r.returns > 0 and r.load_factors[0] < .32
    assert np.isclose(r.limit_point(0).load_factor, fine.limit_point(0).load_factor, rtol=1e-6)
    monkeypatch.setattr(Nonlinear, "_unstable", lambda *a: False)
    r = path(12, 1., 1e30)
    d = np.diff(np.vstack([0 * r.d[:1], r.d]), axis=0)
    c = np.sum(d[1:] * d[:-1], 1) / np.linalg.norm(d[1:], axis=1) / np.linalg.norm(d[:-1], axis=1)
    assert r.load_factors[0] > .7 and c.min() < .8 and not len(recwarn)
    # the states before and after the bend belong to one curve; states of two parts of the path do not
    Z, d0 = s.reduction
    q = [np.zeros(Z.shape[1]), *(Z.T @ x for x in r.d)]
    l, f, k = [0., *r.load_factors], s.calc_fext(), int(c.argmin()) + 1
    assert r._bends(Z, f, d0, q[k - 1:k + 3], l[k - 1:k + 3]) and not r._bends(Z, f, d0, [q[0], q[1], q[7], q[2]], [l[0], l[1], l[7], l[2]])
    monkeypatch.setattr(Nonlinear, "OPEN", -1.)
    assert path(3, .05, .05).returns > 0

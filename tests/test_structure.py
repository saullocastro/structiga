"""Structures of several patches: properties of the coupling, derivatives, and the finder of joints."""
import numpy as np
import pytest
from shapes import net, rect, roof, si
from structiga import gradients as gr
from structiga.joints import Joint, find_joint, find_joints
from test_linear import D, E, H, NU, RHO, lam_section
from test_nonlinear import fd

ISO = si.isotropic(E, NU, H, RHO)


def flat(O, a, b, p=3, n=3, m=3, **k):
    """Plane patch from the corner O with the sides a (along u) and b (along v)."""
    O, a, b = (np.array(x, float) for x in (O, a, b))
    return si.Patch(1, 1, [0, 0, 1, 1], [0, 0, 1, 1], [[O, O + b], [O + a, O + a + b]], **k).refine((p, p), (n, m))


def tee(s1=ISO, s2=ISO):
    """Curved skin with a web on the parameter line v = 0.37, on the other mesh and with other degrees; the web is also curved and its weights differ."""
    skin = roof(2, .5, 1.5, 3, 4, 3)
    w, x = net(2, 1, [[(1, 1, 1, 1)] * 2] * 3), roof(2, .5, 1.5, 2, 1, 1)
    del w, x
    from shapes import arc
    A = [arc(r, np.pi / 2 + .5, np.pi / 2 - .5) for r in (2.0, 1.7)]
    y = 0.37 * 1.5
    web = net(2, 1, [[(p[0], p[2] * y, p[1], p[2]) for p in (A[0][i], A[1][i])] for i in range(3)]).refine((4, 3), (3, 2))
    return si.Structure([si.Shell(skin, s1), si.Shell(web, s2)], penalty=50.0)


def loads(t):
    a, b = t.shells
    a.add_pressure(2.0, follower=True)
    a.add_gravity((0, 0, -9.81))
    b.add_edge_moment("v1", .4)
    b.add_edge_force("u1", (1, -2, .5))
    b.add_point_force((.3, .6), (3, 1, 2))
    return t


def test_finder():
    """Common edges, reversed edges, T joints, partial edges and crossings with knot lines."""
    t = tee()
    j, = t.joints
    assert j.patches == (1, 0) and np.allclose(j.uv[1][:, 1], .37, atol=1e-13)
    X = [s.patch.evaluate(uv) for s, uv in zip((t.shells[1], t.shells[0]), j.uv)]
    assert np.abs(X[0] - X[1]).max() < 1e-13
    T = [r[:, :1] * (f[1] @ s.patch.P.reshape(-1, 3)) + r[:, 1:] * (f[2] @ s.patch.P.reshape(-1, 3)) for s, r, f in
         ((s, r, s.patch.functions(uv)) for s, uv, r in zip((t.shells[1], t.shells[0]), j.uv, j.tangents))]
    assert np.abs(T[0] - T[1]).max() < 1e-12 and np.isclose(j.weights @ np.linalg.norm(T[0], axis=1), 2.0, rtol=1e-12)      # length of the arc
    # a strip that covers a part of the edge, oblique knot lines, three edges on one line
    a, b = flat((0, 0, 0), (0, 3, 0), (1, 0, 0), n=5), flat((0, 2.5, 0), (0, -1.7, 0), (0, 0, 1), n=3)
    j, = find_joints([a, b])
    assert np.isclose(j.weights.sum(), 1.7 / 3 if j.patches[0] == 0 else 1, rtol=1e-9)
    c = flat((0, 0, 0), (0, 3, 0), (-1, 0, 0), n=4)
    d = flat((0, 0, 0), (0, 3, 0), (0, 0, -1), n=2)
    assert sorted(j.patches for j in find_joints([a, c, d])) == [(0, 1), (0, 2)]
    assert find_joints([a, flat((5, 0, 0), (1, 0, 0), (0, 1, 0))]) == [] and find_joints([a, flat((0, 3, 0), (-1, 0, 0), (0, 1, 0))]) == []
    o = flat((.5, 1, 0), (.3, 1.1, 0), (0, 0, 1), n=1)                             # an edge that runs obliquely over the elements of a
    j = find_joint([a, o], (1, "v0"), 0)
    x = a.functions(j.uv[1])
    k = np.array([np.searchsorted(np.unique(U), uv, side="right") for U, uv in ((a.U, j.uv[1][:, 0]), (a.V, j.uv[1][:, 1]))]).T
    n = 4
    assert all(len(np.unique(k[i:i + n], axis=0)) == 1 for i in range(0, len(k), n)) and np.isclose(j.weights.sum(), 1) and len(x) == 6
    # a tube closed on itself: both curves are named
    r = roof(1, np.pi * .45, 1, 3, 4, 2)
    with pytest.raises(ValueError, match="name the second curve"):
        find_joint([r], (0, "u0"), 0)


def test_rigid_motions():
    """Six zero eigenvalues for the coupled structure, and no force for a rotation of 200 degrees with a translation; the force turns with the structure."""
    t = tee(lam_section(16., direction=(1, .2, .3)), ISO)
    K = t.calc_K0().toarray()
    e = np.linalg.eigvalsh(K / np.abs(K).max())
    assert np.all(np.abs(e[:6]) < 1e-12) and e[6] > 1e-10
    n, a = np.array([1, 2, 2]) / 3, np.radians(200)
    W = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    Q = np.eye(3) + np.sin(a) * W + (1 - np.cos(a)) * W @ W
    X = np.concatenate([s.patch.P.reshape(-1, 3) for s in t.shells])
    d = 0.05 * np.random.default_rng(0).standard_normal(X.shape)
    f = t.calc_fint(d).reshape(-1, 3)
    assert np.abs(t.calc_fint(X @ Q.T + [5, -3, 2] - X)).max() < 1e-10 * np.abs(f).max()
    # the jump of the displacements is that of the deformed positions, so it turns as well
    assert np.allclose(t.calc_fint((X + d) @ Q.T + [5, -3, 2] - X).reshape(-1, 3), f @ Q.T, atol=1e-10 * np.abs(f).max())
    assert np.isclose(t.energy((X + d) @ Q.T - X), t.energy(d), rtol=1e-10)


def test_force_and_tangent_are_derivatives():
    t = tee(lam_section(direction=(1, .2, .3)), si.isotropic(E, NU, .02))
    r = np.random.default_rng(0)
    d, a = 0.01 * r.standard_normal(t.n), r.standard_normal(t.n)
    q = t.joint_results(d)
    assert np.sum(q["energy"] * q["length"]) > 1e-3 * t.energy(d)
    for h in (1e-3, 1e-4):
        assert np.isclose(fd(lambda e: t.energy(d + e * a), h), t.calc_fint(d) @ a, rtol=1e-6)
        assert np.allclose(fd(lambda e: t.calc_fint(d + e * a), h), t.calc_KT(d) @ a, rtol=0, atol=1e-5 * np.abs(t.calc_KT(d) @ a).max())
        assert np.allclose(fd(lambda e: t.calc_KT(e * d) @ a, 10 * h), t.calc_KG(d) @ a, rtol=0, atol=1e-6 * np.abs(t.calc_KG(d) @ a).max())
    for K in (t.calc_KT(d), t.calc_KG(d), t.calc_K0()):
        assert abs(K - K.T).max() < 1e-12 * abs(K).max()


def test_derivatives():
    """Every matrix and vector of the structure, adjoint and direct form, with control points, weights and displacements changing in all patches at once."""
    s1, s2 = lam_section(16., direction=(1, .2, .3)), si.isotropic(E, NU, .02, RHO)
    t = loads(tee(s1, s2))
    r = np.random.default_rng(1)
    P, w = [s.patch.P for s in t.shells], [s.patch.w for s in t.shells]
    dP, dw = [.02 * r.standard_normal(p.shape) for p in P], [.02 * r.standard_normal(v.shape) for v in w]
    j = t.joints[0]

    def make(e):                                                                   # the joint stays at its parameters, although the surfaces separate
        q = si.Structure([si.Shell(s.patch.moved(p + e * x, v + e * y), s.section) for s, p, v, x, y in zip(t.shells, P, w, dP, dw)], joints="none", penalty=50.0, tol=1.0)
        q.add_joint(j)
        return loads(q)
    flat_ = (np.concatenate([x.reshape(-1, 3) for x in dP]), np.concatenate([x.ravel() for x in dw]))
    d, a, b, dd = .02 * r.standard_normal(t.n), r.standard_normal(t.n), r.standard_normal(t.n), .1 * r.standard_normal(t.n)
    along = lambda g, with_d=True: np.sum(g.P * flat_[0]) + g.w @ flat_[1] + (g.d @ dd if with_d else 0)
    cases = [
        (gr.d_fint(t, d, a), lambda q, e: a @ q.calc_fint(d + e * dd), lambda: a @ gr.dfint_dp(t, flat_, d) + a @ (t.calc_KT(d) @ dd)),
        (gr.d_KT(t, d, a, b), lambda q, e: a @ (q.calc_KT(d + e * dd) @ b), lambda: a @ (gr.dK_dp(t, flat_, d, dd) @ b)),
        (gr.d_KG(t, d, a, b), lambda q, e: a @ (q.calc_KG(d + e * dd) @ b), lambda: a @ (gr.dKG_dp(t, flat_, d, dd) @ b)),
        (gr.d_KL(t, d, a, b), lambda q, e: a @ (q.calc_KL(d + e * dd) @ b), None),
        (gr.d_fext(t, a, d), lambda q, e: a @ q.calc_fext(d + e * dd), lambda: a @ gr.dfext_dp(t, flat_, d) + a @ (t.calc_KL(d) @ dd))]
    for g, f, direct in cases:
        assert np.isclose(g.value, f(t, 0), rtol=1e-10)
        assert direct is None or np.isclose(along(g), direct(), rtol=1e-9)
        for h in (1e-2, 1e-3):
            assert np.isclose(along(g), fd(lambda e: f(make(e), e), h), rtol=1e-4 if h > 5e-3 else 1e-6)
    g = gr.d_M(t, a, b, True)
    assert np.isclose(along(g, False), a @ (gr.dM_dp(t, flat_, True) @ b), rtol=1e-10)
    assert np.isclose(along(g, False), fd(lambda e: a @ (make(e).calc_M(True) @ b), 1e-3), rtol=1e-6)
    g = gr.d_mass(t)
    assert np.isclose(g.value, t.mass()) and np.isclose(along(g, False), fd(lambda e: make(e).mass(), 1e-3), rtol=1e-8)


def test_section_derivatives():
    """Derivatives with respect to A, B, D and the mass of every shell, with the factors of the joint, against differences."""
    s1, s2 = lam_section(16., direction=(1, .2, .3), angle=25), si.isotropic(E, NU, .02, RHO)
    t = loads(tee(s1, s2))
    r = np.random.default_rng(1)
    d, a, b = .02 * r.standard_normal(t.n), r.standard_normal(t.n), r.standard_normal(t.n)
    dS = []
    for s in (s1, s2):
        x = r.standard_normal((3, 3, 3))
        x = x + x.transpose(0, 2, 1)
        dS.append((x[0] * 1e6, x[1] * 1e4, x[2] * 1e2, .1 * r.standard_normal(3) * s.mass))

    def make(e):
        sec = [si.Section(s.C[:3, :3] + e * A, s.C[:3, 3:] + e * B, s.C[3:, 3:] + e * D_, s.mass + e * m, s.direction, s.angle) for s, (A, B, D_, m) in zip((s1, s2), dS)]
        return loads(tee(*sec))
    cases = [(gr.d_fint(t, d, a), lambda q: a @ q.calc_fint(d)), (gr.d_KT(t, d, a, b), lambda q: a @ (q.calc_KT(d) @ b)), (gr.d_KG(t, d, a, b), lambda q: a @ (q.calc_KG(d) @ b)),
             (gr.d_M(t, a, b, True), lambda q: a @ (q.calc_M(True) @ b)), (gr.d_fext(t, a, d), lambda q: a @ q.calc_fext(d)), (gr.d_mass(t), lambda q: q.mass())]
    for g, f in cases:
        v = sum(np.sum(x.A * A) + np.sum(x.B * B) + np.sum(x.D * D_) + x.mass @ m for x, (A, B, D_, m) in zip(g.shells, dS))
        for h in (1e-1, 1e-2):
            assert np.isclose(v, fd(lambda e: f(make(e)), h), rtol=1e-5)


def test_threads():
    """The results are equal to the last bit for any number of threads."""
    t = loads(tee(lam_section(16., direction=(1, .2, .3))))
    for s in t.shells:
        assert s.patch.n > 20
    big = loads(si.Structure([si.Shell(roof(2, .5, 1.5, 3, 40, 12), ISO), si.Shell(roof(2, .5, 1.5, 3, 7, 30, y0=1.5), ISO)]))
    r = np.random.default_rng(1)
    d, a, b = (x * r.standard_normal(big.n) for x in (.02, 1, 1))
    w = (d, np.ones(big.n // 3))

    def results():
        g = [gr.d_KT(big, d, a, b), gr.d_KG(big, d, a, b), gr.d_M(big, a, b), gr.d_fext(big, a, d)]
        return [big.calc_fint(d), big.calc_KT(d).data, big.calc_KG(d).data, big.calc_M().data, big.calc_fext(d), big.calc_KL(d).data, gr.dK_dp(big, w).data, gr.dfint_dp(big, w, d)] + [x for q in g for x in (q.P, q.w, q.shells[0].A, q.value)]
    assert si.threads() == 1
    ref = results()
    try:
        for n in (2, 3):
            assert si.threads(n) == n
            assert all(np.array_equal(x, y) for x, y in zip(ref, results()))
        bad = si.Shell(roof(2, .5, 1.5, 3, 40, 12), ISO)                           # an error in a thread comes back as an exception
        bad._k = si._core.Model()
        P = bad.patch
        bad._k.add(3, 3, P.U, P.V, P.w.ravel(), np.zeros(3 * P.n), 4, 4)
        with pytest.raises(ValueError, match="no normal"):
            bad.calc_K0()
    finally:
        si.threads(1)
    with pytest.raises(ValueError, match="0 threads"):
        si.threads(0)


def test_refusals():
    a, b = flat((0, 0, 0), (1, 0, 0), (0, 1, 0)), flat((0, 1, 0), (1, 0, 0), (0, 0, 1), n=4)
    s, t = si.Shell(a, ISO), si.Shell(b, ISO)
    st = si.Structure([s, t], joints="none")
    s.clamp("v0")
    t.add_pressure(1.0)
    with pytest.raises(ValueError, match="6 rigid motions"):
        st.static()
    with pytest.raises(ValueError, match="do not have the same knots"):
        st.join((0, "v1"), 1, displacement="shared")
    with pytest.raises(ValueError, match="no part of the curve 'v0' of patch 0 lies on patch 1: the smallest distance is 1"):
        st.join((0, "v0"), 1)
    with pytest.raises(ValueError, match="patch 7"):
        st.join((0, "v0"), 7)
    st.join((0, "v1"), 1, rotation=False)
    with pytest.raises(ValueError, match="1 rigid motions"):                      # a hinge
        st.static()
    t.fix("v1", "y")
    st.static()
    with pytest.raises(ValueError, match="0.1 apart"):
        st.add_joint(Joint((0, 1), [[[.5, 1]], [[.6, 0]]], [[[1, 0]], [[1, 0]]], [1]))
    with pytest.raises(ValueError, match="is not a curve"):
        st.join((0, "u2"), 1)
    with pytest.raises(ValueError, match="twice"):
        si.Structure([s, s])
    with pytest.raises(ValueError, match="penalty -1"):
        st.join((0, "v1"), 1, penalty=-1)
    with pytest.raises(ValueError, match="weights that are not positive"):
        Joint((0, 1), [[[.5, 1]], [[.6, 0]]], [[[1, 0]], [[1, 0]]], [0])
    # a parameter that moves the web over the skin cannot be followed with the points of the joint held on both patches
    skin = flat((0, 0, 0), (1, 0, 0), (0, 1, 0))
    web = flat((0, .4, 0), (1, 0, 0), (0, 0, .2), dP=[[[(0, 1, 0)] * 2] * 2, [[(0, 0, 0), (0, 0, 1)]] * 2], names=["position", "height"])
    q = si.Structure([si.Shell(skin, ISO), si.Shell(web, ISO)])
    q.shells[0].clamp("u0")
    q.shells[0].add_pressure(1.0)
    with pytest.raises(ValueError, match="'position' moves the shells 1 and 0 apart"):
        q.static().compliance_gradient().parameters

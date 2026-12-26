"""Large displacements of structures: frames against the elastica, the divided slit ring, postbuckling of a stiffened panel."""
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_bvp
from scipy.sparse.linalg import splu
from shapes import arc, flat, net, si
from test_structure_linear import end_force, panel


def test_newton_is_quadratic():
    """Angle of two strips under a dead force, the joint turns by a large angle: the plain tangent is consistent, the mixed one needs fewer iterations."""
    n, end = [], []
    for mixed in (False, True):
        t = frame(coupling="penalty")                           # its rounding is below the 1e-7 asked for here
        t.shells[1].add_edge_force("u1", (0, 0, -1.0))
        Z, f, d, last, r = t.reduction[0], t.calc_fext(), np.zeros(t.n), [], []
        while len(r) < 40 and (not r or r[-1] > 1e-7):                            # rounding of the membrane forces: 1e-8
            g = Z.T @ (f - t.calc_fint(d))
            r.append(np.linalg.norm(g))
            K = t._csr(t._k.tangent(d, last if mixed else []))
            assert abs(K - K.T).max() < 1e-11 * abs(K).max()
            last, d = d, d + Z @ splu(sp.csc_matrix(Z.T @ K @ Z)).solve(g)
        assert r[-1] < 1e-4 * r[-2]
        n.append(len(r))
        end.append(d)
    assert n[1] < .75 * n[0] and np.allclose(*end, atol=1e-6)


def frame(L1=10.0, L2=8.0, h=.1, **kw):
    """Clamped column with a horizontal arm, width 1."""
    t = si.Structure([si.Shell(flat((0, 0, 0), (0, 0, L1), (0, 1, 0), 4, 10, 2), si.isotropic(1.2e6, 0, h)), si.Shell(flat((0, 0, L1), (L2, 0, 0), (0, 1, 0), 4, 7, 1), si.isotropic(1.2e6, 0, h))], **kw)
    t.shells[0].clamp("u0", "exact")
    return t


def test_l_frame():
    """Dead force 6 at the end of the arm, which turns the corner by 110 degrees: two elasticas with a rigid right angle between them."""
    L1, L2, EI, P = 10.0, 8.0, 100.0, 6.0
    x = np.linspace(0, 1, 60)
    y = np.zeros((8, 60))
    y[3], y[6], y[7] = L1 * x, L2 * x, L1
    for p in np.linspace(P / 12, P, 12):                                          # turn, its derivative, x, z of the column and of the arm
        q = solve_bvp(lambda s, y: [y[1], -p * L1**2 / EI * np.sin(y[0]), L1 * np.sin(y[0]), L1 * np.cos(y[0]), y[5], -p * L2**2 / EI * np.cos(y[4]), L2 * np.cos(y[4]), -L2 * np.sin(y[4])],
                      lambda a, b: [a[0], a[2], a[3], a[4] - b[0], a[6] - b[2], a[7] - b[3], b[1] / L1 - a[5] / L2, b[5]], x, y, tol=1e-8, max_nodes=20000)
        x, y = q.x, q.y
    assert np.degrees(y[0, -1]) > 110
    t = frame()
    t.shells[1].add_edge_force("u1", (0, 0, -P))
    r = t.nonlinear(initialInc=.25, maxInc=.25)
    u = t.displacement(r.d[-1], (1, .5), 1)[0]
    assert np.allclose(u, [y[6, -1] - L2, 0, y[7, -1] - L1], atol=4e-3)
    j = t.joint_results(r.d[-1])
    assert np.abs(j["angle"]).max() < 2e-4                                        # radians: the right angle is kept
    assert np.isclose(j["length"].sum(), 1) and np.allclose(j["force"].T @ j["length"], [0, 0, P], atol=1e-3)       # the column holds the arm up


def test_lee_frame():
    """Hinged frame with a force at a fifth of the beam: limit load 1.8559 at the deflection 48.74 for the elastica, computed as in the test above [1]_.

    References
    ----------
    .. [1] S. Lee, F. S. Manuel and E. C. Rossow, "Large deflections and stability of elastic frame", *Journal of the Engineering Mechanics Division* 94
       (1968) 521-548, doi:10.1061/jmcea3.0000966. Data as in arXiv:2005.10192, section 3.3: E = 720, A = 6, I = 2, L = 120.
    """
    L, c, b, sec = 120.0, 24.0, 3.0, si.isotropic(720.0, 0, 2.0)
    P = [flat((0, 0, 0), (0, 0, L), (0, b, 0), 4, 8, 1), flat((0, 0, L), (c, 0, 0), (0, b, 0), 4, 3, 1), flat((c, 0, L), (L - c, 0, 0), (0, b, 0), 4, 7, 1)]
    t = si.Structure([si.Shell(p, sec) for p in P])                                # a kink and a smooth joint
    t.shells[0].fix("u0")
    t.shells[2].fix("u1")
    t.shells[1].add_edge_force("u1", (0, 0, -1 / b))
    r = t.nonlinear("arc_length_crisfield", initialInc=.1, maxInc=.3, final_load_factor=None, maxArcLength=40, stop_criterion=lambda an: len(an.cs) > 2 and an.increments[-1] < an.increments[-3])
    w, lam = np.array([-t.displacement(d, (1, .5), 1)[0, 2] for d in r.d]), r.load_factors
    k = int(np.argmax(np.diff(lam) < 0))
    q = np.polyfit(w[k - 1:k + 2], lam[k - 1:k + 2], 2)
    assert np.isclose(np.polyval(q, -q[1] / 2 / q[0]), 1.8559, rtol=2e-3) and np.isclose(-q[1] / 2 / q[0], 48.74, rtol=1e-2)
    assert np.isclose(np.interp(30, w, lam), 1.59553, rtol=1e-2)


def test_slit_ring_divided():
    """Slit ring of four sectors with different meshes: 13.833 and 17.468 with one refined patch. The slit is an edge pair that must not be joined."""
    th, n, m = np.radians([0, 95, 190, 280, 360]), (6, 7, 5, 7), (4, 3, 5, 4)
    P = [net(2, 1, [[(r * x, r * y, 0, w) for r in (6, 10)] for x, y, w in arc(1, th[i], th[i + 1])]).refine((4, 4), (n[i], m[i])) for i in range(4)]
    t = si.Structure([si.Shell(p, si.isotropic(21e6, 0, .03)) for p in P], joints="none")
    for i in range(3):
        t.join((i, "u1"), i + 1)
    t.shells[3].clamp("u1", "exact")
    t.shells[0].add_edge_force("u0", (0, 0, .8))
    r = t.nonlinear(initialInc=.1, maxInc=.2)
    assert np.allclose(t.displacement(r.d[-1], [(0, 0), (0, 1)])[:, 2], [13.833, 17.468], rtol=2.5e-3)


def test_stiffened_panel_postbuckling():
    """Shortening 0.9 mm, twice that of buckling, with two opposite forces of 40 as imperfection: end force and deflections of 40 x 36 Quad4 elements of structfea."""
    t = panel(end=-9e-4, n=12)
    t.shells[0].add_point_force((.5, 1 / 3), (0, 0, 40.0))
    t.shells[0].add_point_force((.5, 2 / 3), (0, 0, -40.0))
    r = t.nonlinear(initialInc=.1, maxInc=.1)
    ref = {.4: (-58878, .1924e-3), .7: (-96516, 1.9338e-3), 1.0: (-128931, 3.0352e-3)}
    assert np.allclose(r.load_factors, np.arange(1, 11) / 10)
    for l, (F, w) in ref.items():
        d = r.d[int(round(10 * l)) - 1]
        assert np.isclose(end_force(t, t.calc_fint(d)), F, rtol=6e-3)
        assert np.isclose(t.displacement(d, (.5, 1 / 3))[0, 2], w, rtol=.1 if l < .5 else 2e-2)

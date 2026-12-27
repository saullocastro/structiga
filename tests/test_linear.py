"""Linear analyses: properties of the element, closed solutions, and the shell obstacle course."""
import numpy as np
import pytest
from shapes import hemisphere, net, quarter_roof, rect, roof, si
from test_patch import curved

E, NU, H, RHO = 70e9, 0.3, 0.01, 2700.0
D = E * H**3 / 12 / (1 - NU**2)


def lam_section(rho_h=0.0, **k):
    """[0/90] laminate with bending-membrane coupling."""
    E1, E2, G, nu, h = 140e9, 10e9, 5e9, .3, .01
    q = 1 - nu * nu * E2 / E1
    Q0 = np.array([[E1 / q, nu * E2 / q, 0], [nu * E2 / q, E2 / q, 0], [0, 0, G]])
    Q9 = Q0[[1, 0, 2]][:, [1, 0, 2]]
    A, B, C = np.zeros((3, 3, 3))
    for Q, a, b in ((Q0, -h / 2, 0), (Q9, 0, h / 2)):
        A, B, C = A + Q * (b - a), B + Q * (b**2 - a**2) / 2, C + Q * (b**3 - a**3) / 3
    return si.Section(A, B, C, (rho_h, 0, rho_h * h * h / 12), **k)


@pytest.mark.parametrize("sec", [si.isotropic(E, NU, H, RHO), lam_section(27., direction=(1, .2, .3), angle=20)])
def test_rigid_motions(sec):
    """The linear stiffness of a curved rational patch has exactly six zero eigenvalues, the rigid motions, and the mass matrix gives their inertia."""
    s = si.Shell(curved().refine((3, 3), (2, 2)), sec)
    K = s.calc_K0().toarray()
    e = np.linalg.eigvalsh(K / np.abs(K).max())
    assert np.all(np.abs(e[:6]) < 1e-12) and e[6] > 1e-9
    X = s.patch.P.reshape(-1, 3)
    for r in (np.tile([1., 2, 3], (len(X), 1)), np.cross([1., -2, .5], X)):
        assert np.abs(K @ r.ravel()).max() < 1e-10 * np.abs(K).max() * np.abs(r).max()
    r = np.tile([1., 0, 0], len(X))
    assert np.isclose(r @ (s.calc_M() @ r), s.mass(), rtol=1e-12)


def test_patch_test():
    """Constant membrane strain and constant curvature are reproduced exactly on a distorted net."""
    p = rect(3, 2, 3, 3, 3)
    P = p.P.copy()
    P[1:-1, 1:-1, :2] += .1 * np.random.default_rng(0).standard_normal(P[1:-1, 1:-1, :2].shape)
    s = si.Shell(p.moved(P), si.isotropic(E, NU, H, RHO))
    X = P.reshape(-1, 3)
    d = np.zeros_like(X)
    d[:, 0], d[:, 1] = 1e-3 * X[:, 0] + 2e-3 * X[:, 1], -5e-4 * X[:, 1]
    e, f = s.strains(d, np.random.default_rng(1).random((20, 2)), linear=True)
    a = f[:, 0]                                                                  # axes along u of the distorted net
    G = np.array([[1e-3, 1e-3], [1e-3, -5e-4]])
    assert np.allclose(e[:, 0], np.einsum("ij,jk,ik->i", a[:, :2], G, a[:, :2]), atol=1e-15)
    b = np.unique(np.concatenate([p.edge(k, r) for k in ("u0", "u1", "v0", "v1") for r in (0,)]))
    for i in b:
        for k in range(3):
            s.fix(int(i), "xyz"[k], d[i, k])
    u = s.static().d.reshape(-1, 3)
    uv = np.random.default_rng(2).random((20, 2))
    x = p.moved(P).evaluate(uv)
    assert np.allclose(s.displacement(u, uv)[:, 0], 1e-3 * x[:, 0] + 2e-3 * x[:, 1], atol=1e-14)
    # w = x^2/2 is in the span of the functions for degree 3 with straight parameters
    t = si.Shell(rect(3, 2, 3, 3, 3), si.isotropic(E, NU, H))
    g = t.patch.greville()
    R = t.patch.functions([(a, b) for a in g[0] for b in g[1]])[0].toarray()
    w = np.linalg.solve(R, [4.5 * a * a for a in g[0] for b in g[1]])
    d = np.zeros((t.patch.n, 3))
    d[:, 2] = w
    N, M = t.resultants(d, uv, linear=True)
    assert np.allclose(M, [-D, -NU * D, 0], rtol=1e-9, atol=1e-9 * D) and np.allclose(N, 0, atol=1e-6)


def navier(sec, a, b, m, n, inplane=True):
    """Frequency of a simply supported laminate with A16 = B16 = B26 = 0, and buckling load for unit Nx (Navier solution)."""
    C, k, l = sec.C, m * np.pi / a, n * np.pi / b
    S = np.array([[k, 0, 0], [0, l, 0], [l, k, 0], [0, 0, k * k], [0, 0, l * l], [0, 0, -2 * k * l]])
    S[:2] *= -1                                                                  # u = cos sin, v = sin cos, w = sin sin
    return S.T @ C @ S


def plate(sec, a, b, p, n):
    s = si.Shell(rect(a, b, p, n, n), sec)
    for e in ("u0", "u1"):
        s.fix(e, "yz")
    for e in ("v0", "v1"):
        s.fix(e, "xz")
    return s


def test_laminated_plate():
    """[0/90] plate with coupling against the Navier solution: frequencies with and without rotary inertia, and deflection."""
    sec, a, b = lam_section(16.0), 1.0, .7
    s = plate(sec, a, b, 5, 6)
    for rotary in (False, True):
        ref = []
        for m in range(1, 5):
            for n in range(1, 5):
                k2 = (m * np.pi / a)**2 + (n * np.pi / b)**2
                M = np.diag([16.0, 16.0, 16.0 + rotary * sec.mass[2] * k2])
                ref += list(np.linalg.eigvals(np.linalg.solve(M, navier(sec, a, b, m, n))))
        w = s.frequencies(3, rotary=rotary).values
        assert np.allclose(w, np.sqrt(np.sort(np.real(ref))[:3]), rtol=4e-6)
    s.add_pressure(1000.0)
    w = sum(np.linalg.solve(navier(sec, a, b, m, n), [0, 0, 16000 / np.pi**2 / m / n])[2] * np.sin(m * np.pi / 2) * np.sin(n * np.pi / 2) for m in range(1, 80, 2) for n in range(1, 80, 2))
    assert np.isclose(s.displacement(s.static().d, (.5, .5))[0, 2], w, rtol=2e-5)


def test_plate_frequencies_and_buckling_converge():
    """Simply supported square plate: omega = pi^2 (m^2 + n^2) sqrt(D/rho h)/a^2, N = 4, 6.25 pi^2 D/a^2; the error falls with the order 2 (p - 1)."""
    err = []
    for n in (4, 8):
        s = si.Shell(rect(1, 1, 3, n, n), si.isotropic(E, NU, H, RHO))
        for e in ("u0", "u1", "v0", "v1"):
            s.fix(e, "z")
        s.fix(0, "xy")
        s.fix(s.patch.edge("v0")[-1], "y")
        s.add_edge_force("u0", (1, 0, 0))
        s.add_edge_force("u1", (-1, 0, 0))
        f, b = s.frequencies(1).values / np.pi**2 / np.sqrt(D / RHO / H), s.buckling(2).values / np.pi**2 / D
        err.append([f[0] / 2 - 1, b[0] / 4 - 1, b[1] / 6.25 - 1])
    assert np.all(np.abs(err[1]) < [1e-5, 2e-5, 4e-4])
    assert np.all(np.log2(np.array(err[0]) / err[1]) > 3.7)


def test_material_direction():
    """Turning the plate in space, with the material direction given as a vector or as an angle, does not change the frequencies."""
    ref = None
    for t, k in ((0., dict(angle=30)), (0., dict(direction=(np.cos(np.pi / 6), .5, 0))), (np.pi / 6, dict(direction=(.5, np.cos(np.pi / 6), 0)))):
        s = rect(1, .6, 3, 4, 3)
        c, z = np.cos(t), np.sin(t)
        s = si.Shell(s.moved(s.P @ np.array([[c, z, 0], [-z, c, 0], [0, 0, 1]])), lam_section(16., **k))
        s.clamp("u0")
        w = s.frequencies(3).values
        ref = w if ref is None else ref
        assert np.allclose(w, ref, rtol=1e-8)


def test_exact_clamp():
    """Clamped plate under pressure: w = 0.00126 q a^4/D for the square [Timoshenko]; the exact clamp is more accurate than fixing two rows, and stops the rotation."""
    w = {}
    for method in ("row", "exact"):
        s = si.Shell(rect(1, 1, 4, 8, 8), si.isotropic(E, NU, H))
        for e in ("u0", "u1", "v0", "v1"):
            s.clamp(e, method)
        s.add_pressure(D)
        w[method] = s.displacement(s.static().d, (.5, .5))[0, 2]
        assert abs(w[method] - .00126532) < 1e-7
    # curved edge: the normal does not turn along the edge
    s = si.Shell(roof(2, .7, 3, 3, 8, 8), si.isotropic(E, NU, H))
    s.clamp("v0", "exact")
    s.add_surface_force((0, 0, -1e4))
    d, h = s.static().d, 1e-6
    n = [np.cross(*(np.stack([q.functions([(u, 0) for u in s.patch.greville()[0]])[k] @ q.P.reshape(-1, 3) for k in (1, 2)]))) for q in (s.patch, s.deformed(d, h))]
    n = [x / np.linalg.norm(x, axis=1)[:, None] for x in n]
    assert np.abs(n[1] - n[0]).max() / h < 1e-6 * np.abs(d).max()


@pytest.mark.parametrize("p,n,tol", [(3, 16, 2e-4), (4, 12, 1e-4)])
def test_scordelis_lo(p, n, tol):
    """Roof under its weight: 0.3006 at the middle of the free edge is the limit of this theory. MacNeal and Harder (1985) took 0.3024 to normalise their tables, as many elements end there; it is no solution of a theory, and they quote 0.3086 as the theoretical value."""
    s = si.Shell(roof(25, np.radians(40), 50, p, n, n), si.isotropic(4.32e8, 0, .25))
    s.fix("v0", "xz")
    s.fix("v1", "xz")
    s.fix(0, "y")
    s.add_surface_force((0, 0, -90))
    r = s.static()
    assert np.isclose(-s.displacement(r.d, (0, .5))[0, 2], .300592, rtol=tol)
    assert np.isclose(r.reactions.reshape(-1, 3)[:, 2].sum(), 90 * s.patch.area(), rtol=1e-9)
    assert np.isclose(s.energy(1e-3 * r.d), .5e-6 * r.compliance, rtol=2e-3)        # work = twice the energy


def test_pinched_cylinder():
    """Cylinder between rigid diaphragms: 1.8248e-5 under the load, the usual value (Belytschko et al. 1985, as quoted by Ko et al. 2017); the limit of thin shells is 1.82820e-5 (verification/problems/cylinder.py)."""
    s = si.Shell(quarter_roof(300, np.pi / 2, 300, 4, 24, 24), si.isotropic(3e6, .3, 3))
    s.fix("v1", "xz")
    for e in ("u0", "u1", "v0"):
        s.symmetry(e)
    s.add_point_force((0, 0), (0, 0, -.25))
    assert np.isclose(-s.displacement(s.static().d, (0, 0))[0, 2], 1.8248e-5, rtol=1e-3)


def test_pinched_hemisphere():
    """Hemisphere with a hole of 18 degrees, two pairs of opposite forces 2: 0.0935 for this theory; symmetric in x and y."""
    s = si.Shell(hemisphere(10, np.radians(72), 4, 16, 16), si.isotropic(6.825e7, .3, .04))
    s.symmetry("u0")
    s.symmetry("u1")
    s.fix(0, "z")
    s.add_point_force((0, 0), (1, 0, 0))
    s.add_point_force((1, 0), (0, -1, 0))
    u = s.displacement(s.static().d, [(0, 0), (1, 0)])
    assert np.isclose(u[0, 0], .0935, rtol=1e-3) and np.isclose(u[0, 0], -u[1, 1], rtol=1e-8)


def test_cylinder_under_pressure():
    """Ring of a long cylinder: N = p R, and the reference pressure and the follower pressure give the same linear solution."""
    u = []
    for follower in (False, True):
        s = si.Shell(quarter_roof(2, np.pi / 2, 1, 4, 6, 2), si.isotropic(E, 0, H))
        for e in ("u0", "u1", "v0"):
            s.symmetry(e)
        s.add_pressure(1e4, follower)
        d = s.static().d
        u.append(s.displacement(d, (.3, .4))[0])
        N, M = s.resultants(d, [(.2, .3), (.7, .9)], linear=True)
        assert np.allclose(N, [[2e4, 0, 0]] * 2, atol=2e-1)
    assert np.allclose(u[0], u[1], rtol=1e-12) and np.isclose(np.linalg.norm(u[0]), 1e4 * 4 / E / H, rtol=1e-4)


def test_cylinder_frequencies():
    """Cylinder between shear diaphragms, R/h = 20, length 4 R: Omega = 0.121249 (n = 2) and 0.129881 (n = 3) from the three-dimensional theory [1]_.

    structfea records 0.121323 and 0.130267 with 96 x 61 of its Quad4 elements in tests/test_quad4_natural_freq_cylinder.py. The thin shell theory is not
    exact at R/h = 20: the converged values here are 0.12111 (-0.11 percent) and 0.12998 (+0.08 percent).

    References
    ----------
    .. [1] A. W. Leissa, *Vibration of Shells*, NASA SP-288, 1973, Table 2.8.
    """
    R, w = .25, 1 / 3
    half = net(3, 1, [[(x, y, v * z, v) for z in (0, 4 * R)] for x, y, v in ((R, 0, 1), (R * w, 2 * R * w, w), (-R * w, 2 * R * w, w), (-R, 0, 1))])
    s = si.Shell(half.refine((5, 5), (16, 10)), si.isotropic(E, NU, R / 20, RHO))
    for e in ("u0", "u1"):
        s.symmetry(e)
    for e in ("v0", "v1"):
        s.fix(e, "xy")
    f = s.frequencies(3)
    omega = f.values[f.values > 1.0][:2] * R * np.sqrt(RHO * (1 - NU**2) / E)
    assert np.allclose(omega, [.121249, .129881], rtol=6e-3)
    assert np.allclose(omega, [.121323, .130267], rtol=3e-3)


def test_refusals():
    s = si.Shell(rect(1, 1, 3, 2, 2), si.isotropic(E, NU, H, RHO))
    s.fix("u0", "x")
    s.add_pressure(1.)
    with pytest.raises(ValueError, match="4 rigid motions"):
        s.static()
    s.clamp("u0")
    s.fix(0, "x", 0.1)
    with pytest.raises(ValueError, match="different values"):
        s.static()
    with pytest.raises(ValueError, match="kink at u = 0.5"):
        si.Shell(rect(1, 1, 3, 2, 2).refine(knots=([.5, .5], [])), si.isotropic(E, NU, H))
    with pytest.raises(ValueError, match="degree 1"):
        si.Shell(si.Patch(np.zeros((2, 2, 3)), 1), si.isotropic(E, NU, H))
    with pytest.raises(ValueError, match="no normal"):
        si.Shell(si.Patch(np.zeros((3, 3, 3)), 2), si.isotropic(E, NU, H)).calc_K0()
    with pytest.raises(ValueError, match="normal to the surface"):
        si.Shell(rect(1, 1, 2, 1, 1), lam_section(direction=(0, 0, 1)))
    with pytest.raises(ValueError, match="right angle"):
        si.Shell(curved(), si.isotropic(E, NU, H)).symmetry("u0")
    with pytest.raises(ValueError, match="not positive definite"):
        si.Section(np.eye(3), 2 * np.eye(3), np.eye(3))
    with pytest.raises(ValueError, match="nu = 0.7"):
        si.isotropic(E, .7, H)

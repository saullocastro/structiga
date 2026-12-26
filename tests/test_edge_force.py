"""Forces and moments per length through a joint: closed solution of a divided plate, equilibrium, derivatives."""
import numpy as np
import pytest
from shapes import flat, si

E, NU, H, A, B, C = 70e9, .3, .01, 1., .8, .3
D = E * H**3 / 12 / (1 - NU**2)


def plate(n, p=3, move=lambda X: X, alpha=1e3, load="sine", blade=False, coupling="penalty"):
    """Supported plate A x B divided at y = C, meshes that do not fit; the pressure is sin sin, or a uniform one."""
    parts = [flat((0, 0, 0), (A, 0, 0), (0, C, 0), p, n, max(1, n // 2)), flat((0, C, 0), (A, 0, 0), (0, B - C, 0), p, n + 1, n)] + ([flat((0, C, 0), (A, 0, 0), (0, 0, .1), p, n, 2)] if blade else [])
    parts = [si.Patch(move(q.P), (q.p, q.q), (q.U, q.V)) for q in parts]
    t = si.Structure([si.Shell(q, si.isotropic(E, NU, H)) for q in parts], penalty=alpha, coupling=coupling)
    for s, side in zip(t.shells, ("v0", "v1")):
        for e in ("u0", "u1", side):
            s.fix(e, "z")
        s.fix("u0", "x")
        if load == "sine":
            uv, w = s.points[:2]
            R, P = s.patch.functions(uv), s.patch.P.reshape(-1, 3)
            X, J = R[0] @ P, np.linalg.norm(np.cross(R[1] @ P, R[2] @ P), axis=1)
            f = np.zeros((s.patch.n, 3))
            f[:, 2] = R[0].T @ (w * J * np.sin(np.pi * X[:, 0] / A) * np.sin(np.pi * X[:, 1] / B))
            s.add_load_vector(f.ravel())
        else:
            s.add_pressure(1.)
    t.shells[0].fix("v0", "y")
    if blade:
        t.shells[2].fix("u0", "xy"), t.shells[2].fix("u1", "y"), t.shells[2].add_edge_force("v1", (0, 0, 2.))
    return t


@pytest.mark.parametrize("coupling", ["penalty", "nitsche"])
def test_closed_solution(coupling):
    """w = W sin(a x) sin(b y): Kirchhoff's force -D (w_yyy + (2 - nu) w_xxy) and the moment D (w_yy + nu w_xx) at the joint; the order of both."""
    a, b = np.pi / A, np.pi / B
    W = 1 / D / (a * a + b * b)**2
    V, M = D * W * np.cos(b * C) * (b**3 + (2 - NU) * a * a * b), D * W * np.sin(b * C) * (b * b + NU * a * a)
    x, e = np.array([.2, .37, .5, .7]), []
    for n in (12, 24):
        t = plate(n, coupling=coupling)
        r = t.static()
        F = np.array([[r.edge_force(k, v, (0, 0, 1), i) for v in x] for i, k in enumerate(("v1", "v0"))])
        j = t.joint_results(r.d)
        y = (j["x"][:, 0] > .15) & (j["x"][:, 0] < .85)
        m = np.abs(j["moment"][y]) / np.sin(a * j["x"][y, 0])
        near = np.array([t.shells[0].resultants(t.split(r.d)[0], [[v, 1.]], linear=True)[1][0, 1] for v in x])
        e.append([np.abs(np.abs(F) / np.sin(a * x) / V - 1).max(), np.abs(m / M - 1).max(), np.abs(np.abs(near) / np.sin(a * x) / M - 1).max(), np.abs(F.sum(0)).max() / V])
    e = np.array(e)
    print(e)
    assert e[1, 0] < 2e-3 and e[1, 1] < 5e-3 and e[1, 2] < 1e-3 and e[1, 3] < 2e-3 and np.all(e[1] < e[0] / 3)


def test_equilibrium():
    """A blade that hangs at its foot: the force through the joint is the load on it, to rounding, on a coarse mesh; the opening of the joint gives the same resultant."""
    t = plate(4, blade=True)
    r = t.static()
    g, w = np.polynomial.legendre.leggauss(6)
    k = np.linspace(0, 1, 5)
    s, w = (k[:-1, None] + .125 * (g + 1)).ravel(), np.tile(.125 * w, 4)
    assert np.isclose(sum(a * r.edge_force("v0", b, (0, 0, 1), 2) for a, b in zip(w, s)), -2 * A, rtol=1e-7)
    j = t.joint_results(r.d)
    i = [n for n, x in enumerate(t.joints) if 2 in x.patches][0]
    q = [m for m in np.unique(j["side"][j["joint"] == i]) if t.joints[i].patches[int(m)] == 2]
    c = (j["joint"] == i) & (j["side"] == q[0])
    assert np.isclose(abs(np.sum(j["force"][c, 2] * j["length"][c])), 2 * A, rtol=1e-7)


@pytest.mark.parametrize("coupling", ["penalty", "nitsche"])
@pytest.mark.parametrize("blade", [False, True])
def test_gradient(blade, coupling):
    move = lambda e: lambda X: X + e * np.stack([.3 * X[..., 0] + .2 * X[..., 0] * X[..., 1], .5 * X[..., 1], .4 * X[..., 2]], -1)
    i, edge = (2, "v0") if blade else (1, "v0")
    f = lambda e: plate(5, move=move(e), load="uniform", blade=blade, coupling=coupling).static()
    r = f(0.)
    g = r.edge_force(edge, .4, (0, .1, 1), i, gradient=True)
    exact = sum(np.sum(a.P * (move(1.)(s.patch.P) - s.patch.P)) for a, s in zip(g.shells, r.shell.shells))
    e = [abs((f(h).edge_force(edge, .4, (0, .1, 1), i) - f(-h).edge_force(edge, .4, (0, .1, 1), i)) / 2 / h / exact - 1) for h in (1e-2, 1e-3)]
    print(exact, e)
    assert e[1] < 1e-5 and (e[1] < e[0] / 30 or e[1] < 1e-7)


def test_refusals():
    r = plate(4).static()
    with pytest.raises(ValueError, match="v7"):
        r.edge_force("v7", .5, (0, 0, 1))
    with pytest.raises(ValueError, match="t = 2"):
        r.edge_force("v1", 2., (0, 0, 1))

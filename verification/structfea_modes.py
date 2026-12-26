"""Why higher modes of structiga and of the finite elements of structfea (Quad4) differed by about 1 %: python verification/structfea_modes.py cylinder | support | panel | column [length]

cylinder: frequencies of the pinched cylinder of trimmed_reference.py with and without the support at one point. Without it both programs agree; with it the second frequency falls with every mesh, in both.
support: the same with structiga, divided at the point again and again: the compliance grows by the same step each time, (3 - nu)(1 + nu) ln 2 / (2 pi E h), from Kelvin's solution for a force in an endless plate. There is no limit.
panel: load factors of the panel of trimmed_reference.py. The geometric stiffness of Quad4 contains only the displacement normal to each element. Exchanged in both programs: structiga with the normal displacement only, Quad4 with all three.
column: a T-shaped cantilever that buckles in the plane of its web, against Euler's formula. Without the displacements in the web its force does not count: the load is too large by the factor A / A_flange = 1.6.
structfea must be importable, e.g. by PYTHONPATH."""
import sys

import numpy as np
import scipy.sparse as sp
import trimmed_reference as tr
from scipy.sparse.linalg import eigsh, splu
from trimmed_reference import cs, near, si


def on(f):
    return lambda e: all(f(*e.point_at(t)) for t in (0., .5, 1.))


def loads(K, G, k=3):
    """Lowest positive load factors."""
    lu = splu(K.tocsc())
    v = eigsh(-G.tocsc(), 2 * k, K.tocsc(), which="LA", Minv=sp.linalg.LinearOperator(K.shape, lu.solve))[0]
    return np.sort(1 / v[v > 0])[:k]


def geometric(B, w, X, h, u, part, E=cs.E, nu=cs.NU):
    """Sum of w N_ab B_a B_b for flat isotropic shells: B: derivatives of the functions along both parameters at the points, w: areas, X, u: places and displacements of the functions, part: "all", "normal" or "inside" displacements."""
    a = [b @ X for b in B]
    n = np.cross(*a)
    n /= np.linalg.norm(n, axis=1)[:, None]
    t = a[0] / np.linalg.norm(a[0], axis=1)[:, None]
    axes = t, np.cross(n, t)
    J = np.linalg.inv(np.array([[np.sum(x * q, 1) for q in axes] for x in a]).transpose(2, 0, 1))
    G = [sp.diags(J[:, k, 0]) @ B[0] + sp.diags(J[:, k, 1]) @ B[1] for k in (0, 1)]
    g = np.array([[np.sum((b @ u) * q, 1) for q in axes] for b in G])
    e = (g + g.transpose(1, 0, 2)) / 2
    N = E * h / (1 - nu**2) * np.array([[e[0, 0] + nu * e[1, 1], (1 - nu) * e[0, 1]], [(1 - nu) * e[0, 1], e[1, 1] + nu * e[0, 0]]])
    m, r = len(X), []
    for i in range(3):
        for j in range(3):
            P = {"all": float(i == j), "normal": n[:, i] * n[:, j], "inside": (i == j) - n[:, i] * n[:, j]}[part]
            Q = sum(G[p].T @ sp.diags(w * N[p, q] * P) @ G[q] for p in (0, 1) for q in (0, 1)).tocoo()
            r.append(sp.coo_matrix((Q.data, (3 * Q.row + i, 3 * Q.col + j)), shape=(3 * m, 3 * m)).tocsr())
    return sum(r)


def of_shells(s, d, h, part, **k):
    """Geometric stiffness of a structure of flat shells, without its shear variables."""
    r = []
    for x, a, b, t in zip(s.shells, s._first[:-1], s._first[1:], h):
        (uv, w), X = x.points[:2], x.patch.P.reshape(-1, 3)
        B = x.patch.functions(uv)[1:3]
        r.append(geometric(B, w * np.linalg.norm(np.cross(B[0] @ X, B[1] @ X), axis=1), X, t, d[3 * a:3 * b].reshape(-1, 3), part, **k))
    m = 3 * int(s._first[-1])
    return sp.block_diag(r + [sp.csr_matrix((s.n - m, s.n - m))] * (s.n > m)).tocsr()


def inside(cells, X, h, u, n, **k):
    """What the geometric stiffness of Quad4 leaves out, with 2 x 2 points and six unknowns per node."""
    r, row = 0, np.repeat(np.arange(len(cells)), 4)
    for x in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
        for y in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
            B = [sp.csr_matrix((np.tile(d, len(cells)), (row, cells.ravel())), shape=(len(cells), len(X))) for d in (np.array([y - 1, 1 - y, 1 + y, -1 - y]) / 4, np.array([x - 1, -1 - x, 1 + x, 1 - x]) / 4)]
            r = r + geometric(B, np.linalg.norm(np.cross(B[0] @ X, B[1] @ X), axis=1), X, h, u.reshape(-1, 6)[:, :3], "inside", **k)
    r = r.tocoo()
    return sp.coo_matrix((r.data, (r.row // 3 * 6 + r.row % 3, r.col // 3 * 6 + r.col % 3)), shape=(n, n)).tocsr()


def walls(held=True, size=.05, degree=3):
    shape, h = cs.cylinder()
    s = si.Structure.from_shape(shape, {k: si.isotropic(cs.E, cs.NU, x, cs.RHO) for k, x in h.items()}, size=size, degree=degree)
    for y in (0, .6):
        s.fix(on(lambda a, b, c: near(b, y)), "xz")
    if held:
        s.fix((0., 0., .3), "y")
    return s


def cylinder():
    low = lambda K, M: np.sqrt(np.abs(np.sort(eigsh(K.tocsc(), 5, M.tocsc(), sigma=-1e6)[0])))
    for held in (False, True):
        print("with the support at a point" if held else "free to move along the axis")
        for size, p in ((.05, 3), (.03, 4)):
            s = walls(held, size, p)
            Z = s.reduction[0]
            print(f"  iga {size} {p}: {s.n} unknowns, frequencies", low(Z.T @ s.calc_K0() @ Z, Z.T @ s.calc_M() @ Z).round(1))
        t = []
        for size in (.02, .014, .01):
            fe = tr.FE(*cs.cylinder(), size)
            tr._cylinder(fe.fix, fe.edge_force, None, fe)
            i = np.setdiff1d(np.arange(fe.n), np.concatenate(fe.held if held else fe.held[:-1]))
            t.append((1 / len(fe.cells), low(fe.K[i][:, i], fe.M[i][:, i])))
            print(f"  fe {size}: {fe.n} unknowns, frequencies", t[-1][1].round(1))
        (a, x), (b, y) = t[-2:]
        print("  extrapolated:", ((a * y - b * x) / (a - b)).round(1))


def support():
    s, last = walls(), None
    s.add_point_force((0., 0., -.3), (0, 1., 0)), s.add_point_force((0., .6, -.3), (0, -1., 0))
    for level in range(6):
        c = s.static().compliance
        step = "" if last is None else f", step / theory {(c - last) / (2 * (3 - cs.NU) * (1 + cs.NU) * np.log(2) / (2 * np.pi * cs.E * .003)):.4f}"
        print(f"divided {level} times: {s.n} unknowns, second frequency {s.frequencies(2).values[1]:.1f}, compliance of two forces {c:.5g}{step}", flush=True)
        last = c
        for p in ((0., 0., .3), (0., 0., -.3), (0., .6, -.3)):
            s = s.refined(p, .01)


def panel():
    shape, h = cs.panel()
    h = {k: float(si.cad.value(shape.model, x)) for k, x in h.items()}
    for theory in ("shear", "thin"):
        for size, p in ((.04, 3), (.02, 4)):
            s = si.Structure.from_shape(shape, {k: si.isotropic(cs.E, cs.NU, x, cs.RHO) for k, x in h.items()}, size=size, degree=p, theory=theory)
            s.clamp(on(lambda x, y, z: near(x, 0))), s.fix(on(lambda x, y, z: near(x, .6)), "yz"), s.add_edge_force(on(lambda x, y, z: near(x, .6)), (-2e4, 0, 0))
            Z, t, d = s.reduction[0], [next(h[k] for k in h if k in f.tags) for f in s.faces], s.static().d
            K = Z.T @ s.calc_K0() @ Z
            r = [loads(K, Z.T @ of_shells(s, d, t, part) @ Z).round(4) for part in ("all", "normal")]
            print(f"iga {theory} {size} {p}: {s.n} unknowns, load factors {s.buckling(3).values.round(4)}, by this script {r[0]}, with the normal displacement only {r[1]}", flush=True)
    t = []
    for size in (.016, .008, .0055):
        fe = tr.FE(shape, h, size)
        tr._panel(fe.fix, fe.edge_force, None, fe)
        u, a, i = fe.solve(), fe.buckling(3), np.ix_(fe.free, fe.free)
        G = fe.matrix("KG") + inside(fe.cells, fe.X, np.array([p.h for _, p in fe.el]), u, fe.n)
        t.append((1 / len(fe.cells), np.array([a, loads(fe.Kr, G.tocsr()[i])])))
        print(f"fe {size}: {fe.n} unknowns, load factors {a.round(4)}, with all displacements {t[-1][1][1].round(4)}", flush=True)
    for (a, x), (b, y) in zip(t[:-1], t[1:]):
        print("extrapolated:", *((a * y - b * x) / (a - b)).round(4))


def tee(L, n=1, b=.1, t=.004, H=.06, w=.004, E=70e9):
    """Cantilever with a flange b x t and a web H x w that cannot move sideways, under a uniform stress with the resultant 1; and Euler's load."""
    s = si.Structure([si.Shell(si.Patch(1, 1, [0, 0, 1, 1], [0, 0, 1, 1], P).refine((3, 3), (8 * n, 2 * n)), si.isotropic(E, 0., h)) for P, h in (
        ([[[0, -b / 2, 0], [0, b / 2, 0]], [[L, -b / 2, 0], [L, b / 2, 0]]], t), ([[[0, 0, 0], [0, 0, H]], [[L, 0, 0], [L, 0, H]]], w))], penalty=1e4)
    A = b * t + H * w
    c = H * w * H / 2 / A
    s.shells[1].fix(np.arange(s.shells[1].patch.n), "y")
    for x, h in zip(s.shells, (t, w)):
        x.clamp("u0", "exact"), x.add_edge_force("u1", (-h / A, 0, 0))
    return s, np.pi**2 * E * (b * t**3 / 12 + b * t * c * c + w * H**3 / 12 + w * H * (H / 2 - c)**2) / 4 / L**2


def column(L=4.8, b=.1, t=.004, H=.06, w=.004):
    import structfea_reference as sr
    sr.NU = 0.
    for n in (1, 2):
        s, P = tee(L, n)
        Z, d = s.reduction[0], s.static().d
        r = [loads(Z.T @ s.calc_K0() @ Z, Z.T @ of_shells(s, d, (t, w), part, nu=0.) @ Z, 2)[0] / P for part in ("all", "normal")]
        print(f"iga {s.n} unknowns: load / Euler's {s.buckling(1).values[0] / P:.5f}, by this script {r[0]:.5f}, with the normal displacement only {r[1]:.5f}")
    r, A = [], b * t + H * w
    for n in (1, 2, 4):
        m = sr.FE([((0, y, 0), (L, 0, 0), (0, b / 2, 0), 24 * n, n, t) for y in (-b / 2, 0)] + [((0, 0, 0), (L, 0, 0), (0, 0, H), 24 * n, 2 * n, w)])
        x, y, z = m.X.T
        f, u, end = np.zeros(m.n), np.zeros(m.n), np.abs(x - L) < 1e-9
        for along, other, h, width in ((y, z, t, b), (z, y, w, H)):
            i = np.flatnonzero(end & (np.abs(other) < 1e-9))
            f[6 * i] -= h * width / A / (2 * n) * np.where((along[i] == along[i].min()) | (along[i] == along[i].max()), .5, 1)
        i = np.setdiff1d(np.arange(m.n), np.r_[(6 * np.flatnonzero(x < 1e-9)[:, None] + np.arange(6)).ravel(), 6 * np.flatnonzero(np.abs(y) < 1e-9) + 1])
        K = m.K[i][:, i]
        u[i] = splu(K).solve(f[i])
        G, cells = m.update(u, False)[1], np.array([[getattr(e, f"n{k}") for k in (1, 2, 3, 4)] for e, _ in m.el])
        G = G, G + inside(cells, m.X, np.array([p.h for _, p in m.el]), u, m.n, nu=0.)
        r.append(np.array([loads(K, g.tocsr()[i][:, i], 2)[0] / P for g in G]))
        print(f"fe {m.n} unknowns: load / Euler's {r[-1][0]:.5f}, with all displacements {r[-1][1]:.5f}")
    print("extrapolated:", ((4 * r[-1] - r[-2]) / 3).round(5), "A / A_flange:", A / b / t)


if __name__ == "__main__":
    globals()[sys.argv[1]](*map(float, sys.argv[2:]))

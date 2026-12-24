"""Reference values of flat shell elements (Quad4 of structfea) for the folded plates and the stiffened panel of tests/test_structure_linear.py and
tests/test_structure_nonlinear.py: python verification/structfea_reference.py fold | buckling [n] | post

structfea must be importable, e.g. by PYTHONPATH. The meshes have 24 x 24 elements (fold), 20 n x 18 n (buckling, n = 2, 3 or 4) and 40 x 36 (post) for the skin."""
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh, splu
from structfea import DOF, DOUBLE, INT, Quad4, Quad4Data, Quad4Probe
from structfea.shellprop_utils import isotropic_plate

E, NU, RHO = 70e9, .3, 2700.


class FE:
    """Flat strips (corner, side a, side b, elements along a, elements along b, thickness) that share the nodes where they meet; six unknowns per node."""

    def __init__(self, strips):
        X, el, n = [], [], 0
        for O, a, b, na, nb, h in strips:
            O, a, b = (np.array(x, float) for x in (O, a, b))
            X.append((O + a * np.arange(na + 1)[:, None, None] / na + b * np.arange(nb + 1)[None, :, None] / nb).reshape(-1, 3))
            el += [([n + i * (nb + 1) + j, n + (i + 1) * (nb + 1) + j, n + (i + 1) * (nb + 1) + j + 1, n + i * (nb + 1) + j + 1], a / np.linalg.norm(a), h) for i in range(na) for j in range(nb)]
            n += len(X[-1])
        X = np.concatenate(X)
        L = np.ptp(X, 0).max()
        u, same = np.unique(np.round(X / L, 8), axis=0, return_inverse=True)
        same = same.ravel()
        self.X, self.n = u * L, DOF * len(u)
        self.x, data, self.probe, self.el, props = self.X.ravel().copy(), Quad4Data(), Quad4Probe(), [], {}
        size = {k: getattr(data, k + "_SPARSE_SIZE") for k in ("KC0", "M", "KG", "KCNL")}
        self.r = {k: (np.zeros(s * len(el), INT), np.zeros(s * len(el), INT), np.zeros(s * len(el), DOUBLE)) for k, s in size.items()}
        for m, (q, t, h) in enumerate(el):
            e, p = Quad4(self.probe), props.setdefault(h, isotropic_plate(thickness=h, E=E, nu=NU, rho=RHO))
            for k in range(4):
                setattr(e, f"n{k + 1}", int(same[q[k]]))
                setattr(e, f"c{k + 1}", DOF * int(same[q[k]]))
            for k, s in size.items():
                setattr(e, "init_k_" + k, m * s)
            e.update_rotation_matrix(self.x, *map(float, t))
            e.update_probe_xe(self.x)
            e.update_KC0(*self.r["KC0"], p)
            e.update_M(*self.r["M"], p, mtype=0)
            self.el.append((e, p))
        self.K, self.M = self.matrix("KC0"), self.matrix("M")

    def matrix(self, k):
        r, c, v = self.r[k]
        return coo_matrix((v, (r, c)), shape=(self.n, self.n)).tocsc()

    def update(self, u, nonlinear=True):
        self.r["KG"][2][:] = self.r["KCNL"][2][:] = 0
        f = np.zeros(self.n)
        for e, p in self.el:
            e.update_probe_xe(self.x)
            e.update_probe_ue(u)
            e.update_KG(*self.r["KG"], p)
            if nonlinear:
                e.update_KCNL(*self.r["KCNL"], p)
                e.update_fint(f, p, nonlinear=1)
        return f, self.matrix("KG"), self.matrix("KCNL")

    def nodes(self, f):
        return np.flatnonzero(f(*self.X.T))


def fold():
    a, h = .6, .01
    for angle in (0, 30, 60, 90):
        b = np.radians(angle)
        m = FE([((0, 0, 0), (a, 0, 0), (0, a / 2, 0), 24, 12, h), ((0, a / 2, 0), (a, 0, 0), (0, a / 2 * np.cos(b), a / 2 * np.sin(b)), 24, 12, h)])
        free = np.setdiff1d(np.arange(m.n), DOF * m.nodes(lambda x, y, z: x < 1e-9)[:, None] + np.arange(6))
        w = np.sqrt(np.sort(eigsh(m.K[free][:, free], 5, m.M[free][:, free], sigma=-1.)[0]))
        print(f"fold {angle:3d} degrees, omega a^2 sqrt(12 rho / E) / h:", (w * a * a * np.sqrt(12 * RHO / E) / h).round(3))


def panel(n, end):
    """Model, free unknowns and prescribed values: skin 0.5 x 0.45 x 0.002 held in z at its edges, three blades 0.03 x 0.003, shortened by `end`."""
    a, b, y = .5, .45, (.075, .225, .375)
    m = FE([((0, p, 0), (a, 0, 0), (0, q - p, 0), 20 * n, round((q - p) / b * 18 * n), .002) for p, q in zip((0,) + y, y + (b,))] + [((0, p, 0), (a, 0, 0), (0, 0, .03), 20 * n, n + n // 2, .003) for p in y])
    x, y, z = m.X.T
    ends, skin, u = (x < 1e-9) | (x > a - 1e-9), abs(z) < 1e-9, np.zeros(m.n)
    u[DOF * np.flatnonzero(x > a - 1e-9)] = end
    held = [DOF * np.flatnonzero(ends), DOF * np.flatnonzero(skin & (ends | (y < 1e-9) | (y > b - 1e-9))) + 2, DOF * np.flatnonzero(skin & ends & (y < 1e-9)) + 1]
    return m, np.setdiff1d(np.arange(m.n), np.concatenate(held)), u, DOF * np.flatnonzero(x > a - 1e-9)


def buckling(n=4):
    m, free, u0, edge = panel(n, -1e-5)
    u, K = u0.copy(), m.K[free][:, free]
    u[free] = splu(K).solve(-(m.K @ u0)[free])
    v = eigsh(-m.update(u, False)[1][free][:, free], 4, K, which="LA")[0]
    print(f"panel {20 * n} x {18 * n}, {m.n} unknowns, buckling loads:", (np.sort(1 / v) * (m.K @ u)[edge].sum()).round(0))


def post():
    m, free, end, edge = panel(2, -9e-4)
    f, u, last = np.zeros(m.n), np.zeros(m.n), np.zeros(m.n)
    mid = [m.nodes(lambda x, y, z: (abs(x - .25) < 1e-6) & (abs(y - s) < 1e-6) & (abs(z) < 1e-9))[0] for s in (.15, .3)]
    f[DOF * mid[0] + 2], f[DOF * mid[1] + 2] = 40, -40
    for t in np.arange(1, 11) / 10:
        last, u = u, 2 * u - last if t > .15 else u.copy()
        held = np.setdiff1d(np.arange(m.n), free)
        u[held] = t * end[held]
        for i in range(25):
            g, KG, KN = m.update(u)
            r = (t * f - g)[free]
            if i and np.linalg.norm(r) < 1e-6 * np.linalg.norm(g):
                break
            u = u.copy()
            u[free] += splu((m.K + KG + KN)[free][:, free].tocsc()).solve(r)
        print(f"post, shortening {t:.1f} x 0.9 mm: end force {g[edge].sum():.0f}, deflection {1e3 * u[DOF * mid[0] + 2]:.4f} mm")


if __name__ == "__main__":
    dict(fold=fold, buckling=buckling, post=post)[sys.argv[1]](*map(int, sys.argv[2:]))

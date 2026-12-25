"""Reference values of flat shell elements (Quad4 of structfea) for the folded plates and the stiffened panel of tests/test_structure_linear.py and
tests/test_structure_nonlinear.py, for the thick plates of tests/test_shear.py, and for inertia relief and loaded states in tests/test_thermal_relief.py: python verification/structfea_reference.py fold | buckling [n] | post | plate | relief | state | steered [n]

structfea must be importable, e.g. by PYTHONPATH. The meshes have 24 x 24 elements (fold), 20 n x 18 n (buckling, n = 2, 3 or 4) and 40 x 36 (post) for the skin."""
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh, splu
from structfea import DOF, DOUBLE, INT, Quad4, Quad4Data, Quad4Probe
from structfea.shellprop_utils import isotropic_plate, laminated_plate

E, NU, RHO = 70e9, .3, 2700.


class FE:
    """Flat strips (corner, side a, side b, elements along a, elements along b, thickness, section, or function that gives the section of an element from its centre) that share the nodes where they meet; six unknowns per node."""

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
            h = h(self.X[same[q]].mean(0)) if callable(h) else h
            e, p = Quad4(self.probe), props.setdefault(h, isotropic_plate(thickness=h, E=E, nu=NU, rho=RHO)) if isinstance(h, float) else h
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


def plate():
    """Square plates 1 x 1 on hard simple supports under sin(pi x) sin(pi y): deflection of the middle and lowest frequency."""
    face, core = (25.0, 1.0, .25, .5, .5, .2), (.04, .04, .25, .016, .06, .06)
    for name, h, plies in (("0/90/0", .25, ((0, 1 / 3, face), (90, 1 / 3, face), (0, 1 / 3, face))), ("0/90/0", .1, ((0, 1 / 3, face), (90, 1 / 3, face), (0, 1 / 3, face))),
                           ("sandwich", .25, ((0, .1, face), (0, .8, core), (0, .1, face))), ("sandwich", .1, ((0, .1, face), (0, .8, core), (0, .1, face)))):
        for n in (16, 32):
            p = laminated_plate(stack=[x[0] for x in plies], plyts=[x[1] * h for x in plies], laminaprops=[x[2] for x in plies], rhos=[1.0 if x[2] is face else .1 for x in plies])
            m = FE([((0, 0, 0), (1, 0, 0), (0, 1, 0), n, n, p)])
            x, y, _ = m.X.T
            ex, ey = (x < 1e-9) | (x > 1 - 1e-9), (y < 1e-9) | (y > 1 - 1e-9)
            held = [DOF * np.flatnonzero(ex | ey) + 2, DOF * np.flatnonzero(ex) + 1, DOF * np.flatnonzero(ey), DOF * np.flatnonzero(ex) + 3, DOF * np.flatnonzero(ey) + 4, DOF * np.arange(len(x)) + 5]
            free, f = np.setdiff1d(np.arange(m.n), np.concatenate(held)), np.zeros(m.n)
            f[2::DOF] = np.sin(np.pi * x) * np.sin(np.pi * y) / n**2
            u = np.zeros(m.n)
            u[free] = splu(m.K[free][:, free]).solve(f[free])
            print(f"plate {name}, h = {h}, {n} x {n}: A44, A55 = {p.A44:.5g}, {p.A55:.5g},"
                  f" w = {u[2::DOF].max():.5g}, omega = {np.sqrt(eigsh(m.K[free][:, free], 1, m.M[free][:, free], sigma=0.)[0][0]):.5g}")


def relief():
    """Free folded plate of 60 degrees, pushed at one end by a force per length (3, 1, 2) kN/m: work of loads and inertia forces, linear acceleration of the centre of mass."""
    from structfea.solver import apply_inertia_relief
    a, h, b = .6, .01, np.radians(60)
    for n in (12, 24, 48):
        m = FE([((0, 0, 0), (a, 0, 0), (0, a / 2, 0), n, n // 2, h), ((0, a / 2, 0), (a, 0, 0), (0, a / 2 * np.cos(b), a / 2 * np.sin(b)), n, n // 2, h)])
        x, y, z = m.X.T
        end = np.flatnonzero(x < 1e-9)
        end = end[np.argsort(y[end])]
        f, L, ref = np.zeros(m.n), a / n, np.zeros(m.n, bool)
        for k, q in enumerate((3e3, 1e3, 2e3)):
            f[DOF * end + k] = q * L
            f[DOF * end[[0, -1]] + k] = q * L / 2
        ref[DOF * int(np.argmin(x + y)) + np.arange(6)] = True
        u, acc, Phi = apply_inertia_relief(m.K, m.M, f, ref)[:3]
        t = Phi @ acc
        rigid = np.zeros((m.n, 3))
        for k in range(3):
            rigid[k::DOF, k] = 1
        print(f"relief {n} x {n}: work {(f - m.M @ t) @ u:.7g}, force / mass {(rigid.T @ f) / (rigid[:, 0] @ (m.M @ rigid[:, 0]))}, mean acceleration {(rigid.T @ (m.M @ t)) / (rigid[:, 0] @ (m.M @ rigid[:, 0]))}")


def state():
    """Square plate 0.6 x 0.6 x 0.01 with held edges that can rotate, under a constant force per area: deflection and first frequencies about the deformed state, omega a^2 sqrt(12 rho / E) / h."""
    a, h = .6, .01
    for n in (16, 32, 64):
        m = FE([((0, 0, 0), (a, 0, 0), (0, a, 0), n, n, h)])
        x, y, _ = m.X.T
        edge = np.flatnonzero((x < 1e-9) | (x > a - 1e-9) | (y < 1e-9) | (y > a - 1e-9))
        free, f, u = np.setdiff1d(np.arange(m.n), np.concatenate([DOF * edge, DOF * edge + 1, DOF * edge + 2])), np.zeros(m.n), np.zeros(m.n)          # drilling rotations stay free: held, they stiffen the modes with in-plane rotation by 1 %
        f[2::DOF] = 4e5 * (a / n)**2
        for t in (.25, .5, .75, 1.0):
            for i in range(25):
                g, KG, KN = m.update(u)
                r = (t * f - g)[free]
                if i and np.linalg.norm(r) < 1e-9 * np.linalg.norm(f):
                    break
                u = u.copy()
                u[free] += splu((m.K + KG + KN)[free][:, free].tocsc()).solve(r)
        w = np.sqrt(np.sort(eigsh((m.K + KG + KN)[free][:, free], 4, m.M[free][:, free], sigma=0.)[0]))
        print(f"state {n} x {n}: w / h = {u[2::DOF].max() / h:.6f}, omega:", (w * a * a * np.sqrt(12 * RHO / E) / h).round(4))


def steered(n=32):
    """Plate a x a, a = 0.254, with twelve plies [90 +- <0|75>]3s of 0.1272 mm and one property per element: buckling factor N a^2 / (E1 h^3) under uniform end shortening, on hard simple supports, the transverse edges free in the plane, for tests/test_varying.py;
    and the same plate with thicknesses of steered tows, h / cos(angle from the edge direction y), and its lowest frequency."""
    a, t, M = .254, 1.272e-4, (181e9, 10.27e9, .28, 7.17e9, 7.17e9, 7.17e9)
    for tows in (False, True):
        def section(X):
            f = 75 * abs(2 * X[1] / a - 1)
            signs = [1, -1] * 3 + [-1, 1] * 3
            return laminated_plate(stack=[90 + i * f for i in signs], plyts=[t / (np.cos(np.radians(f)) if tows else 1)] * 12, laminaprops=[M] * 12, rhos=[1600.0] * 12)
        m = FE([((0, 0, 0), (a, 0, 0), (0, a, 0), n, n, section)])
        x, y, _ = m.X.T
        ex, ey = (x < 1e-9) | (x > a - 1e-9), (y < 1e-9) | (y > a - 1e-9)
        edge, u = DOF * np.flatnonzero(x > a - 1e-9), np.zeros(m.n)
        u[edge] = -1e-6
        held = [DOF * np.flatnonzero(ex | ey) + 2, DOF * np.flatnonzero(ex) + 3, DOF * np.flatnonzero(ey) + 4, DOF * np.flatnonzero(ex), DOF * np.flatnonzero((x < 1e-9) & (y < 1e-9)) + 1, DOF * np.arange(len(x)) + 5]
        free = np.setdiff1d(np.arange(m.n), np.concatenate(held))
        K = m.K[free][:, free]
        u[free] = splu(K).solve(-(m.K @ u)[free])
        v = eigsh(-m.update(u, False)[1][free][:, free], 2, K, which="LA")[0]
        N = np.sort(1 / v)[0] * -(m.K @ u)[edge].sum() / a
        w = np.sqrt(eigsh(K, 1, m.M[free][:, free], sigma=0.)[0][0])
        print(f"steered {n} x {n}, tows {tows}: N a^2 / (E1 h^3) = {N * a * a / M[0] / (12 * t)**3:.5f}, omega = {w:.4f}", flush=True)


if __name__ == "__main__":
    dict(steered=steered, relief=relief, state=state, plate=plate, fold=fold, buckling=buckling, post=post)[sys.argv[1]](*map(int, sys.argv[2:]))

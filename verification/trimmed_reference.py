"""Trimmed shells against flat shell elements (Quad4 of structfea) on the structCAD mesh of the same shape: python verification/trimmed_reference.py perforated | cylinder | panel | wing

Prints displacements, frequencies and buckling loads of the isogeometric model for two meshes and of the finite elements for three, and the latter extrapolated from the first and from the last two meshes with an error in
proportion to h^2, where h^2 is the mean area of the elements. The difference of the two extrapolations shows what they are worth. structfea must be importable, e.g. by PYTHONPATH."""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, splu

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import cad_shapes as cs  # noqa: E402
import structiga as si  # noqa: E402

near = lambda a, b: abs(a - b) < 1e-7


class FE:
    """Quad4 on the mesh of a shape, with the thickness by the first tag that fits."""

    def __init__(self, shape, thickness, size):
        from structfea import DOF, DOUBLE, INT, Quad4, Quad4Data, Quad4Probe
        from structfea.shellprop_utils import isotropic_plate
        g = shape.mesh(size, element="quad")
        self.X, self.dof, self.n = g.nodes, DOF, DOF * len(g.nodes)
        x, data, probe, self.el, cells = self.X.ravel().copy(), Quad4Data(), Quad4Probe(), [], []
        prop = {t: isotropic_plate(thickness=float(getattr(h, "value", h)), E=cs.E, nu=cs.NU, rho=cs.RHO) for t, h in thickness.items()}
        for f in shape.faces:
            c = np.asarray(g.cells_of(f)["quad4"])
            cells += [(q, prop[next(t for t in thickness if t in f.tags)]) for q in c]
        self.cells = np.array([q for q, _ in cells])
        r = {k: (np.zeros(s * len(cells), INT), np.zeros(s * len(cells), INT), np.zeros(s * len(cells), DOUBLE)) for k, s in ((k, getattr(data, k + "_SPARSE_SIZE")) for k in ("KC0", "M", "KG"))}
        for i, (q, p) in enumerate(cells):
            e = Quad4(probe)
            for k in range(4):
                setattr(e, f"n{k + 1}", int(q[k])), setattr(e, f"c{k + 1}", DOF * int(q[k]))
            for k in r:
                setattr(e, "init_k_" + k, i * getattr(data, k + "_SPARSE_SIZE"))
            e.update_rotation_matrix(x)
            e.update_probe_xe(x)
            e.update_KC0(*r["KC0"], p)
            e.update_M(*r["M"], p, mtype=0)
            self.el.append((e, p))
        self.x, self.r = x, r
        self.K, self.M, self.f, self.held = self.matrix("KC0"), self.matrix("M"), np.zeros(self.n), []

    def matrix(self, k):
        r, c, v = self.r[k]
        return sp.coo_matrix((v, (r, c)), shape=(self.n, self.n)).tocsc()

    def at(self, rule):
        return np.flatnonzero(rule(*self.X.T))

    def fix(self, rule, which):
        self.held += [self.dof * self.at(rule) + k for k in which]

    def edge_force(self, rule, f):
        """Force per length on the element sides whose nodes satisfy the rule."""
        on = np.zeros(len(self.X), bool)
        on[self.at(rule)] = True
        s = np.sort(np.concatenate([self.cells[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
        s = np.unique(s[on[s].all(1)], axis=0)
        L = np.linalg.norm(self.X[s[:, 0]] - self.X[s[:, 1]], axis=1)
        for k in range(3):
            np.add.at(self.f, self.dof * s + k, (L * f[k] / 2)[:, None])

    def solve(self):
        self.free = np.setdiff1d(np.arange(self.n), np.concatenate(self.held))
        i, u = np.ix_(self.free, self.free), np.zeros(self.n)
        self.Kr = self.K[i]
        lu = splu(self.Kr)
        u[self.free] = lu.solve(self.f[self.free])
        self.u, self._lu = u, lu
        return u

    def frequencies(self, k=2):
        i = np.ix_(self.free, self.free)
        return np.sqrt(np.sort(eigsh(self.Kr, k, self.M[i], sigma=0., OPinv=sp.linalg.LinearOperator(self.Kr.shape, self._lu.solve))[0]))

    def buckling(self, k=2):
        for e, p in self.el:
            e.update_probe_xe(self.x), e.update_probe_ue(self.u), e.update_KG(*self.r["KG"], p)
        G = self.matrix("KG")[np.ix_(self.free, self.free)]
        v = eigsh(-G, 2 * k, self.Kr, which="LA", Minv=sp.linalg.LinearOperator(G.shape, self._lu.solve))[0]
        return np.sort(1 / v[v > 0])[:k]


def model(name, elements=None, size=None, degree=3, **kw):
    """The isogeometric model with its supports and loads, and the point whose displacement is compared: (shape, direction)."""
    shape, h = getattr(cs, name)(**kw)
    sec = {t: si.isotropic(cs.E, cs.NU, si.cad.value(shape.model, x), cs.RHO) for t, x in h.items()}
    s = si.Structure.from_shape(shape, sec, elements=elements, size=size, degree=degree)
    P, V = lambda e: e.midpoint, lambda f: (lambda e: all(f(*e.point_at(t)) for t in (0., .5, 1.)))
    SUPPORTS[name](lambda rule, which: s.clamp(V(rule)) if len(which) == 6 else s.fix(V(rule), "".join("xyz"[k] for k in which)), lambda rule, f: s.add_edge_force(V(rule), f), s, None)
    return s


def _perforated(fix, force, s, fe):
    for r in (lambda x, y, z: near(x, 0), lambda x, y, z: near(x, 1), lambda x, y, z: near(y, 0), lambda x, y, z: near(y, 1)):
        fix(r, (2,))
    force(lambda x, y, z: near(x, 1), (-1e4, 0, 0)), force(lambda x, y, z: near(x, 0), (1e4, 0, 0))
    if s:
        s.fix((0., 0., 0.), "xy"), s.fix((1., 0., 0.), "y")
    else:
        fe.fix(lambda x, y, z: near(x, 0) & near(y, 0), (0, 1)), fe.fix(lambda x, y, z: near(x, 1) & near(y, 0), (1,))


def _cylinder(fix, force, s, fe):
    for r in (lambda x, y, z: near(y, 0), lambda x, y, z: near(y, .6)):
        fix(r, (0, 2))
    for z in (-.3, .3):
        F = np.array((0, 0, -np.sign(z) * 1e3))
        if s:
            s.add_point_force((0., .3, z), F)
        else:
            fe.f[fe.dof * fe.at(lambda a, b, c: near(a, 0) & near(b, .3) & near(c, z))[0] + 2] = F[2]
    s.fix((0., 0., .3), "y") if s else fe.fix(lambda x, y, z: near(x, 0) & near(y, 0) & near(z, .3), (1,))


def _panel(fix, force, s, fe):
    fix(lambda x, y, z: near(x, 0), range(6))
    fix(lambda x, y, z: near(x, .6), (1, 2))
    force(lambda x, y, z: near(x, .6), (-2e4, 0, 0))


def _wing(fix, force, s, fe):
    fix(lambda x, y, z: near(y, 0), range(6))
    force(lambda x, y, z: near(y, 2), (0, 0, 300.))


SUPPORTS = dict(perforated=_perforated, cylinder=_cylinder, panel=_panel, wing=_wing)


def main(name):
    for i in dict(perforated=[(8, 3), (16, 4)], cylinder=[(.05, 3), (.03, 4)], panel=[(.04, 3), (.02, 4)], wing=[(.1, 3), (.05, 4)])[name]:
        t = time.time()
        s = model(name, **({"elements": i[0]} if name == "perforated" else {"size": i[0]}), degree=i[1])
        t, a = time.time(), time.time() - t
        r = s.static()
        print(f"iga {i}: {s.n} unknowns, model {a:.2f} s, static {time.time() - t:.2f} s; work {r.compliance:.6g}, frequencies {s.frequencies(2).values.round(3)}, load factors {s.buckling(2).values.round(4)}", flush=True)
    shape, h = getattr(cs, name)()
    table = []
    for size in dict(perforated=(.04, .02, .01), cylinder=(.02, .012, .008), panel=(.016, .008, .005), wing=(.04, .025, .018))[name]:
        t, fe = time.time(), FE(shape, h, size)
        SUPPORTS[name](fe.fix, fe.edge_force, None, fe)
        u = fe.solve()
        table.append((1 / len(fe.cells), fe.f @ u, *fe.frequencies(), *fe.buckling()))
        print(f"fe {size}: {fe.n} unknowns, {time.time() - t:.1f} s; work {fe.f @ u:.6g}, frequencies {np.round(table[-1][2:4], 3)}, load factors {np.round(table[-1][4:], 4)}", flush=True)
    for (a, *x), (b, *y) in zip(table[:-1], table[1:]):
        z = (a * np.array(y) - b * np.array(x)) / (a - b)
        print(f"extrapolated: work {z[0]:.6g}, frequencies {z[1:3].round(3)}, load factors {z[3:].round(4)}")


if __name__ == "__main__":
    main(sys.argv[1])

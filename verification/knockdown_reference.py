"""Limit loads of a cylinder with two windows and an imperfection of 0.3 thicknesses against Quad4 of structfea: python verification/knockdown_reference.py iga WINDOW | fe WINDOW SIGN SIZE ...

One eighth of the shell, see `eighth` and `buckles` in tests/cad_shapes.py. The path of the finite elements is followed with structsolve; the limit is the top of the parabola through its three highest states. structfea must be importable for `fe`."""
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trimmed_reference import FE, cs, near  # noqa: E402

T, LOAD = .003, cs.E * .003**2 / .3 / np.sqrt(3 * (1 - cs.NU**2))


def iga(r):
    import structiga as si
    for theory in ("thin", "shear"):
        for elements in ((20, 12), (28, 18)):
            t = time.time()
            s = cs.eighth(r, elements=elements, theory=theory)
            K = si.postbuckling.knockdown(s, cs.buckles, [.3 * T, -.3 * T])
            print(f"window {r}, {theory}, {elements}: linear {K.reference:.5f}, limits {K.load_factors.round(5)}, {time.time() - t:.0f} s", flush=True)


def fe(r, size, sign):
    from structsolve import Analysis
    shape = cs.eighth(r).shape

    def mesh(size, element):
        g = shape.mesh(size, element=element)
        X = np.array(g.nodes)
        n = X * [1, 0, 1] / np.hypot(X[:, 0], X[:, 2])[:, None]
        X += sign * .3 * T * cs.buckles(X)[:, None] * n
        for k, x in ((1, .3), (2, 0.), (0, 0.)):                # nodes on the planes of symmetry stay there
            X[np.abs(g.nodes[:, k] - x) < 1e-7, k] = x
        return SimpleNamespace(nodes=X, cells_of=g.cells_of)
    m = FE(SimpleNamespace(faces=shape.faces, mesh=mesh), {"wall": T}, size)
    m.fix(lambda x, y, z: near(y, 0), (0, 2))
    for rule, k in ((lambda x, y, z: near(y, .3), 1), (lambda x, y, z: near(z, 0), 2), (lambda x, y, z: near(x, 0), 0)):
        m.fix(rule, (k,) + tuple(3 + j for j in range(3) if j != k))
    m.edge_force(lambda x, y, z: near(y, 0), (0, LOAD, 0))
    from structfea import DOUBLE, INT, Quad4Data
    k = Quad4Data().KCNL_SPARSE_SIZE
    m.r["KCNL"] = tuple(np.zeros(k * len(m.el), t) for t in (INT, INT, DOUBLE))
    for i, (e, _) in enumerate(m.el):
        e.init_k_KCNL = i * k
    free = np.setdiff1d(np.arange(m.n), np.concatenate(m.held))
    i = np.ix_(free, free)

    def run(c, stiff):
        u, f = np.zeros(m.n), np.zeros(m.n)
        u[free] = c
        for key in ("KG", "KCNL"):
            m.r[key][2][:] = 0
        for e, p in m.el:
            e.update_probe_xe(m.x), e.update_probe_ue(u)
            if stiff:
                e.update_KG(*m.r["KG"], p), e.update_KCNL(*m.r["KCNL"], p)
            else:
                e.update_fint(f, p, nonlinear=1)
        return (m.K + m.matrix("KG") + m.matrix("KCNL"))[i].tocsr() if stiff else f[free]
    zero = 0 * m.K[i].tocsr()
    an = Analysis(lambda inc=1., silent=False: inc * m.f[free], lambda c, silent=False: run(c, False), lambda c=None, NLgeom=False, silent=False: run(np.zeros(len(free)) if c is None else c, True),
                  lambda c=None, NLgeom=False, silent=False: zero)
    an.NL_method, an.initialInc, an.maxInc, an.maxArcLength, an.final_load_factor, an.relTOL = "arc_length_crisfield", .06, .05, 1e30, None, 1e-7
    an.stop_criterion = lambda a: len(a.cs) > 2 and a.increments[-1] < a.increments[-2]
    t = time.time()
    an.static(NLgeom=True, silent=True)
    L, U = np.array(an.increments[-3:]), an.cs[-3:]
    s = np.r_[0, np.cumsum([np.linalg.norm(b - a) for a, b in zip(U, U[1:])])]
    p = np.polyfit(s, L, 2)
    print(f"window {r}, sign {sign:+d}, size {size}: {len(m.el)} elements, limit {np.polyval(p, -p[1] / 2 / p[0]):.5f}, highest state {max(L):.5f}, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    r = float(sys.argv[2])
    if sys.argv[1] == "iga":
        iga(r)
    else:
        for x in sys.argv[4:]:
            fe(r, float(x), int(sys.argv[3]))

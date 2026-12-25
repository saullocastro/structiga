"""Linear buckling of the cylinder with two windows of tests/cad_shapes.py in the eight classes of symmetry: python verification/symmetry_classes.py iga WINDOW THEORY NX NY | fe WINDOW SIZE ...

The state before buckling has all three planes of symmetry. A mode is symmetric (s) or antisymmetric (a) about each of the planes y, z, x, so one eighth with eight sets of supports for the modes gives those of the whole shell.
structfea (Quad4) must be importable for `fe`."""
import os
import sys
from itertools import product

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trimmed_reference import FE, cs, near  # noqa: E402

CLASSES, PLANES = ["".join(c) for c in product("sa", repeat=3)], ((1, .3), (2, 0.), (0, 0.))


def lowest(K, G):
    K = K + 1e-9 * sp.diags(K.diagonal())                       # the whole shell may move along its axis
    return 1 / eigsh(-G, 1, K, which="LA", return_eigenvectors=False)[0]


def iga(r, theory, elements):
    import structiga as si
    s = cs.eighth(r, elements=elements, theory=theory)
    G = s.calc_KG(s.static().d, False)
    for c in CLASSES:
        q = si.Structure.from_shape(s.shape, s.shells[0].section, elements=elements, theory=theory)
        q.fix(lambda e: near(e.midpoint[1], 0), "xz")
        for a, (k, x) in zip(c, PLANES):
            at = lambda e: near(e.midpoint[k], x)
            q.symmetry(at, "xyz"[k]) if a == "s" else q.fix(at, "xyz".replace("xyz"[k], ""))
        Z = q.reduction[0]
        yield c, lowest(sp.csc_matrix(Z.T @ q.calc_K0() @ Z), sp.csc_matrix(Z.T @ G @ Z))


def fe(r, size):
    def supports(c):
        m.held = []
        m.fix(lambda x, y, z: near(y, 0), (0, 2))
        for a, (k, x) in zip(c, PLANES):
            n = [j for j in range(3) if j != k]
            m.fix(lambda *X: near(X[k], x), [k] + [3 + j for j in n] if a == "s" else n + [3 + k])
        return np.setdiff1d(np.arange(m.n), np.concatenate(m.held))
    m = FE(cs.eighth(r).shape, {"wall": .003}, size)
    m.edge_force(lambda x, y, z: near(y, 0), (0, cs.E * .003**2 / .3 / np.sqrt(3 * (1 - cs.NU**2)), 0))
    supports("sss"), m.solve(), m.buckling(1)
    G = m.matrix("KG")
    for c in CLASSES:
        i = np.ix_(*[supports(c)] * 2)
        yield c, lowest(m.K[i], G[i])


if __name__ == "__main__":
    r = float(sys.argv[2])
    if sys.argv[1] == "iga":
        print(f"window {r}, {sys.argv[3]}, {sys.argv[4:]}:", *(f"{c} {v:.4f}" for c, v in iga(r, sys.argv[3], (int(sys.argv[4]), int(sys.argv[5])))), flush=True)
    else:
        for x in sys.argv[3:]:
            print(f"window {r}, size {x}:", *(f"{c} {v:.4f}" for c, v in fe(r, float(x))), flush=True)

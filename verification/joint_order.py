"""Three shells on a line: does the result depend on the order of the shells, and does the mean of all orders help?

With Nitsche's method one shell takes the forces of all others, the first one if all of them end at the line. This prints the error of the work of the loads, against 20 elements a side, with each of the three shells as the first,
and for the mean of the three energies, which does not depend on the order. Cases: T or Y; equal thicknesses (e), one half as thick (d), 20, 30 and 5 mm (s); equal meshes (=) or different ones (+).
Result: the orders differ by less than the error of the mesh, and the mean is as wrong as the worst order or worse. Worst is the softest shell as the first."""
import os
import sys
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from shapes import si  # noqa: E402

warnings.simplefilter("ignore")


def strips(case, n):
    ends = {"T": [(-1, 0), (1, 0), (0, -1)], "Y": [(-1, .3), (1, .2), (.2, -1)]}[case[0]]
    thick = {"e": (.02, .02, .02), "d": (.02, .02, .01), "s": (.02, .03, .005)}[case[1]]
    mesh = {"=": (n, n, n), "+": (n, n + 1, 2 * n)}[case[2]]
    r = []
    for (x, z), t, k in zip(ends, thick, mesh):
        s = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(x, 0, z), (x, 1., z)]], 1).refine(3, k), si.isotropic(70e9, .3, t, 2700))
        if x:
            s.fix("u1"), s.add_pressure(lambda X: 1e3 * (1 + X[:, 1]))
        else:
            s.clamp("u1")
        r.append(s)
    r[2].add_edge_force("v1", (300., 0, 0))
    return r


def solve(case, n):
    """Work of the loads with the shell 0, 1 and 2 as the first, and from the mean of the matrices."""
    out, K = [], 0
    for first in range(3):
        order = [first] + [i for i in range(3) if i != first]
        S = strips(case, n)
        t = si.Structure([S[i] for i in order])
        r = t.static()
        out.append(r.compliance)
        at = np.concatenate([np.arange(t.n)[t._places(order.index(i))] for i in range(3)])
        K, f = K + sp.csr_matrix(r.K)[at][:, at] / 3, r.f[at]
        if first == 0:
            Z = sp.csr_matrix(t.reduction[0])[at]
    return out + [f @ (Z @ spsolve(sp.csc_matrix(Z.T @ K @ Z), Z.T @ f))]


if __name__ == "__main__":
    for case in ("Te=", "Td=", "Ye+", "Ys+", "Ys="):
        ref = np.mean(solve(case, 20)[:3])
        for n in (2, 4, 8):
            print(case, n, "elements, errors:", *(f"{x / ref - 1:10.2e}" for x in solve(case, n)), flush=True)

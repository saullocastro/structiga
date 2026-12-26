"""Long simply supported tube under axial compression, buckling as a column: python verification/tube_column.py iga | fe. R = 1, t = 0.01, L = 50; loads divided by Euler's load, 0.99 is expected from the Fourier solution.

structfea (Quad4) must be importable for `fe`. Its geometric stiffness contains only the displacement along the normal of the element (von Karman strains, as its documentation says). In a tube that moves sideways as a whole
half of the work of the stress is done by the displacement in the surface, so the load comes out at twice the right value: 1.96 with 24 x 60 elements, 1.98 with 48 x 120."""
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, splu

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
R, T, L, E, NU = 1., .01, 50., 1., .3
EULER = np.pi**2 * E * R**2 * T / 2 / L**2                       # force per length of the circumference


def iga(elements, theory):
    """A quarter of half the length. The state before buckling has all symmetries, the mode is antisymmetric about the plane x = 0."""
    import shapes  # noqa: F401  sets the paths
    import structcad as sc
    import structiga as si
    w = sc.Model().arc(R, 0, np.pi / 2, (0, 0, 0), normal=(0, -1, 0), xdir=(1, 0, 0)).extrude((0, L / 2, 0)).tag("wall")
    at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-6)

    def model(mode):
        q = si.Structure.from_shape(w, si.isotropic(E, NU, T, 1.), elements=elements, theory=theory)
        q.fix(at(1, 0.), "xz"), q.symmetry(at(1, L / 2), "y"), q.symmetry(at(2, 0.), "z")
        q.fix(at(0, 0.), "yz") if mode else q.symmetry(at(0, 0.), "x")
        return q
    s, q = model(False), model(True)
    s.add_edge_force(at(1, 0.), (0, 1., 0))
    Z = q.reduction[0]
    K, G = (sp.csc_matrix(Z.T @ A @ Z) for A in (q.calc_K0(), s.calc_KG(s.static().d, False)))
    return 1 / eigsh(-G, 1, K, which="LA", return_eigenvectors=False)[0] / EULER


def fe(nc, nl):
    """The whole tube with nc x nl elements: load and number of waves around."""
    from structfea import DOF, DOUBLE, INT, Quad4, Quad4Data, Quad4Probe
    from structfea.shellprop_utils import isotropic_plate
    a = np.arange(nc) * 2 * np.pi / nc
    X = np.array([[R * np.cos(q), y, R * np.sin(q)] for y in np.linspace(0, L, nl + 1) for q in a])
    cells = [(i * nc + j, i * nc + (j + 1) % nc, (i + 1) * nc + (j + 1) % nc, (i + 1) * nc + j) for i in range(nl) for j in range(nc)]
    n, x, data, probe, prop = DOF * len(X), X.ravel().copy(), Quad4Data(), Quad4Probe(), isotropic_plate(thickness=T, E=E, nu=NU)
    size = {k: getattr(data, k + "_SPARSE_SIZE") for k in ("KC0", "KG")}
    m, el = {k: [np.zeros(s * len(cells), t) for t in (INT, INT, DOUBLE)] for k, s in size.items()}, []
    for i, q in enumerate(cells):
        e = Quad4(probe)
        for k in range(4):
            setattr(e, f"n{k + 1}", int(q[k])), setattr(e, f"c{k + 1}", DOF * int(q[k]))
        for k, s in size.items():
            setattr(e, "init_k_" + k, i * s)
        e.update_rotation_matrix(x), e.update_probe_xe(x), e.update_KC0(*m["KC0"], prop)
        el.append(e)
    ends = np.r_[:nc, nl * nc:len(X)]
    free = np.setdiff1d(np.arange(n), np.r_[DOF * ends, DOF * ends + 2, DOF * nc * (nl // 2) + 1])
    K, G = (lambda k: sp.coo_matrix((m[k][2], (m[k][0], m[k][1])), shape=(n, n)).tocsc()[np.ix_(free, free)] for k in ("KC0", "KG"))
    K, f, u = K("KC0"), np.zeros(n), np.zeros(n)
    f[DOF * ends + 1] = np.repeat((1, -1), nc) * 2 * np.pi * R / nc
    lu = splu(K)
    u[free] = lu.solve(f[free])
    for e in el:
        e.update_probe_xe(x), e.update_probe_ue(u), e.update_KG(*m["KG"], prop)
    G = G("KG")
    v, V = eigsh(-G, 1, K, which="LA", Minv=LinearOperator(G.shape, lu.solve))
    u[free] = V[:, 0]
    w = u.reshape(-1, DOF)[nl // 2 * nc:(nl // 2 + 1) * nc]
    return 1 / v[0] / EULER, int(np.argmax(np.abs(np.fft.rfft(w[:, 0] * np.cos(a) + w[:, 2] * np.sin(a)))))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "iga":
        for theory in ("thin", "shear"):
            print(theory, *(f"{iga(e, theory):.4f}" for e in ((8, 20), (12, 30))), flush=True)
    else:
        for c in ((24, 60), (48, 120)):
            print("{} x {} elements:".format(*c), "{:.4f}, waves around: {}".format(*fe(*c)), flush=True)

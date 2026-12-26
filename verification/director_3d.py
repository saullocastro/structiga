"""The director along the line of a T joint, against three dimensions:  python verification/director_3d.py

A skin (0 <= y <= 0.15) with a blade in its middle, held at the ends x = 0, a as in strips.py: u = U(y, z) cos kx, v = V sin kx, w = W sin kx solve the equations of the elastic solid exactly, and U, V, W are found on the section
by spectral elements graded to the re-entrant corners. Two treatments of the shear theory are compared: `held`, the shear strain along the line vanishes in every shell (structiga: each shell holds the director of the other by its
stiffness in its own plane), and `free`, the shells share the displacements and the rotation about the line only. Printed: the lowest frequency for m half waves, and the relative differences of both."""
import sys

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from numpy.polynomial import legendre as L

import strips as S

E, NU, RHO, A = S.E, S.NU, S.RHO, S.A


def gll(n):
    c = np.eye(n + 1)[n]
    x = np.r_[-1, np.sort(L.legroots(L.legder(c)).real), 1]
    w = 2 / (n * (n + 1) * L.legval(x, c)**2)
    V = L.legvander(x, n)
    D = np.array([L.legval(x, L.legder(e)) for e in np.eye(n + 1)]).T @ np.linalg.inv(V)
    return x, w, D


def solid(s, m, n=7, grade=2):
    """Lowest frequency, thicknesses s times those of strips.py."""
    k, h, t = m * np.pi / A, .002 * s, .003 * s
    x, w, D = gll(n)
    near = lambda c, d, far: np.r_[[c + d * f for f in np.r_[0, .15**np.arange(grade, 0, -1.) * 4, 4.]], far]
    y = np.unique(np.round(np.r_[0, .15, .0375, .1125, near(.075 + t / 2, t, .1), near(.075 - t / 2, -t, .05), .075, .075 + t / 2 * .8, .075 - t / 2 * .8], 12))
    z = np.unique(np.round(np.r_[-h / 2, 0, .8 * h / 2, near(h / 2, h, .02), .03], 12))
    cell = [(i, j) for i in range(len(y) - 1) for j in range(len(z) - 1) if z[j + 1] <= h / 2 + 1e-12 or (y[i] >= .075 - t / 2 - 1e-12 and y[i + 1] <= .075 + t / 2 + 1e-12)]
    ny = (len(y) - 1) * n + 1
    lam, mu = E * NU / (1 + NU) / (1 - 2 * NU), E / 2 / (1 + NU)
    C = np.zeros((6, 6))
    C[:3, :3], C[range(6), range(6)] = lam, [lam + 2 * mu] * 3 + [mu] * 3
    I, N = np.eye(n + 1), (n + 1)**2
    K, M, ids, pos = [], [], [], {}
    for i, j in cell:
        a, b = (y[i + 1] - y[i]) / 2, (z[j + 1] - z[j]) / 2
        Y, Z, R = np.kron(D, I) / a, np.kron(I, D) / b, np.eye(N)
        o = 0 * R
        B = np.array([np.hstack(r) for r in ([-k * R, o, o], [o, Y, o], [o, o, Z], [o, Z, Y], [Z, o, k * R], [Y, k * R, o])])
        q = np.kron(w, w) * a * b
        K.append(np.einsum("agi,ab,g,bgj->ij", B, C, q, B, optimize=True))
        M.append(RHO * np.tile(q, 3))
        g = ((i * n + np.arange(n + 1))[:, None] + ny * (j * n + np.arange(n + 1))).ravel()
        ids.append(g)
        for c, p in zip(g, np.stack([np.repeat(y[i] + a * (x + 1), n + 1), np.tile(z[j] + b * (x + 1), n + 1)], 1)):
            pos[c] = p
    used, inv = np.unique(np.concatenate(ids), return_inverse=True)
    X, nn = np.array([pos[c] for c in used]), len(used)
    dof = np.concatenate([inv.reshape(-1, N) + c * nn for c in range(3)], 1)
    K = sp.csc_matrix((np.concatenate([q.ravel() for q in K]), (np.repeat(dof, 3 * N, 1).ravel(), np.tile(dof, 3 * N).ravel())))
    M = np.bincount(dof.ravel(), np.concatenate(M))
    side = (X[:, 0] < 1e-12) | (X[:, 0] > .15 - 1e-12)
    fixed = np.r_[2 * nn + np.flatnonzero(side), nn + np.flatnonzero((X[:, 0] < 1e-12) & (np.abs(X[:, 1]) < 1e-12))]
    f = np.setdiff1d(np.arange(3 * nn), fixed)
    e = spl.eigsh(K[f][:, f], 1, sp.diags(M[f]).tocsc(), sigma=0, return_eigenvectors=False)
    return np.sqrt(e[0]) / 2 / np.pi, 3 * nn


def shells(s, m, free):
    old = S.CASES["blade"]
    S.CASES["blade"] = (old[0], [(a, b, h * s, q) for a, b, h, q in old[1]], old[2])
    try:
        K, _, M, *_ = S.ritz("blade", m, "shear", free_kink=free)
    finally:
        S.CASES["blade"] = old
    return np.sqrt(la.eigh(K, M, eigvals_only=True, subset_by_index=[0, 0])[0]) / 2 / np.pi


if __name__ == "__main__":
    for s in map(float, sys.argv[1:] or ("2", "1", ".5")):
        for m in (1, 4, 8):
            f, n = solid(s, m)
            g = solid(s, m, 5)[0]
            x, y = shells(s, m, False), shells(s, m, True)
            print(f"thickness x {s:g}  m = {m}  solid {f:10.4f} Hz ({n} unknowns, degree 5: {g / f - 1:8.1e})  held {x / f - 1:9.2e}  free {y / f - 1:9.2e}", flush=True)

"""Joints by Nitsche's method and by the penalty: a patch test with constant curvature, conditioning under refinement, a joint along an arc, and a joint with an arm, for degrees 2 to 4 and meshes that do not fit.

The arc: a cylindrical roof clamped at one end under a load, cut across its axis, against the roof in one piece on the same and on a fine mesh. The arm: a strip whose second half has its reference surface at the distance e from the middle
surface, the same body as the strip in one piece. python verification/joint_checks.py"""
import os
import sys

import numpy as np
import scipy.linalg as la

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from shapes import flat, roof, si  # noqa: E402

E, NU, H = 70e9, .3, .004
LAW = si.isotropic(E, NU, H, 2700.)
WAYS = "penalty", "nitsche"


def halves(p, n, way):
    return si.Structure([si.Shell(flat((x, 0, 0), (.5, 0, 0), (0, .7, 0), p, m, m + 1), LAW) for x, m in ((0., n), (.5, n + 1))], coupling=way)


def curvature(p, way):
    """Largest force out of balance at the free control points of a plate with constant curvatures and twist, relative to the largest force of one element."""
    s = halves(p, 3, way)
    P, d = np.concatenate([x.patch.P.reshape(-1, 3) for x in s.shells]), []
    for x in s.shells:                                          # the quadratic function by its control points: a least squares fit is exact
        u = np.stack(np.meshgrid(np.linspace(0, 1, 12) * x.patch.U[-1], np.linspace(0, 1, 12) * x.patch.V[-1]), -1).reshape(-1, 2)
        R, X = x.patch.functions(u)[0].toarray(), x.patch.evaluate(u)
        d.append(np.linalg.lstsq(R, 1e-3 * (X[:, 0]**2 - .6 * X[:, 1]**2 + .8 * X[:, 0] * X[:, 1]), rcond=None)[0])
    w = np.zeros((len(P), 3))
    w[:, 2] = np.concatenate(d)
    K = s.calc_K0()
    f, size = (K @ w.ravel()).reshape(-1, 3)[:, 2], (abs(K) @ abs(w.ravel())).max()
    inner = np.concatenate([np.pad(np.ones(np.array(x.patch.P.shape[:2]) - (2, 4), bool), ((2, 0), (2, 2)) if i == 0 else ((0, 2), (2, 2))).ravel() for i, x in enumerate(s.shells)])
    return np.abs(f[inner]).max() / size


def condition(p, n, way):
    """Condition number of the stiffness with a unit diagonal, clamped at one end."""
    s = halves(p, n, way) if way else si.Shell(flat((0, 0, 0), (1., 0, 0), (0, .7, 0), p, 2 * n + 1, n + 1), LAW)
    (s.shells[0] if way else s).clamp("u0")
    Z = s.reduction[0]
    K = (Z.T @ s.calc_K0() @ Z).toarray()
    e = la.eigvalsh(K / np.sqrt(np.outer(np.diag(K), np.diag(K))))
    return e[-1] / e[0]


def arc(p, n, way=None):
    """Compliance of the roof."""
    cut = .4
    if way:
        s = si.Structure([si.Shell(roof(.5, .6, cut, p, n, n), LAW), si.Shell(roof(.5, .6, 1. - cut, p, n + 1, n + 1, cut), LAW)], coupling=way)
        a, b = s.shells
    else:
        s = a = b = si.Shell(roof(.5, .6, 1., p, n, 2 * n), LAW)
    a.clamp("v0"), b.add_edge_force("v1", (0, 0, -100.))
    return s.static().compliance


def arm(p, n, way=None, e=.003):
    """Compliance of the strip, bent and pulled."""
    if way:
        q = [si.Shell(flat((x, 0, z), (.5, 0, 0), (0, .3, 0), p, m, m - 1), w) for x, z, m, w in ((0., 0., n, LAW), (.5, e, n + 1, si.isotropic(E, NU, H, 2700., offset=-e)))]
        s = si.Structure(q, joints="none", coupling=way, tol=10 * e)
        t = np.linspace(0, 1, 3)
        u = [np.unique(x.patch.V) for x in q]
        k = np.unique(np.concatenate(u))
        x, w = np.polynomial.legendre.leggauss(p + 1)
        t = np.concatenate([(a + b) / 2 + (b - a) / 2 * x for a, b in zip(k, k[1:])])
        w = np.concatenate([(b - a) / 2 * w for a, b in zip(k, k[1:])])
        o = np.ones(len(t))
        s.add_joint(si.Joint([0, 1], [np.c_[o * q[0].patch.U[-1], t], np.c_[0 * o, t]], [np.c_[0 * o, o]] * 2, w, arms=(0., -e)))
        a, b = q
    else:
        s = a = b = si.Shell(flat((0, 0, 0), (1., 0, 0), (0, .3, 0), p, 2 * n, n), LAW)
    a.clamp("u0"), b.add_edge_force("u1", (0, 0, -10.))
    return s.static().compliance


if __name__ == "__main__":
    print("curvature patch test, degrees 2 to 4:", {w: [f"{curvature(p, w):.0e}" for p in (2, 3, 4)] for w in WAYS})
    for p in (2, 3, 4):
        print(f"condition p={p}, 2/4/8 elements", {w or "one plate": [f"{condition(p, n, w):.1e}" for n in (2, 4, 8)] for w in (*WAYS, None)})
    for f, fine in ((arc, (5, 20)), (arm, (5, 16))):
        c = f(*fine)
        for p in (2, 3, 4):
            print(f"{f.__name__} p={p}, 4/8/16 elements", {w or "one piece": [f"{f(p, n, w) / c - 1:+.1e}" for n in (4, 8, 16)] for w in (*WAYS, None)})

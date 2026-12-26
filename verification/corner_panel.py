"""The panel with three blades of tests/test_structure_linear.py, whose blades end free at the supported edges of the skin: python verification/corner_panel.py structiga | shear | quad4 [n]

The corners at the ends of the blades are singular: with uniform meshes the error only halves with the elements, for every degree and penalty factor. Meshes graded towards the corners along all three directions (x, across the skin, up
the blade) remove that; grading along one or two of them is not enough. quad4 does the same with elements of structfea (on PYTHONPATH), so that both tools can be compared in the same theory."""
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "..", "python"), os.path.join(here, "..", "tests"), here]
from shapes import flat, si  # noqa: E402
from structiga.refinement import BucklingLoad, joint_error  # noqa: E402

E, NU = 70e9, .3
A, B, Y = .5, .45, np.array([1, 3, 5]) / 6


def panel(p=4, n=16, m=24, wide=2, ends=0, skin=0, blade=0, theory="thin", point=True):
    """n x m elements on the skin, `wide` up the blades; the first one is halved again and again towards the ends, the blades and the feet, as often as `ends`, `skin` and `blade` say.
    point: held along y at two corners, else along the whole side and pushed by a force and not shortened, for the estimates."""
    half = lambda h, k: h * .5**np.arange(1, k + 1)
    x = np.sort(np.r_[half(1 / n, ends), 1 - half(1 / n, ends)])
    y = np.r_[np.repeat(Y, p - 1), np.setdiff1d(np.arange(1, m), np.round(Y * m)) / m, (Y[:, None] + np.r_[half(1 / m, skin), -half(1 / m, skin)]).ravel()]
    P = [flat((0, 0, 0), (A, 0, 0), (0, B, 0), p, n, 1).refine(knots=(x, np.sort(y)))] + [flat((0, B * v, 0), (A, 0, 0), (0, 0, .03), p, n, wide).refine(knots=(x, np.sort(half(1 / wide, blade)))) for v in Y]
    t = si.Structure([si.Shell(q, si.isotropic(E, NU, h, 2700.), theory=theory) for q, h in zip(P, (.002, .003, .003, .003))])
    s = t.shells[0]
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "z")
    for q, h in zip(t.shells, (.002, .003, .003, .003)):
        q.fix("u0", "x"), q.fix("u1", "x", -1e-5) if point else q.add_edge_force("u1", (-1e3 * h, 0, 0))
    if point:
        s.fix(0, "y"), s.fix(s.patch.edge("u1")[0], "y")
    else:
        s.fix("v0", "y")
    return t


def load(t):
    """Lowest buckling load as a force, and the same without the error by the penalty of the joints."""
    b = t.buckling(1)
    r = b.prebuckling
    F = abs(sum((r.K @ r.d - r.f)[t._places(i)][3 * q.patch.edge("u1").ravel()].sum() for i, q in enumerate(t.shells)))
    return b.values[0] * F, (b.values[0] + joint_error(t, BucklingLoad(), b)) * F


def structiga(theory="thin"):
    grid = [dict(n=n, m=m, wide=w) for n, m, w in ((8, 12, 2), (16, 24, 2), (32, 48, 4))] + [dict(ends=k, skin=max(k - 1, 0), blade=max(k - 1, 0)) for k in (3, 5, 7, 9)]
    for g in grid if theory == "thin" else grid[1:-1]:
        t = panel(theory=theory, **g)
        print(f"{theory} {g}: {t.reduction[0].shape[1]} unknowns, load %.1f, without the penalty %.1f N" % load(t), flush=True)


def quad4(n=2):
    """Elements of 12.5 / n mm, and of 3.1 / n mm in the strips of 12.5 mm at the ends and beside the blades (7.5 mm up the blades)."""
    import structfea_reference as ref
    from scipy.sparse.linalg import LinearOperator, eigsh, splu
    X = [(0, .0125, 4 * n), (.0125, .4875, 38 * n), (.4875, .5, 4 * n)]
    cuts = sorted({0., B} | {round(B * v + s, 9) for v in Y for s in (-.0125, 0, .0125)})
    S = [((a, c, 0), (b - a, 0, 0), (0, d - c, 0), k, 4 * n if d - c < .013 else round((d - c) / .0125) * n, .002) for a, b, k in X for c, d in zip(cuts, cuts[1:])]
    S += [((a, B * v, z), (b - a, 0, 0), (0, 0, l), k, q * n, .003) for a, b, k in X for v in Y for z, l, q in ((0, .0075, 3), (.0075, .0225, 2))]
    m = ref.FE(S)
    x, y, z = m.X.T
    end, skin, u = x > A - 1e-9, np.abs(z) < 1e-9, np.zeros(m.n)
    ends = end | (x < 1e-9)
    u[6 * np.flatnonzero(end)] = -1e-5
    i = np.setdiff1d(np.arange(m.n), np.r_[6 * np.flatnonzero(ends), 6 * np.flatnonzero(skin & (ends | (y < 1e-9) | (y > B - 1e-9))) + 2, 6 * np.flatnonzero(skin & ends & (y < 1e-9)) + 1])
    K = m.K[i][:, i]
    lu = splu(K.tocsc())
    u[i] = lu.solve(-(m.K @ u)[i])
    v = eigsh(-m.update(u, False)[1][i][:, i], 1, K, which="LA", Minv=LinearOperator(K.shape, lu.solve))[0]
    print(f"Quad4, n = {n}: {len(i)} unknowns, load {abs((m.K @ u)[6 * np.flatnonzero(end)].sum()) / v[0]:.1f} N", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    si.threads(2)
    a = sys.argv[1]
    quad4(int(sys.argv[2])) if a == "quad4" else structiga("shear" if a == "shear" else "thin")

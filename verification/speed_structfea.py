"""Time for equal accuracy, structiga against the flat Quad4 elements of structfea: buckling of the shortened panel with three blades of tests/test_structure_linear.py.

    python verification/speed_structfea.py structiga | structfea [threads]        structfea must be importable for the second

Both work on the same geometry and supports. Quad4 has transverse shear and a drilling stiffness, structiga is the theory of thin shells, so the limits of both differ a little; each is compared with its own limit,
found from its three finest meshes. The times of structfea are given in parts: the loop over the elements is written in Python there, and in a program in C it would not be the largest part."""
import os
import sys
import time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "..", "python"), os.path.join(here, "..", "tests"), here]
import shapes  # noqa: E402, F401  finds structsolve on the development machine
import structiga as si  # noqa: E402


def limit(h, v):
    """Limit and order for h -> 0 from three values with a constant ratio of the element sizes, or the last value if they do not converge regularly."""
    a, b, c = v[-3:]
    q = (b - a) / (c - b) if c != b else np.inf
    return (c + (c - b) / (q - 1), np.log(q) / np.log(h[-2] / h[-1])) if 1 < q < 1e6 else (c, np.nan)


def report(name, rows):
    h, v = [r[0] for r in rows], np.array([r[3] for r in rows])
    end, order = limit(h, v)
    print(f"{name}: limit {end:.2f}, order {order:.1f}, {si.threads()} threads, load average {os.getloadavg()[0]:.0f}")
    for _, mesh, n, x, parts in rows:
        print(f"  {mesh:16s}{n:9d} unknowns  buckling load {x:10.2f}  error {abs(x / end - 1):8.1e}   " + "  ".join(f"{k} {t:.2f} s" for k, t in parts.items()))


def structiga():
    from test_structure_linear import panel
    rows = []
    for p, n, m, wide in ((4, 8, 12, 2), (4, 16, 24, 2), (4, 32, 48, 4), (4, 64, 96, 8), (4, 128, 192, 16)):
        t = [time.perf_counter()]
        s = panel(p, n, m, wide=wide)
        s.reduction
        t.append(time.perf_counter())
        b = s.buckling(4)
        t.append(time.perf_counter())
        r = b.prebuckling
        force = sum((r.K @ r.d - r.f)[s._places(i)][3 * q.patch.edge("u1").ravel()].sum() for i, q in enumerate(s.shells))
        rows.append((1 / n, f"degree {p}, {n} x {m}", s.reduction[0].shape[1], abs(b.values[0] * force), dict(model=t[1] - t[0], analysis=t[2] - t[1])))
    report("structiga", rows)


def structfea():
    import structfea_reference as ref
    from scipy.sparse.linalg import splu
    from structiga.eigen import buckling
    from structiga.sparse import Factor
    from structsolve import lb
    rows = []
    for n in (1, 2, 4, 8):
        t = [time.perf_counter()]
        m, free, u0, edge = ref.panel(n, -1e-5)
        K = m.K[free][:, free].tocsr()
        t.append(time.perf_counter())
        f = Factor(K, pivoting=False)
        u = u0.copy()
        u[free] = f.solve(-(m.K @ u0)[free])
        t.append(time.perf_counter())
        G = m.update(u, False)[1][free][:, free].tocsr()
        t.append(time.perf_counter())
        lam = buckling(K, G, 7, f)[0]
        t.append(time.perf_counter())
        parts = {"elements (Python loop)": t[1] - t[0] + t[3] - t[2], "solution with the solver of structiga": t[2] - t[1] + t[4] - t[3]}
        if n <= 4:
            t0 = time.perf_counter()
            splu(K.tocsc()).solve(K @ u[free])
            lb(K, G, num_eigvalues=7, silent=True)
            parts["with SuperLU and structsolve"] = time.perf_counter() - t0
        rows.append((1 / n, f"{20 * n} x {18 * n}", len(free), abs(lam[0] * (m.K @ u)[edge].sum()), parts))
    report("structfea", rows)


if __name__ == "__main__":
    si.threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    {"structiga": structiga, "structfea": structfea}[sys.argv[1]]()

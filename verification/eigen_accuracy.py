"""Which eigenvalue is right? python verification/eigen_accuracy.py [size s, m or l] [values to compare ...]

Frequencies of the stiffened panel of speed.py by the solver of structiga and by that of structsolve with the same factors. Judged by quotients of Rayleigh and residuals in numbers with 64 bits of mantissa instead of 53; by one more
refined step of the inverse iteration with such residuals; and by what the rounding of the entries of K alone can change, eps |x|'|K||x| / x'Kx."""
import os
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "..", "python"), os.path.join(here, "..", "tests"), here]
import cad_shapes  # noqa: E402, F401
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import speed  # noqa: E402
import structiga as si  # noqa: E402
from structiga.eigen import fast_solver, frequencies  # noqa: E402
from structiga.sparse import Factor  # noqa: E402

LONG = np.longdouble


def times(A, x):
    """A x with long numbers."""
    n = np.diff(A.indptr)
    out = np.zeros(A.shape[0], LONG)
    p = A.data.astype(LONG) * x[A.indices]
    for k in np.unique(n[n > 0]):
        rows = np.flatnonzero(n == k)
        out[rows] = p[A.indptr[rows][:, None] + np.arange(k)].sum(1)
    return out


def main(size="s", *given):
    si.threads(4)
    s = speed.model("stiffened", size)
    Z = s.reduction[0]
    K, M = ((A + A.T) / 2 for A in (sp.csr_matrix(Z.T @ s.calc_K0() @ Z), sp.csr_matrix(Z.T @ s.calc_M() @ Z)))
    K, M = sp.csr_matrix(K), sp.csr_matrix(M)
    print(f"{K.shape[0]} unknowns, values as frequencies, 1/s", flush=True)
    f, r = Factor(K, pivoting=False), {}
    t = time.perf_counter()
    r["structiga"] = frequencies(K, M, 8)
    t1 = time.perf_counter()
    with fast_solver():
        from structsolve import freq
        w, V = (np.real(x) for x in freq(K, M, num_eigvalues=8, silent=True)[:2])
    r["structsolve"] = np.abs(w), V                          # structsolve returns -omega^2
    print(f"seconds {t1 - t:.0f}, {time.perf_counter() - t1:.0f}", flush=True)
    A = abs(K)
    best = []
    for i in range(5):
        x = r["structiga"][1][:, i].astype(LONG)
        for _ in range(2):                                      # inverse iteration, every solution refined twice with long residuals
            b = times(M, x)
            y = f.once(b.astype(float)).astype(LONG)
            for _ in range(3):
                y = y + f.once((b - times(K, y)).astype(float))
            x = y / np.sqrt(y @ times(M, y))
        best.append(x @ times(K, x))
        e = np.finfo(float).eps * float(abs(x).astype(float) @ (A @ abs(x).astype(float))) / float(best[-1])
        line = f"{i}: refined {float(np.sqrt(best[-1])):.10f}, rounding of K up to {e:.0e}"
        for k, (lam, V) in r.items():
            v = V[:, i].astype(LONG)
            m = v @ times(M, v)
            q, res = (v @ times(K, v)) / m, times(K, v) - LONG(lam[i]) * times(M, v)
            line += f" | {k}: value {float(np.sqrt(lam[i])):.10f} {float(np.sqrt(lam[i] / best[-1]) - 1):.1e}, its long quotient {float(np.sqrt(q / best[-1]) - 1):.1e}, residual {float(np.linalg.norm(res.astype(float)) / np.linalg.norm(times(K, v).astype(float))):.0e}"
        for g in given[i:i + 1]:
            line += f" | given {float(g) / float(np.sqrt(best[-1])) - 1:.1e}"
        print(line, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

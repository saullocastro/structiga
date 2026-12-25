r"""Critical loads of cantilevers under forces that stay tangential, from the equation of the beam: python verification/follower_columns.py

    (1 + b s) w'''' + p(x) w'' + (s^2 + a s) w = 0,   w = w' = 0 at x = 0,   w'' = w''' = 0 at x = 1

for w(x) exp(s t), with p = P for a force at the end (Beck) and p = q (1 - x) for a load along the axis (Leipholz): its part across the undeformed axis, q w', cancels the slope of the axial force. EI = m = L = 1, damping a m + b EI. The equation is solved in two ways that have nothing in common: by integration
as a problem of initial values with a determinant of 2 x 2, and by Chebyshev collocation."""
import numpy as np
import scipy.linalg as la
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar, root


def determinant(kind, load, s, a=0.0, b=0.0):
    """Determinant of the two conditions at the free end for the solutions that satisfy those at the clamped one."""
    p = (lambda x: load) if kind == "beck" else (lambda x: load * (1 - x))
    k, B = s * s + a * s, 1 + b * s

    def rhs(x, y):
        y = y.reshape(2, 4)
        return np.stack([y[:, 1], y[:, 2], y[:, 3], -(p(x) * y[:, 2] + k * y[:, 0]) / B], 1).ravel()
    y = solve_ivp(rhs, (0, 1), np.array([0, 0, 1, 0, 0, 0, 0, 1], complex), rtol=1e-11, atol=1e-13, method="DOP853").y[:, -1].reshape(2, 4)
    return y[0, 2] * y[1, 3] - y[0, 3] * y[1, 2]


def without_damping(kind, first):
    """The load at which two roots omega of the determinant, a real function, meet: its value at the extremum between them is zero."""
    f = lambda load, w: determinant(kind, load, 1j * w).real
    sign = np.sign(f(1e-3, first))

    def between(load):
        r = minimize_scalar(lambda w: -sign * f(load, w), bounds=(4, 20), method="bounded", options=dict(xatol=1e-9))
        return -r.fun, r.x
    guess = np.linspace(*((15, 25) if kind == "beck" else (30, 45)), 6)
    v = [between(g)[0] for g in guess]
    i = next(i for i in range(5) if v[i] * v[i + 1] < 0)
    load = brentq(lambda q: between(q)[0], guess[i], guess[i + 1], xtol=1e-10)
    return load, between(load)[1]


def with_damping(kind, a, b, start):
    def f(x):
        d = determinant(kind, x[0], 1j * x[1], a, b)
        return [d.real, d.imag / max(a, b)]
    return root(f, start, tol=1e-11).x


def collocation(kind, load, a=0.0, b=0.0, n=18):
    """Exponents s from polynomials of the degree n."""
    k = np.arange(n + 1)
    x = np.cos(np.pi * k / n)
    c = np.where((k == 0) | (k == n), 2.0, 1.0) * (-1.0)**k
    X = x[:, None] - x[None]
    D = np.outer(c, 1 / c) / (X + np.eye(n + 1))
    D = 2 * (D - np.diag(D.sum(1)))                             # on 0 to 1
    x = (1 + x) / 2
    D2 = D @ D
    p = np.full(n + 1, load) if kind == "beck" else load * (1 - x)
    A = np.zeros((2 * n + 2, 2 * n + 2))
    B = np.eye(2 * n + 2)
    A[:n + 1, n + 1:] = np.eye(n + 1)
    A[n + 1:, :n + 1] = -(D2 @ D2) - p[:, None] * D2
    A[n + 1:, n + 1:] = -a * np.eye(n + 1) - b * D2 @ D2
    for r, v in zip((n + 1, 2 * n + 1, n + 2, 2 * n), (D2[0], np.eye(n + 1)[n], (D2 @ D)[0], D[n])):         # conditions in the place of the outer points
        A[r], B[r] = 0, 0
        A[r, :n + 1] = v
    s = la.eigvals(A, B)
    return s[np.isfinite(s) & (np.abs(s) < 200)]


def critical(kind, a=0.0, b=0.0, lo=1.0, hi=60.0):
    """Smallest load with a growing exponent, by collocation. Without damping the square roots of rounding errors limit it."""
    bad = lambda q: collocation(kind, q, a, b).real.max() > (1e-3 if a == b == 0 else 0)
    x = np.linspace(lo, hi, 60)
    i = next(i for i, q in enumerate(x) if bad(q))
    lo, hi = x[i - 1], x[i]
    while hi - lo > 1e-9:
        m = (lo + hi) / 2
        lo, hi = (lo, m) if bad(m) else (m, hi)
    return hi


if __name__ == "__main__":
    for kind, first in ("beck", 10.), ("leipholz", 10.):
        load, w = without_damping(kind, first)
        print(f"{kind}: integration {load:.6f}, omega {w:.6f}; collocation {critical(kind):.6f}")
        q = 11. if kind == "beck" else 20.
        for a, b in (0, 1e-4), (0, 1e-2), (.1, 1e-3), (.1, 0):
            c = critical(kind, a, b)
            s = collocation(kind, c, a, b)
            w = abs(s[s.real.argmax()].imag)
            print(f"  damping {a:g} m + {b:g} EI: collocation {c:.6f}, omega {w:.6f}; integration", with_damping(kind, a, b, (c, w)).round(6))

"""Flutter of flat rectangular panels in a supersonic flow by Galerkin's method, without anything of structiga: python verification/panel_flutter.py

w = sum c_mn X_m(x) Y_n(y) in D (lap lap w + N w_xx a^-2) + (D / a^3) L w_x' + mass w_tt = 0, for the side a = 1 along the flow and b across it, with the flow at an angle. Sines for simple supports, and (1 - x^2)^2 times Legendre polynomials for clamped edges.
Printed is L = Lambda a^3 / D where two frequencies meet, and the frequency there times a^2 (mass / D)^1/2."""
import numpy as np
from numpy.polynomial import legendre, polynomial
from scipy.linalg import eig


def along(kind, n, length):
    """Integrals of the products of the functions and of their derivatives over the side."""
    if kind == "S":
        x, w = legendre.leggauss(4 * n + 20)
        x, w, k = (x + 1) / 2 * length, w / 2 * length, np.arange(1, n + 1)[:, None] * np.pi / length
        f = [np.sin(k * x), k * np.cos(k * x), -k**2 * np.sin(k * x)]
    else:
        x, w = legendre.leggauss(n + 10)
        P = [polynomial.polymul([1, 0, -2, 0, 1], legendre.leg2poly(np.eye(n)[i])) for i in range(n)]
        f = [np.array([polynomial.polyval(x, polynomial.polyder(p, d)) if d else polynomial.polyval(x, p) for p in P]) * (2 / length)**d for d in range(3)]
        w = w / 2 * length
        f = [y / np.sqrt(np.sum(f[0]**2 * w, 1))[:, None] for y in f]
    I = lambda i, j: (f[i] * w) @ f[j].T
    return dict(M=I(0, 0), G=I(0, 1), S=I(1, 1), B=I(2, 2), C=I(2, 0))


def flutter(kind, b=1.0, angle=0.0, n=10, pull=0.0):
    """Critical parameter. pull: tension along the flow times a^2 / D."""
    x, y = along(kind, n, 1.0), along(kind, n, b)
    M = np.kron(x["M"], y["M"])
    K = np.kron(x["B"], y["M"]) + np.kron(x["M"], y["B"]) + np.kron(x["C"], y["C"].T) + np.kron(x["C"].T, y["C"]) + pull * np.kron(x["S"], y["M"])
    A = np.cos(angle) * np.kron(x["G"], y["M"]) + np.sin(angle) * np.kron(x["M"], y["G"])
    T = np.linalg.inv(np.linalg.cholesky(M))
    K, A = T @ K @ T.T, T @ A @ T.T
    root = lambda L: np.linalg.eigvals(K + L * A)
    low = lambda L: (lambda m: m[np.argsort(np.abs(m))[:8]])(root(L))                  # the highest ones of a short basis mean nothing
    bad = lambda L: np.abs(low(L).imag).max() > 1e-6 * np.abs(low(L)).min()
    lo = hi = 0.0
    while not bad(hi):
        lo, hi = hi, hi + 10.0
    while hi - lo > 1e-10 * hi:
        lo, hi = (lo, (lo + hi) / 2) if bad((lo + hi) / 2) else ((lo + hi) / 2, hi)
    mu = low(hi)
    return hi, np.sqrt(mu[np.abs(mu.imag).argmax()].real)


def limit_cycle(L, g, stretch, modes=6, end=None, start=1e-3):
    """Largest deflection near x = 3/4 in the limit cycle of a strip with simple supports that cannot approach each other, for a = D = mass = 1: Galerkin's method with the tension stretch / 2 int w_x^2 dx, integrated by an explicit method.
    L: pressure per slope, g: pressure per velocity, stretch: C a^2 / D with the membrane stiffness C, 12 (a / h)^2. The result is in units of a."""
    from scipy.integrate import solve_ivp
    k = np.arange(1, modes + 1) * np.pi
    A = 2 * along("S", modes, 1.0)["G"]
    f = lambda t, y: np.r_[y[modes:], -(k**4 + stretch / 4 * np.sum(k**2 * y[:modes]**2) * k**2) * y[:modes] - L * A @ y[:modes] - g * y[modes:]]
    r = solve_ivp(f, (0, end), np.r_[start, np.zeros(2 * modes - 1)], rtol=1e-9, atol=1e-12, dense_output=True)
    t = np.linspace(0.9 * end, end, 4000)
    return np.abs(np.sin(0.75 * k) @ r.sol(t)[:modes]).max()


if __name__ == "__main__":
    for kind, b, angle, pull in (("S", 1, 0, 0), ("C", 1, 0, 0), ("S", 2, 0, 0), ("S", 1, 0.5, 0), ("S", 1, 0, -10.0), ("S", 50, 0, 0), ("C", 50, 0, 0)):
        print(kind, "b/a", b, "angle", angle, "pull", pull, [tuple(round(float(v), 4) for v in flutter(kind, b, angle, n, pull)) for n in ((8, 12) if b < 9 else (6,))])
    print("limit cycle of a strip, a / h = 100:", [limit_cycle(420, 8.0, 12e4, m, 6.0) * 100 for m in (4, 6, 8)], "thicknesses")

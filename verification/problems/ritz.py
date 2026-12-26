"""Second references, independent of structiga: Ritz solutions with Legendre polynomials for plates."""
import numpy as np
import scipy.linalg as la
from numpy.polynomial import legendre as L


def basis(n, left, right, m):
    """Values and two derivatives on [0, 1] at m Gauss points of n polynomials that vanish `left` times at 0 and `right` times at 1 (1: value, 2: slope as well)."""
    x, w = L.leggauss(m)
    x = (x + 1) / 2
    f = np.polynomial.Polynomial([1.])
    for _ in range(left):
        f = f * np.polynomial.Polynomial([0, 1])
    for _ in range(right):
        f = f * np.polynomial.Polynomial([1, -1])
    P = [L.Legendre.basis(i, domain=[0, 1]) for i in range(n)]
    B = [np.array([sum(c * f.deriv(j)(x) * p.deriv(k - j)(x) if j and k - j else c * (f.deriv(j)(x) if j else f(x)) * (p.deriv(k - j)(x) if k - j else p(x)) for j, c in enumerate(cs)) for p in P]) for k, cs in enumerate(((1,), (1, 1), (1, 2, 1)))]
    return x, w / 2, B


def plate(bc, a=1., b=1., nu=.3, D=None, n=12):
    """Stiffness, mass, load of a unit pressure, and geometric stiffnesses for unit compressions along x, y and unit shear of a plate with D11 = 1 (or the matrix D).

    bc: how often the deflection vanishes at x = 0, x = a, y = 0, y = b."""
    D = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) if D is None else D
    x, wx, X = basis(n, *bc[:2], 2 * n + 4)
    y, wy, Y = basis(n, *bc[2:], 2 * n + 4)
    I = lambda i, j: a**(1 - i - j) * X[i] * wx @ X[j].T
    J = lambda i, j: b**(1 - i - j) * Y[i] * wy @ Y[j].T
    k = [((2, 0), 1), ((0, 2), 1), ((1, 1), 2)]                         # curvatures w,xx w,yy 2 w,xy
    K = sum(D[p, q] * f * g * np.kron(I(i, r), J(j, s)) for p, ((i, j), f) in enumerate(k) for q, ((r, s), g) in enumerate(k))
    G = np.kron(I(1, 0), J(0, 1))
    F = np.kron(X[0] @ wx * a, Y[0] @ wy * b)
    return K, np.kron(I(0, 0), J(0, 0)), F, np.kron(I(1, 1), J(0, 0)), np.kron(I(0, 0), J(1, 1)), G + G.T


def frequency(bc, i=0, **k):
    K, M, *_ = plate(bc, **k)
    return np.sqrt(np.abs(la.eigh(K, M, eigvals_only=True)[i]))


def buckling(bc, which=0, **k):
    K, G = plate(bc, **k)[0], plate(bc, **k)[3 + which]
    v = la.eigh(G, K, eigvals_only=True)
    return 1 / v[-1]


def deflection(bc, **k):
    """Compliance of a unit pressure."""
    K, _, F, *_ = plate(bc, **k)
    return F @ la.solve(K, F, assume_a="pos")

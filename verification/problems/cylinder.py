"""Second references, independent of structiga: thin circular cylinders by Fourier series and polynomials, with the exact first change of the second fundamental form as the change of curvature."""
import numpy as np
import scipy.linalg as la
from numpy.polynomial import legendre as L


def law(E, nu, h):
    Q = E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    return la.block_diag(h * Q, h**3 / 12 * Q)


def strains(R, k, n):
    """Strains x, s, xs and changes of curvature of u = U cos kx cos nt, v = V sin kx sin nt, w = W sin kx cos nt (w outwards), amplitudes; s = R t."""
    q = n / R
    return np.array([[-k, 0, 0], [0, q, 1 / R], [-q, k, 0], [0, 0, k**2], [0, 2 * q / R, q**2 + 1 / R**2], [0, 2 * k / R, 2 * k * q]])


def pinched(R, length, h, E, nu, terms=(400, 1600)):
    """Deflection under two opposite unit forces at the middle of a cylinder with diaphragms; the terms left out are estimated from two sums."""
    C, sums = law(E, nu, h), []
    for M, N in (np.array(terms) // 2, terms):
        r, n = 0., np.arange(0, N, 2)
        for m in range(1, M, 2):
            B = np.stack([strains(R, m * np.pi / length, i) for i in n])
            K = np.swapaxes(B, 1, 2) @ C @ B * (np.where(n == 0, 2, 1) * np.pi * R * length / 2)[:, None, None]
            r += 2 * np.linalg.inv(K)[:, 2, 2].sum()
        sums.append(r)
    return sums[1] + (sums[1] - sums[0]) / 3                            # the rest falls with the square of the number of terms


def frequency(R, length, h, E, nu, rho, m, n):
    B = strains(R, m * np.pi / length, n)
    return np.sqrt(la.eigvalsh(B.T @ law(E, nu, h) @ B)[0] / (rho * h))


def axial_buckling(R, length, h, E, nu, waves=range(0, 40), halves=range(1, 60)):
    """Smallest compression N under which the cylinder between diaphragms buckles, stress before buckling constant; all displacements in the work of N."""
    C, best = law(E, nu, h), np.inf
    for n in waves:
        for m in halves:
            k = m * np.pi / length
            K = strains(R, k, n).T @ C @ strains(R, k, n)
            f = slice(None) if n else [0, 2]
            K = K[f][:, f]
            best = min(best, 1 / la.eigh(k**2 * np.eye(len(K)), K, eigvals_only=True)[-1])
    return best


def roof(R, length, half, h, E, nu, q, terms=40, p=24):
    """Vertical deflection at the middle of the free edge of a cylindrical roof with diaphragms at both ends under a vertical load q per area: Fourier series along x, polynomials across."""
    C = law(E, nu, h)
    x, w = L.leggauss(p + 10)
    t, w = half * x, half * R * w
    P = [np.array([L.Legendre.basis(i).deriv(d)(x) / (half * R)**d if d else L.Legendre.basis(i)(x) for i in range(p)]) for d in range(3)]
    end = np.array([L.Legendre.basis(i)(1.) for i in range(p)])
    r = 0.
    for m in range(1, terms, 2):
        k = m * np.pi / length
        O = 0 * P[0]
        # u = U(s) cos kx, v = V(s) sin kx, w = W(s) sin kx
        B = [(-k * P[0], O, O), (O, P[1], P[0] / R), (P[1], k * P[0], O), (O, O, k**2 * P[0]), (O, 2 * P[1] / R, P[0] / R**2 - P[2]), (O, 2 * k * P[0] / R, -2 * k * P[1])]
        B = np.array([np.concatenate(b) for b in B])
        K = np.einsum("iaq,ij,jbq,q->ab", B, C, B, w)
        F = 4 / (m * np.pi) * q * np.concatenate([0 * end, (P[0] * np.sin(t)) @ w, -(P[0] * np.cos(t)) @ w])
        a = np.linalg.lstsq(K, F, rcond=1e-13)[0]
        V, W = a[p:2 * p] @ end, a[2 * p:] @ end
        r += np.sin(m * np.pi / 2) * (W * np.cos(half) - V * np.sin(half))
    return r

"""Closed solutions used by the tests of shells with transverse shear."""
import numpy as np
import scipy.linalg as la


def navier(section, a, b, m=1, n=1, q=1.0):
    """Simply supported (hard) rectangular plate of first-order shear deformation theory under q sin(m pi x / a) sin(n pi y / b), for sections without coupling of 11, 22 with 12.

    Returns the amplitudes U, V, W, X, Y (u = z X cos sin, v = z Y sin cos) and the angular frequencies."""
    al, be, E = m * np.pi / a, n * np.pi / b, np.zeros((8, 5))
    for k in (0, 3):
        E[k, k], E[k + 1, k + 1], E[k + 2, k], E[k + 2, k + 1] = -al, -be, be, al
    E[6, 2], E[6, 3], E[7, 2], E[7, 4] = al, 1, be, 1
    K = E.T @ la.block_diag(section.C, section.shear) @ E
    M = np.zeros((5, 5))
    i = section.mass
    M[range(5), range(5)] = i[0], i[0], i[0], i[2], i[2]
    M[0, 3] = M[3, 0] = M[1, 4] = M[4, 1] = i[1]
    return np.linalg.solve(K, [0, 0, q, 0, 0]), np.sqrt(la.eigh(K, M, eigvals_only=True)) if i[2] > 0 else None


class Elasticity:
    """Three-dimensional solution of a simply supported cross-ply plate by the transfer of (U, V, W, Txz, Tyz, Sz) through the layers, as Pagano (1970) for loads on the top
    and Srinivas et al. (1970) for vibrations.

    layers: (h, E1, E2, E3, nu12, nu13, nu23, G12, G13, G23, rho, turned by 90 degrees) from the bottom to the top."""

    def __init__(self, layers, a, b, m=1, n=1):
        self.al, self.be, self.layers = m * np.pi / a, n * np.pi / b, []
        for h, E1, E2, E3, n12, n13, n23, G12, G13, G23, rho, turned in layers:
            C = np.linalg.inv([[1 / E1, -n12 / E1, -n13 / E1], [-n12 / E1, 1 / E2, -n23 / E2], [-n13 / E1, -n23 / E2, 1 / E3]])
            if turned:
                C, G13, G23 = C[np.ix_([1, 0, 2], [1, 0, 2])], G23, G13
            self.layers.append((h, C, G12, G13, G23, rho))
        self.H = sum(x[0] for x in self.layers)

    def _matrix(self, layer, w2):
        h, C, G12, G13, G23, rho = layer
        a, b, A = self.al, self.be, np.zeros((6, 6))
        A[0, [2, 3]], A[1, [2, 4]] = (-a, 1 / G13), (-b, 1 / G23)
        A[2, [0, 1, 5]] = C[0, 2] * a / C[2, 2], C[1, 2] * b / C[2, 2], 1 / C[2, 2]
        S = self._plane(layer)
        A[3], A[4] = -a * S[0] + b * S[2], -b * S[1] + a * S[2]
        A[3, 0] -= rho * w2
        A[4, 1] -= rho * w2
        A[5, [2, 3, 4]] = -rho * w2, a, b
        return A

    def _plane(self, layer):
        """Amplitudes of the stresses 11, 22 (sin sin) and 12 (cos cos) from the state."""
        h, C, G12, *_ = layer
        a, b, S = self.al, self.be, np.zeros((3, 6))
        W = np.array([C[0, 2] * a, C[1, 2] * b, 0, 0, 0, 1]) / C[2, 2]
        for i in (0, 1):
            S[i, 0], S[i, 1] = -C[i, 0] * a, -C[i, 1] * b
            S[i] += C[i, 2] * W
        S[2, 0], S[2, 1] = G12 * b, G12 * a
        return S

    def _through(self, w2):
        T = np.eye(6)
        for x in self.layers:
            T = la.expm(self._matrix(x, w2) * x[0]) @ T
        return T

    def bend(self, q=1.0):
        """Load q on the top. Returns a function z -> (U, V, W, Txz, Tyz, Sz, S11, S22, S12), z from the middle; at an interface the layer below."""
        T = self._through(0.0)
        y0 = np.r_[np.linalg.solve(T[3:, :3], [0, 0, q]), 0, 0, 0]

        def at(z):
            y, low = y0, -self.H / 2
            for k, x in enumerate(self.layers):
                t = min(z - low, x[0])
                y = la.expm(self._matrix(x, 0.0) * t) @ y
                low += x[0]
                if z <= low + 1e-12 * self.H or k == len(self.layers) - 1:
                    return np.r_[y, self._plane(x) @ y]
        return at

    def frequency(self, guess):
        """Angular frequency next to a guess, by the secant method."""
        f = lambda w: np.linalg.det(self._through(w * w)[3:, :3] / self.layers[0][1][0, 0])
        x, y = guess, guess * 1.001
        for _ in range(60):
            fx, fy = f(x), f(y)
            if fx == fy or abs(y - x) < 1e-13 * y:
                break
            x, y = y, y - fy * (y - x) / (fy - fx)
        return y


def cylinder_frequency(R, h, L, nu, m, n, guess, E=1.0, rho=1.0, slices=60):
    """Frequency of an isotropic circular cylinder between diaphragms by three-dimensional elasticity: transfer of (Ux, Ut, Ur, Trx, Trt, Sr) for sin(m pi x / L) cos(n t)."""
    l, mu, k = E * nu / (1 + nu) / (1 - 2 * nu), E / 2 / (1 + nu), m * np.pi / L

    def matrix(r, w2):
        U, V, W, X, T, S = np.eye(6)
        et, ex = (n * V + W) / r, -k * U
        dW = (S - l * (et + ex)) / (l + 2 * mu)
        e = dW + et + ex
        st, sx, tx = l * e + 2 * mu * et, l * e + 2 * mu * ex, mu * (k * V - n * U / r)
        return np.array([X / mu - k * W, T / mu + V / r + n * W / r, dW, -X / r - n * tx / r - k * sx - rho * w2 * U, -2 * T / r + n * st / r + k * tx - rho * w2 * V,
                         -(S - st) / r - n * T / r + k * X - rho * w2 * W])

    def det(w):
        P, d = np.eye(6), h / slices
        for i in range(slices):                                           # fourth-order Magnus steps
            r = R - h / 2 + d * (i + 0.5)
            a, b = (matrix(r + s * d * np.sqrt(3) / 6, w * w) for s in (-1, 1))
            P = la.expm(d / 2 * (a + b) - np.sqrt(3) / 12 * d * d * (a @ b - b @ a)) @ P
        return np.linalg.det(P[3:, :3])
    x, y = guess, guess * 1.001
    fx, fy = det(x), det(y)
    for _ in range(40):
        if fx == fy or abs(y - x) < 1e-12 * y:
            break
        x, y, fx = y, y - fy * (y - x) / (fy - fx), fy
        fy = det(y)
    return y


def sheared_elastica(EA, EI, GA, L, F):
    """End displacements (along, across) of a cantilever with a dead force F across it, with bending, stretching and shear.

    The strains of the shell for a plane problem: a section turned by psi has the unit normal t, the axis the derivative a = p n + g t with n across t. Then the membrane
    strain is e = (p^2 + g^2 - 1) / 2, the shear strain g and the bending a . t' = p psi'. The potential int(EA e^2 + EI (p psi')^2 + GA g^2) / 2 ds - F z(L) gives
    p (EA e + EI psi'^2) = F sin psi, g (EA e + GA) = F cos psi, and for m = EI p^2 psi' the equation m' = -F x'."""
    from scipy.integrate import solve_bvp

    def axis(psi, m):
        p, g = np.ones_like(psi), F * np.cos(psi) / GA
        for _ in range(50):
            k, e = m / (EI * p * p), (p * p + g * g - 1) / 2
            a, b = p * (EA * e + EI * k * k) - F * np.sin(psi), g * (EA * e + GA) - F * np.cos(psi)
            aa, ab, bb = EA * (e + p * p) - 3 * EI * k * k, EA * p * g, EA * (e + g * g) + GA
            det = aa * bb - ab * ab
            p, g = p - (bb * a - ab * b) / det, g - (aa * b - ab * a) / det
        assert np.abs(a).max() < 1e-9 * EA
        return p, g

    def f(s, y):                                                          # x, z, psi, m
        p, g = axis(y[2], y[3])
        c, n = np.cos(y[2]), np.sin(y[2])
        return np.array([p * c - g * n, p * n + g * c, y[3] / (EI * p * p), -F * (p * c - g * n)])
    s = np.linspace(0, L, 41)
    y = np.zeros((4, 41))
    y[0] = s
    r = solve_bvp(f, lambda a, b: np.array([a[0], a[1], a[2], b[3]]), s, y, tol=1e-9, max_nodes=20000)
    assert r.success
    return r.y[0, -1] - L, r.y[1, -1]


def hole_in_square(r, half=.5, terms=12):
    """Largest stress at the rim of a round hole of radius r in the middle of a square of side 2 half, over the uniform tension at two of its sides.

    Michell's series of Airy's function in polar coordinates with the terms cos(n t), n even: the rim is free exactly, the forces at the sides are met by least squares."""
    def stresses(n, k, x, t):
        """(rr, tt, rt) of x^k cos(n t)."""
        c, s = np.cos(n * t), np.sin(n * t)
        return np.array([(k - n * n) * x**(k - 2) * c, k * (k - 1) * x**(k - 2) * c, n * (k - 1) * x**(k - 2) * s])
    log = lambda x, t: np.array([1 / x**2, -1 / x**2, 0 * x])
    fields = [lambda x, t: 2 * r * r * log(x, t) - stresses(0, 2, x, t)]
    for n in range(2, 2 * terms, 2):
        for k in (n, n + 2):                                    # each growing term with the two decaying ones that free the rim
            at = [stresses(n, j, r, np.pi / 4 / n) for j in (-n, 2 - n, k)]
            a = np.linalg.solve(np.array([at[0][::2], at[1][::2]]).T, -at[2][::2])
            f = lambda x, t, n=n, k=k, a=a: a[0] * stresses(n, -n, x, t) + a[1] * stresses(n, 2 - n, x, t) + stresses(n, k, x, t)
            size = np.abs(f(half, 0.1)).max()
            fields.append(lambda x, t, f=f, size=size: f(x, t) / size)
    y = half * (np.polynomial.legendre.leggauss(60)[0] + 1) / 2
    A, b = [], []
    for X, Y, side in ((np.full(60, half), y, 0), (y, np.full(60, half), 1)):
        x, t = np.hypot(X, Y), np.arctan2(Y, X)
        c, s = np.cos(t), np.sin(t)
        rows = np.array([f(x, t) for f in fields])
        rr, tt, rt = rows[:, 0], rows[:, 1], rows[:, 2]
        A += [(rr * c * c + tt * s * s - 2 * rt * s * c if side == 0 else rr * s * s + tt * c * c + 2 * rt * s * c).T, ((rr - tt) * s * c + rt * (c * c - s * s)).T]
        b += [np.full(60, 1. - side), np.zeros(60)]
    A, b = np.concatenate(A), np.concatenate(b)
    q = np.linalg.lstsq(A, b, rcond=None)[0]
    return sum(k * f(np.array([r]), np.array([np.pi / 2]))[1, 0] for k, f in zip(q, fields)), np.abs(A @ q - b).max()

"""Second solution for the tumbling cylinder of tests/test_dynamics.py that shares nothing with structiga: Fourier series around the ring and Legendre polynomials along its axis, the energy of a Kirchhoff-Love shell with
the exact strains and curvatures of the mid-surface, and explicit central differences in time. Run as a script it prints energies and positions (some minutes): python verification/tumbling_cylinder.py [waves] [degree]. The test contains those of 10 waves and degree 4."""
import numpy as np
from numpy.polynomial import legendre

R, H, T, E, NU, RHO = 7.5, 3.0, 0.02, 2e8, 0.3, 1.0
FORCES = {0: (0, -1, -1), 1: (1, 1, 1), 2: (1, 1, 1), 3: (0, -1, -1)}        # at the angles k pi / 2, times 4/3 f(t) per length


def pulse(t):
    return np.interp(t, (0, 0.5, 1), (0, 5, 0))


def cross(a, b):
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2], a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)


class Ring:
    def __init__(self, waves=12, degree=3):
        n = 4 * waves
        a, wa = 2 * np.pi * np.arange(n) / n, 2 * np.pi / n
        z, wz = legendre.leggauss(degree + 2)
        k = np.arange(1, waves + 1)
        around = lambda a: np.hstack([np.ones((len(a), 1)), np.cos(np.outer(a, k)), np.sin(np.outer(a, k))])
        d1 = lambda a: np.hstack([np.zeros((len(a), 1)), -k * np.sin(np.outer(a, k)), k * np.cos(np.outer(a, k))]) / R
        c = np.eye(degree + 1)
        L = [legendre.legval(z, legendre.legder(c, m)).T * (2 / H)**m for m in range(3)]
        L[0], L[1], L[2] = (x.reshape(len(z), -1) for x in L)
        A = [around(a), d1(a), np.hstack([np.zeros((n, 1)), -k**2 * np.cos(np.outer(a, k)), -k**2 * np.sin(np.outer(a, k))]) / R**2]
        self.D = [(A[1], L[0]), (A[0], L[1]), (A[2], L[0]), (A[0], L[2]), (A[1], L[1])]                 # _1, _2, _11, _22, _12
        self.w = np.outer(np.full(n, R * wa), wz * H / 2)
        self.M = RHO * T * H * R * np.pi * np.outer(np.r_[2, np.ones(2 * waves)], 1 / (2 * np.arange(degree + 1) + 1))      # diagonal
        X = np.zeros((2 * waves + 1, degree + 1, 3))
        X[1, 0, 0], X[waves + 1, 0, 1], X[0, 1, 2] = R, R, H / 2
        self.X, self.around = X, around
        e = np.array([wz @ L[0]]) * H / 2
        self.load = sum(4 / 3 * around(np.array([m * np.pi / 2])).T[:, :, None] * e[:, :, None] * np.array(f, float) for m, f in FORCES.items())
        self.b0 = self._strains(X)[1]

    def _strains(self, x):
        g = [L @ (A @ x.reshape(len(x), -1)).reshape(-1, *x.shape[1:]) for A, L in self.D]
        n = cross(g[0], g[1])
        J = np.linalg.norm(n, axis=-1, keepdims=True)
        n = n / J
        b = np.stack([np.sum(g[2] * n, -1), np.sum(g[3] * n, -1), np.sum(g[4] * n, -1)])
        e = np.stack([(np.sum(g[0]**2, -1) - 1) / 2, (np.sum(g[1]**2, -1) - 1) / 2, np.sum(g[0] * g[1], -1)])
        return e, b, g, n, J

    def force(self, x):
        """Strain energy and its derivative."""
        e, b, g, n, J = self._strains(x)
        k = self.b0 - b
        k[2] *= 2
        C = E * T / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
        N, m = np.tensordot(C, e, 1), np.tensordot(C * T**2 / 12, k, 1)
        W = 0.5 * np.sum(self.w * (np.sum(N * e, 0) + np.sum(m * k, 0)))
        N, m = (N * self.w)[..., None], (m * self.w)[..., None]
        # - m : b, where n = (g1 x g2) / J: the part of the second derivatives and that of the normal
        q = m[0] * g[2] + m[1] * g[3] + 2 * m[2] * g[4]
        q = (q - n * np.sum(q * n, -1, keepdims=True)) / J
        f = [N[0] * g[0] + N[2] * g[1] - cross(g[1], q), N[1] * g[1] + N[2] * g[0] - cross(q, g[0]), -m[0] * n, -m[1] * n, -2 * m[2] * n]
        return W, sum((A.T @ (L.T @ y).reshape(len(A), -1)).reshape(x.shape) for (A, L), y in zip(self.D, f))

    def run(self, end, times, h=1e-5):
        x, M = self.X.copy(), self.M[..., None]
        steps = int(round(end / h))
        v, out, at = np.zeros_like(x), [], {int(round(t / h)): t for t in times}
        a = -self.force(x)[1] / M
        for i in range(steps + 1):
            if i in at:
                out.append((at[i], 0.5 * np.sum(M * v * v), self.force(x)[0], self.point(x)))
            v = v + h / 2 * a
            x = x + h * v
            a = (pulse((i + 1) * h) * self.load - self.force(x)[1]) / M
            v = v + h / 2 * a
        return out

    def point(self, x):
        """Position of the middle of the line A."""
        return np.einsum("i,ijk,j->k", self.around(np.zeros(1))[0], x, np.array([legendre.legval(0.0, c) for c in np.eye(x.shape[1])]))


if __name__ == "__main__":
    import sys
    r = Ring(*(int(x) for x in sys.argv[1:3]))
    d = 1e-6 * np.random.default_rng(0).standard_normal(r.X.shape)
    x = r.X + 1e4 * d
    print("force against differences of the energy:", (r.force(x + d)[0] - r.force(x - d)[0]) / 2 / np.sum(r.force(x)[1] * d) - 1)
    for t, K, W, p in r.run(2.0, [0.5, 0.83, 1.0, 1.25, 1.7, 2.0]):
        print(f"t = {t:4.2f}: kinetic {K:9.4f}, strain {W:9.4f}, total {K + W:9.4f}, point {np.round(p, 4).tolist()}", flush=True)

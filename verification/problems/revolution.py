"""Second reference, independent of structiga: linear thin shells of revolution, Fourier series around and polynomials along the meridian (r(s), z(s)) with the arc length s."""
import numpy as np
import scipy.linalg as la
from cylinder import law
from numpy.polynomial import legendre as L


class Revolution:
    """Displacements (a cos nt, b sin nt, c cos nt) along r, t and z in pieces of the meridian: (length, function s -> r, z, r', z', r'', z''). The pieces are joined with their slope."""

    def __init__(self, pieces, n, p=30):
        self.pieces, self.n, self.p, self.B, self.w, self.s = pieces, n, p, [], [], []
        x, w = L.leggauss(p + 8)
        self.poly = [L.Legendre.basis(i) for i in range(p)]
        for l, f in pieces:
            s = l * (1 + x) / 2
            P = [np.array([q.deriv(d)(x) if d else q(x) for q in self.poly]) * (2 / l)**d for d in range(3)]
            r, z, r1, z1, r2, z2 = (np.broadcast_to(v, s.shape) for v in f(s))
            O, u, u1, u2 = 0 * P[0], *P
            ab, sy, mix = [n * u, u, O], [u, n * u, O], lambda c, v: [c[0] * k for k in v]
            add = lambda *v: np.concatenate([sum(np.asarray(c) * k[i] for c, k in v) for i in range(3)])
            e = [add((r1, [u1, O, O]), (z1, [O, O, u1])), add((1 / r, sy)), add((-r1 / r, ab), (-n * z1 / r, [O, O, u]), (1., [O, u1, O]))]
            ss = add((-z1, [u2, O, O]), (r1, [O, O, u2]))
            tt = add((z1, [n * n * u + u, 2 * n * u, O]), (-n * n * r1, [O, O, u]), (r * r1, [-z1 * u1, O, r1 * u1]))
            st = add((z1, [n * u1, u1, O]), (-n * r1, [O, O, u1]), (-r1 / r, [z1 * n * u, z1 * u, -n * r1 * u]))
            self.B.append(np.array([*e, ss, tt / r**2, 2 * st / r]))
            self.w.append(w * l / 2 * r * np.pi * (2 if n == 0 else 1)), self.s.append(s)

    def at(self, i, end, d=0):
        """Rows for a, b, c (or their derivatives) at an end, -1 or 1, of the piece i."""
        v = np.array([q.deriv(d)(end) if d else q(end) for q in self.poly]) * (2 / self.pieces[i][0])**d
        R = np.zeros((3, len(self.pieces), 3, self.p))
        for k in range(3):
            R[k, i, k] = v
        return R.reshape(3, -1)

    def solve(self, C, loads, held):
        """Coefficients for a load vector and rows that vanish; the pieces hold together."""
        K = la.block_diag(*[np.einsum("iaq,ij,jbq,q->ab", B, C, B, w) for B, w in zip(self.B, self.w)])
        G = list(held)
        for i in range(len(self.pieces) - 1):
            G += list(self.at(i, 1) - self.at(i + 1, -1)) + list((self.at(i, 1, 1) - self.at(i + 1, -1, 1))[[0, 2]])
        G = np.array(G).reshape(-1, len(K))
        Z = la.null_space(G) if len(G) else np.eye(len(K))
        return Z @ np.linalg.lstsq(Z.T @ K @ Z, Z.T @ loads, rcond=1e-14)[0]

    def pressure(self, q):
        """Load vector of a pressure q(piece, s) along -(-z', r'), that is along (z', -r'), for n = 0."""
        F = []
        for i, ((l, f), s, w) in enumerate(zip(self.pieces, self.s, self.w)):
            P, v = np.array([b(2 * s / l - 1) for b in self.poly]), [np.broadcast_to(x, s.shape) for x in f(s)]
            F += [P @ (w * q(i, s) * v[3]), 0 * P[:, 0], P @ (-w * q(i, s) * v[2])]
        return np.concatenate(F)


def sphere(R, a, b):
    """Meridian from the polar angle a to b (measured from the axis), downwards."""
    return R * (b - a), lambda s: (R * np.sin(a + s / R), R * np.cos(a + s / R), np.cos(a + s / R), -np.sin(a + s / R), -np.sin(a + s / R) / R, -np.cos(a + s / R) / R)


def tube(R, length):
    return length, lambda s: (R + 0 * s, -s, 0 * s, 0 * s - 1, 0 * s, 0 * s)


def pinched_hemisphere(R=10., h=.04, E=6.825e7, nu=.3, hole=18, terms=60):
    r = 0.
    for n in range(2, terms, 4):
        S = Revolution([sphere(R, np.radians(hole), np.pi / 2)], n)
        e = S.at(0, 1)[0]
        r += e @ S.solve(law(E, nu, h), 4 * 2. * e, [])
    return r

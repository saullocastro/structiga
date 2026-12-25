r"""Equations of motion of shells together with free rigid bodies that touch them.

Notes
-----
A free body has six more unknowns: the displacement u of its centre of mass and a number :math:`\Theta` whose change over a step is the vector :math:`\psi` of the turn in this step, in the axes that move with the body,

.. math::

    x = p + u + R (X - p), \qquad R_1 = R_0 \exp \hat\psi, \quad \psi = \Theta_1 - \Theta_0 .

In these axes the inertia J is constant and the equations are

.. math::

    m \ddot u = F + f_c, \qquad J \dot\omega + \omega \times J \omega = R^T m_c ,

with the force :math:`f_c` and the moment :math:`m_c` of the contacts, the opposites of those on the shells with the same line of action. The generalised-alpha scheme takes :math:`\Theta, \omega, \dot\omega` for the displacement, velocity and
acceleration: for one step this is its form for rotations, of the second order and without singular angles. Shells and bodies are solved together.
"""
import numpy as np
import scipy.sparse as sp

from .contact import rotation
from .sliding import _cross

__all__ = ["RigidMotion"]


class RigidMotion:
    """Motion of a free rigid body as a result of ``transient``: displacement, velocity or acceleration of its centre of mass. The mass times the acceleration, less the constant force, is the force of the contacts.

    Parameters
    ----------
    direction : array_like
        Direction, shape (3,).
    body : int, optional
        Number of the free body, in the order of the contacts. The first by default.
    of : str, optional
        ``"displacement"``, ``"velocity"`` or ``"acceleration"``.

    Raises
    ------
    ValueError
        If `of` is something else.
    """

    def __init__(self, direction, body=0, of="displacement"):
        from .dynamics import _STATE
        if of not in _STATE:
            raise ValueError(f"of={of!r}: {', '.join(_STATE)} are possible")
        self.direction, self.body, self.of = np.reshape(np.array(direction, float), 3), int(body), _STATE.index(of)


def _exp_rates(psi):
    """Derivatives of the matrix exp(psi), shape (3, 3, 3), the first index for the component."""
    return np.array([rotation(psi + 1e-30j * e).imag / 1e-30 for e in np.eye(3)])


class Bodied:
    """Equations of motion of `inner`, those of the shells alone, with free bodies. The vectors have six more numbers for every body."""

    def __init__(self, inner, contacts):
        self.inner, self.model, self.cases, self.n, self.a, self.b = inner, inner.model, inner.cases, inner.model.n, inner.a, inner.b
        found = {}
        for c in contacts:
            if c.body is not None and c.body.loose is not None:
                found.setdefault(id(c.body), (c.body, []))[1].append(c)
        self.bodies = list(found.values())
        self.N, self.lumped = self.n + 6 * len(self.bodies), inner.lumped
        M, Z = [inner.M], [inner.Z]
        for b, _ in self.bodies:
            q = b.loose
            M += [q.mass * sp.identity(3), sp.csr_matrix(np.eye(3) if q.inertia is None else q.inertia)]
            Z.append(sp.identity(6, format="csr")[:, :3 if q.inertia is None else 6])
        self.M, self.Z = sp.block_diag(M, format="csr"), sp.block_diag(Z, format="csr")
        self.base = None
        self.start()

    def velocity(self):
        return np.concatenate([np.r_[b.loose.velocity, b.loose.spin] for b, _ in self.bodies])

    def start(self):
        self.inner.start()
        self.by = {}

    def gradient(self):
        return self.inner.gradient()

    def _parts(self, x=None):
        for k, (b, c) in enumerate(self.bodies):
            yield k, b.loose, c, slice(self.n + 6 * k, self.n + 6 * k + 6)

    # -- poses
    def turns(self, d):
        """Matrices of the turns at the end of the step from the state `base`, one row for each body."""
        d0, Q0 = self.base
        return np.concatenate([(Q0[9 * k:9 * k + 9].reshape(3, 3) @ rotation((d - d0)[at][3:])).ravel() for k, _, _, at in self._parts()])

    def put(self, d):
        d0, Q0 = self.base
        Q = self.turns(d)
        for k, _, cs, at in self._parts():
            for c in cs:
                c.place(np.r_[d[at][:3], Q[9 * k:9 * k + 9]], np.r_[d0[at][:3], Q0[9 * k:9 * k + 9]])

    def _by_motion(self, k, d, at):
        """Derivative of the pose at the end by the six unknowns of a body."""
        d0, Q0 = self.base
        T = np.zeros((12, 6))
        T[:3, :3] = np.eye(3)
        T[3:, 3:] = (Q0[9 * k:9 * k + 9].reshape(3, 3) @ _exp_rates((d - d0)[at][3:])).reshape(3, 9).T
        return T

    # -- forces
    def loads(self, f, d, v):
        r = np.zeros(self.N)
        r[:self.n] = self.inner.loads(f, d[:self.n], v[:self.n])
        for _, q, _, at in self._parts():
            r[at.start:at.start + 3] = q.force
        return r

    def resist(self, d, v):
        self.put(d)
        n, r = self.n, np.zeros(self.N)
        r[:n] = self.inner.resist(d[:n], v[:n])
        for _, q, cs, at in self._parts():
            r[at] = sum(c.body_force(d[:n]) for c in cs)
            if q.inertia is not None:
                w = v[at][3:]
                r[at.start + 3:at.stop] += np.cross(w, q.inertia @ w)
        return r

    @staticmethod
    def _gyration(q, w):
        J, hat = q.inertia, lambda a: np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return hat(w) @ J - hat(J @ w)

    def stiffness(self, f, d, v, rate, previous=()):
        self.put(d)
        n, N = self.n, self.N
        K = sp.block_diag([self.inner.stiffness(f, d[:n], v[:n], rate, previous[:n]), sp.csr_matrix((N - n, N - n))], format="csr")
        side, low = np.zeros((n, N - n)), np.zeros((N - n, N))
        for k, q, cs, at in self._parts():
            T, i = self._by_motion(k, d, at), at.start - n
            for c in cs:
                A, B, C = c.body_stiffness(d[:n], n, T)
                side[:, i:i + 6] += A
                low[i:i + 6, :n] += B
                low[i:i + 6, at] += C
            if q.inertia is not None:
                low[i + 3:i + 6, at.start + 3:at.stop] += rate * self._gyration(q, v[at][3:])
        side = sp.coo_matrix(side)
        return K + sp.csr_matrix((side.data, (side.row, side.col + n)), shape=(N, N)) + sp.vstack([sp.csr_matrix((n, N)), sp.csr_matrix(low)])

    # -- derivatives
    def pull_rate(self, f, d, v, x):
        r = np.zeros(self.N)
        r[:self.n] = self.inner.pull_rate(f, d[:self.n], v[:self.n], x[:self.n])
        for _, q, _, at in self._parts():
            if q.inertia is not None:
                r[at.start + 3:at.stop] = self._gyration(q, v[at][3:]).T @ x[at][3:]
        return r

    def pull(self, f, d, v, x):
        return self.stiffness(f, d, v, 0.0).T @ x

    def collect(self, f, d, v, a, x):
        self.put(d)
        n = self.n
        for _, _, cs, at in self._parts():
            for c in cs:
                c.wrench = x[at]
        self.inner.collect(f, d[:n], v[:n], a[:n], x[:n])
        self.pulls = []
        for _, q, cs, at in self._parts():
            self.pulls.append(sum(c.pull for c in cs))
            for c in cs:
                c.wrench = np.zeros(6)
            y, b, w = x[at], a[at], v[at][3:]
            for name, r in q.rates["mass"].items():
                self.add(name, -r * (y[:3] @ b[:3]))
            for name, r in q.rates["force"].items():
                self.add(name, y[:3] @ r)
            for name, r in q.rates["inertia"].items():
                self.add(name, -y[3:] @ (r @ b[3:] + np.cross(w, r @ w)))

    def add(self, name, x):
        self.by[name] = self.by.get(name, 0.0) + float(x)

    def pull_slip(self, d):
        """Derivative by the motion of the bodies of the factors `bar` of the contacts times the new elastic slip."""
        r = np.zeros(self.N)
        self.put(d)
        for k, _, cs, at in self._parts():
            for c in cs:
                if np.any(c.bar):
                    c.gradient(d[:self.n], np.zeros(self.n), None, c.bar)
                    r[at] += self._by_motion(k, d, at).T @ c.pull[:12]
        return r

    def back_turns(self, d, bar):
        """Derivatives through the turns at the end, with the factors `bar`: by the unknowns at the end and by the turns at the start."""
        d0, Q0 = self.base
        D, B = np.zeros(self.N), np.zeros_like(bar)
        for k, _, _, at in self._parts():
            g, s = bar[9 * k:9 * k + 9].reshape(3, 3), (d - d0)[at][3:]
            D[at.start + 3:at.stop] = np.einsum("jk,ijk->i", g, Q0[9 * k:9 * k + 9].reshape(3, 3) @ _exp_rates(s))
            B[9 * k:9 * k + 9] = (g @ rotation(s).T).ravel()
        return D, B

    def back_start(self, d):
        """After `collect`: derivatives of the same sum by the unknowns and the turns at the start of the step."""
        D, B = np.zeros(self.N), np.zeros(9 * len(self.bodies))
        for k, _, _, at in self._parts():
            now, last = self.pulls[k][:12], self.pulls[k][12:]
            D[at.start:at.start + 3] = last[:3]
            D[at.start + 3:at.stop] = -(self._by_motion(k, d, at).T @ now)[3:]
            B[9 * k:9 * k + 9] = last[3:] + (now[3:].reshape(3, 3) @ rotation((d - self.base[0])[at][3:]).T).ravel()
        return D, B

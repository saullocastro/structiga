"""Critical points of a ring segment with overhangs under a pressure that follows it, from the differential equations of the rod.

The segment has the radius 1 and stands on two hinges that hold its position; beyond them it is free. The load on the free ends depends on the path of the motion, so the pressure has no potential there and
the load stiffness is not symmetric. The energy per length is that of a strip of a thin shell without Poisson's effect, EA e^2 / 2 + EI k^2 / 2 with Green's strain e = (l^2 - 1) / 2 and the change k = l t' - t0' of the curvature,
where l is the stretch and t the slope. The equations of equilibrium, with the pressure p per deformed length, are integrated by scipy from one free end to the other. No matrix of structiga is used.

    python verification/overhang_ring.py
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


class Ring:
    """Segment from the angle -left to right, measured from the top, with hinges at -hinge and hinge; EI = 1, EA = 12 / h^2, load p in EI / R^3."""

    def __init__(self, left, right, hinge, h, tol=1e-10):
        self.s, self.EA, self.tol = (-left, -hinge, hinge, right), 12 / h**2, tol

    def _slope(self, s, z, p):
        _, _, t, X, Y, m = z.reshape(6, -1)
        c, n = np.cos(t), np.sin(t)
        T, Q, l = X * c + Y * n, Y * c - X * n, np.ones_like(t)
        for _ in range(4):                                      # T = EA e l + m t' / l with t' = (m / l - 1) / l and the curvature t0' = -1
            k = m / l
            f = self.EA * (l * l - 1) * l / 2 + k * (k - 1) / l - T
            l = l - f / (self.EA * (3 * l * l - 1) / 2 - 3 * m**2 / l**4 + 2 * m / l**3)
        return np.concatenate([l * c, l * n, (m / l - 1) / l, -p * l * n, p * l * c, -l * Q])

    def _run(self, x, p):
        """Errors at the hinges and at the free end; x: position and slope of the left end and the forces of both hinges, shape (7, k)."""
        x = x.reshape(7, -1)
        z = np.concatenate([x[:3], np.zeros((3, x.shape[1]), x.dtype)])
        r = []
        for i in range(3):
            z = solve_ivp(self._slope, self.s[i:i + 2], z.ravel(), "DOP853", rtol=self.tol, atol=self.tol, args=(p,)).y[:, -1].reshape(6, -1).copy()
            if i < 2:
                r += [z[0] - np.sin(self.s[i + 1]), z[1] - np.cos(self.s[i + 1])]
                z[3:5] += x[3 + 2 * i:5 + 2 * i]
        return np.array(r + list(z[3:]))

    def errors(self, x, p):
        """Errors and their derivatives with respect to x and p, by complex steps."""
        y = np.tile(np.r_[x, 0.0][:, None], 8) + 1e-30j * np.eye(8)
        r = self._run(y[:7], p + y[7])
        return r[:, 0].real, r.imag / 1e-30

    def critical(self, step=0.5, most=80):
        """Follows the path by its arc length; returns the kind and the load of the first point with a singular tangent.

        At a branch point Newton's method finds no state, so the point follows from six states around it: the determinant and the load are polynomials of the number of the step."""
        a = self.s[0]
        y, t = np.array([np.sin(a), np.cos(a), -a, 0, 0, 0, 0, 0]), np.eye(8)[7]
        p, det = [], []
        for _ in range(most):
            z = y + step * t
            for _ in range(12):
                r, J = self.errors(z[:7], z[7])
                A = np.vstack([J, t])
                d = np.linalg.solve(A, -np.r_[r, t @ (z - y) - step])
                z = z + d
                if np.abs(d).max() < 1e-7:
                    break
            else:
                raise RuntimeError(f"no state after the load {y[7]:.4g}")
            u = np.linalg.solve(A, np.eye(8)[7])
            y, t = z, u / np.linalg.norm(u)
            p.append(y[7]), det.append(np.linalg.det(J[:, :7]))
            if len(p) > 5 and det[-4] * det[-3] < 0:
                k = np.arange(6) - 2.5
                D, L = np.polyfit(k, det[-6:], 5), np.polyfit(k, p[-6:], 5)
                x = brentq(lambda x: np.polyval(D, x), -0.5, 0.5)
                return "limit" if (p[-1] - p[-3]) * (p[-4] - p[-6]) < 0 else "branch", float(np.polyval(L, x))
        raise RuntimeError(f"no critical point up to the load {y[7]:.4g}")


if __name__ == "__main__":
    for right in (1.4, 0.9):
        print(f"overhangs 0.5 and {right - 0.9:.1f}:", *Ring(1.4, right, 0.9, .01).critical(0.5))

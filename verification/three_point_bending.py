"""Large deflections of a strip that is pressed between two round supports and slides over them with friction: a second solution, independent of the finite elements.

The strip is an inextensible elastica. Half of it is integrated from the point of contact, where the normal force N and the friction mu N act on the face at half the thickness from the middle, to the middle of the span. Two conditions
there give N and the slope at the support. Without friction, thickness and radius the results are those of table 1 of M. Batista, "Large deflections of beam subject to three-points bending", arXiv:1408.3094.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve


def solve(deflections, mu=0.0, r=0.0, h=0.0):
    """Forces F L^2 / (E I), slopes at the support and lengths of the strip between the supports, for increasing deflections; span L = 1, radius r and thickness h by the span."""
    rho, result, start = r + h / 2, [], None

    def shape(phi, N):
        n, t = np.array([-np.sin(phi), np.cos(phi)]), np.array([-np.cos(phi), -np.sin(phi)])
        P = np.array([0.5, -rho]) + rho * n
        f = N * (n - mu * t)

        def rate(s, y):
            a = P - y[:2]
            return [np.cos(y[2]), np.sin(y[2]), -(mu * N * h / 2 + a[0] * f[1] - a[1] * f[0])]
        level = lambda s, y: y[2] - np.pi
        level.terminal, level.direction = True, -1
        q = solve_ivp(rate, (0, 20), [*P, np.pi + phi], events=level, rtol=1e-11, atol=1e-12)
        return q.y[:, -1], q.t[-1], 2 * f[1]
    for w in deflections:
        start = (3 * w, 24 * w) if start is None else start
        x, _, ok, why = fsolve(lambda x: (lambda y: (y[0], y[1] + w))(shape(*x)[0]), start, xtol=1e-11, full_output=True)
        if ok != 1:
            raise RuntimeError(f"deflection {w}: {why}")
        start = x
        _, s, F = shape(*x)
        result.append((F, x[0], 2 * s))
    return np.array(result)


if __name__ == "__main__":
    w = np.array([0.0898, 0.23819, 0.52019])
    r = solve(np.r_[0.04, 0.0898, 0.16, 0.23819, 0.3, 0.38, 0.45, 0.52019])[[1, 3, 7]]
    for a, b, table in zip(w, r, ((3.97140, 1.01922), (6.67181, 1.13015), (2.96785, 1.54559))):
        print(f"deflection {a}: F {b[0]:.5f} (table 1: {table[0]}), length {b[2]:.5f} ({table[1]}), slope {np.degrees(b[1]):.3f} degrees")

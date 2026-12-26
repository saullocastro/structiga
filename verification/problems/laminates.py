"""Laminates and sandwiches with simple supports: Jones, "Mechanics of Composite Materials"; Reddy, "Mechanics of Laminated Composite Plates and Shells"; Pagano 1970 for three dimensions."""
import exact
import numpy as np
import ritz
from common import Problem, problem, rect, rf, si

E2, H = 7e9, 1e-3
VALUES = dict(a=.5, h=H, E=25 * E2)


def cross(angles, h, E, rho=1600.):
    """Plies of a carbon laminate; the thickness of a ply and the modulus along the fibres are parameters."""
    return si.Laminate([si.Ply(h, si.Value(E, {"E": 1}), E2, .25, .5 * E2, .5 * E2, .2 * E2, angle=x, rho=rho, h_name="h") for x in angles])


def modes(most=60):
    return np.meshgrid(np.arange(1, most, 2), np.arange(1, most, 2))


def plate(n, a, section, theory="thin", held="z"):
    s = si.Shell(rect(a, .5, n, 4), section, theory=theory)
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, held.replace("y" if e[0] == "u" else "x", ""))
        if theory == "shear":
            s.fix_shear(e, "v" if e[0] == "u" else "u")
    if held == "z":
        s.fix("u0v0", "xy"), s.fix("u1v0", "y")
    return s


def bent(D, a, b, q=1.):
    m, n = modes(200)
    x, y = m * np.pi / a, n * np.pi / b
    return (16 * q / np.pi**2 / m / n * (-1.)**((m + n) // 2 - 1) / (D[0, 0] * x**4 + 2 * (D[0, 1] + 2 * D[2, 2]) * x**2 * y**2 + D[1, 1] * y**4)).sum()


@problem
def cross_ply_pressure():
    D = cross((0, 90, 90, 0), H, VALUES["E"]).D
    K, _, F, *_ = ritz.plate((1, 1, 1, 1), .5, .5, D=D, n=14)
    X = .25 * np.array([np.polynomial.legendre.Legendre.basis(i, domain=[0, 1])(.5) for i in range(14)])

    def model(n, a, h, E):
        s = plate(n, a, cross((0, 90, 90, 0), h, E))
        s.add_pressure(1.)
        return s
    return Problem(model, VALUES, rf.Displacement((.5, .5), (0, 0, 1)), ((bent(D, .5, .5), "Navier's series"), (np.kron(X, X) @ np.linalg.solve(K, F), "Ritz")))


@problem
def cross_ply_buckling():
    D = cross((0, 90, 90, 0), H, VALUES["E"]).D
    N = min(np.pi**2 / .25 * (D[0, 0] * m**2 + 2 * (D[0, 1] + 2 * D[2, 2]) + D[1, 1] / m**2) for m in range(1, 5))

    def model(n, a, h, E):
        s = plate(n, a, cross((0, 90, 90, 0), h, E))
        s.add_edge_force("u0", (1, 0, 0)), s.add_edge_force("u1", (-1, 0, 0))
        return s
    return Problem(model, VALUES, rf.BucklingLoad(), ((N, "closed"), (ritz.buckling((1, 1, 1, 1), a=.5, b=.5, D=D), "Ritz")))


@problem
def angle_ply_frequency():
    """Two plies at 45 and -45 degrees, coupled; supports that hold the displacement normal to the edge in the plane."""
    S = cross((45, -45), H, VALUES["E"])
    A, B, D, k, m = S.A, S.B, S.D, np.pi / .5, S.mass[0]
    c = {(i, j): x for i, j, x in ((0, 0, (A[0, 0] + A[2, 2]) * k**2), (0, 1, (A[0, 1] + A[2, 2]) * k**2), (1, 1, (A[1, 1] + A[2, 2]) * k**2), (0, 2, -(3 * B[0, 2] + B[1, 2]) * k**3), (1, 2, -(B[0, 2] + 3 * B[1, 2]) * k**3),
                                           (2, 2, (D[0, 0] + 2 * (D[0, 1] + 2 * D[2, 2]) + D[1, 1]) * k**4))}
    f = np.sqrt((c[2, 2] + (2 * c[0, 1] * c[1, 2] * c[0, 2] - c[1, 1] * c[0, 2]**2 - c[0, 0] * c[1, 2]**2) / (c[0, 0] * c[1, 1] - c[0, 1]**2)) / m)
    # the same from the energy of u = U sin ax cos by, v = V cos ax sin by, w = W sin ax sin by, integrated numerically
    x, w = np.polynomial.legendre.leggauss(20)
    x, w = .25 * (1 + x), .25 * w
    X, Y = (z.ravel() for z in np.meshgrid(x, x))
    s, t, p, q = np.sin(k * X), np.cos(k * X), np.sin(k * Y), np.cos(k * Y)
    O, W = 0 * s, np.outer(w, w).ravel()
    R = np.array([[k * t * q, O, O], [O, k * t * q, O], [-k * s * p, -k * s * p, O], [O, O, k**2 * s * p], [O, O, k**2 * s * p], [O, O, -2 * k**2 * t * q]])
    from scipy.linalg import eigh
    K, M = np.einsum("iaq,ij,jbq,q->ab", R, S.C, R, W), m * np.diag([(s**2 * q**2) @ W, (t**2 * p**2) @ W, (s**2 * p**2) @ W])
    return Problem(lambda n, a, h, E: plate(n, a, cross((45, -45), h, E), held="xyz"), VALUES, rf.Frequency(), ((np.sqrt(eigh(K, M, eigvals_only=True)[0]), "energy"), (f, "closed, Jones, section 5.5, without inertia in the plane")))


def sandwich(h, E):
    """Faces of 1 mm at 0 degrees, a core of the thickness h."""
    f = si.Ply(1e-3, si.Value(E, {"E": 1}), E2, .25, .5 * E2, .5 * E2, .2 * E2, rho=1600.)
    return si.Laminate([f, si.Ply(h, 5e7, 5e7, .3, 2e7, 6e7, 3e7, rho=80., h_name="h"), f])


@problem
def sandwich_pressure():
    """Theory with transverse shear, hard supports; a / h = 23, where three-dimensional elasticity is close."""
    face = (1e-3, 25 * E2, E2, E2, .25, .25, .25, .5 * E2, .5 * E2, .2 * E2, 1600., False)
    layers, S, r, k = [face, (.02, 5e7, 5e7, 5e7, .3, .3, .3, 2e7, 6e7, 3e7, 80., False), face], sandwich(.02, 25 * E2), [0., 0.], []
    for m, n in zip(*(x.ravel() for x in modes(80))):
        q = 16 / np.pi**2 / m / n * (-1.)**((m + n) // 2 - 1)
        w = q * exact.navier(S, .5, .5, m, n)[0][2]
        r[0] += w
        if m + n < 14:                                                  # the first terms in three dimensions, the small rest from the theory of the plate
            w = q * exact.Elasticity(layers, .5, .5, m, n).bend()(0.)[2]
        r[1] += w

    def model(n, a, h, E):
        s = plate(n, a, sandwich(h, E), "shear")
        s.add_pressure(1.)
        return s
    return Problem(model, dict(a=.5, h=.02, E=25 * E2), rf.Displacement((.5, .5), (0, 0, 1)), ((r[0], "Navier's series with shear"), (r[1], "three-dimensional elasticity")), agree=2e-2)

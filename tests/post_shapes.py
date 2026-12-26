"""Models of the post-buckling tests: hinged strip, square plate, ring and a periodic part of a cylinder."""
import numpy as np
from shapes import cylinder, rect, si

E, NU = 70e9, .3


def difference(f, h):
    """Central difference of fourth order."""
    return (8 * (f(h) - f(-h)) - f(2 * h) + f(-2 * h)) / 12 / h


def equal(s, points, axis):
    """The control points move together along an axis."""
    C = np.zeros((len(points) - 1, s.n))
    C[np.arange(len(points) - 1), 3 * points[1:] + axis] = 1
    C[:, 3 * points[0] + axis] = -1
    s.constrain(C)


def net(s):
    return np.arange(s.patch.n).reshape(s.patch.P.shape[:2])


def strip(n=20, p=4, L=1., h=.002):
    """Hinged at both ends, pushed by the Euler load; no Poisson effect."""
    s = si.Shell(rect(L, .05, p, n, 1), si.isotropic(E, 0., h, h_name="h", rho=2700.))
    s.fix("u0"), s.fix("u1", "yz"), s.fix(np.arange(s.patch.n), "y")
    s.add_edge_force("u1", (-np.pi**2 * E * h**3 / 12 / L**2, 0, 0))
    return s


def plate(n=8, p=3, h=.002):
    """Quarter of a hinged square plate 1 x 1 under the classical load; its edges stay straight and can move."""
    s = si.Shell(rect(.5, .5, p, n, n), si.isotropic(E, NU, h, h_name="h", rho=2700.))
    s.symmetry("u0"), s.symmetry("v0"), s.fix("u1", "z"), s.fix("v1", "z")
    equal(s, net(s)[-1], 0), equal(s, net(s)[:, -1], 1)
    s.add_edge_force("u1", (-4 * np.pi**2 * E * h**3 / 12 / (1 - NU**2), 0, 0))
    return s


def ring(n=16, p=4, h=.005, follower=True):
    """Quarter of a ring of the radius 1 under the critical external pressure 3 E I / R^3."""
    s = si.Shell(cylinder(1., 0, np.pi / 2, 0, .05, p, n, 1), si.isotropic(E, 0., h, h_name="h", rho=1.))
    s.symmetry("u0"), s.symmetry("u1"), s.fix(np.arange(s.patch.n), "y")
    s.add_pressure(-3 * E * h**3 / 12, follower=follower)
    return s


def wave(R):
    """Wave number of the classical axisymmetric mode of a cylinder of the thickness 1."""
    return (12 * (1 - NU**2))**.25 / np.sqrt(R)


def sector(R=500., h=1., L=None, R0=500., n=6, p=3, pressure=0.):
    """Part of a long cylinder of the thickness 1 under the classical axial stress: one axisymmetric wave long and as wide, with symmetry at all edges; design parameters R, L and h."""
    q = wave(R0)
    L0 = 2 * np.pi / q
    A = cylinder(R0, 0, L0 / R0, 0, L0, p, n, n)
    P = np.array(A.P)
    dR, dL = P / R0, 0 * P
    dR[..., 1], dL[..., 1] = 0, P[..., 1] / L0
    A = si.Patch(P + (R - R0) * dR + ((L or L0) - L0) * dL, (A.p, A.q), (A.U, A.V), A.w, dP=np.array([dR, dL]), dw=np.zeros((2,) + A.w.shape), names=("R", "L"))
    s = si.Shell(A, si.isotropic(E, NU, h, h_name="h"))
    for e in ("u0", "u1", "v0"):
        s.symmetry(e)
    k = net(s)
    equal(s, k[:, -1], 1)                                       # the loaded end stays plane and does not turn
    C, m = np.zeros((2 * len(k), s.n)), np.arange(len(k))
    for i, c in enumerate((0, 2)):
        C[m + i * len(k), 3 * k[:, -1] + c], C[m + i * len(k), 3 * k[:, -2] + c] = 1, -1
    s.constrain(C)
    s.add_edge_force("v1", (0, -E / R0 / np.sqrt(3 * (1 - NU**2)), 0))
    if pressure:
        s.add_pressure(pressure, follower=True)
    return s

"""Patches used by several tests."""
import glob
import os
import sys

import numpy as np

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python")
if glob.glob(os.path.join(SOURCE, "structiga", "_core*")):        # built in place; else the installed package
    sys.path.insert(0, SOURCE)
for path in ("~/repos/structsolve", "~/structCAD/python"):       # only on the development machine; else the installed packages
    if os.path.isdir(os.path.expanduser(path)):
        sys.path.append(os.path.expanduser(path))
import structiga as si  # noqa: E402

BEZ = {n: [0.0] * (n + 1) + [1.0] * (n + 1) for n in range(1, 8)}


def net(p, q, H):
    """Patch of one element from its homogeneous control points."""
    H = np.asarray(H, float)
    return si.Patch(p, q, BEZ[p], BEZ[q], H[..., :3] / H[..., 3:], H[..., 3])


def rect(a, b, p, n, m, q=None):
    """Rectangle a x b in the plane z = 0."""
    s = si.Patch(1, 1, BEZ[1], BEZ[1], [[[0, 0, 0], [0, b, 0]], [[a, 0, 0], [a, b, 0]]])
    return s.refine((p, q or p), (n, m))


def arc(R, a, b):
    """Homogeneous points (x, y, w) of the arc from the angle a to b, less than 180 degrees."""
    c, m = np.cos((b - a) / 2), (a + b) / 2
    return np.array([[R * np.cos(a), R * np.sin(a), 1], [R * np.cos(m), R * np.sin(m), c], [R * np.cos(b), R * np.sin(b), 1]])


def roof(R, half, L, p, n, m, y0=0.0):
    """Cylindrical roof, axis y, arc over u from the angle -half to half about the top, length over v from y0."""
    A = arc(R, np.pi / 2 + half, np.pi / 2 - half)
    return net(2, 1, [[(x, w * y, z, w) for y in (y0, y0 + L)] for x, z, w in A]).refine((p, p), (n, m))


def quarter_roof(R, half, L, p, n, m):
    """Quarter of the roof: from the top (u0) to the side (u1), length over v from the middle (v0) to the end (v1)."""
    A = arc(R, np.pi / 2, np.pi / 2 - half)
    return net(2, 1, [[(x, w * y, z, w) for y in (0, L)] for x, z, w in A]).refine((p, p), (n, m))


def hemisphere(R, top, p, n, m):
    """Quarter of a hemisphere from the equator (v0) up to the latitude `top`; u goes from the x axis to the y axis."""
    a, b = arc(R, 0, top), arc(1, 0, np.pi / 2)
    return net(2, 2, [[(r * x, r * y, w * z, w * v) for r, z, v in a] for x, y, w in b]).refine((p, p), (n, m))


def annulus(a, b, p, n, m):
    """Complete ring slit along the x axis, one patch: u around (degree 5), v from the radius a to b.

    The circle is q^2 / |q|^2 with the complex quadratic q through 1, i, -1, of degree 4, raised to 5 for positive weights."""
    q = np.array([1, 1j, -1])
    c = np.array([1, 2, 1])
    Q, W = np.convolve(c * q, c * q), np.convolve(c * q, c * q.conj()).real
    d = np.array([1, 4, 6, 4, 1])
    H = np.array([Q.real / d, Q.imag / d, W / d]).T
    H = np.array([(k * H[max(k - 1, 0)] + (5 - k) * H[min(k, 4)]) / 5 for k in range(6)])
    return net(5, 1, [[(r * x, r * y, 0, w) for r in (a, b)] for x, y, w in H]).refine((5, p), (n, m))


def flat(O, a, b, p=3, n=3, m=3, **k):
    """Plane patch from the corner O with the sides a (along u) and b (along v)."""
    O, a, b = (np.array(x, float) for x in (O, a, b))
    return si.Patch(1, 1, BEZ[1], BEZ[1], [[O, O + b], [O + a, O + a + b]], **k).refine((p, p), (n, m))


def cylinder(R, a, b, y0, y1, p, n, m):
    """Part of a cylinder with the axis y: over u from the angle a to b, measured from the top, over v from y0 to y1."""
    return net(2, 1, [[(x, w * y, z, w) for y in (y0, y1)] for x, z, w in arc(R, np.pi / 2 - a, np.pi / 2 - b)]).refine((p, p), (n, m))


def disc(p, n, a=1.):
    """Quarter of a disc in polar parameters: u leads from the centre, the pole u0, to the edge u1."""
    P, w = np.zeros((2, 3, 3)), np.ones((2, 3))
    P[1], w[:, 1] = [[a, 0, 0], [a, a, 0], [0, a, 0]], np.sqrt(.5)
    return si.Patch(1, 2, [0, 0, 1, 1], [0, 0, 0, 1, 1, 1], P, w).refine((p, p), elements=(n, n))

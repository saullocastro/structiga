"""Plates: Timoshenko and Woinowsky-Krieger, "Theory of Plates and Shells"; Timoshenko and Gere, "Theory of Elastic Stability"; Leissa, "Vibration of Plates", NASA SP-160 (1969)."""
import numpy as np
import ritz
from common import Problem, isotropic, problem, rect, rf, si

NU = .3
VALUES = dict(a=1., h=1e-3, E=1e7)
D = lambda v: v["E"] * v["h"]**3 / 12 / (1 - NU**2)
EDGES = "u0", "u1", "v0", "v1"


def plate(held, n, a, h, E, b=1., load=None, p=4, rho=1.):
    s = si.Shell(rect(a, b, n, p), isotropic(E, h, rho=rho))
    for e, k in zip(EDGES, held):
        if k:
            s.clamp(e) if k == 2 else s.fix(e)
    if load:
        load(s)
    return s


def bending(held, uv, refs, **k):
    q = 1e-6
    return Problem(lambda n, **v: plate(held, n, **v, load=lambda s: s.add_pressure(q)), VALUES, rf.Displacement(uv, (0, 0, 1)), refs, scale=lambda r, v: r * D(v) / q / v["a"]**4, **k)


def navier(point=False):
    m = np.arange(1, 400, 2)
    x, y = np.meshgrid(m, m)
    s = np.sin(x * np.pi / 2) * np.sin(y * np.pi / 2)
    return (4 / np.pi**4 / (x**2 + y**2)**2).sum() if point else (16 / np.pi**6 * s / (x * y * (x**2 + y**2)**2)).sum()


def levy():
    m = np.arange(1, 60, 2)
    a = m * np.pi / 2
    return 5 / 384 - 4 / np.pi**5 * ((-1.)**((m - 1) // 2) / m**5 * (a * np.tanh(a) + 2) / 2 / np.cosh(a)).sum()


@problem
def supported_pressure():
    return bending((1, 1, 1, 1), (.5, .5), ((navier(), "Navier's series"), (levy(), "Levy's series"), (.004062, "MacNeal and Harder 1985, table 4")))


@problem
def clamped_pressure():
    K, _, F, *_ = ritz.plate((2, 2, 2, 2))
    c = np.linalg.solve(K, F)
    X = .5**4 * np.array([np.polynomial.legendre.Legendre.basis(i, domain=[0, 1])(.5) for i in range(12)])
    return bending((2, 2, 2, 2), (.5, .5), ((np.kron(X, X) @ c, "Ritz, 12 x 12 polynomials"), (.00126, "MacNeal and Harder 1985, table 4")), agree=6e-3)


@problem
def supported_point_load():
    return Problem(lambda n, **v: plate((1, 1, 1, 1), n, **v, load=lambda s: s.add_point_force((.5, .5), (0, 0, 1e-6))), VALUES, rf.Displacement((.5, .5), (0, 0, 1)), ((navier(True), "Navier's series"), (.0116, "MacNeal and Harder 1985, table 4")),
                   scale=lambda r, v: r * D(v) / 1e-6 / v["a"]**2, meshes=(4, 8, 16, 32))


def vibration(held, i, refs, **k):
    return Problem(lambda n, **v: plate(held, n, **v), VALUES, rf.Frequency(i), refs, scale=lambda r, v: r * v["a"]**2 * np.sqrt(v["h"] / D(v)), **k)


@problem
def supported_frequency():
    return vibration((1, 1, 1, 1), 0, ((2 * np.pi**2, "closed"), (ritz.frequency((1, 1, 1, 1)), "Ritz"), (19.7392, "Leissa")))


@problem
def clamped_frequency():
    return vibration((2, 2, 2, 2), 0, ((ritz.frequency((2, 2, 2, 2)), "Ritz"), (35.992, "Leissa, quoted by Narita 1980")))


@problem
def cantilever_frequency():
    return vibration((2, 0, 0, 0), 1, ((ritz.frequency((2, 0, 0, 0), 1, n=16), "Ritz"), (8.525, "Leissa, quoted in arXiv:2102.05088")), agree=5e-3)


def squeeze(s):
    """Unit compression along x that leaves the plate free to widen."""
    s.add_edge_force("u0", (1, 0, 0)), s.add_edge_force("u1", (-1, 0, 0))


def shear(s):
    for e, f in zip(EDGES, ((0, -1, 0), (0, 1, 0), (-1, 0, 0), (1, 0, 0))):
        s.add_edge_force(e, f)


def flat(held, n, load, **v):
    """Plate held normal to its plane at its edges, and at two corners in its plane."""
    s = si.Structure([si.Shell(rect(v["a"], 1., n, 4), isotropic(v["E"], v["h"]))])
    for e, k in zip(EDGES, held):
        s.shells[0].fix(e, "z")
        if k == 2:
            s.add_support(edge(s.shells[0].patch, e), "", rotation=True)
    s.shells[0].fix("u0v0", "xy"), s.shells[0].fix("u1v0", "y")
    load(s.shells[0])
    return s


def edge(patch, name, m=6):
    """Gauss points along an edge."""
    k = "uv".index(name[0])
    x = np.unique((patch.U, patch.V)[1 - k])
    t, w = np.polynomial.legendre.leggauss(m)
    t, w = (x[:-1, None] + np.diff(x)[:, None] * (1 + t) / 2).ravel(), (np.diff(x)[:, None] * w / 2).ravel()
    uv, r = np.zeros((2, len(t), 2))
    uv[:, k], uv[:, 1 - k], r[:, 1 - k] = float(name[1]), t, 1
    return si.Curve(0, uv, r, w)


@problem
def supported_compression():
    return Problem(lambda n, **v: flat((1, 1, 1, 1), n, squeeze, **v), VALUES, rf.BucklingLoad(), ((4., "closed"), (ritz.buckling((1, 1, 1, 1)) / np.pi**2, "Ritz")), scale=lambda r, v: r * v["a"]**2 / D(v) / np.pi**2)


@problem
def clamped_compression():
    return Problem(lambda n, **v: flat((2, 2, 2, 2), n, squeeze, **v), VALUES, rf.BucklingLoad(), ((ritz.buckling((2, 2, 2, 2)) / np.pi**2, "Ritz"), (10.074, "Levy, quoted in NACA Report 848")), scale=lambda r, v: r * v["a"]**2 / D(v) / np.pi**2)


@problem
def supported_shear():
    return Problem(lambda n, **v: flat((1, 1, 1, 1), n, shear, **v), VALUES, rf.BucklingLoad(), ((ritz.buckling((1, 1, 1, 1), 2, n=14) / np.pi**2, "Ritz"), (9.35, "NACA TN 1222")), scale=lambda r, v: abs(r) * v["a"]**2 / D(v) / np.pi**2, agree=3e-3)

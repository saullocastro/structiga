"""Shells: roof, cylinders, hemisphere, tank, and the stress at a hole."""
import cylinder
import numpy as np
import revolution
import scipy.linalg as la
from common import Problem, isotropic, problem, rf, sc, si
from structiga import measures
from structiga.transfer import PressurePoints

HOOP = np.pi / 2


def tube(R, a, b, length):
    """Part of a cylinder about the axis y between two angles, u around and v along; the radius is a parameter."""
    m = sc.Model(R=R)
    return si.Patch.from_face(m.arc(m["R"], a, b, normal=(0, -1, 0), xdir=(1, 0, 0)).extrude((0, length, 0)).faces[0])


def dome(R, hole):
    """Quarter of a hemisphere about the axis z with a hole of the polar angle `hole` at the top."""
    m = sc.Model(R=R)
    return si.Patch.from_face(m.arc(m["R"], 0, HOOP - hole, normal=(0, -1, 0), xdir=(1, 0, 0)).revolve(HOOP).faces[0])


@problem
def scordelis_lo():
    """Thin shells converge to 0.3006 (arXiv:2007.00075, Table 1, and the isogeometric solution quoted there). MacNeal and Harder took 0.3024 to normalise their tables; it is no solution of a theory."""
    v, half = dict(R=25., h=.25, E=4.32e8), np.radians(40)

    def model(n, R, h, E):
        s = si.Shell(tube(R, HOOP - half, HOOP, 25.).refine(4, n), isotropic(E, h, 0.))
        s.fix("v0", "xz"), s.symmetry("v1"), s.symmetry("u1"), s.add_surface_force((0, 0, -90.))
        return s
    return Problem(model, v, rf.Displacement((0, 1), (0, 0, -1)), ((-cylinder.roof(25, 50, half, .25, 4.32e8, 0., 90.), "Fourier series"), (.3006, "arXiv:2007.00075"), (.3024, "MacNeal and Harder 1985, a number to normalise with")), agree=7e-3)


def octant(n, R, h, E, length=300., rho=1., nu=.3):
    s = si.Shell(tube(R, 0, HOOP, length).refine(4, n), isotropic(E, h, nu, rho))
    s.fix("v0", "xz"), s.symmetry("v1"), s.symmetry("u0"), s.symmetry("u1")
    return s


@problem
def pinched_cylinder():
    """The usual reference 1.8248e-5 is not the limit of thin shells."""
    def model(n, **v):
        s = octant(n, **v)
        s.add_point_force((0, 1), (-.25, 0, 0))
        return s
    return Problem(model, dict(R=300., h=3., E=3e6), rf.Displacement((0, 1), (-1, 0, 0)), ((cylinder.pinched(300, 600, 3, 3e6, .3), "Fourier series"), (1.8248e-5, "Belytschko et al. 1985, quoted by Ko et al. 2017")), meshes=(8, 16, 32, 48), agree=3e-3)


@problem
def pinched_hemisphere():
    def model(n, R, h, E):
        s = si.Shell(dome(R, np.radians(18)).refine(4, n), isotropic(E, h))
        s.symmetry("u0"), s.symmetry("u1"), s.fix("u0v0", "z")
        s.add_point_force((0, 0), (1, 0, 0)), s.add_point_force((1, 0), (0, -1, 0))
        return s
    return Problem(model, dict(R=10., h=.04, E=6.825e7), rf.Displacement((0, 0), (1, 0, 0)), ((revolution.pinched_hemisphere(terms=160), "Fourier series, shell of revolution"), (.0940, "MacNeal and Harder 1985, a number to normalise with"), (.093, "Simo, Fox and Rifai 1989")), agree=7e-3)


@problem
def cylinder_frequency():
    """A quarter of the circumference and half of the length, so an even number of waves around and one half wave along."""
    E, nu, h, rho = 2.1e11, .3, 1e-2, 7800.
    n = min(range(2, 9, 2), key=lambda n: cylinder.frequency(1., 4., h, E, nu, rho, 1, n))
    S = revolution.Revolution([revolution.tube(1., 4.)], n)
    P, K = np.array([q(2 * S.s[0] / 4 - 1) for q in S.poly]), np.einsum("iaq,ij,jbq,q->ab", S.B[0], cylinder.law(E, nu, h), S.B[0], S.w[0])
    M, Z = np.kron(np.eye(3), rho * h * P * S.w[0] @ P.T), la.null_space(np.concatenate([S.at(0, x)[:2] for x in (-1, 1)]))
    second = np.sqrt(la.eigh(Z.T @ K @ Z, Z.T @ M @ Z, eigvals_only=True)[0])
    return Problem(lambda n, R, h, E: octant(n, R, h, E, 2., rho), dict(R=1., h=h, E=E), rf.Frequency(), ((cylinder.frequency(1., 4., h, E, nu, rho, 1, n), f"Fourier series, {n} waves"), (second, "polynomials along the meridian")))


@problem
def cylinder_axial_buckling():
    """Classical load E h^2 / (R sqrt(3 (1 - nu^2))), less at few waves around; the ends stay free to widen before buckling, nu = 0."""
    R, h, E, length = 1., .02, 1e9, 1.
    N = cylinder.axial_buckling(R, length, h, E, 0., waves=range(0, 20, 2), halves=range(1, 30, 2))

    def model(n, **v):
        s = octant(n, **v, length=length / 2, nu=0.)
        s.add_edge_force("v0", (0, -1, 0))
        return s
    return Problem(model, dict(R=R, h=h, E=E), rf.BucklingLoad(), ((N, "Fourier series"), (E * h**2 / R / 3**.5, "classical")), meshes=(6, 12, 24), agree=5e-2, tol=3e-3)


@problem
def water_tank():
    """Clamped at the bottom, free at the top; Timoshenko, article 118: a beam on an elastic foundation."""
    from scipy.integrate import solve_bvp
    R, H, h, E, nu, g = 5., 4., .02, 2e11, .3, 1e4
    D = E * h**3 / 12 / (1 - nu**2)
    q = solve_bvp(lambda s, y: np.array([y[1], y[2], y[3], (g * s - E * h / R**2 * y[0]) / D]), lambda a, b: np.r_[a[2], a[3], b[0], b[1]], np.linspace(0, H, 400), np.zeros((4, 400)), tol=1e-10, max_nodes=10**5)
    S = revolution.Revolution([revolution.tube(R, H)], 0)
    a = S.solve(cylinder.law(E, nu, h), -S.pressure(lambda i, s: g * s), [*S.at(0, 1), S.at(0, 1, 1)[0]])

    def model(n, R, h, E):
        s = si.Shell(tube(R, 0, HOOP, H).refine(4, (2, n)), isotropic(E, h, nu))
        s.clamp("v0"), s.symmetry("u0"), s.symmetry("u1")
        z = np.array([(5 * np.cos(t), y, 5 * np.sin(t)) for t in (0, .8, 1.5) for y in (0., 1.7, H)])
        s.add_transfer(PressurePoints(z), g * z[:, 1])
        return s
    return Problem(model, dict(R=R, h=h, E=E), rf.Displacement((0, .2), (1, 0, 0)), ((S.at(0, .6)[0] @ a, "shell of revolution"), (float(q.sol(.8 * H)[0]), "beam on elastic foundation")), meshes=(8, 16, 32))


def hole(d=.1, terms=14):
    """Stress along the tension at the distance r from the middle, across the tension, in a square plate of side 1 with a hole of the diameter d: Airy's function as a series of Michell, sides by least squares."""
    a, m = d / 2, np.arange(2, 2 * terms, 2)
    b = .5                                                              # scales the powers

    def stress(r, t):
        c, s, R = np.cos(m[:, None] * t), np.sin(m[:, None] * t), r / b
        n, A = m[:, None], a / b
        rr, tt, rt = [np.stack([1 / R**2, 0 * R + 2]).T], [np.stack([-1 / R**2, 0 * R + 2]).T], [np.zeros((len(R), 2))]
        for k, f in ((n, 0), (-n, 0), (n + 2, 1), (2 - n, 1)):          # phi = R^k cos(n t)
            P = R**(k - 2.) * np.where(k - 2 < 0, A**(2. - k), 1.)
            rr.append(((k - n**2) * P * c).T), tt.append((k * (k - 1) * P * c).T), rt.append((n * (k - 1) * P * s).T)
        return [np.concatenate(x, 1) for x in (rr, tt, rt)]
    t = np.linspace(0, np.pi / 2, 60)
    rr, _, rt = stress(a + 0 * t, t)
    y = np.linspace(0, .5, 60)
    rows, rhs = [30 * rr, 30 * rt], [0 * t, 0 * t]
    for X, Y, load in ((.5 + 0 * y, y, 1.), (y, .5 + 0 * y, 0.)):
        r, w = np.hypot(X, Y), np.arctan2(Y, X)
        s = stress(r, w)
        c, z = np.cos(w)[:, None], np.sin(w)[:, None]
        xx, yy, xy = s[0] * c**2 + s[1] * z**2 - 2 * s[2] * c * z, s[0] * z**2 + s[1] * c**2 + 2 * s[2] * c * z, (s[0] - s[1]) * c * z + s[2] * (c**2 - z**2)
        rows += [xx if load else yy, xy]
        rhs += [load + 0 * y, 0 * y]
    q = np.linalg.lstsq(np.concatenate(rows), np.concatenate(rhs), rcond=1e-13)[0]
    return lambda r: (stress(np.array([r]), np.array([np.pi / 2]))[1] @ q)[0]


@problem
def hole_in_tension():
    """Stress beside the hole of a plate ten times as wide, where it is twice the applied one."""
    def model(n, a, h, E):
        m = sc.Model(a=a)
        s = si.Structure.from_shape(m.rect(.5, .5) - m.disk(m["a"]), isotropic(E, h, direction=(1, 0, 0)), size=.5 / n)
        s.symmetry(lambda e: abs(e.midpoint[0]) < 1e-9, (1, 0, 0)), s.symmetry(lambda e: abs(e.midpoint[1]) < 1e-9, (0, 1, 0))
        s.add_edge_force(lambda e: abs(e.midpoint[0] - .5) < 1e-9, (.01, 0, 0))
        s.fix((.5, .5, 0), "z")
        return s.refined((0, .05, 0), distance=.03)
    q, r = hole(), .05 / .06
    return Problem(model, dict(a=.05, h=.01, E=1.), rf.PointResult(measures.stress("11"), (.12, 1)), ((q(.06), "Airy's function, series"), ((2 + r**2 + 3 * r**4) / 2, "Kirsch, infinite plate")), agree=4e-2, meshes=(8, 16, 32), tol=1e-3)

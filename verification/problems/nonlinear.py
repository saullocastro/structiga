"""Large displacements, contact and flutter."""
import os
import sys

import numpy as np
from common import Problem, isotropic, problem, rect, sc, si
from scipy.integrate import solve_bvp
from shells import HOOP, tube
from structiga.quasistatic import ContactForce

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import follower_columns  # noqa: E402
import panel_flutter  # noqa: E402

BEAM = dict(a=1., h=.01, E=1.2e7)


def strip(n, a, h, E, b=.1, **k):
    s = si.Shell(rect(a, b, (n, 1), 4), isotropic(E, h, 0., **k))
    s.clamp("u0")
    return s


def elastica(P, M=0.):
    """End (x, z) of a cantilever of length 1 and EI = 1 under a dead force P across and a moment M; the axis does not stretch."""
    r = solve_bvp(lambda s, y: np.array([np.cos(y[2]), np.sin(y[2]), y[3], -P * np.cos(y[2])]), lambda a, b: np.array([a[0], a[1], a[2], b[3] - M]), np.linspace(0, 1, 60), np.array([[s, 0, 0, 0] for s in np.linspace(0, 1, 60)]).T, tol=1e-9)
    return r.y[0, -1], r.y[1, -1]


@problem
def cantilever_large_force():
    """P L^2 / EI = 10. Mattiasson 1981 (doi:10.1002/nme.1620170113) gives 0.81061 from elliptic integrals."""
    P = 10 * 1.2e7 * .01**3 / 12

    def goal(s):
        s.add_edge_force("u1", (0, 0, P))
        return s.nonlinear(initialInc=.1).displacement_gradient((1, .5), (0, 0, 1))
    return Problem(strip, BEAM, goal, ((elastica(10.)[1], "elastica"), (.81061, "Mattiasson 1981")), tol=2e-3)


@problem
def cantilever_rolled_up():
    """A moment pi EI / L bends the strip to half a circle; the end is 2 L / pi above the clamp.
    The limit of the shell is lower by (h / R)^2 / 4 = 2.47e-4, R = L / pi: resultants act on the stretched surface in its theory of small strains, not in the beam."""
    M = np.pi * 1.2e7 * .01**3 / 12

    def goal(s):
        s.add_edge_moment("u1", M)
        return s.nonlinear(initialInc=.1).displacement_gradient((1, .5), (0, 0, 1))
    return Problem(strip, BEAM, goal, ((2 / np.pi, "circle"), (elastica(0., np.pi)[1], "elastica")), scale=lambda r, v: abs(r), tol=2e-3, meshes=(6, 12, 24))


@problem
def slit_annulus():
    """Sze, Liu and Lo 2004 (doi:10.1016/j.finel.2003.11.001): 17.528 with shell elements; 17.473 with a Kirchhoff-Love isogeometric code.
    The warning about a jump is right: on these coarse meshes the path has a small limit point (4 elements: at the load factor 0.953), after which the load rises again.
    Plain Newton steps pass it; the mixed ones stop there with 6 elements."""
    def model(n, a, h, E):
        m = sc.Model(a=a)
        faces = []
        for x in HOOP * np.arange(4):
            c, z = np.cos(x), np.sin(x)
            faces.append(m.nurbs_face([[(r * p, r * q, 0) for r in (m["a"], 10.)] for p, q in ((c, z), (c - z, z + c), (-z, c))], (2, 1), weights=[[1, 1], [.5**.5] * 2, [1, 1]]))
        s = [si.Shell(si.Patch.from_face(f.faces[0]).refine(4, (n, max(n // 2, 2))), isotropic(E, h, 0.)) for f in faces]
        t = si.Structure(s, joints="none")
        for i in range(3):
            t.join((i, "u1"), (i + 1, "u0"))
        s[0].clamp("u0"), s[3].add_edge_force("u1", (0, 0, .8))
        return t

    def goal(t):
        return t.nonlinear(initialInc=.1, maxNumIter=80, too_slow_TOL=-1e9, mixed=False).displacement_gradient((1, 1), (0, 0, 1), shell=3)
    return Problem(model, dict(a=6., h=.03, E=21e6), goal, ((17.473, "Kirchhoff-Love, PENGoLINS"), (17.528, "Sze, Liu and Lo 2004")), meshes=(4, 6), tol=4e-3, agree=4e-3)


@problem
def hinged_panel():
    """Limit load of a cylindrical panel with a force in its middle, a quarter; Sze, Liu and Lo 2004: 0.7421 times 3000 for h = 12.7; Quad4 and Tria3 of structfea 0.7425."""
    def model(n, R, h, E):
        s = si.Shell(tube(R, HOOP - .1, HOOP, 254.).refine(4, n), isotropic(E, h))
        s.fix("u0"), s.symmetry("u1"), s.symmetry("v1"), s.add_point_force((1, 1), (0, 0, -750.))
        return s

    def goal(s):
        return s.nonlinear("arc_length_crisfield", initialInc=.1, maxInc=.2, maxArcLength=30., stop_criterion=falls).limit_point(0).gradient()
    return Problem(model, dict(R=2540., h=12.7, E=3102.75), goal, ((.7421, "Sze, Liu and Lo 2004"), (.7425, "structfea")), meshes=(4, 8), tol=2e-3)


def falls(an):
    return len(an.increments) > 2 and an.increments[-1] < an.increments[-2]


def pressed_ring(d):
    """Force per EI on a quarter of a ring of radius 1 whose top goes down by d, large rotations."""
    def f(s, y, p):                                                     # x, z, angle of the tangent, curvature
        V = p[0]
        return np.array([np.cos(y[2]), np.sin(y[2]), y[3], V * np.cos(y[2])])
    s = np.linspace(0, np.pi / 2, 200)
    r = solve_bvp(f, lambda a, b, p: np.array([a[1], a[2] - np.pi / 2, b[0], b[2] - np.pi, b[1] - (1 - d)]), s, np.array([np.cos(s), np.sin(s), np.pi / 2 + s, 1 + 0 * s]), [d], tol=1e-9)
    return abs(r.p[0])


@problem
def ring_between_plates():
    """Two rigid plates press a thin ring, a quarter; F / 2 = EI d / (R^3 (pi / 4 - 2 / pi)) for a small way d of each plate.
    The number of watched points is given: with density="auto" the error only stays below the 2 % that are its aim, here 0.6 %, and does not fall with every mesh."""
    d, b, EI = 1e-4, .1, 1e7 * .01**3 / 12 * .1

    def model(n, R, h, E):
        s = si.Shell(tube(R, 0, HOOP, b).refine(4, (n, 1)), isotropic(E, h, 0.))
        s.symmetry("u0"), s.symmetry("u1"), s.fix("v0", "y")
        top = si.contact.Plane((0, 0, si.Value(R + h / 2, {"R": 1, "h": .5})), (0, 0, -1))
        s.add_contact(top.moving(lambda t: (0, 0, -d * t)), density=(16, 1))
        return s

    def goal(s):
        return s.quasistatic((0., 1.)).gradient(ContactForce((0, 0, 1)), time=1.)
    return Problem(model, dict(R=1., h=.01, E=1e7), goal, ((d * EI / (np.pi / 4 - 2 / np.pi), "bending of a thin ring"), (pressed_ring(d) * EI, "elastica")), scale=lambda r, v: abs(r), tol=1e-3, slope=2e-2, agree=5e-3)


@problem
def panel_in_supersonic_flow():
    """Critical pressure b a^3 / D of a square panel; Dowell's 512.6."""
    def model(n, a, h, E):
        s = si.Shell(rect(a, 1., n, 4), isotropic(E, h))
        for e in ("u0", "u1", "v0", "v1"):
            s.fix(e)
        return s

    def goal(s):
        f = s.without_loads()
        f.add_flow((1, 0, 0), 1.)
        return s.panel_flutter(f, vary="slope").gradient()
    return Problem(model, dict(a=1., h=1e-3, E=1e7), goal, ((panel_flutter.flutter("S")[0], "Galerkin"), (512.651, "Pany 2023, table 1")), scale=lambda r, v: r * v["a"]**3 * 12 * (1 - .09) / v["E"] / v["h"]**3)


@problem
def follower_column():
    """Beck's column: a force that follows the end; 20.05 EI / L^2."""
    def goal(s):
        s.add_edge_force("u1", (-1, 0, 0), follower=True)
        return s.flutter().gradient()
    return Problem(lambda n, **v: strip(n, **v, rho=1.), BEAM, goal, ((follower_columns.critical("beck"), "equation of the beam"), (20.05, "Beck 1952, quoted in arXiv:1611.03886")), scale=lambda r, v: r * v["a"]**2 * 12 / v["E"] / v["h"]**3)

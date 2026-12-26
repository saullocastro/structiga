"""Structures from CAD shapes: stiffened panel, wing box, tank with a dome."""
import os
import sys

import cylinder
import numpy as np
import revolution
from common import Problem, isotropic, problem, rf, sc, si
from scipy.optimize import brentq
from shells import HOOP

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import strips  # noqa: E402



def at(k, x):
    """Rule for the edges in the plane where the coordinate k is x."""
    return lambda e: abs(e.midpoint[k] - x) < 1e-9 and abs(e.point_at(0.)[k] - x) < 1e-9


def stiffened(n, b, h, E):
    """The panel with three blades of `strips`, whose first frequency is 0, as it can slide along x; both ends keep their cross-section. b: height of the blades, h: thickness of the skin."""
    m, X = sc.Model(b=b), strips.section("panel")[0]
    y = sorted({p[0] for n, p in X.items() if abs(p[1]) < 1e-12})
    blades = sorted({p[0] for n, p in X.items() if p[1] > 0})
    skin = m.rect(strips.A, y[-1] - y[0], origin=(0, y[0], 0)).tag("skin")
    parts = [m.line((0, x, 0), (strips.A, x, 0)).extrude((0, 0, m["b"])).tag("blade") for x in blades]
    s = si.Structure.from_shape(m.fragment([skin, *parts]), {"skin": isotropic(E, h, strips.NU, strips.RHO), "blade": si.isotropic(si.Value(E, {"E": 1}), strips.NU, blade(), strips.RHO)}, size=.6 / n, degree=4, coupling="nitsche")
    for x in (0., strips.A):
        s.fix(at(0, x), "yz")
    s.fix(at(1, y[0]), "yz"), s.fix(at(1, y[-1]), "z")
    return s


def blade():
    return next(h for a, b, h, q, l, t in strips.section("panel")[1] if abs(t[1]) > .5)


def plate_thickness():
    return next(h for a, b, h, q, l, t in strips.section("panel")[1] if abs(t[1]) < .5)


@problem
def stiffened_panel():
    """Lowest frequency of a skin with three blades, exact solution of the strips by polynomials and by the exponential of their differential equations."""
    r = strips.exact("panel")
    x = r["frequency"]
    second = brentq(lambda w: strips.stiffness("panel", 1, 0., w * w), x * .999, x * 1.001)
    height = max(p[1] for p in strips.section("panel")[0].values())
    return Problem(stiffened, dict(b=height, h=plate_thickness(), E=strips.E), rf.Frequency(1), ((x, "polynomials in the strips"), (second, "exact stiffness of the strips")), meshes=(6, 12, 24))


@problem
def box_beam_in_torsion():
    """Square tube, clamped, with a rib at its end where the shear flow of a torque acts. A square tube of one thickness does not warp, so Bredt's theory holds up to the clamp."""
    L, b, T, E, h = 2., .2, 1000., 70e9, 2e-3
    q = T / 2 / b**2

    def model(n, L, h, E):
        m = sc.Model(L=L)
        P = [(0, 0, 0), (0, b, 0), (0, b, b), (0, 0, b)]
        walls = [m.line(P[i], P[(i + 1) % 4]).extrude((m["L"], 0, 0)) for i in range(4)]
        rib = m.rect(b, b, origin=(m["L"], 0, 0), normal=(1, 0, 0), xdir=(0, 1, 0))
        s = si.Structure.from_shape(m.fragment([*walls, rib]), isotropic(E, h), size=.404 / n)                      # not a divisor of the length, so the mesh does not change with it
        s.clamp(at(0, 0.))
        for k, x, f in ((1, 0., (0, 0, -q)), (1, b, (0, 0, q)), (2, 0., (0, q, 0)), (2, b, (0, -q, 0))):
            s.add_edge_force(lambda e, k=k, x=x: at(0, L)(e) and at(k, x)(e), f)
        return s
    G = E / 2.6
    return Problem(model, dict(L=L, h=h, E=E), rf.Compliance(), ((T**2 * L / G / (b**3 * h + 4 * b * h**3 / 3), "Bredt, and the torsion of the walls"), (T**2 * L / G / (b**3 * h), "Bredt")), meshes=(4, 8), tol=5e-3)


@problem
def tank_with_dome():
    """Cylinder with a hemisphere under internal pressure, one eighth: radial displacement at the joint; Timoshenko, article 117: the mean of the membrane solutions."""
    R, H, h, E, nu, p = 1., 1., 5e-3, 2e11, .3, 1e6
    S = revolution.Revolution([revolution.sphere(R, 1e-9, HOOP), revolution.tube(R, H)], 0, 60)
    a = S.solve(cylinder.law(E, nu, h), -S.pressure(lambda i, s: p + 0 * s), [S.at(1, 1)[2], S.at(1, 1, 1)[0], S.at(0, -1)[0], *S.at(0, 1)[1:2], *S.at(1, 1)[1:2]])

    def model(n, R, h, E):
        m = sc.Model(R=R)
        dome = m.arc(m["R"], 0, HOOP, (0, 0, H), normal=(0, -1, 0), xdir=(1, 0, 0)).revolve(HOOP)
        s = si.Structure.from_shape(m.fragment([m.line((m["R"], 0, 0), (m["R"], 0, H)).revolve(HOOP), dome]), isotropic(E, h), size=HOOP / n)
        for k, normal in enumerate(np.eye(3)):
            s.symmetry(at(k, 0.), normal)
        for i, x in enumerate(s.shells):                                # the normals of the faces decide the sign of a pressure
            X, _, _, N = frame(x.patch)
            x.add_pressure(p * np.sign(N @ (X - (0, 0, min(X[2], H)))))
        return s

    def goal(s):
        i = next(i for i, x in enumerate(s.shells) if np.ptp(x.patch.P[..., 2]) > .9 and x.patch.P[..., 2].max() < H + 1e-9)
        uv = next(u for u in ((0, 0), (1, 0), (0, 1), (1, 1)) if np.allclose(s.shells[i].patch.evaluate(u)[0, 1:], (0, H)))
        return s.static().displacement_gradient(uv, (1, 0, 0), shell=i)
    return Problem(model, dict(R=R, h=h, E=E), goal, ((S.at(0, 1)[0] @ a, "shell of revolution"), (p * R**2 / E / h * ((1 - nu / 2) + (1 - nu) / 2) / 2, "Timoshenko")), agree=2e-2, meshes=(6, 12, 24))


def frame(patch):
    """Point, tangents and normal in the middle of a patch."""
    X, a, b = (f @ patch.P.reshape(-1, 3) for f in patch.functions((.5 * (patch.U[0] + patch.U[-1]), .5 * (patch.V[0] + patch.V[-1])))[:3])
    return X[0], a[0], b[0], np.cross(a[0], b[0])

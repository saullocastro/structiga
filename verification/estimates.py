"""Estimated errors against true ones on eight structures and more, for all results: python verification/estimates.py [names]

The references are graded overkill meshes of a higher degree with the correction for the penalty of the joints; 'own change' is the change of the reference by its own last refinement, relative to the result: it shows to which size true errors mean anything."""
import os
import sys
import warnings

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "..", "python"), os.path.join(here, "..", "tests"), here]
from shapes import cylinder, flat, si  # noqa: E402
from structiga import measures as ms, refinement as rf  # noqa: E402

E, NU, RHO = 70e9, .3, 2700.
iso = lambda h: si.isotropic(E, NU, h, RHO)


def plate(p, n):                                                # supported, uniform tension of the opposite sign along x, pressure
    s = si.Shell(flat((0, 0, 0), (1, 0, 0), (0, .7, 0), p, n, n), iso(.01))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "z")
    s.fix("u0", "x"), s.fix("v0", "y"), s.add_edge_force("u1", (-1e3, 0, 0)), s.add_pressure(1.)
    return s, (.5, .5)


def cantilever(p, n):                                           # clamped at one side: singular corners
    s = si.Shell(flat((0, 0, 0), (1, 0, 0), (0, .5, 0), p, 2 * n, n), iso(.01))
    s.clamp("u0"), s.add_edge_force("u1", (-1., 0, .01))
    return s, (.4, .5)


def roof(p, n):                                                 # Scordelis-Lo with an end force for the buckling
    h = np.radians(40)
    s = si.Shell(cylinder(25, -h, h, 0, 50, p, n, n), si.isotropic(4.32e8, .0, .25, 1.))
    for e in ("v0", "v1"):
        s.fix(e, "xz")
    s.fix("v0", "y"), s.add_surface_force((0, 0, -90))
    return s, (.5, .5)


def fold(p, n):
    t = si.Structure([si.Shell(flat((0, 0, 0), (.6, 0, 0), (0, .3, 0), p, 2 * n, n), iso(.006)), si.Shell(flat((0, .3, 0), (.6, 0, 0), (0, 0, .3), p, 2 * n + 1, n + 1), iso(.006))])
    for s in t.shells:
        s.clamp("u0")
    t.shells[0].add_edge_force("u1", (-1, 0, .01)), t.shells[1].add_edge_force("u1", (-1, 0.01, 0))
    return t, (.5, .5)


def panel(p, n):                                                # three blades with free ends
    import corner_panel as cp
    t = cp.panel(p, n, max(6, 6 * round(n / 5)), max(1, n // 6), point=False)
    t.shells[0].add_pressure(1.)
    return t, (.5, .25)


def box(p, n):                                                  # clamped box beam under a force at the end
    b, O = .1, [(0, -.05, -.05), (0, .05, -.05), (0, .05, .05), (0, -.05, .05)]
    d = b * np.array([(0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1)])
    t = si.Structure([si.Shell(flat(O[k], (.5, 0, 0), d[k], p, 3 * n + k % 3, n + k % 2), iso(.002)) for k in range(4)])
    for k, s in enumerate(t.shells):
        s.clamp("u0")
        if k % 2:
            s.add_edge_force("u1", (0, 0, 1.))
    return t, (.3, .4)


def tube(p, n):                                                 # two halves of a cylinder between diaphragms, compressed
    t = si.Structure([si.Shell(cylinder(.2, a, a + np.pi / 2, 0, .4, p, n, n + k), iso(.004)) for k, a in enumerate((0, np.pi / 2))])
    for k, s in enumerate(t.shells):
        s.symmetry("u0" if k == 0 else "u1")
        s.fix("v0", "xyz"), s.fix("v1", "xz"), s.add_edge_force("v1", (0, -1e3, 0)), s.add_pressure(1.)
    return t, (.5, .5)


def tee(p, n):                                                  # T-shaped cantilever, transverse shear
    t = si.Structure([si.Shell(flat((0, -.05, 0), (.4, 0, 0), (0, .1, 0), p, 3 * n, 2 * max(1, n // 2)), iso(.006), theory="shear"), si.Shell(flat((0, 0, 0), (.4, 0, 0), (0, 0, -.06), p, 3 * n + 1, n), iso(.006), theory="shear")])
    for s in t.shells:
        s.clamp("u0")
    t.shells[1].add_edge_force("u1", (-1, .05, 0))
    return t, (.5, .25)


def angle(p, n):                                                # L-shaped plate: re-entrant corner
    t = si.Structure([si.Shell(flat(O, (.5, 0, 0), (0, .5, 0), p, n, n), iso(.01)) for O in ((0, 0, 0), (.5, 0, 0), (0, .5, 0))])
    for k, e in ((0, "u0"), (2, "u0"), (0, "v0"), (1, "v0"), (1, "u1"), (1, "v1"), (2, "u1"), (2, "v1")):
        t.shells[k].fix(e, "z")
    for e, k in (("u0", 0), ("u0", 2)):
        t.shells[k].fix(e, "x")
    t.shells[0].fix("v0", "y"), t.shells[1].fix("v0", "y"), t.shells[1].add_edge_force("u1", (-1e3, 0, 0)), t.shells[0].add_pressure(1.)
    return t, (.5, .5)


CASES = {"plate": (plate, (3, 6)), "cantilever": (cantilever, (3, 6)), "roof": (roof, (4, 8)), "fold": (fold, (3, 6)), "panel": (panel, (8, 16)), "box": (box, (3, 6)), "tube": (tube, (5, 10)), "tee": (tee, (3, 6)), "angle": (angle, (4, 8))}


def goals(uv, k):
    return [rf.Compliance(), rf.Displacement(uv, (1, 1, 1), k), rf.PointResult(ms.von_mises(1.), uv, k), rf.Frequency(), rf.BucklingLoad()]


def states(m):
    st = m.static()
    return [st, st, st, m.frequencies(1), m.buckling(1)]


def value(goal, m, s):
    if isinstance(goal, (rf.Frequency, rf.BucklingLoad)):
        return float(s.values[0]) + rf.joint_error(m, goal, s)
    if isinstance(goal, rf.StrengthBound):
        goal._start(s)
    return goal._value(s) + rf.joint_error(m, goal, s)


def run(name, degrees=(3, 2)):
    make, sizes = CASES[name]
    k = 1 if name in ("panel",) else 0
    ref = []
    for grade in ((6, 9) if name == "angle" else (3, 5)):       # overkill: degree 4, elements halved towards the corners
        m, uv = make(4, sizes[1] + (0 if name == "angle" else min(grade, 2 if name == "panel" else 5)))
        m = m.refined("corners", levels=grade)
        ref.append([value(g, m, s) for g, s in zip(goals(uv, k), states(m))])
    ref = np.array(ref)
    print(f"{name}: reference {m.n} unknowns", *(f"{x:.6g}" for x in ref[1]), " own change", *(f"{abs(x):.0e}" for x in ref[0] / ref[1] - 1), flush=True)
    if name == "angle":                                         # the corner of 270 degrees with w = 0 at its sides: error h^(2/3), a factor of 4 for three halvings
        ref[1] += (ref[1] - ref[0]) / 3
    M = []
    for p in degrees:
        for n in sizes:
            m, uv = make(p, n)
            r = []
            for i, (g, s) in enumerate(zip(goals(uv, k), states(m))):
                e = rf.estimate(m, g, s)
                true = ref[1][i] - e.value
                r.append(f"{true / ref[1][i]:9.1e} {e.error / true:5.2f} {e.margin / abs(true):4.1f}")
                M.append(e.margin / abs(true)) if abs(true / ref[1][i]) > 20 * abs(ref[0][i] / ref[1][i] - 1) else None
            print(f"  p = {p}, {n:2d}: {m.n:6d} unknowns " + " |".join(r), flush=True)
    print(f"  margin / error, where the reference is good enough: {min(M):.2f} to {max(M):.2f}, median {np.median(M):.2f}, {sum(x < .5 for x in M)} below 0.5 and {sum(x > 5 for x in M)} above 5 of {len(M)}", flush=True)
    m, _ = make(3, sizes[0])
    for i, (g, tol) in enumerate(zip(goals(uv, k), (1e-3, 1e-3, 1e-2, 1e-3, 1e-3))):
        a = rf.adapt(m, g, 5 * tol if name == "angle" else tol, unknowns=12000)
        print(f"  adapt {g!r}: {a.model.n} unknowns, {len(a.history)} meshes, {'reached' if a.reached else 'NOT reached'}, true error {abs(a.estimate.value / ref[1][i] - 1):.1e}, corrected {abs(a.estimate.corrected / ref[1][i] - 1):.1e}", flush=True)


if __name__ == "__main__":
    si.threads(1)
    warnings.simplefilter("ignore")
    print("relative error, estimate / error and margin / error of: compliance | displacement | von Mises stress at a point | frequency | buckling load")
    for x in sys.argv[1:] or CASES:
        run(x)

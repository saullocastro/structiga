"""Measurements behind two choices: python verification/convergence.py penalty | newton

penalty: error of the divided Scordelis-Lo roof against the penalty factor, for a joint of the same shells with four different meshes.
newton: tangent matrices until the final load, for the plain and the mixed Newton method and several load increments."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from shapes import annulus, cylinder, hemisphere, rect, si  # noqa: E402


def penalty():
    h, s, ref = np.radians(40), .31 * np.radians(40), .3005925                      # one patch of degree 5 with 24 x 24 elements
    for p, f in ((3, 2), (3, 3), (4, 2), (4, 3)):
        r = []
        for alpha in (1e1, 1e2, 1e3, 1e4, 1e5):
            P = [cylinder(25, -h, s, 0, 21, p, 5 * f, 4 * f), cylinder(25, s, h, 0, 21, p, 3 * f, 6 * f), cylinder(25, -h, s, 21, 50, p, 6 * f, 3 * f), cylinder(25, s, h, 21, 50, p, 4 * f, 5 * f)]
            t = si.Structure([si.Shell(q, si.isotropic(4.32e8, 0, .25)) for q in P], penalty=alpha)
            for k, x in enumerate(t.shells):
                x.fix("v0" if k < 2 else "v1", "xz")
                x.add_surface_force((0, 0, -90))
            t.shells[0].fix(0, "y")
            r.append(-t.displacement(t.static().d, (0, 4 / 29), 2)[0, 2] / ref - 1)
        print(f"degree {p}, {t.n} unknowns, error for alpha = 1e1 ... 1e5:", " ".join(f"{e:9.1e}" for e in r), flush=True)


def ring():
    s = si.Shell(annulus(6, 10, 4, 20, 4), si.isotropic(21e6, 0, .03))
    s.clamp("u1", "exact")
    s.add_edge_force("u0", (0, 0, .8))
    return s, (0, 1)


def hemi():
    s = si.Shell(hemisphere(10, np.radians(72), 4, 14, 14), si.isotropic(6.825e7, .3, .04))
    s.symmetry("u0")
    s.symmetry("u1")
    s.fix(0, "z")
    s.add_point_force((0, 0), (100, 0, 0))
    s.add_point_force((1, 0), (0, -100, 0))
    return s, (0, 0)


def rollup():
    s = si.Shell(rect(12, 1, 4, 16, 1), si.isotropic(1.2e6, 0, .1))
    s.clamp("u0", "exact")
    s.add_edge_moment("u1", -2 * np.pi * 100 / 12)
    return s, (1, .5)


def cantilever():
    s = si.Shell(rect(10, 1, 4, 16, 1), si.isotropic(1.2e6, 0, .1))
    s.clamp("u0", "exact")
    s.add_edge_force("u1", (0, 0, 4.0))
    return s, (1, .5)


def newton():
    for f in (cantilever, rollup, hemi, ring):
        for inc in (.1, .25, 1.0):
            for mixed in (False, True):
                s, uv = f()
                t = time.perf_counter()
                r = s.nonlinear(mixed=mixed, initialInc=inc, maxInc=inc, maxNumIter=80, too_slow_TOL=-1e9)
                print(f"{f.__name__:10s} increment {inc:4.2f} {'mixed' if mixed else 'plain'}: {len(r.d):3d} steps, {r.tangents:4d} tangents, {time.perf_counter() - t:5.1f} s, u =", s.displacement(r.d[-1], uv)[0].round(4), flush=True)


if __name__ == "__main__":
    dict(penalty=penalty, newton=newton)[sys.argv[1]]()

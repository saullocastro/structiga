"""Which side of a joint by Nitsche's method should give the forces: python verification/joint_sides.py [seed] [number of cases]

Random pairs of supported plates, flat or at an angle, whose meshes differ by 1.5 to 3 and whose thicknesses may differ, degrees 2 and 3. Every case is solved with the forces of the one and of the other side, against a mesh of degree 4.
The errors of the compliance, two frequencies and the buckling load with the forces of the finer side over those with the coarser one, geometric means of 78 cases: 1.14, 1.07, 1.06, 1.08 for degree 2 and 1.05, 1.07, 1.06, 1.04 for degree 3
with equal thicknesses; 1.16, 1.17, 1.21, 1.08 if the finer side is the stiffer one, and 0.99, 0.98, 0.98, 1.00 if it is the softer one. So the softer side gives them, and of equal ones the coarser."""
import inspect
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from shapes import flat, si  # noqa: E402
from structiga import joints as jo, model as mo  # noqa: E402

warnings.simplefilter("ignore")
CHOICE, SIDE = "np.trace(C[3:, 3:]), -side,", [None]              # the stiffness that decides; SIDE: the side that is taken in its place, None: that of structiga
chooser = next(f for f in vars(jo).values() if inspect.isfunction(f) and CHOICE in inspect.getsource(f))
jo._rank = lambda side, C: np.trace(C[3:, 3:]) if SIDE[0] is None else 1.0 + (side != SIDE[0])
exec(inspect.getsource(chooser).replace(CHOICE, "_rank(side, C), -side,"), vars(jo))
for m in (mo, si.structure):
    if hasattr(m, chooser.__name__):
        setattr(m, chooser.__name__, vars(jo)[chooser.__name__])


def model(p, meshes, h, angle, theory):
    c, s, a, b = np.cos(angle), np.sin(angle), .4, 1.
    q = [si.Shell(flat(o, u, (0, b, 0), p, *m), si.isotropic(70e9, .3, t, 2700.), theory=theory) for o, u, m, t in zip(((0, 0, 0), (a, 0, 0)), ((a, 0, 0), (.5 * c, 0, .5 * s)), meshes, h)]
    q[0].fix("u0")
    if angle < 1:
        q[1].fix("u1", "z")
    for x in q:
        x.fix("v0", "xz"), x.fix("v1", "xz"), x.add_pressure(1e3)
    q[1].add_edge_force("u1", (-1e4 * c, 0, -1e4 * s))
    return si.Structure(q)


def results(s):
    return np.array([s.static().compliance, *s.frequencies(2).values, s.buckling(1).values[0]])


if __name__ == "__main__":
    r, ratios = np.random.default_rng(int(sys.argv[1]) if sys.argv[1:] else 1), {}
    for _ in range(int(sys.argv[2]) if sys.argv[2:] else 20):
        p, n, fine, k = int(r.integers(2, 4)), int(r.integers(2, 5)), int(r.integers(0, 2)), r.choice([1.5, 2, 3])
        meshes = [(n, n + 1), (round(n * k), round((n + 1) * k))][::1 if fine else -1]
        stiff, thick = int(r.integers(0, 2)), r.choice([1., 1.5, 2.5])
        h, angle, theory = [.01 * thick if i == stiff else .01 for i in (0, 1)], r.choice([0., .6, np.pi / 2]), str(r.choice(["thin", "shear"]))
        SIDE[0], e = None, []
        exact = results(model(4, ((9, 14), (9, 14)), h, angle, theory))
        for SIDE[0] in (fine, 1 - fine):
            e.append(np.abs(results(model(p, meshes, h, angle, theory)) / exact - 1))
        kind = f"equal thickness, degree {p}" if thick == 1 else f"the finer side is the {'stiffer' if stiff == fine else 'softer'} one"
        ratios.setdefault(kind, []).append(np.log(e[0] / e[1]))
    print("error with the forces of the finer side over that with those of the coarser one: compliance, two frequencies, buckling load")
    for kind, x in sorted(ratios.items()):
        print(f"{kind}, {len(x)} cases:", np.exp(np.mean(x, 0)).round(2).tolist())

"""Rates of convergence at joints that are curved and trim both shells, with meshes that do not fit: python joint_orders.py plate|roof [thin|shear] [penalty|nitsche] [thickness of the disc / thickness of the rest]

plate: supported square plate with a disc set in, energy under uniform pressure against the series of Navier. roof: cylindrical panel between diaphragms with a round piece set in, against the panel in one piece of degree 5.
With a ratio of the thicknesses other than 1 the reference is the finest mesh of degree 4."""
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests")]
from cad_shapes import sc  # noqa: E402
from shapes import si  # noqa: E402
from test_nitsche_orders import EM, H, exact, plate  # noqa: E402

R = 1.0


def roof(p, n, way="nitsche", theory="thin", ratio=1.0, whole=False):
    m = sc.Model()
    s = m.arc(R, -.5, .5, (0, 0, 0), normal=(0, -1, 0), xdir=(0, 0, 1)).extrude((0, 1., 0))
    if not whole:
        tool = m.disk(.2731, center=(.0363, .5219, 0)).extrude((0, 0, 2.))
        s = m.fragment([s - tool, s.common(tool)])
    law = [si.isotropic(EM, .3, H * k, 1.) for k in (1., ratio)]
    t = si.Structure.from_shape(s, lambda f: law[int(f.area < .4)], elements=n, degree=p, theory=theory, coupling=way)
    y = lambda v: (lambda e: abs(e.midpoint[1] - v) < 1e-9)
    x = lambda v: (lambda e: abs(e.midpoint[0] - v * np.sin(.5)) < 1e-9)
    t.fix(y(0.), "xz"), t.fix(y(1.), "xz"), t.clamp(x(1.)), t.clamp(x(-1.))
    for q in t.shells:
        q.add_pressure(1.)
    return t


def main(case="plate", theory="thin", way="nitsche", ratio="1"):
    ratio = float(ratio)
    if case == "plate":
        law = [si.isotropic(EM, .3, H * k, 1.) for k in (1., ratio)]
        make = lambda p, n: plate(p, n, theory, coupling=way, section=lambda f: law[int(f.area < .5)])
        x = exact(theory) if ratio == 1 else plate(4, 28, theory, section=lambda f: law[int(f.area < .5)]).static().compliance
    else:
        make = lambda p, n: roof(p, n, way, theory, ratio)
        x = (roof(5, 16, theory=theory, whole=True) if ratio == 1 else roof(4, 28, theory=theory, ratio=ratio)).static().compliance
    for p, sizes in ((2, (6, 12, 24)), (3, (6, 12, 24)), (4, (4, 8, 16))):
        e = np.array([make(p, n).static().compliance / x - 1 for n in sizes])
        print(f"{case} {theory} {way} {ratio:g} p = {p}: " + " ".join(f"{q:9.1e}" for q in e) + "   orders " + " ".join(f"{o:4.1f}" for o in np.log2(np.abs(e[:-1] / e[1:]))), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:])

"""Whether the penalties that stay limit the accuracy: python penalty_places.py edge|round|cross|local [penalty factor]

Relative error of the energy under a uniform pressure, degrees 2 to 4.
edge: square plate, all edges supported or clamped by `add_support`, and held exactly in the same mesh. round: plate whose edge cuts the elements, supported or clamped, against the closed solution.
cross: a supported plate and a blade that both go on over their common line, and the same with both divided there. local: disc in a plate, with elements refined at the line."""
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests")]
from cad_shapes import sc  # noqa: E402
from shapes import flat, si  # noqa: E402
from structiga.joints import Curve  # noqa: E402
from test_nitsche_orders import EM, H, exact, plate  # noqa: E402

NU = .3
D = EM * H**3 / 12 / (1 - NU**2)
LAW = si.isotropic(EM, NU, H, 1.)


def edge(shell, p, n, where):
    g, w = np.polynomial.legendre.leggauss(p + 1)
    t, along = ((np.arange(n)[:, None] + (g + 1) / 2) / n).ravel(), int(where[0] == "u")
    uv, T = np.full((len(t), 2), float(where[1])), np.zeros((len(t), 2))
    uv[:, along], T[:, along] = t, 1
    return Curve(shell, uv, T, np.tile(w / 2 / n, n))


def square(p, n, way, clamped, **o):
    s = si.Structure([si.Shell(flat((0, 0, 0), (1, 0, 0), (0, 1, 0), p, n, n), LAW)], **o)
    q = s.shells[0]
    for e in ("u0", "u1", "v0", "v1"):
        if way == "penalty":
            s.add_support(edge(0, p, n, e), "xyz", rotation=clamped)
        else:
            q.clamp(e) if clamped else q.fix(e, "xyz")
    q.add_pressure(1.)
    return s.static().compliance


def disc(p, n, clamped, **o):
    m = sc.Model()
    s = si.Structure.from_shape(m.disk(.4637), LAW, elements=n, degree=p, **o)
    every = lambda e: True
    s.clamp(every) if clamped else s.fix(every, "xyz")
    s.shells[0].add_pressure(1.)
    return s.static().compliance


def cross(p, n, divided, **o):
    x, h = .4637, .1
    a = [flat((0, 0, 0), (x, 0, 0), (0, 1, 0), p, n // 2, n), flat((x, 0, 0), (1 - x, 0, 0), (0, 1, 0), p, n // 2, n)] if divided else [flat((0, 0, 0), (1, 0, 0), (0, 1, 0), p, n, n)]
    b = [flat((x, 0, -h), (0, 0, h), (0, 1, 0), p, 2, n + 1), flat((x, 0, 0), (0, 0, h), (0, 1, 0), p, 2, n + 1)] if divided else [flat((x, 0, -h), (0, 0, 2 * h), (0, 1, 0), p, 4, n + 1)]
    s = si.Structure([si.Shell(q, LAW) for q in a + b], **o)
    if not divided:
        s.join((0, ("u", .4637)), 1)
    for i, q in enumerate(s.shells):
        q.fix("v0", "xz"), q.fix("v1", "xz")
        if i < len(a):
            q.add_pressure(1.)
    s.shells[0].fix("u0", "xyz"), s.shells[len(a) - 1].fix("u1", "xyz")
    return s.static().compliance


def local(p, n, **o):
    return plate(p, n // 2, **o).refined("joints", levels=1).static().compliance


def table(name, make, x, sizes=((6, 12, 24), (4, 8, 16))):
    for p in (2, 3, 4):
        e = np.array([make(p, n) / x - 1 for n in sizes[p > 3]])
        print(f"{name} p = {p}: " + " ".join(f"{q:9.1e}" for q in e) + "   orders " + " ".join(f"{o:4.1f}" for o in np.log2(np.abs(e[:-1] / e[1:]))), flush=True)


def main(case, factor=None):
    o = {} if factor is None else {"penalty": float(factor)}
    if case == "edge":
        for clamped, x in ((False, exact("thin")), (True, square(6, 24, "exact", True))):
            for way in ("exact", "penalty"):
                table(f"edge {'clamped' if clamped else 'supported'} {way} {factor or ''}", lambda p, n: square(p, n, way, clamped, **o), x)
    elif case == "round":
        a = np.pi * .4637**6 / 64 / D
        for clamped, x in ((False, a * ((5 + NU) / (1 + NU) / 2 - 1 / 6)), (True, a / 3)):
            table(f"round {'clamped' if clamped else 'supported'} {factor or ''}", lambda p, n: disc(p, n, clamped, **o), x)
    elif case == "cross":
        x = cross(6, 16, True)
        for divided in (False, True):
            table(f"cross {'divided' if divided else 'goes on'} {factor or ''}", lambda p, n: cross(p, n, divided, **o), x)
    elif case == "local":
        table(f"local {factor or ''}", lambda p, n: local(p, n, **o), exact("thin"))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:])

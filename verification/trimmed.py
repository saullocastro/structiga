"""Tables of doc/source/verification.md for trimmed shells: python verification/trimmed.py kirsch | disk | square | cut | times"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import test_trimmed as t  # noqa: E402
from test_trimmed import D, H, RHO, SEC, near, sc, si  # noqa: E402
from structiga.supports import Extension  # noqa: E402


def kirsch():
    print("degree, elements per side: error of the stresses in the norm of the energy, peak stress")
    for p in (3, 4):
        for n in (8, 16, 32):
            print(p, n, "%.2e %.4f" % t.plate_with_hole(n, p))


def disk():
    print("clamped disk, degree, elements: deflection / (q R^4 / 64 D), first two frequencies")
    for p, n in ((3, 8), (3, 16), (3, 32), (4, 8), (4, 16)):
        m = sc.Model()
        s = si.Structure.from_shape(m.disk(1.), SEC, elements=n, degree=p)
        s.clamp(t.every), s.add_pressure(t.every, 1.)
        print(p, n, s.shells[0].displacement(s.static().d, [(.5, .5)])[0, 2] * 64 * D, s.frequencies(2).values * np.sqrt(RHO * H / D))


def square():
    print("simply supported square cut obliquely, penalty, elements over the square, degree: relative errors of deflection, first two frequencies, buckling load")
    for f in (10., 100., 1e3, 1e4):
        for n, p in ((8, 2), (16, 2), (8, 3), (16, 3), (8, 4), (16, 4)):
            s = t.oblique_square(2 * n, p, f)
            v = [s.shells[0].displacement(s.static().d, [(.5, .5)])[0, 2] * D / .00406235, *np.sort(s.frequencies(2).values) * np.sqrt(RHO * H / D) / np.pi**2 / (2, 5), s.buckling(1).values[0] / (4 * np.pi**2 * D)]
            print("%.0e" % f, n, p, *("%9.1e" % (x - 1) for x in v))


def cut():
    print("part of the element inside, condition number, extended functions, work, two frequencies, two buckling loads; then without extension: condition number without scaling, first buckling load")
    share = Extension.__init__.__defaults__
    for theory, p in (("thin", 3), ("thin", 4), ("shear", 3)):
        print(theory, "degree", p)
        for part in (1e-7, 1e-5, 1e-3, .01, .1, .3, .5, .7, .9, .999):
            s = t.cut_plate((5 + part) / 8, p, theory, load=(-1., 0, 100.))
            Z = s.reduction[0]
            w = np.linalg.eigvalsh((Z.T @ s.calc_K0() @ Z).toarray())
            r = w[-1] / w[0], sum(len(e.functions) for _, e in s._extensions()), s.static().compliance, *s.frequencies(2).values, *s.buckling(2).values
            Extension.__init__.__defaults__ = (0.,)             # functions with a very small part of the shell stay free
            b = t.cut_plate((5 + part) / 8, p, theory, load=(-1., 0, 100.))
            false = b.buckling(1).values[0]
            Extension.__init__.__defaults__ = share
            K, Z = b.calc_K0(), b.reduction[0]
            Z = Z @ sp.diags(1 / np.asarray(Z.power(2).sum(0)).ravel()**.5)                          # without the scaling as well
            w = np.linalg.eigvalsh((Z.T @ K @ Z).toarray())
            print("%.0e  %.1e %3d  %.5f  %.3f %.3f  %.0f %.0f  %.0e %.0f" % (part, *r, w[-1] / abs(w[0]), false))


def times():
    import cad_shapes as cs
    from structiga import gradients as gr
    for size in (.1, .05):
        T = [time.perf_counter()]
        shape, h = cs.wing()
        sec = {k: si.isotropic(cs.E, cs.NU, si.cad.value(shape.model, x), cs.RHO) for k, x in h.items()}
        lap = lambda: (T.append(time.perf_counter()), T[-1] - T[-2])[1]
        lap()
        s = si.Structure.from_shape(shape, sec, size=size)
        s.fix(near(1, 0.)), s.add_edge_force(near(1, 2.), (0, 0, 300.))
        print("wing", s.n, "unknowns; model %.2f s" % lap(), end="; ")
        s.calc_K0()
        print("K %.2f s" % lap(), end="; ")
        s.calc_KG(np.zeros(s.n), False)
        print("KG %.2f s" % lap(), end="; ")
        r = s.static()
        print("static %.2f s" % lap(), end="; ")
        gr.d_KT(s, 0 * r.d, r.d, r.d).parameters
        print("d'(dK/dp)d for all parameters %.2f s" % lap(), end="; ")
        r.compliance_gradient().parameters
        print("gradient of the compliance %.2f s" % lap())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    dict(kirsch=kirsch, disk=disk, square=square, cut=cut, times=times)[sys.argv[1]]()

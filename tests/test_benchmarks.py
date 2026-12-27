"""Benchmarks of the literature whose sources were opened, see the section "Sources of the benchmarks" of doc/source/verification.md, each with a second, independent confirmation.

References
----------
.. [1] Y. Ko, Y. Lee, P. S. Lee and K. J. Bathe, "Performance of the MITC3+ and MITC4+ shell elements in widely-used benchmark problems", *Computers and Structures* 193 (2017) 187-206. doi:10.1016/j.compstruc.2017.08.003
.. [2] P. S. Lee and K. J. Bathe, "On the asymptotic behavior of shell structures and the evaluation in finite element solutions", *Computers and Structures* 80 (2002) 235-255, Table 7.
.. [3] R. H. MacNeal and R. L. Harder, "A proposed standard set of problems to test finite element accuracy", *Finite Elements in Analysis and Design* 1 (1985) 3-20. doi:10.1016/0168-874X(85)90003-4
.. [4] arXiv:1207.2062, Table 9, and arXiv:1905.02030: buckling of clamped plates compressed equally in all directions.
.. [5] PENGoLINS, documentation, "Slit annular plate", https://hanzhao2020.github.io/PENGoLINS/docs/benchmarks/slit_annular_plate
"""
import os
import sys
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.sparse.linalg import splu
from shapes import hemisphere, rect, si

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verification", "problems"))
import ritz  # noqa: E402


def test_partly_clamped_hyperbolic_paraboloid():
    """z = x^2 - y^2 on a unit square, clamped at x = -1/2, own weight, t / L = 1/1000. [1] has w = -2.8780e-4 at the middle of the free edge for the weight 360 per volume, from 72 x 144 elements MITC9; the usual weight is 8000.
    [2] has the energy 5.48614e-3 of one half under this weight, from 144 x 72 elements MITC4 (0.0548614 times the scale 0.1)."""
    x, z = (-.5, 0, .5), (.25, -.25, .25)
    s = si.Shell(si.Patch([[(x[i], x[j], z[i] - z[j]) for j in range(3)] for i in range(3)], degree=2).refine(4, 48), si.isotropic(2e11, .3, 1e-3))
    s.clamp("u0")
    s.add_surface_force((0, 0, -8000e-3))
    r = s.static()
    assert np.isclose(s.displacement(r.d, (1, .5))[0, 2], -2.8780e-4 * 8000 / 360, rtol=2e-3)
    assert np.isclose(r.compliance / 2, 2 * 5.48614e-3, rtol=5e-3)


@pytest.mark.parametrize("t, F, known, shear", [(.0032, 1e-6, (5.256e-3, 1.294e-3), 2e-3), (.32, 1., (5.424e-3, 1.754e-3), 6e-3)])
def test_twisted_beam(t, F, known, shear):
    """Strip of 12 x 1.1 twisted by 90 degrees with a force at its end, in its plane and across. t = 0.32: Table 3 of [3]. t = 0.0032 is not in [3]: [1] gives the values after Belytschko, Wong and Stolarski (1989). The beam without shear, whose
    axes turn, is the second confirmation. The thin shell lacks the shear strains, which count for the thick strip only."""
    p = rect(12., 1.1, 4, 32, 6)
    uv = p.centers()
    X, A = p.evaluate(uv), p.evaluate(uv, np.eye(p.n))
    a, y = np.pi / 24 * X[:, 0], X[:, 1] - .55
    p = p.moved(np.linalg.solve(A, np.c_[X[:, 0], y * np.cos(a), y * np.sin(a)]))
    c, s = (quad(lambda x: (12 - x)**2 * f(np.pi / 24 * x)**2, 0, 12)[0] / 29e6 * 12 / 1.1 / t for f in (np.cos, np.sin))
    for d, ref, beam in zip(((0, 0, 1.), (0, 1., 0)), known, (s / 1.1**2 + c / t**2, c / 1.1**2 + s / t**2)):
        q = si.Shell(p, si.isotropic(29e6, .22, t))
        q.clamp("u0")
        q.add_edge_force("u1", F * np.array(d), total=True)
        w = q.displacement(q.static().d, (1, .5))[0] @ np.array(d)
        assert np.isclose(w, ref, rtol=shear) and np.isclose(w, F * beam, rtol=1.5e-2)


def test_heated_clamped_plate():
    """Square plate, clamped and held in its plane: N = E h alpha T / (1 - nu) in all directions, k = 5.3036 pi^2 D / a^2 in both papers of [4] and by an own Ritz solution."""
    s = si.Shell(rect(1, 1, 4, 10, 10), si.isotropic(70e9, .3, .01, alpha=23e-6))
    s.clamp(["u0", "u1", "v0", "v1"])
    s.add_temperature(1.)
    k = s.buckling(1).values[0] * 23e-6 * 12 * 1.3 / np.pi**2 / .01**2
    K, _, _, Gx, Gy, _ = ritz.plate((2, 2, 2, 2))
    assert np.isclose(k, 5.3036, rtol=2e-5) and np.isclose(k, 1 / eigh(Gx + Gy, K, eigvals_only=True)[-1] / np.pi**2, rtol=1e-5)


def test_closed_hemisphere():
    """Without the hole: 0.0924, the theoretical value that [3] quotes. The hole is made so small, 0.5 degrees, that it does not count. The value 0.0940 of [3] with the hole of 18 degrees only normalises its tables; thin shells give 0.0935."""
    s = si.Shell(hemisphere(10, np.radians(89.5), 4, 14, 14), si.isotropic(6.825e7, .3, .04))
    s.symmetry("u0"), s.symmetry("u1"), s.fix(0, "z")
    s.add_point_force((0, 0), (1, 0, 0)), s.add_point_force((1, 0), (0, -1, 0))
    assert np.isclose(s.displacement(s.static().d, (0, 0))[0, 0], .0924, rtol=2e-3)


def slit_ring(n):
    c, e = np.sqrt(.5), [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0)]
    s = si.Structure([si.Shell(si.Patch([[(r * x, r * y, 0) for r in (6, 10)] for x, y in e[2 * k:2 * k + 3]], degree=(2, 1), weights=[[1, 1], [c, c], [1, 1]]).refine(4, n), si.isotropic(21e6, 0., .03)) for k in range(4)], joints="none")
    s.shells[0].clamp("u0"), s.shells[3].add_edge_force("u1", (0, 0, .8))
    for k in range(3):
        s.join((k, "u1"), (k + 1, "u0"))
    return s


PLAIN = dict(initialInc=.05, too_slow_TOL=-1e9, maxNumIter=80, mixed=False)


def test_slit_ring():
    """Four sectors with 8 x 4 elements each, plain Newton steps: 13.8346 and 17.4726 of [5], and no warning."""
    s = slit_ring((8, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = s.nonlinear(**PLAIN)
    assert np.allclose(s.displacement(r.d[-1], [(1, 0), (1, 1)], shell=3)[:, 2], [13.8346, 17.4726], rtol=3e-3)


def test_slit_ring_warning_is_right():
    """With 6 x 3 elements a sector the end is right as well, so the warning about a jump looks false. It is not: the path of this mesh has a limit point at the load factor 0.996. Steps from below and from above end at two different states under the
    same load 0.996, and the lowest eigenvalue of the tangent falls to a fifth towards the limit point."""
    s = slit_ring((6, 3))
    with pytest.warns(RuntimeWarning, match="probably jumped.*coarse mesh"):
        r = s.nonlinear(**PLAIN)
    assert np.allclose(s.displacement(r.d[-1], [(1, 0), (1, 1)], shell=3)[:, 2], [13.8346, 17.4726], rtol=3e-3)
    Z, _ = s.reduction
    f, end, low = s.calc_fext(), [], []
    for d, path in ((r.d[-2], np.arange(.984, .9961, .002)), (r.d[-1], np.arange(.999, .9959, -.001))):
        for lam in path:
            for _ in range(30):
                dq = splu((Z.T @ s.calc_KT(d) @ Z).tocsc()).solve(Z.T @ (lam * f - s.calc_fint(d)))
                d = d + Z @ dq
                if np.abs(dq).max() < 1e-8:
                    break
            else:
                raise AssertionError(f"no equilibrium at {lam}")
            K = (Z.T @ s.calc_KT(d) @ Z).toarray()
            D = np.sqrt(K.diagonal())
            low.append(eigh(K / D / D[:, None], eigvals_only=True, subset_by_index=(0, 0))[0])
        end.append(s.displacement(d, (1, 1), shell=3)[0, 2])
    assert min(low) > 0 and low[6] < .25 * low[0] and end[1] - end[0] > .04, (low, end)

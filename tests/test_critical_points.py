"""Critical points under loads without a potential, and two points of opposite effect in one step."""
import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp
from post_shapes import E, equal, net
from scipy.optimize import brentq
from shapes import cylinder, si

import structiga.postbuckling as pb
from structiga.analyses import LimitPoint, _lu

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verification"))
from overhang_ring import Ring  # noqa: E402


def overhang(left, right, n, h=.01, p=4, hinge=.9):
    """Segment of a ring on two hinges with free ends beyond them, under a pressure that follows it; the load is E I / R^3."""
    A = cylinder(1., -left, right, 0, .05, 2, 1, 1)
    u = [brentq(lambda x: np.arctan2(*A.evaluate([[x, 0]])[0][[0, 2]]) - t, 0, 1, xtol=1e-15) for t in (-hinge, hinge) if t < right]
    A = A.refine((p, 2), knots=([x for x in u for _ in range(p - 2)], ())).refine(elements=(n // (len(u) + 1), 1))        # the shear force jumps at the hinges
    s = si.Shell(A, si.isotropic(E, 0., h, name="h", rho=1.))
    s.fix(np.arange(A.n), "y")
    B = A.functions([[x, v] for x in (u + [1.])[:2] for v in (0., 1.)])[0].toarray()
    C = np.zeros((2 * len(B), s.n))
    C[:len(B), ::3], C[len(B):, 2::3] = B, B
    s.constrain(C), s.add_pressure(-E * .01**3 / 12, follower=True)
    return s


def first_point(s, inc):
    path = s.nonlinear("arc_length_crisfield", initialInc=inc, maxInc=2 * inc, final_load_factor=None, maxArcLength=1e30,
                       stop_criterion=lambda an: an.increments[-1] > 15 or len(an.cs) > 3 and an.increments[-1] < an.increments[-2])
    return path.critical_points(1)[0]


@pytest.mark.parametrize("right, kind, inc", [(1.4, "branch", 3.), (.9, "limit", 1.5)])
def test_pressure_on_free_ends(right, kind, inc):
    """The rod's differential equations give the same points."""
    s = overhang(1.4, right, 48 if right < 1 else 72)
    p, (name, load) = first_point(s, inc), Ring(1.4, right, .9, .01).critical()
    assert p.kind == name == kind and np.isclose(p.load_factor, load, rtol=1e-4)
    assert pb._asymmetry(s, p.d) > .1


@pytest.mark.parametrize("right, inc", [(1.4, 3.), (.9, 1.5)])
def test_gradient_without_potential(right, inc):
    g = first_point(overhang(1.4, right, 24), inc).gradient().parameters["h"]
    r = [(first_point(overhang(1.4, right, 24, .01 + t), inc).load_factor - first_point(overhang(1.4, right, 24, .01 - t), inc).load_factor) / 2 / t for t in (1e-4, 5e-5)]
    assert abs(r[1] / g - 1) < 2e-5 and abs((4 * r[1] - r[0]) / 3 / g - 1) < 1e-6


def test_expansion_without_potential():
    """The branch that is computed approaches b of the expansion with the square of its distance."""
    p = first_point(overhang(1.4, 1.4, 24), 3.)
    e, r = p.expansion(1.), []
    for x in (.02, .01):
        r.append((p.branch(size=x, steps=2).load_factors[0] / p.load_factor - 1) / x**2)
    assert abs(e["a"]) < 1e-4 and np.isclose((4 * r[1] - r[0]) / 3, e["b"], rtol=1e-3)


def test_count_of_a_matrix_that_is_not_symmetric():
    """Real negative eigenvalues are counted, however far from zero; complex pairs with a negative real part are not."""
    rng = np.random.default_rng(1)
    n = 60
    D = np.diag(np.r_[-50., -3., -.01, np.linspace(.02, 30., n - 3)])
    D[10:12, 10:12] = [[-1., 2.], [-2., -1.]]
    T = np.eye(n) + .3 * rng.standard_normal((n, n)) / np.sqrt(n)
    K = sp.csc_matrix(np.diag(np.linspace(1., 4., n)))
    J = sp.csc_matrix(K @ T @ D @ np.linalg.inv(T))
    assert pb._negative_general(J, K) == 3
    e = pb._near_null_general(J, K, 4)[0]
    assert np.isclose(e[0].real, -.01) and np.all(np.diff(np.abs(e)) >= 0)


def snapped(n=12, h=.002, rise=1.4):
    """Flat arch of the span 1 on two hinges, whose middle is pushed down by twice its rise."""
    f = rise * h
    R = (1 / 4 + f**2) / 2 / f
    half = np.arcsin(.5 / R)
    s = si.Shell(cylinder(R, -half, half, 0, .05, 4, n, 1), si.isotropic(E, 0., h, name="h", rho=1.))
    s.fix("u0"), s.fix("u1"), s.fix(np.arange(s.patch.n), "y")
    s.constrain(sp.csr_matrix(s.patch.functions([[.5, 0.], [.5, 1.]])[0].toarray() @ np.eye(s.n)[2::3]), [-2 * f] * 2)
    return s


@pytest.mark.parametrize("inc", [1., .5, .125])
def test_two_opposite_points_in_one_step(inc):
    """The arch buckles sideways when its thrust passes 4 pi^2 E I / L^2 and comes back when the thrust falls below it again."""
    s = snapped()
    path = s.nonlinear(initialInc=inc, maxInc=inc, final_load_factor=1.)
    c = path.critical_points()
    assert len(path.d) == round(1 / inc) and [p.kind for p in c] == ["branch"] * 2
    for p in c:
        thrust = -E * .002 * s.strains(p.d, np.c_[np.linspace(0, 1, 21), np.full(21, .5)])[0][:, 0].mean()
        assert np.isclose(thrust, 4 * np.pi**2 * E * .002**3 / 12, rtol=2e-4)


def test_tangent_that_is_not_finite(capfd):
    """SuperLU went on with such a matrix and called BLAS with wrong sizes, "DTRSV parameter number 6 had an illegal value"."""
    A = sp.identity(40, format="csc")
    A.data[7] = np.nan
    with pytest.raises(RuntimeError, match="not finite"):
        _lu(A)
    s = overhang(1.4, .9, 12)
    with np.errstate(all="ignore"), pytest.raises(RuntimeError, match="not finite|no limit point"):
        LimitPoint(s, 1e160 * np.random.default_rng(0).standard_normal(s.n), 1.)
    out = capfd.readouterr()
    assert "illegal" not in out.out + out.err


def test_symmetry_classes_of_a_cylinder():
    """The lowest modes of a closed cylinder have five and seven waves around; one eighth with symmetry holds only even numbers. Exact solution in trigonometric functions, except for the bending at the ends before buckling."""
    from symmetry_classes import fourier, iga
    r, x = dict(iga(0., "thin", (20, 12))), fourier()
    for ours, theirs in (("sss", "ss*"), ("ssa", "sa*"), ("sas", "sa*"), ("aas", "aa*"), ("aaa", "as*")):
        assert np.isclose(r[ours], x[theirs][0], rtol=4e-3), (ours, r[ours], x[theirs])
    assert x["sa*"][1] == 5 and r["ssa"] < .96 * r["sss"]

"""Accuracy of the linear equations: slender structures, whose residual relative to the load is large even for the exact solution."""
import numpy as np
import pytest
import scipy.sparse as sp

from shapes import disc, si

sc = pytest.importorskip("structcad")
from structiga.analyses import _Factor  # noqa: E402

E, NU, B, T, L = 70e9, .3, .05, .002, 4.


def beam(c=1., degree=4, size=.0167, penalty=1e3):
    """Cantilever of 4 m with an I section of 50 mm under a transverse force of 1 N per length of the edges of its end, in units of length of 1 / c m."""
    m = sc.Model()
    line = lambda a, b: m.line((0, c * a[0], c * a[1]), (0, c * b[0], c * b[1])).extrude((c * L, 0, 0)).tag("wall")
    s = si.Structure.from_shape(m.fragment([line((0, 0), (B / 2, 0)), line((B / 2, 0), (B, 0)), line((B / 2, 0), (B / 2, B)), line((0, B), (B / 2, B)), line((B / 2, B), (B, B))]), si.isotropic(E / c**2, NU, c * T), size=c * size, degree=degree, penalty=penalty)
    end = lambda x: (lambda e: all(abs(e.point_at(q)[0] - c * x) < 1e-9 * c for q in (0, .5, 1)))
    s.clamp(end(0.)), s.add_edge_force(end(L), (0, 0, -1. / c))
    return s


def test_slender_cantilever():
    """Work of the force between that of beam theory without and with the shear of the web. The residual relative to the load is above the former limit of 1e-6. Other units of length change the rounding: the
    solutions (work in units of 3 m N, hence the factor) differ by no more than the accuracy that they state."""
    r = [beam(c).static() for c in (1., 1 / 3.)]
    F, I = 3 * B, 2 * (B * T**3 / 12 + B * T * B**2 / 4) + T * B**3 / 12
    w = F**2 * L**3 / (3 * E * I)
    a = r[0]
    Z = a.shell.reduction[0]
    assert np.linalg.norm(Z.T @ (a.K @ a.d - a.f)) > 1e-6 * np.linalg.norm(Z.T @ a.f)
    assert .9998 * w < a.compliance < 1.0002 * w * (1 + 3 * E * I / (L**2 * E / 2.6 * B * T))
    assert all(x.backward_error < 1e-12 and x.accuracy < 1e-3 for x in r)
    assert abs(3 * r[1].compliance / a.compliance - 1) < 3 * max(x.accuracy for x in r)


def test_refinement_and_estimate():
    """Ill-conditioned matrix with a known solution: the backward error reaches the rounding, and the estimate of the error has the size of the true one."""
    n = 400
    A = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocsr()
    A = sp.csr_matrix(A @ A)                                    # condition number 7e8
    s = sp.diags(10.**np.linspace(-3, 3, n))
    A, x = sp.csr_matrix(s @ A @ s), 1 / s.diagonal()           # the solution in the scale of the matrix
    f = _Factor(A)
    q, e = f.solve(A @ x)
    true, estimate = np.abs(q / x - 1).max(), np.abs(f.rounding(A, sp.identity(n), q) / x[:, None]).max()
    assert e < 1e-15 and true < estimate < 1e-4


def test_solutions_that_mean_nothing_are_refused():
    with pytest.raises(ValueError, match="not solved: backward error .* the penalty of the joints may be too large|singular"):
        beam(degree=3, size=.1, penalty=1e14).static()


def test_result_without_rounding_is_unchanged():
    """The untouched unknowns without stiffness stay zero, and adjoint solutions use the same factors."""
    A = sp.csr_matrix(np.diag([4., 0., 2.]))
    q, e = _Factor(A).solve(np.array([4., 0., 1.]))
    assert np.array_equal(q, [1, 0, .5]) and e == 0


def test_accuracy_covers_the_cancellation_at_a_pole():
    """Clamped circular plate, w = q (a^2 - r^2)^2 / 64 D is a function of the space for p = 4. On the finer mesh the large terms of 1 / r^2 at the pole cancel, and rounding is the only error left."""
    for n, most in (4, 1e-7), (16, 1e-3):
        s = si.Shell(disc(4, n), si.isotropic(E, NU, .02))
        s.pole("u0"), s.clamp("u1", "exact"), s.symmetry("v0"), s.symmetry("v1"), s.add_pressure(1.)
        r = s.static()
        true = abs(r.compliance / (np.pi / 768 * 12 * (1 - NU**2) / (E * .02**3)) - 1)
        assert true < 2 * r.accuracy < most

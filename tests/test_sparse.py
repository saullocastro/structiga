"""The solver of the kernel: solutions, inertia, eigenvalues, and the same bits for any number of threads."""
import cad_shapes as cs
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
import structiga as si
from structiga import eigen, gradients
from structiga.analyses import Nonlinear
from structiga.sparse import Factor


@pytest.fixture
def threads():
    n = si.threads()
    yield si.threads
    si.threads(n)


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("last", [0, 2])
def test_random(symmetric, last):
    """Indefinite matrices of many sizes against dense algebra: solutions of A x = b and A' x = b, number of negative eigenvalues and sign of the determinant."""
    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 40, 150, 700):
        if n <= last:
            continue
        A = sp.random(n, n, min(1, 4 / n), random_state=n).toarray()
        A = (A + A.T if symmetric else A) + np.diag(rng.choice([-1, 1], n) * (8 + rng.random(n)))
        f, b = Factor(sp.csc_matrix(A), last, bool(last)), rng.standard_normal((n, 3))
        assert not f.fallback and f.sign == np.linalg.slogdet(A)[0]
        assert np.allclose(A @ f.solve(b), b, atol=1e-11) and np.allclose(A.T @ f.solve(b[:, 0], "T"), b[:, 0], atol=1e-11)
        if symmetric and not last:
            assert f.negative == np.sum(np.linalg.eigvalsh(A) < 0)


def test_singular_leading_part():
    """The bordered system at a critical point: the matrix itself is singular, the system is not."""
    n = 900
    K = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csc")
    e, v = 2 - 2 * np.cos(np.pi / (n + 1)), np.sin(np.pi * np.arange(1, n + 1) / (n + 1))
    A = sp.bmat([[K - e * sp.identity(n), v[:, None]], [v[None], None]], format="csc")
    b = np.random.default_rng(0).standard_normal(n + 1)
    x = Factor(A, last=1).solve(b)
    assert np.abs(A @ x - b).max() < 1e-10 * np.abs(x).max() and np.allclose(x, np.linalg.solve(A.toarray(), b), rtol=1e-6, atol=1e-6 * np.abs(x).max())


def test_refusals():
    A = sp.csc_matrix(np.array([[1.0, 1.0, 0], [1, 1, 0], [0, 0, 1]]))
    with pytest.raises(RuntimeError):
        Factor(A)
    A[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="not finite"):
        Factor(A)
    zero = Factor(sp.csc_matrix(np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, 1]])), pivoting=False)      # regular, but no pivots on its diagonal
    assert zero.fallback and np.allclose(zero.solve([1.0, 2, 3]), [2, 1, 3])


def test_equal_bits(threads):
    """Matrices, gradients, factors and solutions do not depend on the number of threads."""
    shape, t = cs.panel()
    s = si.Structure.from_shape(shape, {k: si.isotropic(cs.E, cs.NU, float(getattr(x, "value", x)), cs.RHO) for k, x in t.items()}, size=.02)
    s.clamp(lambda e: abs(e.midpoint[0]) < 1e-9)
    d, r = 1e-5 * np.random.default_rng(0).standard_normal(s.n), []
    Z = s.reduction[0]
    for n in (1, 3, 8):
        threads(n)
        K, g = s.calc_KT(d), gradients.d_KT(s, d, d, d)
        f = Factor(Z.T @ K @ Z, pivoting=False)
        r.append([x.tobytes() for x in (K.data, s.calc_KG(d).data, s.calc_M().data, s.calc_fint(d), g.P, g.d, f.pivots, f.solve(Z.T @ d))])
    assert r[0] == r[1] == r[2]


def test_eigenvalues():
    """Against dense solutions, with a double eigenvalue and with load factors of both signs."""
    m = 26
    T = sp.diags([-np.ones(m - 1), 2 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1])
    K = sp.csr_matrix(sp.kron(T, sp.identity(m)) + sp.kron(sp.identity(m), T))                         # a square: the second value is double
    M = sp.csr_matrix(sp.diags(np.random.default_rng(0).uniform(0.99, 1.01, m * m)))
    G = sp.csr_matrix(sp.kron(T, sp.diags(np.linspace(-1, 0.5, m))))
    assert m * m > eigen.DENSE
    for N in (M, sp.csr_matrix(sp.identity(m * m))):
        assert np.allclose(eigen.frequencies(K, N, 6)[0], la.eigvalsh(K.toarray(), N.toarray())[:6], rtol=1e-10)
    mu = la.eigvalsh(-G.toarray(), K.toarray())
    lam, V = eigen.buckling(K, G, 5)
    assert np.allclose(lam, 1 / mu[::-1][:5], rtol=1e-10) and np.abs(K @ V + (G @ V) * lam).max() < 1e-8


def test_contact_corrected_on_the_path(monkeypatch):
    """A path whose contact gets more points: states corrected where they are, and the whole path followed again, are the same."""
    from shapes import flat

    def path():
        s = si.Shell(flat((0, 0, 0), (1, 0, 0), (0, .2, 0), 3, 12, 1), si.isotropic(70e9, 0, .01))
        s.clamp("u0"), s.add_edge_force("u1", (0, 0, -300.)), s.add_contact(si.contact.Cylinder((.503, 0, -.1052), (0, 1, 0), .1))
        return s.nonlinear(initialInc=.5, maxInc=.5)
    done, correct = [], Nonlinear._correct
    monkeypatch.setattr(Nonlinear, "_correct", lambda self, m: done.append(correct(self, m)) or done[-1])
    a = path()
    assert done and done[0]
    monkeypatch.setattr(Nonlinear, "_correct", lambda self, m: False)
    b = path()
    assert np.array_equal(a.load_factors, b.load_factors) and a.tangents < 1.5 * b.tangents        # b counts the second path alone
    assert np.abs(a.d - b.d).max() < 1e-7 * np.abs(b.d).max() and max(a.residual(i) for i in range(len(a.d))) < 1e-7


@pytest.mark.parametrize("symmetric", [True, False])
def test_part_of_the_inverse(symmetric, threads):
    """The flexibility of some unknowns against dense algebra, in any order of them, with equal bits for any number of threads."""
    n, rng = 900, np.random.default_rng(0)
    A = sp.random(n, n, .004, random_state=1).toarray()
    A = A + A.T + (0 if symmetric else np.triu(A) / 2)
    A += np.diag(np.abs(A).sum(1) * np.where(np.arange(n) % 7, 1, -1) + .1)
    f, at = Factor(sp.csc_matrix(A), pivoting=False), rng.permutation(n)[:130]
    W = f.flexibility(at)
    assert f.symmetric == symmetric and np.allclose(W, np.linalg.inv(A)[np.ix_(at, at)], rtol=0, atol=1e-13 * np.abs(W).max())
    threads(1)
    assert np.array_equal(W, f.flexibility(at))
    with pytest.raises(ValueError, match="each once"):
        f.flexibility([3, 3])

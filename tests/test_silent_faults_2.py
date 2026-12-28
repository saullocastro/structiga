"""Wrong results without a message, found by the review before the first release. Every test failed on the code before its repair."""
import numpy as np
import pytest
import shapes  # noqa: F401  sets the paths
import structiga as si

E = 70e9


def strip(elements=(8, 2), theory="thin", **options):
    """Strip 1 x 0.2 x 0.01."""
    P = si.Patch([[(0, 0, 0), (0, .2, 0)], [(1, 0, 0), (1, .2, 0)]], degree=1).refine(3, elements)
    return si.Shell(P, si.isotropic(E, .3, .01, 2700, **options), theory=theory)


def test_small_vibrations_have_linear_strains():
    """A strip that bends has no membrane force; the terms of second order gave 9.5e6 N/m."""
    s, at = strip(), (.3, .5)
    s.clamp("u0")
    s.add_edge_force("u1", (0, 0, 2000.))
    d = s.transient([0, .01, .02], linear=True, step=.002).d[-1]
    N, M = (s.resultants(d, at)[k][0, 0] for k in (0, 1))
    assert abs(N) < 1e-6 * abs(M) and M == s.resultants(np.array(d), at, linear=True)[1][0, 0]
    h = s.harmonic([40.], damping=(1., 0)).d[0]
    assert abs(s.resultants(h.real, at)[0][0, 0]) < 1e-6 * abs(s.resultants(h.real, at)[1][0, 0])
    with pytest.raises(ValueError, match="real and the imaginary"):
        s.resultants(h, at)


def test_sums_of_linear_states_stay_linear():
    """sum([d1, d2]) starts from the number 0, and lost the mark; so did zeros + d, modes @ q and the transfer to a finer mesh."""
    s, at = strip(), (.3, .5)
    s.clamp("u0")
    s.add_edge_force("u1", (0, 0, 2000.))
    d, V = s.static().d, s.frequencies(2).modes
    total = np.zeros(s.n)
    total += d
    fine = s.divided((2, 1))
    for x in (sum([d, d]), total, 0.0 + d, V @ [1., 2.], (V * [1., 2.]).sum(1), np.stack([d, d], 1) @ np.ones(2), np.copy(d)):
        assert abs(s.resultants(x, at)[0][0, 0]) < 1e-6 * abs(s.resultants(x, at)[1][0, 0])
    x = s.transfer(d, fine)
    assert abs(fine.resultants(x, at)[0][0, 0]) < 1e-6 * abs(fine.resultants(x, at)[1][0, 0])
    path = s.nonlinear(initialInc=.5).d[-1]
    e = lambda x: s.resultants(x, at)[0]
    assert np.array_equal(e(path + d), e(np.array(path + d))) and np.array_equal(e(d * d), e(np.array(d * d))) and not np.allclose(e(path + d), s.resultants(path + d, at, linear=True)[0])


def test_strains_of_modes_about_a_path_are_refused():
    """They depend on the state: the membrane force of the mode about the unloaded shape was given, 0.4 of the true one."""
    s, at = strip(), (.3, .5)
    s.clamp("u0")
    s.add_edge_force("u1", (0, 0, 2000.))
    p = s.nonlinear(initialInc=.5)
    x = p.frequencies(1)[1][-1].modes[:, 0]
    for y in (x, 2 * x, x[:s.n], s.buckling(1, state=(p, 0)).modes[:, 0], s.transient([0, .001], linear=p, loads=[(s, 1.)], step=.001).d[-1]):
        with pytest.raises(ValueError, match="about a state d of a nonlinear path"):
            s.resultants(y, at)
    n = lambda e: (s.resultants(p.d[-1] + e * x, at)[1] - s.resultants(p.d[-1], at)[1])[0, 0] / e         # the way that the message names
    assert n(1e-5) == pytest.approx(n(-1e-5), rel=1e-3)

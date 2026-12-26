"""Contact on large models: the states from the condensed problem are those of the common form of Newton's method, with friction, sliding, several bodies and in time, and one step is the exact solution of its problem."""
import numpy as np
import pytest
import scipy.sparse as sp

from shapes import si
from structiga import condensed
from structiga import contact as ct
from test_bodies import BAR, pinned
from test_contact import H, STEPS, strip
from test_sliding import arch, no_estimate, plates


def floor(n=32):
    s = strip(3, n)
    s.clamp("u0"), s.add_surface_force((0, 0, -1000.)), s.add_contact(ct.Plane((0, 0, -.002 - H / 2), (0, 0, 1)))
    return s


def two():
    s = [strip(3, 16, .005), strip(3, 19, .007, -.006)]
    for x in s:
        x.fix("u0", "xz"), x.fix("u1", "z")
    s[0].add_surface_force((0, 0, -100.))
    t = si.Structure(s, joints="none")
    t.add_contact(0, 1)
    return t


def pulled(kind):
    m, pull = arch(kind)
    return m, [(m, lambda t: min(t, 1.)), (pull, lambda t: max(t - 1, 0))]


def falling():
    s = plates(.3)
    v = np.zeros((s._first[-1], 3))
    v[:s._first[1]] = 3., 1., -2.
    return s.transient((0, 2e-4, 4e-4), step=1e-5, velocity=v.ravel(), tolerance=1e-6)


CASES = {"floor": lambda: floor().nonlinear(**STEPS), "two shells": lambda: two().nonlinear(**STEPS, relTOL=1e-9),
         "pins": lambda: pinned(BAR, 0., u0z=-.02, u1z=-.02).nonlinear(**STEPS), "moving bar": lambda: pinned(BAR.moving(lambda t: (0, 0, .02 * t)), 0.).nonlinear(**STEPS),
         "friction": lambda: (lambda m, l: m.quasistatic((0, 1, 2), loads=l, step=.25, tolerance=1e-11))(*pulled("body")),
         "friction of shells": lambda: (lambda m, l: m.quasistatic((0, 1, 2), loads=l, step=.25, tolerance=1e-11))(*pulled("pair")), "time": falling}


@pytest.mark.filterwarnings("ignore:the contact between")
@pytest.mark.parametrize("case", list(CASES))
def test_same_states(case, monkeypatch):
    """Both ways, for models small enough for the common one; the new one must have been used to the end."""
    no_estimate(monkeypatch)
    a, done, step = CASES[case](), [], condensed.Condensed.step

    def counted(self, *args):
        done.append(1)
        return step(self, *args)
    monkeypatch.setattr(condensed, "MANY", 0), monkeypatch.setattr(condensed.Condensed, "step", counted)
    b = CASES[case]()
    assert len(done) > 5 and np.abs(a.d[-1] - b.d[-1]).max() < 1e-9 * np.abs(a.d[-1]).max()


def test_one_step():
    """The step against the same problem solved with springs in the matrix: K x plus the forces of the contact is the load, up to the rounding of the solutions with K, which the next step removes, though the strip without the floor would go far through it."""
    s = floor()
    Z, f, d = s.reduction[0], s.calc_fext(), np.zeros(s.n)
    K = sp.csr_matrix(Z.T @ s.calc_K0() @ Z)
    c = condensed.Condensed(K, Z, s._contacts)
    x = c.step(d, Z.T @ f)
    g = np.zeros(s.n)
    s._contacts[0].points.add_force(Z @ x, g)
    assert np.linalg.norm(K @ x + Z.T @ g - Z.T @ f) < 1e-7 * np.linalg.norm(Z.T @ f) and np.linalg.norm(g) > .1 * np.linalg.norm(f) and c.inner < 40
    assert -s.contact_results(Z @ x)[0]["gap"].min() < 1e-2 * .002 < -(Z @ np.linalg.solve(K.toarray(), Z.T @ f)).min()


def test_left_to_the_common_way(monkeypatch):
    """A tangent that is not positive definite, as of a shell that only the contact holds, is refused; and a path whose steps are not found is followed by the common way."""
    s = floor(8)
    with pytest.raises(condensed.Lost):
        condensed.Condensed(sp.csr_matrix(-s.calc_K0()), sp.identity(s.n, format="csr"), s._contacts)
    monkeypatch.setattr(condensed, "MANY", 10**9)
    a = s.nonlinear(**STEPS)

    def lost(*args):
        raise condensed.Lost
    monkeypatch.setattr(condensed, "MANY", 0), monkeypatch.setattr(condensed.Condensed, "step", lost)
    assert np.array_equal(a.d, s.nonlinear(**STEPS).d)


def test_far_points_are_left_out():
    """The forces with the points that are too far away left out, along a way of states, against all points."""
    s = strip(3, 30)
    s.add_contact(ct.Cylinder((.5, 0, -1.01), (0, 1, 0), 1.), density=(24, 6))
    p, rng = s._contacts[0].points, np.random.default_rng(0)
    d, less = np.zeros(s.n), 0
    for _ in range(30):
        d = d + rng.uniform(0, 4e-3) * rng.standard_normal(3).repeat(s.n // 3).reshape(3, -1).T.ravel() * rng.uniform(.5, 1, s.n)
        f = np.zeros(s.n)
        p.add_force(d, f)
        less += len(p._close(d)[0]) < len(p.w) // 2
        assert np.allclose(f, p.M.T @ p.force(d)[2].ravel(), rtol=0, atol=1e-12 * max(np.abs(f).max(), 1e-300))
    assert less > 3 and np.abs(f).max() >= 0

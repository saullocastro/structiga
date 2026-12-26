"""Supports that hold the rotation by the moment of the shell: order, derivatives, designs."""
import numpy as np
import pytest

from cad_shapes import sc
from shapes import si

E, NU, H = 1e7, .3, .01
D = E * H**3 / 12 / (1 - NU**2)


def disc(p, n, a=.4637, theory="thin", rotation=True, **o):
    m = sc.Model(a=a)
    s = si.Structure.from_shape(m.disk(m["a"]), si.isotropic(E, NU, H, 1.), elements=n, degree=p, theory=theory, **o)
    s.fix(lambda e: True, "xyz", rotation=rotation)
    s.shells[0].add_pressure(1.)
    return s


def around(f, x, a, h):
    """Derivative of f at x along a by differences of the fourth order."""
    return (8 * (f(x + h * a) - f(x - h * a)) - f(x + 2 * h * a) + f(x - 2 * h * a)) / (12 * h)


def test_clamped_round_plate():
    """Edge that cuts the elements against w = p (a^2 - r^2)^2 / (64 D): the penalty leaves 7.5e-4 on the finer mesh, of the first order."""
    x = np.pi * .4637**6 / 192 / D
    e = [disc(4, n).static().compliance / x - 1 for n in (4, 8)]
    q = disc(4, 8, coupling="penalty").static()
    assert abs(e[0]) < 1e-4 and abs(e[1]) < 1e-5 and q.compliance / x - 1 > 1e-3
    s = disc(4, 8)
    r = s.support_results(s.static().d)
    assert all(np.allclose(abs(y["moment"]), .4637**2 / 8, rtol=1e-2) and abs(y["angle"]).max() < 1e-9 for y in r)


@pytest.mark.parametrize("theory", ["thin", "shear"])
@pytest.mark.parametrize("rotation", [True, "plane"])
def test_derivatives(theory, rotation):
    s = disc(3, 4, theory=theory, rotation=rotation)
    assert all(l["outer"][0] is not None for l in s._links)
    k, n, no = s._k, s.n, np.zeros(0)
    r = np.random.default_rng(4)
    d, a, b = (x * r.standard_normal(n) for x in (1e-4, 1., 1.))
    f = lambda x: np.asarray(k.fint(x))
    K = lambda x: s._csr(k.tangent(x, []))
    close = lambda x, y, tol: np.testing.assert_allclose(x, y, rtol=0, atol=tol * np.abs(y).max())
    close(K(d) @ a, around(f, d, a, 1e-7), 1e-6)
    assert a @ f(d) == pytest.approx(around(s.energy, d, a, 1e-6), rel=1e-6)
    assert k.adjoint(1, d, a, b, no)[3] @ a == pytest.approx(around(lambda x: a @ (K(x) @ b), d, a, 1e-7), rel=1e-6)
    # a step in time
    e = d + 1e-4 * r.standard_normal(n)
    g = lambda x, y: np.asarray(k.mean_fint(x, y, .5, .5, False))
    assert g(d, e) @ (e - d) == pytest.approx(s.energy(e) - s.energy(d), rel=1e-8)
    close(s._csr(k.mean_tangent(d, e, .5, .5, False)) @ a, around(lambda y: g(d, y), e, a, 1e-7), 1e-6)
    v, first = k.mean_adjoint(d, e, a, .5, .5, False)
    assert first @ b == pytest.approx(a @ around(lambda x: g(x, e), d, b, 1e-7), rel=1e-6)
    close(v[3], s._csr(k.mean_tangent(d, e, .5, .5, False)).T @ a, 1e-8)


def test_design():
    """The energy goes with the sixth power of the radius; the differences are those of rebuilt models, over steps of several sizes."""
    q = disc(4, 6).static()
    g = q.compliance_gradient().parameters["a"]
    assert g == pytest.approx(6 * q.compliance / .4637, rel=1e-3)
    d = [around(lambda a: disc(4, 6, a).static().compliance, .4637, 1., h) for h in (1e-4, 4e-5, 2e-5)]
    assert g == pytest.approx(np.median(d), rel=1e-5), d


def test_locally_refined():
    """Cut elements of locally refined patches take the forces of a joint from an element beside them, which can be of another level."""
    from test_nitsche_orders import exact, plate
    s = plate(4, 4).refined("joints", levels=1)
    assert all(j[3] is not None for j in s.nitsche_joints()) and any(type(q.patch).__name__ == "LocalPatch" for q in s.shells)
    assert abs(s.static().compliance / exact("thin") - 1) < 1e-4          # -2.7e-5; the penalty leaves 1.8e-4 and, on finer meshes, falls with the first order only
    k, r = s._k, np.random.default_rng(4)
    d, a = (x * r.standard_normal(s.n) for x in (1e-4, 1.))
    x, y = s._csr(k.tangent(d, [])) @ a, around(lambda x: np.asarray(k.fint(x)), d, a, 1e-7)
    assert np.abs(x - y).max() < 1e-6 * np.abs(x).max()

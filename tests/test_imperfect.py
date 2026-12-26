"""Imperfect shells: the moved surface has no stress, equals a shell built there, and the amplitudes are design parameters."""
import cad_shapes
import numpy as np
import pytest
from post_shapes import difference
from shapes import cylinder, flat, rect, si
from test_patch import curved



def iso(h=.05):
    return si.isotropic(1e3, .3, h, 2., h_name="h")


def shell(patch, theory):
    s = si.Shell(patch, iso(), theory=theory)
    s.clamp("u0"), s.fix("v0", "z"), s.add_edge_force("u1", (1, 2, 3)), s.add_pressure(.5)
    return s


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_equals_a_shell_built_there(theory):
    """Matrices, loads and supports are those of a shell with the moved control points, also conditions that depend on the geometry; without load there are no forces."""
    P = curved().refine((3, 3), (3, 2))
    s, D = shell(P, theory), .02 * np.random.default_rng(0).standard_normal(P.P.shape)
    a, b = s.imperfect(D.ravel(), .7, normalize=False), shell(P.moved(P.P + .7 * D), theory)
    K = b.calc_K0()
    assert abs(a.calc_K0() - K).max() < 1e-12 * abs(K).max() and abs(a.calc_M() - b.calc_M()).max() < 1e-12
    assert np.allclose(a.calc_fext(), b.calc_fext(), atol=1e-12) and not np.any(a.calc_fint(np.zeros(a.n)))
    assert np.allclose(a.static().d, b.static().d, rtol=1e-8, atol=1e-10)
    assert np.array_equal(s.patch.P, P.P)                       # the perfect shell is not changed


def test_modes_and_functions():
    """Vectors are scaled to the largest displacement, matrices have modes in the columns, and a constant along the normals makes a cylinder of another radius."""
    P = cylinder(2., -.5, .5, 0, 1., 3, 8, 4)
    s = si.Shell(P, iso())
    s.fix("u0"), s.fix("u1"), s.add_surface_force((0, 0, -1.))
    b = s.buckling(3)
    assert b.modes.shape == s.frequencies(3).modes.shape == (P.P.size, 3)      # not the additional ones that serve the derivatives
    m = s.imperfect(b.modes, [.01, 0., 0.])
    uv = np.random.default_rng(0).random((400, 2))
    D = np.linalg.norm(m.patch.evaluate(uv) - P.evaluate(uv), axis=1)
    assert .0098 < D.max() < .01 * (1 + 1e-3)
    assert np.allclose(m.patch.P, s.imperfect(b.modes[:, 0], .01).patch.P)
    X = s.imperfect(lambda X: np.full(len(X), .1)).patch.evaluate(uv)
    r = np.hypot(X[:, 0], X[:, 2])
    assert np.allclose(abs(r - 2), .1, atol=1e-5)
    assert np.allclose(s.imperfect(lambda X: X * [.1, 0, .1]).patch.P, P.P * [1.1, 1, 1.1])


def angle(a=(0., 0.), theory="thin"):
    """Two plates that meet at a right angle, with two imperfections."""
    A, B = flat((0, 0, 0), (1, 0, 0), (0, .5, 0), 3, 4, 3), flat((0, .5, 0), (1, 0, 0), (0, 0, .4), 3, 4, 3)
    s = si.Structure([si.Shell(x, iso(), theory=theory) for x in (A, B)])
    for x in s.shells:
        x.fix("u0"), x.add_edge_force("u1", (-1, .02, .01))
    f = lambda X: np.stack([0 * X[:, 0], .3 * np.sin(3 * X[:, 0]) * X[:, 2], np.sin(3 * X[:, 0]) * X[:, 1]], 1)
    g = lambda X: X[:, [2, 0, 1]]**2
    return s.imperfect([f, g], [si.Value(a[0], {"a": 1.}), a[1]], [None, "b"])


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_amplitude_gradient(theory):
    """Derivatives with respect to two amplitudes in shells with a joint against models built again."""
    a = np.array([.02, .03])

    def results(x):
        s = angle(x, theory)
        return [s.static(), s.buckling(1), s.frequencies(1)]
    r = results(a)
    g = [r[0].compliance_gradient().parameters, r[1].gradient(0).parameters, r[2].gradient(0).parameters]
    val = lambda x: np.array([(q := results(x))[0].compliance, q[1].values[0], q[2].values[0]])
    for k, n in enumerate("ab"):
        for step in (1e-3, 3e-4):
            assert np.allclose(difference(lambda t: val(a + t * np.eye(2)[k]), step), [x[n] for x in g], rtol=1e-6), (n, step)


def test_field_of_structcad():
    """The imperfection of a mesh of structCAD goes on the cylinder with windows; the trimmed shells stay joined."""
    shape, t = cad_shapes.cylinder()
    mesh = shape.mesh(size=.05)
    X = mesh.nodes
    n = np.stack([X[:, 0], 0 * X[:, 1], X[:, 2]], 1) / np.hypot(X[:, 0], X[:, 2])[:, None]
    U = mesh.imperfection(n * np.sin(np.pi * X[:, 1] / .6)[:, None], .003)
    s = si.cad.CadStructure(shape, {k: si.isotropic(70e9, .3, v) for k, v in t.items()}, elements=8)
    m = s.imperfect(mesh.field(U))
    big = max(np.linalg.norm(b.patch.evaluate(b.points[0]) - a.patch.evaluate(a.points[0]), axis=1).max() for a, b in zip(s.shells, m.shells))
    assert .9 * .003 < big < 1.05 * .003
    assert not np.any(m.calc_fint(np.zeros(m.n)))
    # A small rotation of the imperfect structure, with its joints, needs no force. The field of the coarse mesh has kinks, so its fits on the two sides of a joint differ by 0.3 % of the amplitude.
    smooth = s.imperfect(lambda X: .003 * np.sin(np.pi * X[:, 1] / .6)[:, None] * np.stack([X[:, 0], 0 * X[:, 1], X[:, 2]], 1) / np.hypot(X[:, 0], X[:, 2])[:, None])
    for q, tol in ((smooth, 1e-9), (m, 5e-6)):
        X = np.concatenate([x.patch.P.reshape(-1, 3) for x in q.shells])
        K, r = q.calc_K0(), np.cross([.2, 1., -.4], X).ravel()
        assert np.abs(K @ r).max() < tol * abs(K).max() * abs(r).max()


def test_refusals():
    s = si.Shell(rect(1, 1, 3, 2, 2), iso())
    for shape, amplitude, message in ((np.zeros(s.n), 1., "zero"), (np.zeros(5), 1., "5 values"), (np.ones(s.n), np.nan, "amplitude nan"), (lambda X: X[:, :2], 1., "returns the shape"),
                                      (lambda X: X[:, 0] / 0. * 0., 1., "not finite"), ([np.ones(s.n)], [1., 2.], "2 amplitudes")):
        with np.errstate(all="ignore"), pytest.raises(ValueError, match=message):
            s.imperfect(shape, amplitude)

"""Pressures and forces from points and from other meshes: resultant, moment and work, linear fields, load cases, and derivatives against differences."""
import numpy as np
import pytest
from shapes import flat, roof, si
from structiga import gradients as gr
from structiga import transfer as tr
from test_gradients import direction

R = np.random.default_rng(3)
X = roof(2, .6, 3, 3, 2, 3)
DP, DW = direction(X, .05)
ANGLE = R.uniform(-.55, .55, 40)
AT = np.stack([2.05 * np.sin(ANGLE), R.uniform(.1, 2.9, 40), 2.05 * np.cos(ANGLE)], 1)
OUT = np.r_[AT, [[2.05 * np.sin(.65), 1., 2.05 * np.cos(.65)]]]                 # one beyond an edge
V = R.standard_normal(41)


def shell(kind, t=0.):
    s = si.Shell(X.moved(X.P + t * DP, X.w + t * DW), si.isotropic(1e3, .3, .05, 1.))
    if kind == "flow":
        s.add_flow((1, .3, 0), 2., .7), s.add_flow((0, 1, 0), 1., 0, True)
    elif kind == "forces":
        s.add_transfer(tr.ForcePoints(OUT, reach=1.), np.outer(V, [1, 2, 3]))
    else:
        s.add_transfer(tr.PressurePoints(AT, kind == "follower"), V[:40])
    return s


@pytest.mark.parametrize("kind", ["flow", "points", "follower", "forces"])
def test_derivatives(kind):
    """Load stiffness, load damping, and the derivatives of a . F and a . K b for the displacements, the geometry with the weights and the values."""
    s = shell(kind)
    a, b, d, v = (x * R.standard_normal(s.n) for x in (1, 1, .05, 1))
    slope = lambda f, h=1e-6: (f(h) - f(-h)) / 2 / h
    close = lambda x, y: np.abs(x - y).max() < 1e-6 * np.abs(y).max()
    along = lambda g: np.sum(g.P * DP) + np.sum(g.w * DW)
    g = gr.d_fext(s, a, d, v)
    assert np.isclose(g.value, a @ s.calc_fext(d, v)) and np.isclose(along(g), slope(lambda h: a @ shell(kind, h).calc_fext(d, v), 1e-5), rtol=1e-6)
    if kind in ("flow", "follower"):
        assert close(s.calc_KL(d, v) @ b, slope(lambda h: s.calc_fext(d + h * b, v))) and close(g.d, s.calc_KL(d, v).T @ a)
        g = gr.d_KL(s, d, a, b, v)
        assert np.isclose(along(g), slope(lambda h: a @ (shell(kind, h).calc_KL(d, v) @ b), 1e-5), rtol=1e-6) and np.isclose(g.d @ a, slope(lambda h: a @ (s.calc_KL(d + h * a, v) @ b)), rtol=1e-6)
    if kind == "flow":
        assert close(s.calc_CL(d) @ b, slope(lambda h: s.calc_fext(d, v + h * b))) and b @ (s.calc_CL(d) @ b) < 0
        s = si.Shell(X, s.section)
        s.add_flow((1, .3, 0), 2.)
        assert np.abs(s.calc_fext()).max() < 1e-14              # without the static part the undeformed shell feels nothing
    else:
        q = tr.d_values(s, a)
        assert np.isclose(np.sum(q * s._transfers[0].values), a @ s.calc_fext(), rtol=1e-12)
    if kind == "forces":
        F, Y, f = s.calc_fext().reshape(-1, 3), X.P.reshape(-1, 3), np.outer(V, [1, 2, 3])
        assert np.allclose(F.sum(0), f.sum(0), atol=1e-12) and np.allclose(np.cross(Y, F).sum(0), np.cross(OUT, f).sum(0), atol=1e-11)


def test_linear_pressure():
    """A linear pressure at the nodes of a mesh of triangles and quadrilaterals, at the middles of its faces or at points: resultant and moments of the exact integrals."""
    x, y = (g.ravel() for g in np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, .5, 5), indexing="ij"))
    nodes, faces = np.c_[x, y, 0 * x + .01], []
    for i in range(6):
        for j in range(4):
            q = [i * 5 + j, (i + 1) * 5 + j, (i + 1) * 5 + j + 1, i * 5 + j + 1]
            faces += [q] if (i + j) % 2 else [q[:3], [q[0], q[2], q[3]]]
    P, p = flat((0, 0, 0), (1, 0, 0), (0, .5, 0), 3, 4, 4), lambda x: 1 + 2 * x[:, 0] - 3 * x[:, 1]
    exact = .625, .125, -.5 * (.5 + 2 / 3 - .375)
    middles = np.array([nodes[f].mean(0) for f in faces])
    for source, values, tol in ((tr.PressureMesh(nodes, faces), p(nodes), 1e-12), (tr.PressurePoints(nodes[::3]), p(nodes[::3]), 1e-10), (tr.PressureMesh(nodes, faces, at="faces"), p(middles), 1e-1)):
        s = si.Shell(P, si.isotropic(1e3, .3, .05, 1.))
        s.add_transfer(source, values)
        F = s.calc_fext().reshape(-1, 3)
        M = np.cross(P.P.reshape(-1, 3), F).sum(0)
        assert np.allclose((F[:, 2].sum(), M[0], M[1]), exact, rtol=tol, atol=0), (source, F.sum(0), M)
    # pressures at the faces: the resultant is that of the other mesh
    area = np.array([.5 * np.linalg.norm(np.cross(nodes[f[1]] - nodes[f[0]], nodes[f[2]] - nodes[f[0]])) * (len(f) - 2) for f in faces])
    assert np.isclose(F[:, 2].sum(), area @ p(middles), rtol=1e-12)


def test_load_cases_and_refined():
    """A model without its loads keeps everything else; a refined one has the same resultant."""
    s = shell("follower")
    s.clamp("u0"), s.add_flow((1, 0, 0), 3., 1.), s.add_temperature(5.), s.add_pressure(2.)
    c = s.without_loads()
    assert not np.any(c.calc_fext()) and not c.follower and np.array_equal(c.calc_K0().toarray(), s.calc_K0().toarray()) and c.reduction[0].shape == s.reduction[0].shape and s.follower
    c.add_transfer(tr.PressurePoints(AT), 1 + AT[:, 0] * AT[:, 1]), c.add_flow((1, 0, 0), 3., 1.)
    t = c.refined("corners", distance=.2, size=.5)
    assert t.n > c.n and np.allclose(t.calc_fext().reshape(-1, 3).sum(0), c.calc_fext().reshape(-1, 3).sum(0), rtol=1e-3) and t.calc_CL().nnz


def test_trimmed():
    """Forces and pressures on a stiffened panel whose cutout moves."""
    pytest.importorskip("structcad")
    import cad_shapes as cs

    def make(x=.3):
        shape, t = cs.panel(x=x)
        s = si.Structure.from_shape(shape, {k: si.isotropic(cs.E, cs.NU, .002, cs.RHO) for k in t}, elements=dict(skin=4, blade=(3, 1)))
        skin = [i for i, q in enumerate(s.shells) if np.ptp(q.patch.P[..., 2]) < 1e-9]
        s.add_transfer(tr.PressurePoints([[0, 0, 0], [.6, 0, 0], [0, .4, 0], [.6, .4, 0], [.3, .3, 0]]), 1e3 * np.array([1, 2, -1, 3, .5]), skin)
        s.add_transfer(tr.ForcePoints([[.1, .1, .01], [.55, .33, 0]]), [[1, 2, 30.], [5, -6, 7]], skin)
        return s
    s = make()
    a = np.sin(np.arange(s.n))
    g, h = gr.d_fext(s, a).parameters["x"], 1e-5
    # the unknowns belong to the control points of the untrimmed patches, which the cutout does not move
    assert np.isclose(g, (make(.3 + h).calc_fext() @ a - make(.3 - h).calc_fext() @ a) / 2 / h, rtol=1e-6)


def test_refusals():
    s = shell("points")
    for f, words in [(lambda: s.add_transfer(tr.ForcePoints([[9, 9, 9.]]), [[1, 0, 0]]), "away from the shells"), (lambda: s.add_transfer(tr.ForcePoints(AT), V[:40]), "finite numbers of the shape"), (lambda: s.add_transfer(tr.PressurePoints(AT), V[:3]), "pressures"),
                     (lambda: s.add_transfer(tr.PressurePoints(AT), V[:40], 3), "the model has 1"), (lambda: tr.d_values(s, np.zeros(s.n), 4), "the model has 1"), (lambda: tr.PressurePoints(AT[:, :2]), "points")]:
        with pytest.raises(ValueError, match=words):
            f()

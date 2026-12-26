"""Interlaminar stresses of laminates that vary: constant fields, one material described in two ways, the closed solutions of the wedge, equilibrium by differences, and gradients."""
import numpy as np
import pytest
from shapes import BEZ, rect, roof, si
from structiga import measures as me
from test_varying import PATH, curved, derivatives

P = dict(E1=140e3, E2=10e3, nu12=.3, G12=5e3, G13=5e3, G23=3.5e3)


def field(x):
    return si.SplineField(f"f{x:g}".replace("-", "m").replace(".", "_"), np.full((2, 2), float(x)))


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_constant_fields(theory):
    """Fields with equal control values give the stresses of the constant laminate to rounding."""
    X, r = roof(10, .5, 8, 3, 5, 5), np.random.default_rng(1)
    s = [si.Shell(X, si.Laminate([si.Ply(f(.1), angle=f(30), **P), si.Ply(f(.2), angle=f(-50), **P), si.Ply(f(.15), angle=f(90), **P)], (1, .3, .1), 7., offset=f(.05)), None, theory) for f in (float, field)]
    x, d = X.P.reshape(-1, 3), 1e-3 * r.standard_normal(s[0].n)
    d[:x.size] = 1e-3 * (x @ r.standard_normal((3, 3)) + x**2 @ r.standard_normal((3, 3)) / 9).ravel()
    a, b = (q.interlaminar(d, [(.3, .4), (.8, .15)]) for q in s)
    assert np.abs(a - b).max() < 1e-13 * np.abs(a).max()


def test_polar_laminate():
    """Fibres at fixed angles to the radius of a ring sector, once with axes that turn with the patch and a constant laminate, once with fixed axes and angles that vary: other terms, the same stresses for a given smooth deflection, up to an error of the third order."""
    a, uv, error = np.pi / 6, [(.31, .42), (.7, .8), (.55, .2)], []
    H = np.array([[(r, 0, 0, 1), (r, r * np.tan(a), 0, np.cos(a)), (r * np.cos(2 * a), r * np.sin(2 * a), 0, 1)] for r in (1., 2.)])
    turn = si.FunctionField(lambda x: 180 / np.pi * np.arctan(x[:, 1] / x[:, 0]))
    for n in (6, 12):
        X, v = si.Patch(H[..., :3], (1, 2), (BEZ[1], BEZ[2]), H[..., 3]).refine((4, 4), (n, n)), []
        d = np.zeros((X.n, 3))
        x = np.stack(np.meshgrid(*X.greville(), indexing="ij"), -1).reshape(-1, 2)
        R, x = X.functions(x)[0], X.evaluate(x)
        d[:, 2] = np.linalg.solve(R.toarray(), .01 * np.sin(2 * x[:, 0] + x[:, 1]) * np.cos(x[:, 1]))
        for direction, t in (None, 0.), ((1, 0, 0), turn):
            v.append(si.Shell(X, si.Laminate([si.Ply(.01, angle=t + b, **P) for b in (30., -20., 75.)], direction)).interlaminar(d.ravel(), uv, True))
        error.append(np.abs(v[0] - v[1]).max() / np.abs(v[0]).max())
    assert error[1] < 1e-3 and error[1] < error[0] / 6, error


def wedge(alpha, force=0., moment=0., n=24):
    """Strip of the width 1 without Poisson's effect from x = 1 to 2, whose faces at z = +-x tan(alpha) meet at the apex x = 0, in six plies; loaded at its thin end as by a force across or a moment at the apex."""
    g, E = np.tan(alpha), 1e4
    h = si.FunctionField(lambda x: g * x[:, 0] / 3)
    s = si.Shell(rect(1, 1, 4, n, 1).moved(rect(1, 1, 4, n, 1).P + [1, 0, 0]), si.Laminate([si.Ply(h, E1=E, E2=E, nu12=0., G12=E / 2, G13=E / 2, G23=E / 2)] * 6, (1, 0, 0)), theory="shear")
    s.clamp("u1"), s.fix(np.arange(s.patch.n), "y")
    s.add_edge_force("u0", (0, 0, force)), s.add_edge_moment("u0", force + moment)
    return s


@pytest.mark.parametrize("alpha", [.02, .1])
def test_wedge(alpha):
    """Michell's wedge: under a force at the apex the stresses are radial, so the surfaces between the plies, which all go through the apex, carry nothing, though every formula for a constant thickness gives 1.5 F / h. Under a moment M at the apex the shear stress
    on the radial line at the angle t is M (cos 2t - cos 2a) / (r^2 (sin 2a - 2a cos 2a)). The theory of the shell differs by terms of the order a^2."""
    s = wedge(alpha, force=1.)
    v = s.interlaminar(s.static().d, (.5, .5), True)[0, :, :, 0]
    assert np.abs(v).max() < 2 * alpha**2 * 1.5 / (3 * np.tan(alpha))
    s = wedge(alpha, moment=1.)
    v = s.interlaminar(s.static().d, (.5, .5), True)[0, :, :, 0]
    z = np.tan(alpha) * (np.arange(-3, 3)[:, None] + [0, .5, 1]) / 3
    t = np.arctan(z)
    e = (np.cos(2 * t) - np.cos(2 * alpha)) / (1.5**2 * (1 + z**2)) / (np.sin(2 * alpha) - 2 * alpha * np.cos(2 * alpha))
    assert np.abs(np.abs(v) - e).max() < 3 * alpha**2 * e.max()


RESULTS = {"point": lambda s: s.static().measure_gradient(me.interlaminar("13", 1, "bottom"), (.3, .4)), "top": lambda s: s.static().measure_gradient(me.interlaminar("23", 2, "middle"), (.8, .6)),
           "delamination": lambda s: s.static().measure_gradient(me.delamination(80, 60), how="integral"), "path": lambda s: s.nonlinear(**PATH).measure_gradient(me.delamination(80, 60), how="ks", parameter=8),
           "strength": lambda s: s.static().strength(me.delamination(80, 60)).gradient()}


@pytest.mark.parametrize("name, theory", list(zip(RESULTS, ["thin", "shear"] * 3)) + [("point", "shear")])
@pytest.mark.filterwarnings("ignore:ply 2. the thickness of steered tows")
def test_gradients(name, theory):
    """Geometry, control values of angles, thicknesses and the offset, and named numbers, against models built again: the slopes of the fields change as well."""
    make = lambda i: lambda h: RESULTS[name](curved(h * np.eye(3)[i], theory)).value
    for i, x in enumerate(derivatives(RESULTS[name](curved((0, 0, 0), theory)))):
        f = make(i)
        e = [(f(h) - f(-h)) / 2 / h for h in ((8e-4, 4e-4) if i == 0 else (4e-3, 2e-3))]
        assert np.isclose((4 * e[1] - e[0]) / 3, x, rtol=3e-6), (i, x, e)

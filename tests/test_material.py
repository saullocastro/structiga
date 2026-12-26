"""Constants of materials as design parameters: derivatives of results against differences of models built again."""
import numpy as np
import pytest

from shapes import rect, si
from structiga import measures, strength

BASE = dict(E1=140e9, E2=10e9, nu12=.3, G12=5e9, G13=5e9, G23=3e9, rho=1600., alpha1=1e-6, alpha2=3e-5)
STRENGTHS = dict(Xt=1500e6, Xc=1200e6, Yt=50e6, Yc=200e6, S12=80e6)


def shell(theory="thin", held="u0", **change):
    c = {**BASE, **change}
    s = si.Shell(rect(1., .6, 4, 6, 4), si.Laminate([si.Ply(2e-3, angle=a, strengths=STRENGTHS, **c) for a in (0, 45, 90, 20)]), theory=theory)
    s.clamp(held)
    return s


def loaded(s):
    s.add_pressure(100.), s.add_temperature(5., 100.)
    return s.static()


RESULTS = {
    "displacement": lambda s: loaded(s).displacement_gradient((1, 1), (0, 0, 1)),
    "stress": lambda s: loaded(s).measure_gradient(measures.stress("22", 2, "top"), (.3, .4)),
    "tsai_wu": lambda s: loaded(s).measure_gradient(strength.tsai_wu()),
    "frequency": lambda s: s.frequencies(4).gradient(1),
    "path": lambda s: (s.add_edge_force("u1", (0, 0, 300.)), s.nonlinear(initialInc=.5))[1].displacement_gradient((1, 1), (0, 0, 1))}


@pytest.mark.parametrize("theory", ["thin", "shear"])
@pytest.mark.parametrize("result", list(RESULTS))
def test_gradients(result, theory):
    f, names = RESULTS[result], [n for n in BASE if theory == "shear" or n not in ("G13", "G23")]
    g = f(shell(theory, **{n: si.Value(BASE[n], {n: 1.}) for n in names}))
    for n in names:
        q = [(f(shell(theory, **{n: BASE[n] * (1 + e)})).value - f(shell(theory, **{n: BASE[n] * (1 - e)})).value) / (2 * e * BASE[n]) for e in (1e-3, 1e-4)]
        assert min(abs(g.parameters[n] - x) for x in q) * BASE[n] < 2e-6 * abs(g.value), (n, g.parameters[n], q)


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_interlaminar(theory):
    def f(**k):
        s = shell(theory, **k)
        s.add_pressure(100.)
        return s.static().measure_gradient(measures.interlaminar("13", 1, "top"), (.3, .4))
    g = f(E1=si.Value(BASE["E1"], {"E1": 1.}))
    q = (f(E1=BASE["E1"] * 1.0001).value - f(E1=BASE["E1"] * .9999).value) / (2e-4 * BASE["E1"])
    assert abs(g.parameters["E1"] / q - 1) < 1e-5


def test_isotropic():
    """The shear modulus changes with both constants, and the matrices can be read."""
    k = dict(E=70e9, nu=.3)
    f = lambda **c: si.isotropic(**{**k, **c}, h=.01)
    s = si.isotropic(si.Value(70e9, {"E": 1}), si.Value(.3, {"nu": 1}), .01)
    for n, x in k.items():
        q = [(f(**{n: x * 1.0001}).__getattribute__(m) - f(**{n: x * .9999}).__getattribute__(m)) / (2e-4 * x) for m in ("C", "shear")]
        i = s.names.index(n)
        assert np.allclose(s.dC[i], q[0], atol=1e-6 * np.abs(q[0]).max()) and np.allclose(s.dshear[i], q[1], atol=1e-6 * np.abs(q[1]).max())
    assert np.isclose(s.D[0, 0], 70e9 * 1e-6 / 12 / .91) and np.isclose(s.A[0, 1], .3 * s.A[0, 0]) and not s.B.any()


def test_refused():
    c = {**BASE, "E1": si.Value(140e9, {"E1": 1})}
    with pytest.raises(ValueError, match="do not vary"):
        si.Laminate([si.Ply(2e-3, angle=si.SplineField("a", np.zeros((3, 3))), **c)])
    s = si.Shell(rect(1., .6, 3, 3, 3), si.Laminate([si.Ply(2e-3, **c)]))
    s.clamp("u0"), s.add_pressure(1.)
    with pytest.raises(ValueError, match="max_strain"):
        s.static().measure_gradient(strength.max_strain(dict(Xt=.01, Xc=.01, Yt=.01, Yc=.01, S12=.01)))

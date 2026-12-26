"""Joints with the forces of one side along a curve that trims both shells: rates of convergence against the series of Navier, cuts of any size, and derivatives with respect to shape, thickness and material against differences."""
import functools

import numpy as np
import pytest
from cad_shapes import sc
from shapes import si

EM, H = 1e7, .01


def plate(p, n, theory="thin", r=.2731, c=(.4637, .5219), section=None, **options):
    """Supported square plate of a disc and the rest around it, two trimmed sides with meshes that do not fit."""
    m = sc.Model(r=r)
    s = m.fragment([m.rect(1, 1), m.disk(m["r"], center=(*c, 0))])
    t = si.Structure.from_shape(s, section or si.isotropic(EM, .3, H, 1.), elements=n, degree=p, theory=theory, **{"coupling": "nitsche", **options})
    at = lambda k, v: (lambda e: abs(e.midpoint[k] - v) < 1e-9)
    for v in (0., 1.):
        t.fix(at(0, v), "yz"), t.fix(at(1, v), "xz")
    for q in t.shells if theory == "shear" else ():
        if np.ptp(q.patch.P.reshape(-1, 3)[:, 0]) > .99:        # hard supports: the solution is a product of sines
            q.fix_shear("u0", "v"), q.fix_shear("u1", "v"), q.fix_shear("v0", "u"), q.fix_shear("v1", "u")
    for q in t.shells:
        q.add_pressure(1.)
    return t


def exact(theory):
    D, G = EM * H**3 / 12 / (1 - .09), 5 / 6 * EM / 2.6 * H
    a, b = np.meshgrid(*[np.arange(1, 800, 2)] * 2)
    L = np.pi**2 * (a**2 + b**2.)
    return np.sum((16 / (np.pi**2 * a * b))**2 / 4 * (1 / (D * L**2) + (theory == "shear") / (G * L)))


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_order(theory):
    """Order 2 (p - 1) of the energy at a curved joint; the penalty stays at 5e-5 for degree 3."""
    for p, n, tol in ((2, (6, 12), 5e-3), (3, (6, 12), 3e-5), (4, (6, 12), 2e-7)):
        e = []
        for k in n:
            t = plate(p, k, theory)
            assert all(j[3] is not None for j in t.nitsche_joints())
            e.append(abs(t.static().compliance / exact(theory) - 1))
        assert e[1] < tol and np.log2(e[0] / e[1]) > 2 * (p - 1) - .6, (p, e)


def test_cuts():
    """Elements of which almost nothing is left: the factor of the penalty stays bounded, and so do the results and the first frequency."""
    from structiga.joints import _flux
    r = []
    for k in range(1, 9):
        t = plate(3, 8, r=.25 - 10.**-k, c=(.5, .5))
        r.append((max(np.max(f["per"]) for f in _flux(t) if f["per"] is not None), t.static().compliance / exact("thin"), t.frequencies(1).values[0]))
    r = np.array(r)
    assert r[:, 0].max() < 1000 and np.ptp(r[2:, 1]) < 1e-6 and np.ptp(r[2:, 2]) < 1e-6 * r[0, 2]


@functools.lru_cache
def results(theory, kind, name=None, step=0.):
    x = {"r": .2731, "h": H, "E": EM, "f": 0.}
    if name:
        x[name] += step
    if kind == "fields":
        f = np.random.default_rng(2).random((4, 4)) * .004 + .006
        h = si.SplineField("f", f + x["f"], chart=si.PlaneChart(), domain=((0, 1), (0, 1)))
    else:
        h = si.Value(x["h"], {"h": 1.})
    ply = lambda h, a: si.Ply(h, si.Value(x["E"], {"E": 1.}) if kind != "fields" else EM, EM / 10, .3, EM / 20, EM / 20, EM / 25, angle=a, rho=1., alpha1=1e-4, alpha2=3e-4)
    t = plate(2, 5, theory, r=x["r"], section=si.Laminate([ply(h, 30.), ply(.007, -40.)]))
    for q in t.shells:
        q.add_temperature(2., 5.)
    s = t.static()
    w = t.frequencies(1)
    n = t.nonlinear()
    b = [s.compliance_gradient(), w.gradient(0), n.displacement_gradient((.5, .5), (0, 0, 1.))]
    return np.array([s.compliance, w.values[0], float(np.ravel(t.displacement(n.d[-1], [(.5, .5)]))[2])]), b


@pytest.mark.parametrize("theory", ["thin", "shear"])
@pytest.mark.parametrize("kind", ["numbers", "fields"])
def test_gradients(theory, kind):
    v, g = results(theory, kind)
    for name, h in (("r", 2e-5), ("f", 1e-6)) if kind == "fields" else (("r", 2e-5), ("h", 1e-6), ("E", 1e2)):
        d = [(8 * (results(theory, kind, name, k)[0] - results(theory, kind, name, -k)[0]) - results(theory, kind, name, 2 * k)[0] + results(theory, kind, name, -2 * k)[0]) / (12 * k) for k in (h,)][0]
        for i, q in enumerate(g):
            x = np.sum(q.fields["f"]) if name == "f" else q.parameters[name]
            size = max(abs(x), 1e-2 * abs(v[i] / {"r": .2731, "h": H, "E": EM, "f": H}[name]))      # temperature and pressure can cancel
            assert abs(x - d[i]) < 2e-5 * size, (name, i, x, d[i])

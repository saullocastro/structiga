"""Derivatives of the results of trimmed structures with respect to CAD parameters, against structures built again for other values, on the same knot lines."""
import numpy as np
import pytest

import shapes  # noqa: F401  sets the paths

sc = pytest.importorskip("structcad")
import cad_shapes as cs  # noqa: E402
import structiga as si  # noqa: E402
from cad_shapes import E, NU, RHO  # noqa: E402
from structiga import gradients as gr  # noqa: E402

at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-9)
STRESS = si.measures.von_mises(1e6)


def sections(shape, thickness):
    return {k: si.isotropic(E, NU, si.cad.value(shape.model, t), RHO) for k, t in thickness.items()}


def plate(elements=8, **p):
    """Hole that moves and grows in one patch."""
    m = sc.Model(**{**dict(r=.12, x=.47, t=.01), **p})
    s = si.Structure.from_shape((m.rect(1, 1) - m.disk((m["x"], .52, 0), m["r"])).tag("plate"), si.isotropic(E, NU, si.cad.value(m, m["t"]), RHO), elements=elements)
    s.clamp(at(0, 0.)), s.add_edge_force(at(0, 1.), (-1e4, 300., 100.)), s.add_pressure("plate", 800.)
    return s


def slide(elements=None, **p):
    """Oblique blade that ends inside the only patch of the skin and slides over it."""
    m = sc.Model(**{**dict(y=.17, a=.115, x=.42), **p})
    skin = (m.rect(.6, .4) - m.disk((m["x"], .3, 0), .05)).tag("skin")
    blade = m.line((m["a"], m["y"], 0), (.45, m["y"] + .02, 0)).extrude((0, 0, .04)).tag("blade")
    s = si.Structure.from_shape(m.fragment([skin, blade]), si.isotropic(E, NU, .004, RHO), elements=elements or dict(skin=6, blade=(5, 2)))
    s.clamp(at(0, 0.)), s.add_edge_force(at(0, .6), (-1e4, 30., 10.)), s.add_pressure("skin", 800.)
    return s


def tied(elements=4, **p):
    """Blade on the face of a skin: the arm is half the thickness, a parameter."""
    m = sc.Model(**{**dict(y=.17, t=.01, h=.05, x=.3), **p})
    z = m["t"] / 2
    parts = [(m.rect(.6, .4) - m.disk((m["x"], .31, 0), .04)).tag("skin"), m.line((0, m["y"], z), (.6, m["y"] + .02, z)).extrude((0, 0, m["h"])).tag("blade")]
    s = si.Structure.from_shape(m.collect(parts), {"skin": si.isotropic(E, NU, si.cad.value(m, m["t"]), RHO), "blade": si.isotropic(E, NU, .004, RHO)}, elements=elements)
    s.tie(lambda e: at(0, .3)(e) and abs(e.midpoint[2] - z.value) < 1e-9, "skin")
    s.clamp(at(0, 0.)), s.add_edge_force(at(0, .6), (-1e4, 30., 10.)), s.add_pressure("skin", 800.)
    return s


def curved(elements=5, theory="thin", **p):
    """Cylindrical panel, whose weights depend on the angle, with a hole and a pressure that follows."""
    m = sc.Model(**{**dict(R=.5, a=1.2, r=.06, z=.21, t=.004), **p})
    arc = m.arc((0, 0, 0), m["R"], np.pi / 2 - m["a"] / 2, np.pi / 2 + m["a"] / 2, normal=(0, -1, 0), xdir=(1, 0, 0))
    s = si.Structure.from_shape(arc.extrude((0, .5, 0)) - m.cylinder(m["r"], 1., origin=(.03, m["z"], 0)), si.isotropic(E, NU, si.cad.value(m, m["t"]), RHO), elements=elements, theory=theory)
    s.clamp(at(1, 0.)), s.add_edge_force(at(1, .5), (30., -2e4, -300.)), s.add_pressure(lambda f: True, 2000., follower=True)
    return s


def shear(**p):
    return curved(theory="shear", **p)


def wing(elements=None, **p):
    """Wing box: ribs and spar that move between ruled skins, with a hole in a rib."""
    shape, t = cs.wing(**p)
    s = si.Structure.from_shape(shape, sections(shape, t), elements=elements, size=None if elements else .5)
    s.fix(at(1, 0.)), s.add_edge_force(at(1, 2.), (0, 0, 300.)), s.add_pressure("rib", 800.)
    return s


def results(s, nonlinear, order, gradients):
    """Pairs of values and derivatives, or the values alone."""
    r, f, b, m = s.static(), s.frequencies(2), s.buckling(2), dict(how="integral", parameter=order)
    v = dict(mass=s.mass(), compliance=r.compliance, stress=r.measure_value(STRESS, **m), frequency=f.values[0], buckling=b.values[0])
    if nonlinear:
        n = s.nonlinear(initialInc=1., maxInc=1.)
        v.update(displacement=n.displacement_gradient((.99, .5), (0, 0, 1.)).value, final_stress=n.measure_value(STRESS, **m))
    if not gradients:
        return v
    g = [gr.d_mass(s), r.compliance_gradient(), r.measure_gradient(STRESS, **m), f.gradient(0), b.gradient(0)]
    if nonlinear:
        g += [n.displacement_gradient((.99, .5), (0, 0, 1.)), n.measure_gradient(STRESS, **m)]
    return {k: (x, y.parameters) for (k, x), y in zip(v.items(), g)}


@pytest.mark.parametrize("build, values, nonlinear, order, tol", [
    (plate, dict(r=.12, x=.47, t=.01), True, 6, 1e-4), (slide, dict(y=.17, a=.115, x=.42), True, 6, 1e-3), (tied, dict(y=.17, t=.01, h=.05, x=.3), True, 6, 3e-4),
    (curved, dict(R=.5, a=1.2, r=.06, z=.21, t=.004), True, 6, 1e-4), (shear, dict(a=1.2, r=.06, z=.21, t=.004), False, 6, 1e-4), (wing, dict(x=.71, r=.03, xs=.4537), False, 8, 1e-3), (wing, dict(ch=1., t=.003, sw=.2), False, 8, 1e-3)])
def test_against_structures_built_again(build, values, nonlinear, order, tol):
    """The solutions are exact to about 1e-9, which hides very small derivatives: these are measured by the value itself.
    The derivative of an integral over a moving part assumes an exact quadrature, which the mean of the stresses reaches by dividing the elements."""
    s = build()
    exact = results(s, nonlinear, order, True)
    for name, v in values.items():
        errors = {k: [] for k in exact}
        for h in (3e-3 * v, 3e-4 * v):
            a, b = (results(build(elements=s.elements, **{name: v + e}), nonlinear, order, False) for e in (h, -h))
            for k, (x, g) in exact.items():
                g = g.get(name, 0)
                errors[k].append(abs((a[k] - b[k]) / (2 * h) - g) / max(abs(g), 1e-2 * abs(x / v)))
        for k, e in errors.items():
            assert min(e) < tol, (name, k, e)


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_stiffness_of_the_stresses(theory):
    """The part of the geometric stiffness from the stresses, s(u) . e''(a, b): its cyclic sum is the whole one, and its derivatives agree with those by differences and with each other.

    The sum holds for a joint only if its stiffness does not turn with the normals, thus with equal factors along and across the shell: here in the limit of a very thick section."""
    def make(thick=None, **p):
        m = sc.Model(**{**dict(y=.17, t=.01, h=.05), **p})
        parts = [(m.rect(.6, .4) - m.disk((.3, .31, 0), .04)).tag("skin"), m.line((0, m["y"], m["t"] / 2), (.6, m["y"] + .02, m["t"] / 2)).extrude((0, 0, m["h"])).tag("blade")]
        s = si.Structure.from_shape(m.collect(parts), si.isotropic(E, NU, thick or si.cad.value(m, m["t"])), elements=(4, 2), theory=theory)
        s.tie(lambda e: at(0, .3)(e) and e.midpoint[2] < .02 and e.midpoint[2] > 0, "skin")
        return s
    s, rng = make(), np.random.default_rng(0)
    a, b, u, du = (rng.normal(size=s.n) * 1e-2 for _ in range(4))
    f = lambda q, x, y, z: y @ q.calc_KG(x, False) @ z
    k = make(1e7)
    assert np.isclose(f(k, u, a, b) + f(k, a, u, b) + f(k, b, u, a), a @ k.calc_KG(u) @ b, rtol=1e-11)
    g = gr.d_KG(s, u, a, b, False)
    assert np.isclose(g.d @ du, f(s, du, a, b), rtol=1e-11)
    for n, v in dict(y=.17, t=.01, h=.05).items():
        e = [abs((f(make(**{n: v + h}), u, a, b) - f(make(**{n: v - h}), u, a, b)) / (2 * h) / g.parameters[n] - 1) for h in (1e-3 * v, 1e-4 * v)]
        assert e[1] < 1e-6 and (e[1] < e[0] / 50 or e[0] < 1e-9), (n, e)
    n = sum(x.patch.n for x in s.shells)
    dP, dw = rng.normal(size=(n, 3)) * 1e-3, rng.normal(size=n) * 1e-2
    assert np.isclose(a @ gr.dKG_dp(s, (dP, dw), u, du, False) @ b, np.sum(g.P * dP) + np.sum(g.w * dw) + g.d @ du, rtol=1e-8)


@pytest.mark.parametrize("name, value", [("xs", .4537), ("sw", .2)])
def test_stress_means_of_high_order_on_a_coarse_mesh(name, value):
    """Means that weigh the peaks, on a wing of 2424 unknowns, against wings built again with two steps. With the points of the stiffness the derivative of order 8 was wrong by 490 % for the spar."""
    s = wing()
    r = s.static()
    kinds = [dict(how="integral", parameter=8), dict(how="integral", parameter=40), dict(how="ks_integral", parameter=2.)]
    g = [r.measure_gradient(STRESS, **k) for k in kinds]
    peak = np.max([STRESS.values(x, q, x.points[0], True).max() for x, q in zip(s.shells, s.split(r.d))])
    assert g[0].value < g[1].value < 1.05 * peak
    errors = []
    for h in (1e-3, 1e-4):
        a, b = (wing(elements=s.elements, **{name: value * (1 + e)}).static() for e in (h, -h))
        errors.append([abs((a.measure_value(STRESS, **k) - b.measure_value(STRESS, **k)) / (2 * h * value) / x.parameters[name] - 1) for k, x in zip(kinds, g)])
    assert np.max(errors[-1]) < 3e-6 and np.max(errors[0]) < 1e-3


def test_mean_that_does_not_converge_is_refused():
    r = plate().static()
    for order, text in ((1e4, "10000"), (1e6, "1e.06")):                    # the second one overflows
        with pytest.raises(ValueError, match=f"order {text} is not accurate"):
            r.measure_gradient(STRESS, how="integral", parameter=order)

"""Derivatives of the results of trimmed structures with respect to CAD parameters, against structures built again for other values, on the same knot lines."""
import functools

import numpy as np
import pytest

import shapes  # noqa: F401  sets the paths

sc = pytest.importorskip("structcad")
import cad_shapes as cs  # noqa: E402
import structiga as si  # noqa: E402
from cad_shapes import E, NU, RHO  # noqa: E402
from structiga import gradients as gr  # noqa: E402
from structiga.analyses import _measure  # noqa: E402

at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-9)
STRESS = si.measures.von_mises(1e6)


def sections(shape, thickness):
    return {k: si.isotropic(E, NU, si.cad.value(shape.model, t), RHO) for k, t in thickness.items()}


def plate(elements=8, **p):
    """Hole that moves and grows in one patch."""
    m = sc.Model(**{**dict(r=.12, x=.47, t=.01), **p})
    s = si.Structure.from_shape((m.rect(1, 1) - m.disk(m["r"], (m["x"], .52, 0))).tag("plate"), si.isotropic(E, NU, si.cad.value(m, m["t"]), RHO), elements=elements)
    s.clamp(at(0, 0.)), s.add_edge_force(at(0, 1.), (-1e4, 300., 100.)), s.add_pressure("plate", 800.)
    return s


def slide(elements=None, **p):
    """Oblique blade that ends inside the only patch of the skin and slides over it."""
    m = sc.Model(**{**dict(y=.17, a=.115, x=.42), **p})
    skin = (m.rect(.6, .4) - m.disk(.05, (m["x"], .3, 0))).tag("skin")
    blade = m.line((m["a"], m["y"], 0), (.45, m["y"] + .02, 0)).extrude((0, 0, .04)).tag("blade")
    s = si.Structure.from_shape(m.fragment([skin, blade]), si.isotropic(E, NU, .004, RHO), elements=elements or dict(skin=6, blade=(5, 2)))
    s.clamp(at(0, 0.)), s.add_edge_force(at(0, .6), (-1e4, 30., 10.)), s.add_pressure("skin", 800.)
    return s


def tied(elements=4, **p):
    """Blade on the face of a skin: the arm is half the thickness, a parameter."""
    m = sc.Model(**{**dict(y=.17, t=.01, h=.05, x=.3), **p})
    z = m["t"] / 2
    parts = [(m.rect(.6, .4) - m.disk(.04, (m["x"], .31, 0))).tag("skin"), m.line((0, m["y"], z), (.6, m["y"] + .02, z)).extrude((0, 0, m["h"])).tag("blade")]
    s = si.Structure.from_shape(m.collect(parts), {"skin": si.isotropic(E, NU, si.cad.value(m, m["t"]), RHO), "blade": si.isotropic(E, NU, .004, RHO)}, elements=elements)
    s.tie(lambda e: at(0, .3)(e) and abs(e.midpoint[2] - z.value) < 1e-9, "skin")
    s.clamp(at(0, 0.)), s.add_edge_force(at(0, .6), (-1e4, 30., 10.)), s.add_pressure("skin", 800.)
    return s


def curved(elements=5, theory="thin", **p):
    """Cylindrical panel, whose weights depend on the angle, with a hole and a pressure that follows."""
    m = sc.Model(**{**dict(R=.5, a=1.2, r=.06, z=.21, t=.004), **p})
    arc = m.arc(m["R"], np.pi / 2 - m["a"] / 2, np.pi / 2 + m["a"] / 2, (0, 0, 0), normal=(0, -1, 0), xdir=(1, 0, 0))
    s = si.Structure.from_shape(arc.extrude((0, .5, 0)) - m.cylinder(m["r"], 1., origin=(.03, m["z"], 0)), si.isotropic(E, NU, si.cad.value(m, m["t"]), RHO), elements=elements, theory=theory)
    s.clamp(at(1, 0.)), s.add_edge_force(at(1, .5), (30., -2e4, -300.)), s.add_pressure(lambda f: True, 2000., follower=True)
    return s


def shear(**p):
    return curved(theory="shear", **p)


def wing(elements=None, load=1., coupling=None, **p):
    """Wing box: ribs and spar that move between ruled skins, with a hole in a rib."""
    shape, t = cs.wing(**p)
    s = si.Structure.from_shape(shape, sections(shape, t), elements=elements, size=None if elements else .5, coupling=coupling)
    s.fix(at(1, 0.)), s.add_edge_force(at(1, 2.), (0, 0, 300. * load)), s.add_pressure("rib", 800. * load)
    return s


def results(s, nonlinear, order, known=None, static=None):
    """Pairs of values and derivatives, and the nonlinear state; or, with the state of the model next to it, the values alone. Without the order of the mean stress this is left out."""
    r, f, b, m = static or s.static(), s.frequencies(2), s.buckling(2), dict(how="integral", parameter=order)
    v = dict(mass=s.mass(), compliance=r.compliance, frequency=f.values[0], buckling=b.values[0])
    if order:
        v["stress"] = r.measure_value(STRESS, **m)
    if nonlinear:
        n = s.nonlinear(initialInc=1., maxInc=1.) if known is None else None
        d = n.d[-1] if known is None else cs.state_next_to(s, known)
        v.update(displacement=s.shells[0].displacement(s.split(d)[0], [(.99, .5)])[0, 2], final_stress=_measure(s, STRESS, d, None, None, "integral", order, False, True))
    if known is not None:
        return v
    g = [gr.d_mass(s), r.compliance_gradient(), f.gradient(0), b.gradient(0)]
    if order:
        g.append(r.measure_gradient(STRESS, **m))
    if nonlinear:
        g += [n.displacement_gradient((.99, .5), (0, 0, 1.)), n.measure_gradient(STRESS, **m)]
    return {k: (x, y.parameters) for (k, x), y in zip(v.items(), g)}, d if nonlinear else r.d


@functools.lru_cache(1)
def start(build, nonlinear, order):
    """The structure that is not changed and its results with gradients, once for all parameters."""
    s = build()
    return s, *results(s, nonlinear, order)


@pytest.mark.parametrize("build, values, nonlinear, order, tol", [
    (plate, dict(r=.12, x=.47, t=.01), True, 6, 1e-4), (slide, dict(y=.17, a=.115, x=.42), True, 6, 1e-3), (tied, dict(y=.17, t=.01, h=.05, x=.3), True, 6, 3e-4),
    (curved, dict(R=.5, a=1.2, r=.06, z=.21, t=.004), True, 6, 1e-4), (shear, dict(a=1.2, r=.06, z=.21, t=.004), True, 6, 1e-4), (wing, dict(x=.71, r=.03), False, 8, 1e-3), (wing, dict(ch=1., t=.003), False, 8, 1e-3)])
def test_against_structures_built_again(build, values, nonlinear, order, tol):
    """The solutions are exact to about 1e-9, which hides very small derivatives: these are measured by the value itself.
    The derivative of an integral over a moving part assumes an exact quadrature, which the mean of the stresses reaches by dividing the elements."""
    s, exact, known = start(build, nonlinear, order)
    for name, v in values.items():
        errors = {k: [] for k in exact}
        for h in (3e-4 * v, 3e-3 * v):
            a, b = (results(build(elements=s.elements, **{name: v + e}), nonlinear, order, known) for e in (h, -h))
            for k, (x, g) in exact.items():
                g = g.get(name, 0)
                errors[k].append(abs((a[k] - b[k]) / (2 * h) - g) / max(abs(g), 1e-2 * abs(x / v)))
            if all(min(e) < tol for e in errors.values()):      # the smallest error of both steps counts: the second step cannot change the verdict
                break
        for k, e in errors.items():
            assert min(e) < tol, (name, k, e)


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_stiffness_of_the_stresses(theory):
    """The part of the geometric stiffness from the stresses, s(u) . e''(a, b): its cyclic sum is the whole one, and its derivatives agree with those by differences and with each other.

    The sum holds for a joint only if its stiffness does not turn with the normals, thus with equal factors along and across the shell: here in the limit of a very thick section."""
    def make(thick=None, **p):
        m = sc.Model(**{**dict(y=.17, t=.01, h=.05), **p})
        parts = [(m.rect(.6, .4) - m.disk(.04, (.3, .31, 0))).tag("skin"), m.line((0, m["y"], m["t"] / 2), (.6, m["y"] + .02, m["t"] / 2)).extrude((0, 0, m["h"])).tag("blade")]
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


HIGH = [dict(how="integral", parameter=8), dict(how="integral", parameter=40), dict(how="ks_integral", parameter=2.)]


@functools.lru_cache(1)
def high_means():
    s, exact, _ = start(functools.partial(wing, coupling="penalty"), False, 8)      # the differences ask for less rounding than Nitsche's joints leave
    r, first = s.static(), exact["stress"]                      # the mean of HIGH[0]
    return s, r, [first] + [(g.value, g.parameters) for g in (r.measure_gradient(STRESS, **k) for k in HIGH[1:])], {k: x for k, x in exact.items() if k != "stress"}


@pytest.mark.parametrize("name, value", [("xs", .4537), ("sw", .2)])
def test_stress_means_of_high_order_on_a_coarse_mesh(name, value):
    """Means that weigh the peaks, on a wing of 2424 unknowns, against wings built again with two steps. With the points of the stiffness the derivative of order 8 was wrong by 490 % for the spar.
    The same wings confirm the other linear results, as in the test above."""
    s, r, g, exact = high_means()
    peak = np.max([STRESS.values(x, q, x.points[0], True).max() for x, q in zip(s.shells, s.split(r.d))])
    assert g[0][0] < g[1][0] < 1.05 * peak
    errors, others = [], []
    for h in (1e-3, 1e-4) if name == "sw" else (1e-4,):      # the strict bound belongs to the small step; that the error falls with the step is shown once
        wings = [wing(coupling="penalty", elements=s.elements, **{name: value * (1 + e)}) for e in (h, -h)]
        a, b = (x.static() for x in wings)
        errors.append([abs((a.measure_value(STRESS, **k) - b.measure_value(STRESS, **k)) / (2 * h * value) / x[name] - 1) for k, (_, x) in zip(HIGH, g)])
        if others and max(others[0]) < 1e-3:                    # the better step counts, as above
            continue
        u, v = (results(x, False, None, r.d, y) for x, y in zip(wings, (a, b)))
        others.append([abs((u[k] - v[k]) / (2 * h * value) - y.get(name, 0)) / max(abs(y.get(name, 0)), 1e-2 * abs(x / value)) for k, (x, y) in exact.items()])
    assert np.max(errors[-1]) < 3e-6 and np.max(errors[0]) < 1e-3
    assert np.max(np.min(others, 0)) < 1e-3, others


MEAN, TIP = dict(how="integral", parameter=8), ((.99, .5), (0, 0, 1.))


def wing_path(s):
    return s.nonlinear(initialInc=1., maxInc=1., relTOL=1e-10)


@functools.lru_cache(1)
def loaded_wing():
    s = wing(coupling="penalty", load=10.)
    n = wing_path(s)
    d = n.d[-1]
    linear = s.static().d
    assert np.abs(d - linear).max() > .5 * np.abs(linear).max()
    return s, d, [n.displacement_gradient(*TIP), n.measure_gradient(STRESS, **MEAN), n.gradient(s.calc_fext()) + gr.d_fext(s, d)]


@pytest.mark.parametrize("name, value", [("xs", .4537), ("ch", 1.), ("r", .03)])
def test_nonlinear_wing(name, value):
    """Ten times the load of the other tests, near the buckling load of the linear analysis, where a panel moves by more than half of the largest deflection against the linear result: displacement, mean stress of order 8 and work of the loads, against wings built again."""
    s, d, g = loaded_wing()

    def values(e):
        q = wing(s.elements, 10., coupling="penalty", **{name: value * (1 + e)})
        x = cs.state_next_to(q, d)
        return np.array([q.shells[0].displacement(q.split(x)[0], TIP[0])[0, 2], _measure(q, STRESS, x, None, None, "integral", MEAN["parameter"], False, True), x @ q.calc_fext()])
    v, g = np.array([x.value for x in g[:2]] + [d @ s.calc_fext()]), np.array([x.parameters[name] for x in g])
    size = np.maximum(np.abs(g), 1e-2 * np.abs(v / value))
    e = [np.abs((values(h) - values(-h)) / (2 * h * value) - g) / size for h in ((3e-3, 3e-4) if name == "r" else (3e-4,))]      # the strict bound for all, the large step once
    assert np.max(e[-1]) < 1e-4 and np.max(e[0]) < 1e-3, e


@pytest.mark.parametrize("theory", ["thin", "shear"])
def test_interlaminar_stresses_with_a_moving_hole(theory):
    """Mean of the index of the stresses between the plies over a trimmed laminate, and a stress at a point near the hole: the points of the interpolation lie also in the hole and outside of the shell."""
    ply = lambda t, a: si.Ply(t, 140e9, 10e9, .3, 5e9, 5e9, 3.5e9, angle=a)
    index = si.measures.delamination(60e6, 40e6)

    def build(elements=6, **p):
        m = sc.Model(**{**dict(R=.5, r=.06, z=.21), **p})
        arc = m.arc(m["R"], np.pi / 2 - .6, np.pi / 2 + .6, (0, 0, 0), normal=(0, -1, 0), xdir=(1, 0, 0))
        shape = arc.extrude((0, .5, 0)) - m.cylinder(m["r"], 1., origin=(.03, m["z"], 0))
        s = si.Structure.from_shape(shape, si.Laminate([ply(.001, 0), ply(.001, 45), ply(.001, 90)], (0, 1, 0)), elements=elements, theory=theory)
        s.clamp(at(1, 0.)), s.add_edge_force(at(1, .5), (30., -2e4, -300.)), s.add_surface_force(lambda f: True, (0, 0, -2000.))
        return s
    s = build()
    uv = [(.62, .45)]
    kinds = [(index, dict(how="integral", parameter=6)), (si.measures.interlaminar("13", 1, "bottom"), dict(uv=uv))]
    r = s.static()
    g = [r.measure_gradient(m, **k) for m, k in kinds]
    for name, value in dict(R=.5, r=.06, z=.21).items():
        e = []
        for h in (3e-4 * value, 3e-3 * value):
            if e and max(e[0]) < 1e-4:                          # the better step counts
                break
            a, b = (build(s.elements, **{name: value + x}).static() for x in (h, -h))
            e.append([abs((a.measure_value(m, **k) - b.measure_value(m, **k)) / (2 * h) / x.parameters[name] - 1) for (m, k), x in zip(kinds, g)])
        assert np.max(np.min(e, 0)) < 1e-4, (name, e)


def test_mean_that_does_not_converge_is_refused():
    r = plate().static()
    for order, text in ((1e4, "10000"), (1e6, "1e.06")):                    # the second one overflows
        with pytest.raises(ValueError, match=f"order {text} is not accurate"):
            r.measure_gradient(STRESS, how="integral", parameter=order)

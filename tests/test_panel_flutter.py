"""Panels in supersonic flow: critical dynamic pressure of flat plates by Galerkin's method (verification/panel_flutter.py) and by a published table, growth and limit cycle in time, and gradients against differences."""
import os
import sys

import numpy as np
import pytest
from shapes import rect, si
from structiga.dynamics import Point
from structiga.flutter import piston_theory
from test_dynamics import DP, DW, shell

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verification"))
E, H = 70e9, .002
D = E * H**3 / 12 / .91


def plate(kind, b=1., angle=0., g=0., n=6, m=6):
    """Plate and its flow with the pressure D per slope, so that the factor is the parameter 2 q a^3 / (D (M^2 - 1)^1/2)."""
    s = si.Shell(rect(1, b, 4, n, m), si.isotropic(E, .3, H, 2700.))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "xyz") if kind == "S" else s.clamp(e)
    f = s.without_loads()
    f.add_flow((np.cos(angle), np.sin(angle), 0), D, g)
    return s, f


def test_flat_plates():
    """The table 1 of [1] has 512.651 with the frequency 42.99 for simple supports and, for clamped edges, 850.418 with 65.43 and 853.80 with 65.504 by two programs. Galerkin's method gives the same, also with a flow at an angle and with a compression by
    heat; for a / b = 0.5 the table has 387 to 392, while the series has 384.17.

    .. [1] C. Pany, "Panel flutter numerical study of thin isotropic flat plates and curved plates with various edge boundary conditions", Politeknik Dergisi 26 (2023) 1467-1473. doi:10.2339/politeknik.1139958"""
    from panel_flutter import flutter
    for args, known in ((("S",), (512.651, 42.99)), (("C",), (850.418, 65.43)), (("S", 1., .5), None), (("S", 2.), None)):
        s, f = plate(*args)
        r, exact = s.panel_flutter(f), flutter(*args)
        x = r.load_factor, r.frequency * np.sqrt(2700 * H / D)
        assert r.kind == "flutter" and np.allclose(x, exact, rtol=6e-4) and (known is None or np.allclose(exact, known, rtol=1.2e-3)), (args, x, exact)
    # compressed by 10 D / a^2 along the flow and across it: heat in a plate that cannot expand
    s, f = plate("S")
    q = si.Shell(s.patch, si.isotropic(E, .3, H, 2700., alpha=1e-5))
    for e in ("u0", "u1", "v0", "v1"):
        q.fix(e, "xyz")
    f = q.without_loads()
    f.add_flow((1, 0, 0), D)
    q.add_temperature(10 * D * .7 / (E * H * 1e-5))
    # the pull across shifts all squares of the frequencies in the same way in one row of modes, n = 1, so it does not matter
    assert np.isclose(q.panel_flutter(f, state=q.static()).load_factor, flutter("S", pull=-10.)[0], rtol=1e-3)
    # the damping of the flow raises the pressure, and the vibrations of the whole model decay below it
    s, f = plate("S", g=.0025 * D)
    r = s.panel_flutter(f)
    assert 515 < r.load_factor < 530 and r.exponents(.99 * r.load_factor).real.max() < 0 < r.exponents(1.01 * r.load_factor).real.max()


def test_limit_cycle():
    """Strip between supports that cannot approach each other: beyond the critical pressure the stretching limits the vibration, to 0.427 thicknesses by Galerkin's method with 8 modes; below it the vibration dies out."""
    from panel_flutter import limit_cycle
    s = si.Shell(rect(1, .1, 4, 5, 1), si.isotropic(12 * .91e6, .3, .01, 100.))
    for e in ("u0", "u1"):
        s.fix(e, "xyz")
    s.symmetry("v0"), s.symmetry("v1")
    f, p = s.without_loads(), Point((.75, .5), (0, 0, 1))
    f.add_flow((1, 0, 0), 420., 8.)
    r = s.panel_flutter(f, vary="slope")
    d = np.real(r.mode) / (p._vector(s) @ np.real(r.mode)) * 4e-3
    grown = s.transient([0, 1.2, 1.5], loads=[(f, 1.)], start=d, step=.006).value(p, window=(1.2, 1.5), how="largest")
    assert np.isclose(grown, limit_cycle(420, 8., 12e4, 8, 3.), rtol=.01), grown / .01
    small = s.transient([0, .6, .8], loads=[(f, .9 * r.load_factor)], start=d, step=.01).value(p, window=(.6, .8), how="largest")
    assert small < 2e-3


CASES = {"free of stress": ({}, {}, 0.), "damping": ({}, dict(damping=(20., 1e-6)), 60.), "shear, slope": (dict(theory="shear"), dict(damping=(20., 1e-6), vary="slope"), 2000.), "heated": (dict(heat=20.), "static", 60.), "loaded": (dict(heat=20., dead=3e4), "nonlinear", 60.)}


@pytest.mark.parametrize("name", CASES)
def test_gradients(name):
    """Curved panel, flow at an angle: for the geometry with the weights and for the thickness."""
    k, o, g = CASES[name]

    def run(**p):
        q = {**k, **p}
        dead = q.pop("dead", 0)
        s = shell(pressure=0, **q)
        if dead:
            s.add_pressure(dead)
        f = s.without_loads()
        f.add_flow((.3, 1, 0), 1e5, g)
        return s.panel_flutter(f, modes=12, **(o if isinstance(o, dict) else dict(state=getattr(s, o)(**({} if o == "static" else dict(initialInc=.5))))))
    d = run().gradient()
    for x, along in ((np.sum(d.P * DP) + np.sum(d.w * DW), lambda h: dict(t=h)), (.004 * d.parameters["t"], lambda h: dict(dt=.004 * h))):
        e = [(run(**along(h)).load_factor - run(**along(-h)).load_factor) / 2 / h for h in (2e-4, 1e-4)]
        assert np.isclose((4 * e[1] - e[0]) / 3, x, rtol=2e-6), (name, x, e)


def test_stiffened_panel():
    """Heated panel with a cutout and three blades in a flow at an angle: parameters that move the cutout and the blades."""
    pytest.importorskip("structcad")
    import cad_shapes as cs
    at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-9)

    def run(**p):
        shape, t = cs.panel(**p)
        s = si.Structure.from_shape(shape, {k: si.isotropic(cs.E, cs.NU, si.cad.value(shape.model, h), cs.RHO, alpha=2e-5) for k, h in t.items()}, elements=dict(skin=4, blade=(3, 1)))
        s.clamp(at(0, 0.)), s.fix(at(0, .6), "xyz"), s.fix(lambda e: at(1, 0.)(e) or at(1, .4)(e), "z")
        f = s.without_loads()
        for q in s.shells:
            q.add_temperature(5.)
        f.add_flow("skin", (1, .2, 0), 1e5, 10.)
        return s.panel_flutter(f, state=s.static(), modes=12)
    r = run()
    g = r.gradient().parameters
    for n, x in (("x", .3), ("y", .13), ("t", .002)):
        e = [(run(**{n: x + h}).load_factor - run(**{n: x - h}).load_factor) / 2 / h for h in (2e-3 * x, 1e-3 * x)]
        assert np.isclose((4 * e[1] - e[0]) / 3, g[n], rtol=2e-4), (n, r.kind, g[n], e)


def test_piston_theory_and_refusals():
    assert np.allclose(piston_theory(5e4, 2.), (1e5 / np.sqrt(3), 0)) and np.isclose(piston_theory(5e4, 2., 600.)[1], 1e5 / np.sqrt(3) / 600 * 2 / 3)
    s, f = plate("S", n=2, m=2)
    loaded = s.without_loads()
    loaded.add_flow((1, 0, 0), D), loaded.add_pressure(1.)
    for g, words in [(lambda: piston_theory(1., .9), "supersonic"), (lambda: piston_theory(1., 1.2, 300.), "1.414"), (lambda: s.panel_flutter(s), "flows alone"), (lambda: s.panel_flutter(loaded), "flows alone"), (lambda: s.panel_flutter(f, vary="speed"), "are possible"),
                     (lambda: s.panel_flutter(f, damping=(-1, 0)), "not negative"), (lambda: s.panel_flutter(f, most=10.), "stable up to"), (lambda: f.add_flow((0, 0, 0), 1.), "not zero"), (lambda: f.add_flow((1, 0, 0), -1.), "not be negative")]:
        with pytest.raises(ValueError, match=words):
            g()

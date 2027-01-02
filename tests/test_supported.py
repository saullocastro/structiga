"""The tables of the page doc/source/supported.md: every cell is tried on a small model, so a change of the program that the page does not know fails here."""
import os
import re
import warnings

import numpy as np
import pytest
import shapes  # noqa: F401  (sets the paths)

import structiga as si
from structiga.dynamics import Point
from structiga.flutter import piston_theory
from structiga.postbuckling import Koiter

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "doc", "source", "supported.md")


def table(first):
    """{(name of the row, name of the column): cell} of the table whose first column has this title."""
    with open(PAGE, encoding="utf-8") as f:
        block = re.search(rf"^\| {first} \|.*?\n\n", f.read(), re.M | re.S).group()
    head, _, *rows = [[c.strip() for c in x.strip("|").split("|")] for x in block.strip().split("\n")]
    plain = lambda x: re.sub(r"^\{\w+\}`~?[\w.]*?(\w+)`$", r"\1", x.replace(" with a displacement", "")).strip("`")
    return {(plain(r[0]), h): c for r in rows for h, c in zip(head[1:], r[1:], strict=True)}


def section(**options):
    return si.isotropic(70e9, .3, .005, 2700, alpha=2e-5, **options)


def steered():
    t = si.SplineField("angle", np.full((3, 3), 20.))
    return si.Laminate([si.Ply(.00125, E1=140e9, E2=10e9, nu12=.3, G12=5e9, G13=5e9, G23=3e9, rho=1600, angle=a) for a in (t, -t, -t, t)])


def plate(load=True, section=section(), pressure=50., **options):
    s = si.Shell(si.Patch([[(0, 0, 0), (0, .5, 0)], [(1, 0, 0), (1, .5, 0)]], degree=1).refine(3, (4, 3)), section, **options)
    s.fix(["u0", "u1", "v0", "v1"], "z"), s.fix("u0", "x"), s.fix("v0", "y")
    if pressure:
        s.add_pressure(pressure)
    if load:
        s.add_edge_force("u1", (-2e3, 0, 0))
    return s


def joined():
    strip = lambda a, b, n: si.Shell(si.Patch([[(a, 0, 0), (a, .5, 0)], [(b, 0, 0), (b, .5, 0)]], degree=1).refine(3, n), section())
    a, b = strip(0, .6, (3, 3)), strip(.6, 1, (2, 2))
    a.fix(["u0", "v0", "v1"], "z"), a.fix("u0", "x"), a.fix("v0", "y")
    b.fix(["u1", "v0", "v1"], "z"), b.fix("v0", "y")
    b.add_edge_force("u1", (-2e3, 0, 0))
    a.add_pressure(50.), b.add_pressure(50.)
    return si.Structure([a, b])


def trimmed():
    sc = pytest.importorskip("structcad")
    m = sc.Model(r=.08)
    s = si.Structure.from_shape((m.rect(1, .5) - m.disk(m["r"], (.75, .25, 0))).tag("skin"), section(direction=(1, 0, 0)), size=.25)
    at = lambda i, x: lambda e: abs(e.midpoint[i] - x) < 1e-9
    for i, x in ((0, 0), (0, 1), (1, 0), (1, .5)):
        s.fix(at(i, x), "z")
    s.fix(at(0, 0), "x"), s.fix(at(1, 0), "y")
    s.add_edge_force(at(0, 1), (-2e3, 0, 0)), s.add_pressure("skin", 50.)
    return s


def more(*calls, **options):
    """The plate after further calls: (name of the method, arguments, keywords)."""
    def make():
        s = plate(**options)
        for name, args, kw in calls:
            getattr(s, name)(*args, **kw)
        return s
    return make


def held():
    s = plate(load=False)
    s.hold_loads(), s.add_edge_force("u1", (-2e3, 0, 0))
    return s


def touching(body, **options):
    return more(("add_contact", (body(),), dict(density=1, **options)), load=False, pressure=-50.)


def floor():
    return si.contact.Plane((0, 0, -.0026), (0, 0, 1))


EVERYWHERE = {                                                  # what the sentence above the first table lists
    "shear": more(theory="shear"), "fields": more(section=steered()), "joints": joined, "trimmed": trimmed, "local": lambda: plate().refined((.5, .25, 0), distance=.1),
    "temperature": more(("add_temperature", (1., 10.), {})), "foundation": more(("add_foundation", (1e5, 1e4), {})),
    "springs and masses": more(("add_spring", ((.3, .5), 1e3, "z"), {}), ("add_mass", ((.3, .5), .1), {}))}
MODELS = {
    "constant loads": held, "prescribed displacements": more(("fix", ("u1", "x", -1e-4), {}), load=False), "turning forces": more(("add_edge_force", ("v1", (0, 0, -20.)), dict(follower=True))),
    "contact": touching(floor), "friction": touching(floor, friction=.2), "moving body": touching(lambda: floor().moving(lambda t: (0, 0, 1e-4 * t))),
    "free body": touching(lambda: si.contact.Sphere(.02, (.5, .25, .0226)).free(mass=.1, velocity=(0, 0, -1.)))}


def point(s):
    return Point((.3, .25, 0), (0, 0, 1))


def case(s, add):
    """A load case with one load on all shells."""
    try:
        c = s.without_loads()
    except ValueError:                                          # prescribed displacements are no loads: the case comes from a model without them
        c = plate(load=False, pressure=0.)
    for x in [c] if isinstance(c, si.Shell) else c.shells:
        add(x)
    return c


def flow(s):
    return case(s, lambda x: x.add_flow((1, 0, 0), *piston_theory(1e5, 2., 600.)))


def one(s):
    return case(s, lambda x: x.add_pressure(1.))


def in_time(s, **options):
    return s.transient([0, 2e-3], step=1e-3, **options), dict(time=2e-3)


ANALYSES = {                                                    # the analysis, with a state or load cases if they are given, and then its gradient
    "static": lambda s, **k: s.static(**k).compliance_gradient(),
    "buckling": lambda s, **k: s.buckling(1, **k).gradient(0),
    "frequencies": lambda s, **k: s.frequencies(1, **k).gradient(0),
    "flutter": lambda s, **k: s.flutter(**k).gradient(),
    "nonlinear": lambda s, **k: s.nonlinear(**k).displacement_gradient((.3, .25, 0), (0, 0, 1)),
    "Koiter": lambda s, **k: Koiter(s, **k).b,                 # without a gradient, as the page says
    "quasistatic": lambda s, **k: s.quasistatic((0, 1), **k).gradient(point(s), time=1.),
    "transient": lambda s, **k: (lambda r, o: r.gradient(point(s), **o))(*in_time(s, **k)),
    "energy-momentum": lambda s, **k: (lambda r, o: r.gradient(point(s), **o))(*in_time(s, scheme="energy-momentum", **k)),
    "harmonic": lambda s, **k: s.harmonic([100.], [(one(s), 1.)], damping=(5, 0), **k).gradient(point(s)),
    "random": lambda s, **k: s.random(1., [one(s)], band=(50, 2000), damping=(10, 0), **k).gradient(point(s)),
    "panel_flutter": lambda s, **k: s.panel_flutter(flow(s), damping=(20, 0), **k).gradient()}


@pytest.fixture(autouse=True)
def coarse():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                         # coarse meshes are meant here
        yield


@pytest.mark.parametrize("name", EVERYWHERE)
def test_everywhere(name):
    for run in ANALYSES.values():
        run(EVERYWHERE[name]())


@pytest.mark.parametrize("name", MODELS)
def test_analyses(name):
    rows = table("Analysis")
    assert {c for _, c in rows} == set(MODELS) and {r for r, _ in rows} == set(ANALYSES)
    for analysis, run in ANALYSES.items():
        s, cell = MODELS[name](), rows[analysis, name]
        if cell == "yes":
            run(s)
            continue
        with pytest.raises(ValueError):
            run(s)
        if cell == "state":                                     # refused as it is, possible about a state that is given
            path = s.nonlinear()
            run(s, state=(path, len(path.d) // 2) if analysis != "Koiter" else (path.d[len(path.d) // 2], path.load_factors[len(path.d) // 2]))
        elif cell == "case":                                    # the constant loads are a load case of their own
            run(s, loads=[(s.constant_loads(), lambda t: 1.)])
        elif cell == "start":                                   # the motion begins at a loaded state
            run(s, start=s.static())
        else:
            assert cell == "no", (analysis, name, cell)


LOADS = {
    "add_edge_force": lambda s, v, **k: s.add_edge_force("u1", (0, 0, v), **k), "add_edge_moment": lambda s, v, **k: s.add_edge_moment("u1", v, **k),
    "add_surface_force": lambda s, v, **k: s.add_surface_force((0, 0, v), **k), "add_pressure": lambda s, v, **k: s.add_pressure(v, **k),
    "add_point_force": lambda s, v, **k: s.add_point_force((.5, .25), (0, 0, v), **k), "add_gravity": lambda s, v, **k: s.add_gravity((0, 0, v), **k),
    "add_temperature": lambda s, v, **k: s.add_temperature(v, 1., **k), "add_foundation": lambda s, v, **k: s.add_foundation(v, **k),
    "add_spring": lambda s, v: s.add_spring((.5, .25), v, "z"), "add_mass": lambda s, v: s.add_mass((.5, .25), v), "fix": lambda s, v: s.fix("u1", "x", v), "add_flow": lambda s, v: s.add_flow((1, 0, 0), v)}


@pytest.mark.parametrize("name", LOADS)
def test_loads(name):
    rows = table("Call")
    assert {r for r, _ in rows} == set(LOADS)
    gave = {"Value": (si.Value(1., {"q": 1.}), {}), "function of the place": (lambda x: 1 + x[:, 0], {}), "follower": (1., dict(follower=True)), "total": (1., dict(total=True))}
    for column, (v, k) in gave.items():
        s = plate()
        if rows[name, column] == "yes":
            LOADS[name](s, v, **k)
            g = s.frequencies(1).gradient(0) if name in ("add_mass", "add_foundation", "add_spring") else s.static().compliance_gradient()
            assert column != "Value" or "q" in g.parameters
        else:
            with pytest.raises((ValueError, TypeError)):
                LOADS[name](s, v, **k)
                s.static().compliance_gradient()                # a prescribed displacement is refused by the gradient

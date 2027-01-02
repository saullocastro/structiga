"""The docstrings are complete and their examples run."""
import os
import sys

import pytest
import shapes  # noqa: F401  (sets the paths)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "doc"))


def test_docstrings():
    import check_docs
    n, bad, ran, failed = check_docs.check()
    assert n > 60 and not bad and ran > 5 and failed == 0


def test_lists():
    """All public names are on the API page, all notebooks and pages in the lists, and the files of the repository that the pages name exist."""
    import glob
    import inspect
    import re
    import check_docs
    import structiga as si
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    read = lambda *name: open(os.path.join(root, *name), encoding="utf-8").read()
    listed = check_docs.listed()
    for name in si.__all__:
        o = getattr(si, name)
        assert (name if inspect.ismodule(o) else f"{o.__module__}.{o.__name__}".replace("structiga.", "", 1)) in listed, name
    names = lambda *pattern: {os.path.splitext(os.path.basename(x))[0] for x in glob.glob(os.path.join(root, *pattern))}
    assert names("notebooks", "*.ipynb") == set(re.findall(r"^notebooks/(\w+)$", read("doc", "source", "examples.md"), re.M))
    assert names("doc", "source", "*.md") | {"api"} == set(re.findall(r"^(\w+)$", read("doc", "source", "index.md").split("toctree}")[1], re.M)) | {"index"}
    texts = [os.path.join("doc", "source", x + ".md") for x in names("doc", "source", "*.md")] + ["README.md", os.path.join("docs", "DESIGN.md"), os.path.join("docs", "RELEASE.md")]
    for text in texts:
        for x in re.findall(r"`(?:python )?((?:tests|verification|notebooks|docs?|jobs)/[\w/.-]*\w)", read(text)):
            assert os.path.exists(os.path.join(root, x)), (text, x)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="older versions refuse such a file themselves")
def test_syntax_of_older_versions():
    """Quotes inside a text f"..{x["a"]}.." are an error before Python 3.12."""
    import glob
    import tokenize
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    for name in (n for d in ("python", "tests", "verification", "doc") for n in glob.glob(os.path.join(root, d, "**", "*.py"), recursive=True)):
        around = []
        with open(name, "rb") as f:
            for t in tokenize.tokenize(f.readline):
                if t.type == tokenize.FSTRING_START:
                    around.append(t.string.lstrip("rRfF"))
                elif t.type == tokenize.FSTRING_END:
                    around.pop()
                elif t.type == tokenize.STRING and around:
                    assert t.string.lstrip("rRbBuU")[0] != around[-1], (name, t.start)


def examples(name):
    """The Python blocks of a page, one after the other in one name space."""
    import re
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", *name.split("/")), encoding="utf-8") as f:
        return "\n".join(re.findall(r"```python\n(.*?)```", f.read(), re.S))


def flat(x=0., z=0., size=(1., 1.), elements=(4, 4), section=None, **options):
    """Plate at the height z."""
    import structiga as si
    a, b = size
    P = si.Patch([[(x, 0, z), (x, b, z)], [(x + a, 0, z), (x + a, b, z)]], degree=1).refine(3, elements)
    return si.Shell(P, section or si.isotropic(70e9, .3, .01, 2700, limit=300e6), **options)


def prepared(page):
    """The names that the fragments of a page expect, for each block: models of the kind that the text around it speaks of."""
    import numpy as np
    import structcad as sc
    import structiga as si
    from structiga import strength
    from structiga.dynamics import Point
    strong = dict(Xt=1500e6, Xc=1200e6, Yt=50e6, Yc=200e6, S12=80e6)
    carbon = dict(E1=140e9, E2=10e9, nu12=.3, G12=5e9, G13=5e9, G23=3e9, rho=1600, strengths=strong)
    laminate = si.Laminate([si.Ply(.0005, angle=a, **carbon) for a in (0, 45, -45, 90, 90, -45, 45, 0)])

    def plate(axial=0., pressure=0., section=laminate):
        s = flat(section=section)
        s.fix("u0"), s.fix("u1", "yz"), s.fix(["v0", "v1"], "z")
        if axial:
            s.add_edge_force("u1", (axial, 0, 0))
        if pressure:
            s.add_pressure(pressure)
        return s

    def cad(pressure=100.):
        m = sc.Model(r=.1, h=.1, t=.004)
        shape = m.fragment([(m.rect(1, .6) - m.disk(m["r"], (.7, .35, 0))).tag("skin"), *(m.line((0, y, 0), (1, y, 0)).extrude((0, 0, m["h"])).tag("rib") for y in (.1, .2))])
        s = si.Structure.from_shape(shape, {"skin": si.Laminate([si.Ply(si.cad.value(m, m["t"] / 4), angle=a, **carbon) for a in (0, 90, 90, 0)], direction=(1, 0, 0)), "rib": si.isotropic(70e9, .3, .003, 2700, limit=300e6)}, size=.3)
        s.fix(lambda e: abs(e.midpoint[0]) < 1e-9), s.fix(lambda e: abs(e.midpoint[0] - 1) < 1e-9, "yz")
        s.add_pressure("skin", pressure)
        return s

    def case(s, *add):
        t = s.without_loads()
        getattr(t, add[0])(*add[1:])
        return t
    if page == "analyses":
        s = flat(elements=(4, 4))
        s.fix("u0"), s.fix("u1", "yz"), s.fix(["v0", "v1"], "xz")
        arch = si.Shell(si.Patch([[(np.cos(a), y, np.sin(a)) for y in (0, .2)] for a in np.linspace(np.pi - 1.35, 1.35, 9)], degree=(3, 1)).refine(3, (8, 1)), si.isotropic(70e9, 0., .01, 2700))
        arch.fix(["u0", "u1"]), arch.add_surface_force((0, 0, -3e6))
        slab, column = flat(), flat(size=(1., .1), elements=(8, 1))
        slab.fix("u0"), slab.add_pressure(-1e4), column.clamp("u0")
        return [dict(shell=s), dict(shell=arch), {}, dict(slab=slab), dict(column=column)]
    if page == "refinement":
        p, s = cad(), plate(pressure=100.)
        p.add_edge_force(lambda e: abs(e.midpoint[0] - 1) < 1e-9, (-100., 0, 0))
        tank = flat()
        tank.clamp("u0"), tank.add_pressure(10.)
        return [dict(panel=p, shell=s, panel_of_next_design=cad(120.)), dict(s=flat(), path=type("Path", (), dict(d=[np.zeros(flat().n)]))), dict(at=[(.4, .5), (.6, .5)]), {}, dict(tank=tank), {}]
    if page == "postbuckling":
        from post_shapes import sector
        s = plate(-1e3, section=si.isotropic(70e9, .3, .01, 2700))
        mesh = sc.Model().rect(1, 1).mesh(size=.2)
        return [dict(shell=s, h=.01, mesh=mesh, U=np.sin(3 * mesh.nodes[:, :1]) * [0, 0, 1.]), dict(shell=sector(), modes=sector().buckling(1).modes, h=1.)]
    if page == "dynamics":
        p, w = cad(1.), cad()
        rng = np.random.default_rng(0)
        nodes = np.array([(x, y, 0) for x in (0., .5, 1.) for y in (0., .6)])
        return [dict(panel=p), dict(shaker=case(p, "add_point_force", (.5, .5, 0), (0, 0, 1.))), dict(pressure=case(p, "add_pressure", "skin", 1.)), {},
                dict(wing=w, taps=np.array([(.2, .1, 0), (.8, .1, 0), (.2, .5, 0), (.8, .5, 0)]), measured=rng.random(4), nodes=nodes, triangles=np.array([(0, 2, 3), (0, 3, 1), (2, 4, 5), (2, 5, 3)]), pressures=rng.random(6), forces=np.ones((6, 3)))]
    if page == "strength":
        s = plate(1e4, 100.)
        return [dict(shell=s, path=plate(3e6).nonlinear(initialInc=.5)), {}]
    if page == "gradients":
        s = plate(1e4, 100.)
        return [dict(shell=s), dict(static=s.static())]
    if page == "shell":
        return [dict(a=1., b=1., carbon=carbon, patch=flat().patch, new_values=np.full((5, 5), 40.0))]
    blades = [flat(section=si.isotropic(70e9, .3, .003, 2700)) for _ in range(2)]
    for k, y in enumerate((.25, .75)):
        P = si.Patch([[(0, y, 0), (0, y, .1)], [(1, y, 0), (1, y, .1)]], degree=1).refine(3, (4, 1))
        blades[k] = si.Shell(P, si.isotropic(70e9, .3, .003, 2700))
    skin = flat()
    skin.clamp("u0"), skin.add_pressure(10.)
    m = sc.Model()
    box = m.fragment([m.rect(1, .6).tag("skin"), m.line((0, .3, 0), (1, .3, 0)).extrude((0, 0, .1)).tag("rib")])
    for e in box.edges:
        if abs(e.midpoint[0]) < 1e-9:
            e.tag("root")

    def stack():
        """Shell 0 below the shells 1 and 2, which are joined."""
        s = si.Structure([flat(0, .006, (1., .5), (4, 1)), *(flat(x, .018, (.5, .5), (2, 1)) for x in (0, .5))])
        s.shells[0].clamp("u0"), s.shells[1].clamp("u0")
        s.shells[2].add_pressure(-1e3)
        return s
    def sideways(t):
        q = t.without_loads()
        q.shells[2].add_edge_force("u1", (100., 0, 0))
        return q
    s, t = stack(), stack()
    ball = flat(elements=(5, 5))
    ball.clamp(["u0", "u1"])
    pushed = flat(elements=(5, 5))
    pushed.clamp(["u0", "u1"])
    single = lambda x: si.Structure([x])
    return [dict(skin=skin, blade_1=blades[0], blade_2=blades[1]), dict(shape=box, skin_section=si.isotropic(70e9, .3, .005, 2700), rib_section=si.isotropic(70e9, .3, .005, 2700)), dict(s=s),
            dict(s=t, press=lambda x: min(x, 1.), drag=lambda x: max(x - 1., 0.), pull=sideways(t), body=si.contact.Plane((0, 0, -.1), (0, 0, 1)), Point=Point), dict(s=single(pushed), panel=single(ball), times=[0, 2e-5], strength=strength)]


@pytest.mark.parametrize("page", ["analyses", "refinement", "postbuckling", "dynamics", "strength", "gradients", "shell", "structures"])
def test_fragments(page):
    """Every block of the other pages runs as it is printed, with the models of which the text speaks."""
    import re
    import numpy as np
    pytest.importorskip("structcad")
    import structiga as si
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "doc", "source", page + ".md"), encoding="utf-8") as f:
        blocks = re.findall(r"```python\n(.*?)```", f.read(), re.S)
    given, space = prepared(page), dict(np=np, si=si)
    assert len(blocks) == len(given)
    for x, names in zip(blocks, given):
        space.update(names)
        exec(x, space)


@pytest.mark.parametrize("name", ["doc/source/llms.txt", "README.md", "doc/source/installation.md", "doc/source/first_tasks.md"])
def test_first_pages(name):
    """What a new user copies first runs as it is written."""
    if "structcad" in examples(name):
        pytest.importorskip("structcad")
    space = {}
    exec(examples(name), space)
    if name.endswith("installation.md"):
        assert space["shell"].displacement(space["d"], (1, 0.5))[0, 2].round(4) == 0.0189

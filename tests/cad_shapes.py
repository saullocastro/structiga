"""Shapes of structCAD with cutouts, for the tests and for verification/trimmed_reference.py: each function returns the shape and the thicknesses by tag."""
import numpy as np
import shapes  # noqa: F401  sets the paths

try:
    import structcad as sc
except ImportError:                                             # the files of tests that use it are skipped
    import pytest
    pytest.importorskip("structcad")
from structcad.structural import rib_spar_grid  # noqa: E402

E, NU, RHO = 70e9, .3, 2700.


def perforated(r=.2, **kw):
    """Square plate 1 x 1 x 0.01 with a hole in the middle."""
    m = sc.Model(r=r)
    return (m.rect(1, 1) - m.disk(m["r"], (.5, .5, 0))).tag("plate"), {"plate": .01}


def cylinder(r=.08, **kw):
    """Cylinder of radius 0.3, length 0.6 and thickness 0.003 with round windows at both sides. Its four faces meet at the points (0, 0.3, 0.3) and (0, 0.3, -0.3) of the loads."""
    m = sc.Model(r=r)
    parts = [m.arc(.3, a, a + np.pi, (0, y, 0), normal=(0, -1, 0), xdir=(1, 0, 0)).extrude((0, .3, 0)) for y in (0, .3) for a in (np.pi / 2, 3 * np.pi / 2)]
    return (m.fragment(parts) - m.cylinder(m["r"], 1., origin=(-.5, .3, 0), axis=(1, 0, 0))).tag("wall"), {"wall": .003}


def eighth(r=.05, t=.003, elements=(20, 12), theory="thin"):
    """One eighth of a cylinder of radius 0.3 and length 0.6 with two round windows (none for r = 0), as a structure with symmetry at three sides, held radially at the end y = 0 and pushed there by the classical buckling load."""
    import structiga as si
    m = sc.Model(r=r, t=t)
    w = m.arc(.3, 0, np.pi / 2, (0, 0, 0), normal=(0, -1, 0), xdir=(1, 0, 0)).extrude((0, .3, 0))
    if r:
        w = w - m.cylinder(m["r"], 1., origin=(-.5, .3, 0), axis=(1, 0, 0))
    s = si.Structure.from_shape(w.tag("wall"), si.isotropic(E, NU, si.cad.value(m, m["t"]), RHO), elements=elements, theory=theory)
    at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-6)
    s.fix(at(1, 0.), "xz"), s.symmetry(at(1, .3), "y"), s.symmetry(at(2, 0.), "z"), s.symmetry(at(0, 0.), "x")
    s.add_edge_force(at(1, 0.), (0, E * .003**2 / .3 / np.sqrt(3 * (1 - NU**2)), 0))
    return s


def buckles(X):
    """A pattern of buckles along the normal with the symmetry of :func:`eighth`, zero at its loaded end."""
    return np.cos(5 * np.pi * (X[:, 1] - .3) / .6) * np.cos(8 * np.arctan2(X[:, 2], X[:, 0]))


def panel(y=.13, r=.05, x=.3, h=.03, t=.002, **kw):
    """Skin 0.6 x 0.4 with an oval cutout and three blades, the middle one with run-outs so that it ends inside the skin."""
    m = sc.Model(y=y, r=r, x=x, h=h, t=t)
    X, R, H = m["x"], m["r"], m["h"]
    hole = m.disk(R, (X - .04, .2, 0)).fuse(m.disk(R, (X + .04, .2, 0))).fuse(m.rect(.08, 2 * R, origin=(X - .04, .2 - R, 0)))
    parts = [(m.rect(.6, .4) - hole).tag("skin")]
    for p in (m["y"] - .06, .4 - m["y"] + .06):
        parts.append(m.line((0, p, 0), (.6, p, 0)).extrude((0, 0, H)).tag("blade"))
    parts.append(m.polygon([(.42, .2, 0), (.6, .2, 0), (.6, .2, H), (.5, .2, H)]).tag("blade"))
    return m.fragment(parts), {"skin": m["t"], "blade": .003}


def wing(x=.71, r=.03, ch=1., xs=.4537, t=.003, sw=.2, **kw):
    """Box with ruled skins between two aerofoils, two ribs, one of them with a lightening hole, and a spar."""
    m = sc.Model(x=x, r=r, ch=ch, xs=xs, t=t, sw=sw)
    up = [(0, 0), (.1, .05), (.3, .075), (.6, .06), (1, .01)]
    lo = [(1, -.01), (.6, -.045), (.3, -.055), (.1, -.035), (0, 0)]

    def foil(y, c, o):
        f = lambda q: [(o + a * c, y, b * c) for a, b in q]
        return m.wire(m.spline(f(up)), m.line(f(up)[-1], f(lo)[0]), m.spline(f(lo)))
    w = m.loft([foil(0., m["ch"], 0), foil(2., .6, m["sw"])], ruled=True)
    s = rib_spar_grid(w, ribs=[((0, m["x"], 0), (0, 1, 0)), ((0, 1.43, 0), (0, 1, 0))], spars=[((m["xs"], 0, 0), (1, 0, 0))], holes=[(0, (.28, m["x"], .01), m["r"])])
    return s, {"skin": m["t"], "rib": .002, "spar": .004}


def state_next_to(q, d):
    """Equilibrium under the full load of a model built again, by Newton's method from the state d of the model itself: a few steps in the place of the whole path."""
    from structiga.analyses import _lu
    Z = q.reduction[0]
    for _ in range(12):
        K = q.calc_KT(d) - q.calc_KL(d) if q.follower else q.calc_KT(d)
        step = Z @ _lu(Z.T @ K @ Z).solve(Z.T @ (q.calc_fext(d) - q.calc_fint(d)))
        d = d + step
        if np.linalg.norm(step) < 1e-5 * np.linalg.norm(d):     # the residual would not do: a thin shell has soft directions. The error left is the square of this
            return d
    raise RuntimeError("Newton's method does not converge")

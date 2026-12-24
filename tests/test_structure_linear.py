"""Linear analyses of structures: divided shells against one patch, beams, folded plates and a stiffened panel against closed formulas and finite elements."""
import numpy as np
import pytest
from shapes import cylinder, flat, si
from test_linear import E, H, NU, RHO

G = E / 2 / (1 + NU)


def test_scordelis_lo_divided():
    """Roof of 2 x 2 patches with four different meshes: 0.300592 as with one patch; the error of the penalty falls like 1 / alpha."""
    h, s = np.radians(40), .31 * np.radians(40)
    err = []
    for alpha in (1e2, 1e3):
        P = [cylinder(25, -h, s, 0, 21, 4, 10, 8), cylinder(25, s, h, 0, 21, 4, 6, 12), cylinder(25, -h, s, 21, 50, 4, 12, 6), cylinder(25, s, h, 21, 50, 4, 8, 10)]
        t = si.Structure([si.Shell(p, si.isotropic(4.32e8, 0, .25)) for p in P], penalty=alpha)
        assert sorted(j.patches for j in t.joints) == [(0, 1), (0, 2), (1, 3), (2, 3)]
        for k, x in enumerate(t.shells):
            x.fix("v0" if k < 2 else "v1", "xz")
            x.add_surface_force((0, 0, -90))
        t.shells[0].fix(0, "y")
        r = t.static()
        err.append(-t.displacement(r.d, (0, 4 / 29), 2)[0, 2] / .3005925 - 1)
        assert np.isclose(t.energy(1e-3 * r.d), .5e-6 * r.compliance, rtol=2e-3)
    assert abs(err[1]) < 1e-4 and np.isclose(err[0] / err[1], 10, rtol=.1)


def test_pinched_cylinder_divided():
    """Four patches with different meshes and the force in a corner of the first: 1.8248e-5."""
    a, q = .45 * np.pi / 2, np.pi / 2
    P = [cylinder(300, 0, a, 0, 130, 4, 12, 12), cylinder(300, a, q, 0, 130, 4, 10, 9), cylinder(300, 0, a, 130, 300, 4, 9, 10), cylinder(300, a, q, 130, 300, 4, 13, 14)]
    t = si.Structure([si.Shell(p, si.isotropic(3e6, .3, 3)) for p in P])
    for k, s in enumerate(t.shells):
        s.symmetry("u0" if k % 2 == 0 else "u1")
        s.symmetry("v0") if k < 2 else s.fix("v1", "xz")
    t.shells[0].add_point_force((0, 0), (0, 0, -.25))
    assert np.isclose(-t.displacement(t.static().d, (0, 0))[0, 2], 1.8248e-5, rtol=1e-3)


@pytest.mark.parametrize("displacement", ["penalty", "shared"])
def test_equal_meshes(displacement):
    """Plate divided along a line with equal meshes, once with common control points: frequencies pi^2 (m^2 + n^2) sqrt(D / rho h)."""
    t = si.Structure([si.Shell(flat((0, 0, 0), (.4, 0, 0), (0, 1, 0), 4, 4, 8), si.isotropic(E, NU, H, RHO)), si.Shell(flat((.4, 1, 0), (.6, 0, 0), (0, -1, 0), 4, 6, 8), si.isotropic(E, NU, H, RHO))], joints="none")
    t.join((0, "u1"), 1, displacement=displacement)
    for s, x in zip(t.shells, ("u0", "u1")):
        for e in (x, "v0", "v1"):
            s.fix(e, "z")
    t.shells[0].fix(0, "xy")
    t.shells[0].fix(t.shells[0].patch.edge("v1")[0], "x")
    f = t.frequencies(3)
    c = np.pi**2 * np.sqrt(E * H**3 / 12 / (1 - NU**2) / RHO / H)
    assert np.allclose(f.values, [2 * c, 5 * c, 5 * c], rtol=2e-4)
    r = t.joint_results(f.modes[:, 0])
    assert np.abs(r["jump"]).max() < (1e-13 if displacement == "shared" else 1e-3) * np.abs(f.modes[:, 0]).max()


def test_box_beam():
    """Square box of four walls, clamped: twist T L / G J with J = b^3 h (Bredt) + 4 b h^3 / 3 of the walls, and bending with the shear of the two webs."""
    L, b, h, n, m = 2.0, .1, .002, 14, 3
    O, d = [(0, -b / 2, -b / 2), (0, b / 2, -b / 2), (0, b / 2, b / 2), (0, -b / 2, b / 2)], np.array([(0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1)])
    u = []
    for load in "TP":
        t = si.Structure([si.Shell(flat(O[k], (L, 0, 0), b * d[k], 4, n + k % 3, m + k % 2), si.isotropic(E, NU, h)) for k in range(4)])
        assert len(t.joints) == 4
        for k, s in enumerate(t.shells):
            s.fix("u0")
            if load == "T":
                s.add_edge_force("u1", d[k] / (2 * b * b))
            elif k % 2:
                s.add_edge_force("u1", (0, 0, 1 / (2 * b)))
        u.append(t.displacement(t.static().d, (1, .5), 0 if load == "T" else 1)[0])
    assert np.isclose(u[0][1] / (b / 2), L / G / (b**3 * h + 4 * b * h**3 / 3), rtol=1e-3)
    I = 2 * (h * b**3 / 12) + 2 * (b * h**3 / 12 + b * h * (b / 2)**2)
    assert np.isclose(u[1][2], L**3 / 3 / E / I + L / (G * 2 * b * h), rtol=3e-3)


def test_t_beam():
    """Flange with a web in its middle: bending about the common centroid, and St. Venant torsion with J = sum b h^3 / 3, away from the clamp."""
    L, f, w, h = 2.0, .1, .12, .002
    make = lambda: si.Structure([si.Shell(flat((0, -f / 2, 0), (L, 0, 0), (0, f, 0), 4, 14, 3), si.isotropic(E, NU, h)), si.Shell(flat((0, 0, 0), (L, 0, 0), (0, 0, -w), 4, 17, 3), si.isotropic(E, NU, h))])
    t = make()
    for s in t.shells:
        s.fix("u0")
    t.shells[1].add_edge_force("u1", (0, 0, 1 / w))
    z = -w * w / 2 / (f + w)
    I = f * h * z**2 + f * h**3 / 12 + h * w**3 / 12 + w * h * (w / 2 + z)**2
    assert np.isclose(t.displacement(t.static().d, (1, .5), 1)[0, 2], L**3 / 3 / E / I + L / (G * w * h), rtol=2e-3)
    t = make()
    for s in t.shells:
        s.clamp("u0")
    for v, F in ((0, -1 / f), (1, 1 / f)):
        t.shells[0].add_point_force((1, v), (0, 0, F))
    y = t.displacement(t.static().d, [(x, v) for x in (.75, .5) for v in (.4, .6)])[:, 2]
    assert np.isclose(((y[1] - y[0]) - (y[3] - y[2])) / (.2 * f) / (.25 * L), 1 / (G * (f + w) * h**3 / 3), rtol=3e-3)


@pytest.mark.parametrize("angle,ref", [(0, [3.638, 8.900, 22.360, 28.520, 32.442]), (90, [8.884, 17.725, 32.395, 37.964, 66.448])])
def test_folded_plate(angle, ref):
    """Cantilever plate 0.6 x 0.6 x 0.01, folded along the middle line: omega a^2 sqrt(12 rho / E) / h of 24 x 24 Quad4 elements of structfea [1]_.

    The flat plate gives the known 3.471 sqrt(D / rho h) / a^2.

    References
    ----------
    .. [1] verification/structfea_reference.py
    """
    a, h, b = .6, .01, np.radians(angle)
    t = si.Structure([si.Shell(flat((0, 0, 0), (a, 0, 0), (0, a / 2, 0), 4, 5, 3), si.isotropic(E, NU, h, RHO)), si.Shell(flat((0, a / 2, 0), (a, 0, 0), (0, a / 2 * np.cos(b), a / 2 * np.sin(b)), 4, 6, 4), si.isotropic(E, NU, h, RHO))])
    for s in t.shells:
        s.clamp("u0", "exact")
    assert np.allclose(t.frequencies(5).values * a * a * np.sqrt(12 * RHO / E) / h, ref, rtol=6e-3)


def panel(p=4, n=8, m=12, h=.002, blade=.003, end=-1e-5, wide=2):
    """Skin 0.5 x 0.45 with three blades of the height 0.03; knots of multiplicity p - 1 at the blades let the moments of the skin jump there."""
    a, b, y = .5, .45, np.array([1, 3, 5]) / 6
    k = np.setdiff1d(np.arange(1, m), np.round(y * m))
    skin = flat((0, 0, 0), (a, 0, 0), (0, b, 0), p, n, 1).refine(knots=((), np.r_[np.repeat(y, p - 1), k / m]))
    t = si.Structure([si.Shell(skin, si.isotropic(E, NU, h, RHO))] + [si.Shell(flat((0, b * v, 0), (a, 0, 0), (0, 0, .03), p, n + 2, wide), si.isotropic(E, NU, blade, RHO)) for v in y])
    s = t.shells[0]
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "z")
    for q in t.shells:
        q.fix("u0", "x")
        q.fix("u1", "x", end)
    s.fix(0, "y")
    s.fix(s.patch.edge("u1")[0], "y")
    return t


def end_force(t, f):
    return sum(f[3 * (t._first[i] + s.patch.edge("u1"))].sum() for i, s in enumerate(t.shells))


def test_stiffened_panel_buckling():
    """Shortened panel: lowest loads of 80 x 72 Quad4 elements of structfea (44226 unknowns), which still fall by 0.4 percent from 60 x 54, against 1548 unknowns."""
    b = panel().buckling(4)
    assert np.allclose(b.values * end_force(b.shell, b.prebuckling.reactions), [-71923, -74883, -77535, -85023], rtol=1.2e-2)

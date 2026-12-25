"""Contact zones narrower than the elements: the estimate of the error, its warning, and the automatic density, against closed solutions."""
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import structiga as si  # noqa: E402
from shapes import rect  # noqa: E402
from structiga import resolution as rs  # noqa: E402

ct, E = si.contact, 70e9


def beam(radius, density, n=20):
    """A strip clamped at one end lies on a cylinder at a = 0.537, and its other end is pressed down by w. Beam theory: the support carries 3 w / (L^3/3 (2a/(3L - a)) - a^2 (3L - a)/6) E I."""
    a, w, h, b = .537, 3e-3, .004, .1
    s = si.Shell(rect(1., b, 3, n, 1, 2), si.isotropic(E, 0., h))
    s.clamp("u0"), s.fix("u1", "z", -w), s.add_contact(ct.Cylinder((a, 0, -radius - h / 2), (0, 1, 0), radius), density=density)
    return s, w * E * b * h**3 / 12 / (2 * a / (3 - a) / 3 - a * a * (3 - a) / 6)


def plate(radius, density, n=8, q=-600.):
    """A simply supported square plate under a pressure rests on a sphere beside its middle; the reaction by the series of Navier."""
    x, y, h = .537, .463, .01
    s = si.Shell(rect(1., 1., 3, n, n, 2), si.isotropic(E, .3, h))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "xyz")
    s.add_pressure(q), s.add_contact(ct.Sphere((x, y, -radius - h / 2), radius), density=density)
    m = np.arange(1, 400)
    f, g, k = np.sin(np.pi * m * x), np.sin(np.pi * m * y), (m[:, None]**2 + m**2)**2.
    odd = np.where(m % 2, 1 / m, 0)
    return s, -q * 16 / np.pi**2 * np.sum(np.outer(f * odd, g * odd) / k) / (4 * np.sum(np.outer(f * f, g * g) / k))


def solved(s, how):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = s.nonlinear(initialInc=.5, maxInc=.5) if how == "nonlinear" else s.quasistatic(step=.5)
    return r, r.contact_results()[0], [str(x.message) for x in w if "distance of the watched points" in str(x.message)]


@pytest.mark.parametrize("how", ["nonlinear", "quasistatic"])
@pytest.mark.parametrize("case, small, wide, limit", [(beam, .02, dict(radius=3.), .012), (plate, 1., dict(radius=30., n=16, q=-6e4), .015)])
def test_narrow_and_wide_zones(case, small, wide, limit, how):
    """One point over a narrow zone: the warning names pair, place, error and density, and the error has the size of the true one. The density it names, and the automatic one, give the closed solution. A wide zone gives no warning."""
    s, F = case(small, 1)
    r, c, w = solved(s, how)
    fine = case(small, {beam: (64, 1), plate: 32}[case])[0]
    q, e, _ = solved(fine, how)
    true = max(np.linalg.norm(c["force"] - e["force"]) / np.linalg.norm(e["force"]), np.abs(r.d[-1] - q.d[-1]).max() / np.abs(q.d[-1]).max())
    assert len(w) == 1 and "the shell 0 and" in w[0] and "near (u, v) = (0.5" in w[0] and "density=(" in w[0] and .01 < true and .6 < c["error"] / true < 1.7, (true, c["error"], w)
    enough = eval(w[0].split("density=")[1].split(" in add")[0])
    for density in (enough, "auto") if case is beam else ("auto",):
        s, _ = case(small, density)
        r, c, w = solved(s, how)
        assert not w and c["error"] < .02 and np.isclose(c["force"][2], F, rtol=limit), (density, c["force"], F, c["error"])
        assert max(c["density"]) > 1 and np.isclose(s.contact_results(r.d[-1])[0]["force"][2], c["force"][2], rtol=1e-12)
    if case is plate and how == "nonlinear":
        return
    s, _ = case(density="auto", **wide)
    r, c, w = solved(s, how)
    assert not w and c["density"] == (1, 1) and c["error"] < .02


def test_estimate_of_other_cases():
    """Between two shells, in time and with friction: with one point across the zone the estimate is the change that more points make. The points used by an analysis stay with it, and elements divided in some places can have more points too."""
    def model(density, friction=0.):
        a, b = rect(.1, .1, 2, 3, 3), rect(.4, .1, 3, 9, 1, 2)
        P = a.P + (.13, 0, .10275)
        P[..., 2] -= np.sqrt(.01 - (P[..., 0] - .18)**2)       # a trough on a strip
        s = si.Structure([si.Shell(a.moved(P, a.w), si.isotropic(E, 0., .004, rho=2700.)), si.Shell(b, si.isotropic(E, 0., .004, rho=2700.))], joints="none")
        s.shells[1].clamp("u0"), s.shells[1].clamp("u1"), s.add_contact(0, 1, sliding=True, density=density, friction=friction)
        return s

    def force(density):
        s = model(density, .2)
        v = np.zeros((s._first[-1], 3))
        v[:s._first[1]] = .3, 0, -1.
        r = s.transient((0, 3e-4), step=3e-4, velocity=v.ravel())
        return r, r.contact_results()[0]
    r, c = force(1)
    _, e = force((64, 1))
    true = np.linalg.norm(c["force"] - e["force"]) / np.linalg.norm(e["force"])
    assert true > .015 and .8 < c["error"] / true < 1.25, (c["error"], true)
    # the same model with other points afterwards
    s, before = r.model, r.contact_results()[0]["force"]
    s._contacts[0].use((4, 4))
    assert np.array_equal(r.contact_results()[0]["force"], before) and s._contacts[0].density == (4, 4)
    q = si.Shell(rect(1., .5, 3, 6, 3).split([7]), si.isotropic(E, .3, .004))
    uv, w, _ = rs.rule(q, (2, 3), [4, 9])
    f = lambda x: x[:, 0]**3 * x[:, 1]**2
    assert np.isclose(w @ f(uv), q.points[1] @ f(q.points[0]), rtol=1e-12) and len(w) > len(q.points[1])

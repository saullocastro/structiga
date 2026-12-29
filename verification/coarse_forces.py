"""Displacements that are right while forces are wrong: models on coarse meshes, judged against meshes of 4 to 8 times as many elements in each direction.

python verification/coarse_forces.py            all cases, with NP processes side by side: found, missed, false
python verification/coarse_forces.py NAME...    only the cases whose names contain one of these words

Each case is a function without arguments that gives the model on the coarse mesh; the finer ones are the same model with ``divided``, so that places have the same parameters (u, v) on all of them."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import shapes as sh  # noqa: E402
import structiga as si  # noqa: E402

PI, CASES = np.pi, {}
ALU = lambda h: si.isotropic(70e9, 0.3, h, 2700, alpha=23e-6)
PLY = dict(E1=140e9, E2=10e9, nu12=0.3, G12=5e9, G13=5e9, G23=3e9)
LAY = lambda h, *a, **k: si.Laminate([si.Ply(h=h / len(a), angle=x, **PLY) for x in a], **k)
SAND = lambda: si.Laminate([si.Ply(h=0.001, E1=70e9, E2=70e9, nu12=0.3, G12=27e9, G13=27e9, G23=27e9), si.Ply(h=0.02, E1=1e6, E2=1e6, nu12=0.3, G12=4e5, G13=3e7, G23=3e7), si.Ply(h=0.001, E1=70e9, E2=70e9, nu12=0.3, G12=27e9, G13=27e9, G23=27e9)])


def case(name, f, *a, **k):
    assert name not in CASES, name
    CASES[name] = lambda: f(*a, **k)


def tube(R, L, h, p, around, along, load="side", section=None, theory="thin", top="free"):
    """Half a tube on a clamped foot, axis y, with the plane of symmetry x = 0 at both edges u0 and u1."""
    s = si.Shell(half_tube(R, L, p, around, along), section or ALU(h), theory=theory)
    s.clamp("v0"), s.symmetry("u0"), s.symmetry("u1")
    if top == "ring":
        s.fix("v1", "xz")
    if load == "side":
        s.add_surface_force((0, 0, 1e3))
    elif load == "end":
        s.add_edge_force("v1", (0, 0, 1e3))
    elif load == "pressure":
        s.add_pressure(1e4)
    elif load == "wind":
        s.add_pressure(lambda X: 1e3 * (0.3 + X[:, 2] / R - 0.8 * (X[:, 0] / R)**2))
    elif load == "water":
        s.add_pressure(lambda X: 1e4 * (L - X[:, 1]) / L)
    elif load == "axial":
        s.add_edge_force("v1", (0, -1e4, 0))
    return s


def half_tube(R, L, p, around, along):
    """Half a cylinder as one smooth patch, from z = R to z = -R over x > 0."""
    a = np.array([1, np.exp(1j * PI / 4), 1j])                  # homogeneous z + i x of the arc over 90 degrees
    b = np.array([1, 2, 1])
    w = np.array([1, np.cos(PI / 4), 1])
    d = np.array([1, 4, 6, 4, 1])
    Z, W = np.convolve(b * a, b * a) / d, np.convolve(b * w, b * w) / d                         # (a / w)^2: twice the angle
    return sh.net(4, 1, [[(R * z.imag, v * y, R * z.real, v) for y in (0, L)] for z, v in zip(Z, W)]).refine((max(p, 4), p), (around, along))


def plate(a, b, h, p, n, m, held, load="pressure", section=None, theory="thin", skew=0.0):
    """held: words such as "clamp u0 v0", "z u1"."""
    s = si.Shell(sh.flat((0, 0, 0), (a, 0, 0), (skew, b, 0), p, n, m), section or ALU(h), theory=theory)
    for x in held.split(","):
        how, *e = x.split()
        s.clamp(e) if how == "clamp" else s.symmetry(e[0]) if how == "sym" else s.fix(e, how, hard=True) if theory == "shear" and how == "z" else s.fix(e, how)
    if load == "pressure":
        s.add_pressure(1e3)
    elif load == "point":
        s.add_point_force((0.5, 0.5), (0, 0, 100.0))
    elif load == "patch":
        s.add_pressure(lambda X: 1e4 * np.exp(-((X[:, 0] / a - 0.6)**2 + (X[:, 1] / b - 0.5)**2) / 0.02))
    elif load == "tip":
        s.add_edge_force("u1", (0, 0, 100.0))
    elif load == "pull":
        s.add_edge_force("u1", (1e4, 0, 0))
    elif load == "shear":
        s.add_edge_force("u1", (0, 1e4, 0))
    elif load == "heat":
        s.add_temperature(50.0)
    elif load == "bow":
        s.add_temperature(0.0, 2000.0)
    return s


def beam(kind, p, n, m, b=0.1, h=0.002, L=1.0, load=(0, 0, 100.0)):
    """Clamped beams of flat walls under a force at the end."""
    walls = dict(box=[((0, 0, 0), (0, b, 0)), ((0, b, 0), (0, 0, b)), ((0, b, b), (0, -b, 0)), ((0, 0, b), (0, 0, -b))],
                 I=[((0, -b / 2, 0), (0, b, 0)), ((0, 0, 0), (0, 0, b)), ((0, -b / 2, b), (0, b, 0))],
                 T=[((0, -b / 2, 0), (0, b, 0)), ((0, 0, 0), (0, 0, b))], L=[((0, 0, 0), (0, b, 0)), ((0, 0, 0), (0, 0, b))],
                 U=[((0, 0, 0), (0, b, 0)), ((0, 0, 0), (0, 0, b)), ((0, b, 0), (0, 0, b))])[kind]
    s = si.Structure([si.Shell(sh.flat(O, (L, 0, 0), d, p, n, m), ALU(h)) for O, d in walls])
    for x, (_, d) in zip(s.shells, walls):
        x.clamp("u0")
        if d[2]:
            x.add_edge_force("u1", load)
    return s


def ribs(p, n, m, inside=False, load="pressure", number=2):
    """A skin 0.6 x 0.4 with blades 30 mm high; inside: they end inside the skin."""
    a, b, H = 0.6, 0.4, 0.03
    s = [si.Shell(sh.flat((0, 0, 0), (a, 0, 0), (0, b, 0), p, n, m), ALU(0.002))]
    x0, x1 = (a / 4, 3 * a / 4) if inside else (0, a)
    for k in range(number):
        s.append(si.Shell(sh.flat((x0, b * (k + 1) / (number + 1), 0), (x1 - x0, 0, 0), (0, 0, H), p, max(n // (2 if inside else 1), 1), 1), ALU(0.003)))
    s = si.Structure(s)
    if load == "pressure":
        s.shells[0].fix(["u0", "u1", "v0", "v1"], "z"), s.shells[0].fix("u0", "x"), s.shells[0].fix("u0v0", "y")
        s.shells[0].add_pressure(1e3)
    else:
        for x in s.shells if not inside else s.shells[:1]:
            x.clamp("u0"), x.add_edge_force("u1", (0, 0, 100.0) if load == "tip" else (1e4, 0, 0))
    return s


def roof(p, n, m, ends="xz", R=25.0, L=50.0, half=40.0, h=0.25, load=90.0, section=None):
    s = si.Shell(sh.roof(R, np.radians(half), L, p, n, m), section or si.isotropic(4.32e8, 0.0, h))
    if ends == "clamp":
        s.clamp(["v0", "v1"])
    else:
        s.fix(["v0", "v1"], ends), s.fix("u0v0", "y")
    s.add_surface_force((0, 0, -load))
    return s


def arch(p, n, m, h=0.01, load="point"):
    s = si.Shell(sh.roof(1.0, np.radians(60), 0.3, p, n, m), ALU(h))
    s.clamp(["u0", "u1"])
    s.add_edge_force("v0", (0, 0, -100.0)) if load == "edge" else s.add_point_force((0.5, 0.5), (0, 0, -100.0)) if load == "point" else s.add_pressure(1e4)
    return s


def bowl(p, n, m, h=0.04, load="point", top=72.0):
    s = si.Shell(sh.hemisphere(10.0, np.radians(top), p, n, m), si.isotropic(6.825e7, 0.3, h))
    s.symmetry("u0"), s.symmetry("u1")
    if load == "point":
        s.fix("u0v0", "z"), s.add_point_force((0, 0), (1.0, 0, 0)), s.add_point_force((1, 0), (0, -1.0, 0))
    else:
        s.clamp("v0"), s.add_pressure(1.0) if load == "pressure" else s.add_surface_force((0, 0, -1.0))
    return s


def disc(p, n, a=1.0, h=0.01):
    s = si.Shell(sh.disc(p, n, a), ALU(h))
    s.symmetry("v0"), s.symmetry("v1"), s.clamp("u1"), s.add_pressure(1e3)
    return s


def cut(size, load="pull", r=0.2, shape="hole", p=3):
    """Shapes of CAD: a plate with a hole, or one with a corner that points inwards."""
    import structcad as sc
    m = sc.Model()
    f = m.rect(1, 1) - m.disk(r, (0.5, 0.5, 0)) if shape == "hole" else m.polygon([(0, 0, 0), (1, 0, 0), (1, 0.5, 0), (0.5, 0.5, 0), (0.5, 1, 0), (0, 1, 0)])
    s = si.Structure.from_shape(f, ALU(0.01), size=size, degree=p)
    s.clamp(lambda e: abs(e.midpoint[0]) < 1e-9)
    right = lambda e: abs(e.midpoint[0] - 1) < 1e-9
    s.add_edge_force(right, dict(pull=(1e4, 0, 0), bend=(0, 0, 100.0), shear=(0, 1e4, 0))[load])
    return s


for R, L, h in ((1, 2, 0.01), (1, 4, 0.02), (1, 1, 0.005), (1, 2, 0.05)):
    for p, k, m in ((3, 8, 3), (3, 8, 6), (2, 8, 4), (3, 8, 12)):
        case(f"tube side L{L} h{h} p{p} {k}x{m}", tube, R, L, h, p, k, m)
for load in ("end", "pressure", "wind", "water", "axial"):
    for m in (3, 6, 16):
        case(f"tube {load} {m}", tube, 1, 2, 0.01, 3, 8, m, load)
case("tube composite 4", tube, 1, 2, 0.01, 3, 8, 4, "side", LAY(0.01, 0, 45, -45, 90, 90, -45, 45, 0, direction=(0, 1, 0)))
case("tube sandwich 4", tube, 1, 2, 0.01, 3, 8, 4, "side", SAND(), "shear")
case("tube ring 4", tube, 1, 2, 0.01, 3, 8, 4, "wind", top="ring")
ALL = "u0 u1 v0 v1"
for p, n in ((3, 4), (3, 8), (2, 8), (4, 3), (3, 2), (2, 4), (3, 16)):
    case(f"plate clamped p{p} {n}", plate, 1, 1, 0.01, p, n, n, f"clamp {ALL}")
for p, n in ((3, 4), (2, 6), (3, 10)):
    case(f"plate hinged p{p} {n}", plate, 1, 1, 0.01, p, n, n, f"z {ALL},xy u0v0,y u1v0")
    case(f"plate point p{p} {n}", plate, 1, 1, 0.01, p, n, n, f"z {ALL},xy u0v0,y u1v0", "point")
case("plate patch 5", plate, 1, 1, 0.01, 3, 5, 5, f"clamp {ALL}", "patch")
case("plate patch 10", plate, 1, 1, 0.01, 3, 10, 10, f"clamp {ALL}", "patch")
case("plate skew 6", plate, 1, 1, 0.01, 3, 6, 6, f"z {ALL},xy u0v0,y u1v0", skew=0.8)
case("plate skew clamped 8", plate, 1, 1, 0.01, 3, 8, 8, f"clamp {ALL}", skew=0.8)
case("plate corners 6", plate, 1, 1, 0.01, 3, 6, 6, "z u0v0 u1v0 u0v1 u1v1,xy u0v0,y u1v0")
case("plate corners 12", plate, 1, 1, 0.01, 3, 12, 12, "z u0v0 u1v0 u0v1 u1v1,xy u0v0,y u1v0")
for load in ("tip", "pull", "shear", "heat", "pressure"):
    case(f"cantilever {load} 6x3", plate, 1, 0.4, 0.01, 3, 6, 3, "clamp u0", load)
case("cantilever shear 2x1", plate, 1, 0.2, 0.01, 2, 2, 1, "clamp u0", "shear")
case("cantilever tip 2x1", plate, 1, 0.2, 0.01, 3, 2, 1, "clamp u0", "tip")
case("cantilever tip fine", plate, 1, 0.4, 0.01, 3, 16, 8, "clamp u0", "tip")
case("plate heat", plate, 1, 1, 0.01, 3, 8, 8, f"xyz {ALL}", "heat")
case("plate laminate 6", plate, 1, 1, 0.01, 3, 6, 6, f"clamp {ALL}", section=LAY(0.01, 0, 0, 90, 90, 0, 0))
case("plate unsymmetric 5", plate, 1, 1, 0.01, 3, 5, 5, f"clamp {ALL}", section=LAY(0.01, 0, 0, 90, 90))
case("plate sandwich 6", plate, 1, 1, 0.01, 3, 6, 6, f"clamp {ALL}", section=SAND(), theory="shear")
case("plate sandwich 12", plate, 1, 1, 0.01, 3, 12, 12, f"z {ALL},xy u0v0,y u1v0", section=SAND(), theory="shear")
for k in ("box", "I", "T", "L", "U"):
    case(f"beam {k} p3 6x2", beam, k, 3, 6, 2)
case("beam box p2 1x1", beam, "box", 2, 1, 1)
case("beam box p2 6x2", beam, "box", 2, 6, 2)
case("beam box p3 12x3", beam, "box", 3, 12, 3)
case("beam I p2 8x1", beam, "I", 2, 8, 1)
for load in ("pressure", "tip", "pull"):
    case(f"ribs {load} 6x6", ribs, 3, 6, 6, False, load)
    case(f"ribs inside {load} 8x6", ribs, 3, 8, 6, True, load)
case("ribs pressure p2 8x6", ribs, 2, 8, 6)
for p, n, m in ((3, 4, 4), (3, 8, 8), (2, 8, 8)):
    case(f"roof p{p} {n}", roof, p, n, m)
case("roof clamped 4", roof, 3, 4, 4, "clamp")
case("roof clamped 10", roof, 3, 10, 10, "clamp")
case("roof thin 8", roof, 3, 8, 8, h=0.08)
for load in ("point", "edge", "pressure"):
    case(f"arch {load} 6x2", arch, 3, 6, 2, load=load)
case("arch pressure thin 5", arch, 3, 5, 2, 0.003, "pressure")
case("bowl point 8", bowl, 3, 8, 8)
case("bowl point 4", bowl, 3, 4, 4)
case("bowl pressure 4", bowl, 3, 3, 4, 0.1, "pressure")
case("bowl pressure 12", bowl, 3, 4, 12, 0.1, "pressure")
case("bowl weight 5", bowl, 3, 3, 5, 0.2, "weight")
case("disc 4", disc, 3, 4)
case("disc 2", disc, 2, 3)
for load in ("pull", "bend", "shear"):
    case(f"hole {load} 0.2", cut, 0.2, load)
    case(f"notch {load} 0.2", cut, 0.2, load, shape="notch")
case("hole pull 0.1", cut, 0.1, "pull")
case("hole small 0.2", cut, 0.2, "pull", 0.05)

# ---- cases that were added after the limits were chosen ----
SEEN = len(CASES)
for p, m in ((4, 3), (4, 5), (3, 5), (2, 12)):
    case(f"tube side L4 h0.05 p{p} 8x{m}", tube, 1, 4, 0.05, p, 8, m)
    case(f"tube side L2 h0.1 p{p} 8x{m}", tube, 1, 2, 0.1, p, 8, m)
    case(f"tube wind L3 h0.02 p{p} 10x{m}", tube, 1, 3, 0.02, p, 10, m, "wind")
for n, m in ((4, 2), (8, 2), (12, 4), (3, 3)):
    case(f"long plate {n}x{m}", plate, 2, 0.5, 0.01, 3, n, m, "clamp u0 v0,z u1 v1")
    case(f"console heavy {n}x{m}", plate, 1, 0.5, 0.02, 4, n, m, "clamp u0", "patch")
    case(f"beam box long {n}x{m}", beam, "box", 3, n, m, 0.2, 0.004, 3.0)
for n in (3, 6, 12):
    case(f"arch pressure p2 {n}", arch, 2, n, 3, 0.02, "pressure")
    case(f"arch edge {n}", arch, 4, n, 3, 0.03, "edge")
    case(f"roof p4 {n}", roof, 4, n, n)
    case(f"roof laminate {n}", roof, 3, n, n, "xz", 1.0, 2.0, 40.0, 0.01, 100.0, LAY(0.01, 45, -45, -45, 45, direction=(0, 1, 0)))
    case(f"bowl weight h0.5 {n}", bowl, 3, 3, n, 0.5, "weight")
    case(f"plate bow {n}", plate, 1, 1, 0.01, 3, n, n, f"clamp {ALL}", "patch", LAY(0.01, 0, 90, 90, 0))
    case(f"plate corners pull {n}", plate, 1, 1, 0.01, 3, n, n, "clamp u0,z u1v0 u1v1", "patch")
    case(f"ribs three {n}", ribs, 3, 2 * n, n, False, "pressure", 3)
case("hole bend 0.1", cut, 0.1, "bend")
case("notch bend 0.1", cut, 0.1, "bend", shape="notch")
case("hole p2 shear 0.1", cut, 0.1, "shear", p=2)


# ---- judgement ----
def judge(name):
    """(name, unknowns, change with halved elements of displacements and of forces, their errors, whether static() warns); forces relative to the largest ones, on the 2 % of the area where they are worst."""
    import warnings
    from structiga import checks
    model = CASES[name]()
    fields = checks._Fields(model)
    with checks.quiet():
        r = model.static()
        k = 16 if model.n < 380 else 8
        ref, near, half = (fields.of(m, m.static().d) for m in (model.divided((n, n)) for n in (k, k // 2, 2)))
        here = fields.of(model, r.d)
    u, _, force = fields.change(here, half)
    fields.free = np.ones(len(fields.X), bool)
    norms = lambda x: [np.concatenate([np.sqrt(np.maximum(np.einsum("mi,...ij,mj->m", x[i:j, 3:][:, c], C[..., c, c], x[i:j, 3:][:, c]), 0)) for i, j, C in zip(fields.first[:-1], fields.first[1:], fields.inverse)]) for c in (slice(0, 3), slice(3, 6))]
    # only places where the two fine meshes agree to 2 %: there is a limit value
    top = [fields._most(x, checks.PEAK) for x in norms(ref)]
    wrong = [fields._most(np.where(b < 0.02 * t, a, 0), checks.AREA) / t if t > checks.PART * max(top) else 0.0 for a, b, t in zip(norms(here - ref), norms(ref - near), top)]
    checks._seen.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model.static()
    return name, model.n, u, force[0], fields.change(here, ref)[0], max(wrong), any(issubclass(x.category, si.AccuracyWarning) and "soft supports" not in str(x.message) for x in w)


def main(words):
    from multiprocessing import Pool
    from structiga import checks
    names = [n for n in CASES if not words or any(w in n for w in words)]
    with Pool(int(os.environ.get("NP", 3))) as pool:
        rows = pool.map(judge, names, chunksize=1)
    print(f"{'case, on the coarse mesh':34}{'unknowns':>9}{'change u, N or M':>20}{'error u, N or M':>20}  told")
    for name, n, u, f, eu, ef, told in rows:
        print(f"{name:34}{n:9}{100 * u:10.1f}{100 * f:10.1f}{100 * eu:10.1f}{100 * ef:10.1f}  {'yes' if told else '-'}")
    late = set(list(CASES)[SEEN:])
    for title, part in (("all", rows), ("cases that came after the limits were chosen", [r for r in rows if r[0] in late]), ("displacements right to 2 %", [r for r in rows if r[4] < checks.HALF])):
        L = checks.FORCE
        for what, says in (("the change of the forces", lambda r: r[3] > L), ("static()", lambda r: r[6])):
            bad = [r for r in part if r[5] > L]
            fine = [r for r in part if r[5] <= L and (what != "static()" or r[4] < checks.HALF)]
            missed, false = [r for r in bad if not says(r)], [r for r in fine if says(r)]
            show = lambda x: ", ".join(f"{r[0]} ({100 * r[5]:.0f} %)" for r in x)
            print(f"{title}, {len(part)} cases: {what} found {len(bad) - len(missed)} of {len(bad)} with forces wrong by more than {100 * L:.0f} %; missed {len(missed)}: {show(missed)}; false {len(false)}: {show(false)}")


if __name__ == "__main__":
    main(sys.argv[1:])

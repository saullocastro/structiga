"""Stresses and failure indices next to other codes and next to corners and joints: python verification/strength.py structfea | corner | joint

structfea: clamped laminate without symmetry under pressure, stresses at three points against Quad4 elements of structfea on three meshes, extrapolated. The strains of structfea are central differences of the displacements and rotations at the nodes.
corner, joint: largest index of a sheet with a re-entrant corner, and of a skin whose stiffener ends inside, on finer and finer meshes: everywhere, without the neighbourhood, and as a mean over a disk."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from shapes import rect, si  # noqa: E402
from structiga import strength as st  # noqa: E402

PLY = dict(E1=140e3, E2=10e3, nu12=.3, G12=5e3, G13=5e3, G23=3.5e3)
ANGLES, H, Q = (30., -45., 90., 0.), .5, .02                    # plies of 0.5 mm, plate of 200 x 160 mm, 0.02 MPa
POINTS = np.array([[.5, .5], [.25, .5], [.375, .25]])


def structfea():
    from scipy.sparse.linalg import splu
    from structfea import DOF
    from structfea.shellprop_utils import laminated_plate
    from structfea_reference import FE
    a, b = 200., 160.
    lam = si.Laminate([si.Ply(H, angle=t, **PLY) for t in ANGLES], (1, 0, 0))
    print("largest stress along and across the fibres and in shear, MPa, at the points", POINTS.tolist())
    values = []
    for n in (16, 32, 64):
        p = laminated_plate([*ANGLES], plyt=H, laminaprop=(PLY["E1"], PLY["E2"], PLY["nu12"], PLY["G12"], PLY["G13"], PLY["G23"]), rho=1e-9)
        m = FE([((0, 0, 0), (a, 0, 0), (0, b, 0), n, n, p)])
        x, y, _ = m.X.T
        f = np.zeros(m.n)
        w = np.where((x < 1e-6) | (x > a - 1e-6), .5, 1) * np.where((y < 1e-6) | (y > b - 1e-6), .5, 1)
        f[2::DOF] = Q * a * b / n**2 * w
        held = (DOF * np.flatnonzero(w < 1)[:, None] + np.arange(6)).ravel()
        free, u = np.setdiff1d(np.arange(m.n), held), np.zeros(m.n)
        u[free] = splu(m.K[free][:, free]).solve(f[free])
        grid = np.lexsort((np.round(y, 6), np.round(x, 6))).reshape(n + 1, n + 1)
        U, i, j = u.reshape(-1, DOF)[grid], (POINTS[:, 0] * n).round().astype(int), (POINTS[:, 1] * n).round().astype(int)
        dx, dy = (U[i + 1, j] - U[i - 1, j]) * n / 2 / a, (U[i, j + 1] - U[i, j - 1]) * n / 2 / b
        e = np.stack([dx[:, 0], dy[:, 1], dy[:, 0] + dx[:, 1], dx[:, 4], -dy[:, 3], dy[:, 4] - dx[:, 3], 0 * i, 0 * i], 1)      # u = z ry, v = -z rx
        values.append(lam.stresses(e, (0., 0.))[..., :3])
        print(f"structfea {n:2d} x {n:2d}:", np.abs(values[-1]).max((1, 2)).round(3).tolist())
    fine, coarse = (4 * values[2] - values[1]) / 3, (4 * values[1] - values[0]) / 3
    print("extrapolated:     ", np.abs(fine).max((1, 2)).round(3).tolist(), f"changed by {np.abs(fine - coarse).max() / np.abs(fine).max():.1e} of the largest from the last two pairs")
    for theory in ("shear", "thin"):
        for k in (8, 16, 24):
            s = si.Shell(rect(a, b, 4, k, k), lam, theory=theory)
            for edge in ("u0", "u1", "v0", "v1"):
                s.clamp(edge)
                if theory == "shear":
                    s.fix_shear(edge)
            s.add_pressure(Q)
            v = s.stresses(s.static().d, POINTS, True)[..., :3]
            print(f"structiga {theory}, {k} x {k}:", np.abs(v).max((1, 2)).round(3).tolist(), f"largest difference of any stress {np.abs(v - fine).max() / np.abs(fine).max():.1e} of the largest stress")


def table(make, criterion, places, distances, meshes):
    print("n, unknowns, largest index: everywhere |", " | ".join([f"{d} away from {' and '.join(places)}" for d in distances] + [f"mean over {d}" for d in distances]))
    for n in meshes:
        r = make(n).static()
        row = [r.strength(criterion).index]
        for c in [criterion.away_from(*places, distance=d) for d in distances] + [criterion.averaged(d) for d in distances]:
            try:
                row.append(r.strength(c).index)
            except ValueError:
                row.append(np.nan)                              # too few points in the disk
        print(f"{n:3d} {len(r.d):7d} ", " | ".join(f"{x:.4f}" for x in row), flush=True)


def corner():
    """L-shaped sheet of metal, 200 x 200 without a square of 100, clamped at the top and pulled sideways."""
    import structcad as sc

    def make(n):
        m = sc.Model()
        s = si.Structure.from_shape((m.rect(200., 200.) - m.rect(100., 100.)).tag("sheet"), si.isotropic(70e3, .3, 2., limit=300.), elements=n)
        at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-6)
        s.clamp(at(1, 200.)), s.add_edge_force(at(0, 200.), (0, -20., 0))
        return s
    table(make, st.tsai_wu(), ("corners",), (10., 20.), (8, 16, 32, 64))


def joint():
    """Skin under tension with a blade that ends 60 before its edge."""
    import structcad as sc

    def make(n):
        m = sc.Model()
        skin = m.rect(300., 200.).tag("skin")
        blade = m.line((0, 100., 0), (240., 100., 0)).extrude((0, 0, 25.)).tag("blade")
        s = si.Structure.from_shape(m.fragment([skin, blade]), dict(skin=si.isotropic(70e3, .3, 2., limit=300.), blade=si.isotropic(70e3, .3, 3., limit=300.)), elements=dict(skin=n, blade=(n, max(n // 8, 2))))
        at = lambda k, x: (lambda e: abs(e.midpoint[k] - x) < 1e-6)
        s.clamp(at(0, 0.)), s.add_edge_force(at(0, 300.), (150., 0, 0))
        return s
    table(make, st.tsai_wu(), ("joints", "supports"), (10., 20.), (8, 16, 32, 64))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    dict(structfea=structfea, corner=corner, joint=joint)[sys.argv[1]]()

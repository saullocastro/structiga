"""Exact solutions of prismatic structures of flat strips (plates that meet at any angle, blade, T, hat), and the order of convergence of structiga against them:

    python verification/strips.py exact | order | corrected | quad4 | theories [case ...]        cases can run side by side

Ends x = 0 and a are held in the plane of the section (diaphragms). Then u = U(s) cos kx, v = V(s) sin kx, w = W(s) sin kx with k = m pi / a solves the equations, and U, V, W follow from ordinary differential equations across
each strip. No corner is singular, so nothing but the discretisation separates structiga from these numbers. Loads: a uniform shortening, with the stress -E eps in every strip (buckling); none (frequencies);
a pressure q sin kx on some strips (compliance).

Two ways that share no code but the strain energy: `ritz`, polynomials of high degree in every strip, and `stiffness`, the exact stiffness of a strip from the exponential of its differential equations.
theory="shear" has the two rotations of the director as well; at a line where strips meet at an angle the shear strain along the line vanishes, as in the joints of structiga."""
import os
import sys

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from numpy.polynomial import legendre as L

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "..", "python"), os.path.join(here, "..", "tests"), here]
from shapes import flat, si  # noqa: E402

E, NU, RHO, A = 70e9, .3, 2700., .5


def corners(angle):
    b = np.radians(angle)
    return {"0": (0, 0), "m": (.1, 0), "e": (.1 + .1 * np.cos(b), .1 * np.sin(b))}


Y3 = [.075, .225, .375]
BLADE = {"0": (0, 0), "m": (.075, 0), "1": (.15, 0), "t": (.075, .03)}
# case: points of the section (y, z), strips (from, to, thickness, loaded), held points with directions
CASES = {
    "plate": ({"0": (0, 0), "1": (.2, 0)}, [("0", "1", .002, 1)], {"0": "yz", "1": "yz"}),
    **{f"fold{g}": (corners(g), [("0", "m", .002, 1), ("m", "e", .003, 1)], {"0": "yz", "e": "yz"} if g < 5 else {"0": "yz"}) for g in (0, 30, 90, 120)},
    "blade": (BLADE, [("0", "m", .002, 1), ("m", "1", .002, 1), ("m", "t", .003, 0)], {"0": "yz", "1": "z"}),
    "T": ({**BLADE, "l": (.06, .03), "r": (.09, .03)}, [("0", "m", .002, 1), ("m", "1", .002, 1), ("m", "t", .002, 0), ("t", "l", .003, 0), ("t", "r", .003, 0)], {"0": "yz", "1": "z"}),
    "hat": ({"0": (0, 0), "a": (.05, 0), "b": (.1, 0), "1": (.15, 0), "c": (.06, .03), "d": (.09, .03)},
            [("0", "a", .002, 1), ("a", "b", .002, 1), ("b", "1", .002, 1), ("a", "c", .0015, 0), ("b", "d", .0015, 0), ("c", "d", .002, 0)], {"0": "yz", "1": "z"}),
    "panel": ({"0": (0, 0), "1": (.45, 0), **{f"m{i}": (y, 0) for i, y in enumerate(Y3)}, **{f"t{i}": (y, .03) for i, y in enumerate(Y3)}},
              [("0", "m0", .002, 1), ("m0", "m1", .002, 1), ("m1", "m2", .002, 1), ("m2", "1", .002, 1)] + [(f"m{i}", f"t{i}", .003, 0) for i in range(3)], {"0": "yz", "1": "z"}),
}


def strip(k, h, theory, e=0.0, w2=0.0, normal_only=False):
    """Quadratic form of the energy of a strip in r = (U, V, W, X, Y, U', V', W', X', Y', W'') per length and amplitude: elastic part, geometric part for the shortening 1, mass. X, Y: rotations of the director along x and s."""
    G = E / 2 / (1 + NU)
    C = E / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
    i = {n: j for j, n in enumerate(("U", "V", "W", "X", "Y", "U'", "V'", "W'", "X'", "Y'", "W''"))}

    def row(**c):
        r = np.zeros(11)
        for n, v in c.items():
            r[i[n.replace("_", "'")]] = v
        return r
    m = np.array([row(U=-k), row(V_=1), row(U_=1, V=k)])
    if theory == "thin":
        b, s = np.array([row(W=k * k), row(W__=-1), row(W_=-2 * k)]), np.zeros((0, 11))
    else:
        b, s = np.array([row(X=-k), row(Y_=1), row(X_=1, Y=k)]), np.array([row(W=k, X=1), row(W_=1, Y=1)])
    S = h * m.T @ C @ m + h**3 / 12 * b.T @ C @ b + 5 / 6 * G * h * s.T @ s
    g, M = np.zeros((11, 11)), np.zeros((11, 11))
    g[range(3), range(3)] = E * h * k * k * np.array([0, 0, 1] if normal_only else [1, 1, 1])
    M[range(3), range(3)] = RHO * h
    if theory == "shear":
        M[(3, 4), (3, 4)] = RHO * h**3 / 12
    return S, g, M


def section(case):
    X, S, held = CASES[case]
    X = {n: np.array(p, float) for n, p in X.items()}
    r = []
    for a, b, h, q in S:
        d = X[b] - X[a]
        r.append((a, b, h, q, np.linalg.norm(d), d / np.linalg.norm(d)))
    return X, r, held


def kinks(S):
    """Points at which strips meet at an angle."""
    r = set()
    for i, (a, b, *_, t) in enumerate(S):
        for c, d, *_, u in S[i + 1:]:
            if {a, b} & {c, d} and abs(t[0] * u[1] - t[1] * u[0]) > 1e-9:
                r |= {a, b} & {c, d}
    return r


def ritz(case, m, theory="thin", n=16, normal_only=False, free_kink=False):
    """Matrices K, G, M and the load vector for q = 1 on the free unknowns, per half of the length."""
    k = m * np.pi / A
    X, S, held = section(case)
    x, w = L.leggauss(n + 4)
    val = [np.array([L.legval(y, L.legder(np.eye(n + 1)[j], o)) if j >= o else 0 * y for j in range(n + 1)]).T for o in (0, 1, 2) for y in [x]]
    at = lambda y, o: np.array([L.legval(y, L.legder(np.eye(n + 1)[j], o)) if j >= o else 0. for j in range(n + 1)])
    nf, N = (3, 3 * (n + 1)) if theory == "thin" else (5, 5 * (n + 1))
    mats, f, rows = [np.zeros((N * len(S),) * 2) for _ in range(3)], np.zeros(N * len(S)), []
    first = {}
    for e, (a, b, h, q, l, t) in enumerate(S):
        B = np.zeros((len(x), 11, N))
        for i in range(nf):
            B[:, i, i * (n + 1):(i + 1) * (n + 1)], B[:, 5 + i, i * (n + 1):(i + 1) * (n + 1)] = val[0], val[1] * 2 / l
        B[:, 10, 2 * (n + 1):3 * (n + 1)] = val[2] * 4 / l**2
        s = slice(e * N, (e + 1) * N)
        for Q, s0 in zip(mats, strip(k, h, theory, normal_only=normal_only)):
            Q[s, s] = np.einsum("g,gia,ij,gjb->ab", w * l / 2, B, s0, B)
        f[s] = q * (w * l / 2) @ B[:, 2]
        for p, y in ((a, -1.), (b, 1.)):
            c = np.zeros((6, N * len(S)))               # u, displacements y and z, rotation about the line, shear strain along the line, its rotation X
            F = [np.zeros(N * len(S)) for _ in range(nf)]
            for i in range(nf):
                F[i][e * N + i * (n + 1):e * N + (i + 1) * (n + 1)] = at(y, 0)
            c[0], c[1], c[2] = F[0], F[1] * t[0] - F[2] * t[1], F[1] * t[1] + F[2] * t[0]
            if theory == "thin":
                c[3][e * N + 2 * (n + 1):e * N + 3 * (n + 1)] = at(y, 1) * 2 / l
            else:
                c[3], c[4], c[5] = -F[4], k * F[2] + F[3], F[3] * 1.
            if theory == "shear" and not free_kink and p in kinks(S):
                rows.append(c[4])
            if p in first:
                r = c[:4] - first[p][:4]
                rows += list(r)
                if theory == "shear" and p not in kinks(S):
                    rows.append(c[5] - first[p][5])
            else:
                first[p] = c
                rows += [c["xyz".index(d)] for d in held.get(p, "")]
                if theory == "shear" and p in held:     # hard support: the director stays normal to the line
                    rows.append(c[5])
    C = np.array(rows)
    Z = la.null_space(C / np.linalg.norm(C, axis=1)[:, None], rcond=1e-11)
    return [Z.T @ Q @ Z for Q in mats] + [Z.T @ f]


def exact(case, theory="thin", n=16, ms=range(1, 13), normal_only=False, free_kink=False):
    """Lowest shortening at buckling and its number of half waves, lowest frequency for one half wave, compliance for one half wave."""
    v = []
    for m in ms:
        K, G, M, f = ritz(case, m, theory, n, normal_only, free_kink)
        v.append(1 / la.eigh(G, K, eigvals_only=True)[-1])
        if m == ms[0]:
            w, c = np.sqrt(la.eigh(M, K, eigvals_only=True)[-1]**-1), f @ np.linalg.solve(K, f) * A / 2
    j = int(np.argmin(v))
    return dict(buckling=v[j], waves=ms[j], frequency=w, compliance=c)


def stiffness(case, m, lam=0.0, w2=0.0):
    """Smallest eigenvalue, relative to the diagonal, of the exact stiffness of the thin structure under the shortening lam at the squared frequency w2. State of a strip: U, V, W, W' and their forces."""
    k = m * np.pi / A
    X, S, held = section(case)
    names = list(X)
    K = np.zeros((4 * len(names),) * 2)
    for a, b, h, _, l, t in S:
        Q, g, M = strip(k, h, "thin")
        Q = Q - lam * g - w2 * M
        q, s = [0, 1, 2, 7], [5, 6, 10]                 # q = (U, V, W, T), s = (U', V', T'), W' = T
        P, R, B = Q[np.ix_(s, s)], Q[np.ix_(s, q)], Q[np.ix_(q, q)]
        Pi, H = np.linalg.inv(P), np.zeros((8, 8))
        I = np.zeros((4, 3))
        I[0, 0] = I[1, 1] = I[3, 2] = 1                 # forces p of U, V, T belong to s; p of W is the multiplier of W' = T
        H[:4, :4], H[:4, 4:] = -I @ Pi @ R, I @ Pi @ I.T
        H[2, 3] += 1
        H[4:, :4], H[4:, 4:] = B - R.T @ Pi @ R, R.T @ Pi @ I.T
        H[7, 6] -= 1
        D = np.diag(np.r_[np.ones(4), np.full(4, E * h**3)])
        T = D @ la.expm(np.linalg.solve(D, H @ D) * l / 8) @ np.linalg.inv(D)
        T = np.linalg.matrix_power(T, 8)
        i = np.linalg.inv(T[:4, 4:])
        k0 = np.block([[i @ T[:4, :4], -i], [T[4:, :4] - T[4:, 4:] @ i @ T[:4, :4], T[4:, 4:] @ i]])
        r = np.array([[1, 0, 0, 0], [0, t[0], t[1], 0], [0, -t[1], t[0], 0], [0, 0, 0, 1]])
        r = la.block_diag(r, r)
        j = np.r_[4 * names.index(a) + np.arange(4), 4 * names.index(b) + np.arange(4)]
        K[np.ix_(j, j)] += r.T @ k0 @ r
    free = np.setdiff1d(np.arange(len(K)), [4 * names.index(p) + "xyz".index(d) for p, D in held.items() for d in D])
    K = K[np.ix_(free, free)]
    d = np.sqrt(np.abs(np.diag(K)))
    v = la.eigvalsh((K + K.T) / 2 / d / d[:, None])
    return v[np.argmin(np.abs(v))]


def check(cases):
    from scipy.optimize import brentq
    D = E * .002**3 / 12 / (1 - NU**2)
    print("plate, deviation from pi^2 D (m / a + a / (m b^2))^2 / (E h) and pi^2 (1 / a^2 + 1 / b^2) (D / rho h)^(1/2):")
    x = exact("plate")
    # the closed formula counts w alone; u and v decouple for one plate, so the values must be equal
    print(f"   {x['buckling'] * E * .002 / min(np.pi**2 * D * (m / A + A / m / .04)**2 for m in range(1, 9)) - 1:.1e} {x['frequency'] / (np.pi**2 * (1 / A**2 + 25) * np.sqrt(D / RHO / .002)) - 1:.1e}")
    for c in cases:
        x, y, s = exact(c), exact(c, n=12), exact(c, "shear")
        r = []
        for kind, f, v in (("buckling", lambda z: stiffness(c, x["waves"], lam=z), x["buckling"]), ("frequency", lambda z: stiffness(c, 1, w2=z * z), x["frequency"])):
            z = brentq(f, v * (1 - 1e-3), v * (1 + 1e-3), xtol=1e-14 * v, rtol=1e-13) if f(v * .999) * f(v * 1.001) < 0 else np.nan
            r.append(z / v - 1)
        print(f"{c:8s} shortening {x['buckling']:.8e} ({x['waves']} half waves), frequency {x['frequency']:.7f}, compliance {x['compliance']:.8e}; degree 12 against 16: " + " ".join(f"{y[k] / x[k] - 1:.0e}" for k in ("buckling", "frequency", "compliance"))
              + "; exact stiffness against Ritz: " + " ".join(f"{z:.0e}" for z in r) + "; with shear: " + " ".join(f"{s[k] / x[k] - 1:.2%}" for k in ("buckling", "frequency", "compliance")))


def model(case, p, n, theory="thin", different=1, **options):
    """The same structure: 2 n elements along x, n across every strip but for the narrow ones (half of it); meshes that do not fit at the joints for different = 1."""
    X, S, held = section(case)
    shells = []
    for i, (a, b, h, q, l, t) in enumerate(S):
        nx = 2 * n + (i % 3) * different
        s = si.Shell(flat((0, *X[a]), (A, 0, 0), (0, *(X[b] - X[a])), p, nx, max(1, round(n * (.5 if l < .04 else 1)))), si.isotropic(E, NU, h, RHO), theory=theory)
        for e in ("u0", "u1"):
            s.fix(e, "yz")
        for e, pt in (("v0", a), ("v1", b)):
            if pt in held:
                s.fix(e, held[pt])
        if theory == "shear":
            s.fix_shear("u0", "v"), s.fix_shear("u1", "v")
            for e, pt in (("v0", a), ("v1", b)):
                if pt in held:
                    s.fix_shear(e, "u")
        shells.append(s)
    return si.Structure(shells, **options) if len(shells) > 1 else shells[0]


def results(case, t, waves, corrected=False):
    """Shortening at buckling, first frequency and compliance of the model, by the matrices of structiga and prescribed stresses."""
    from structiga.eigen import buckling
    from structiga.sparse import Factor
    X, S, _ = section(case)
    shells = getattr(t, "shells", [t])
    Z, K = t.reduction[0], t.calc_K0()
    G, f = [], np.zeros(t.n)
    for i, (s, (_, _, h, q, l, d)) in enumerate(zip(shells, S)):
        P = s.patch.P.reshape(-1, 3)
        y = np.array([0, *d])
        u = np.zeros(s.n)
        u[:3 * len(P)] = (np.outer(P[:, 0], [-1., 0, 0]) + NU * np.outer((P - [0, *X[S[i][0]]]) @ y, y)).ravel()
        G.append((s.calc_KG(u, displacements=False), s))
        (uv, w), n = s.points[:2], np.array([0, -d[1], d[0]])
        R = s.patch.functions(uv)
        J = np.linalg.norm(np.cross(R[1] @ P, R[2] @ P), axis=1)
        at = t._places(i) if shells[0] is not t else np.arange(s.n)
        f[np.asarray(at)[:3 * len(P)]] = np.outer(R[0].T @ (w * J * q * np.sin(np.pi * (R[0] @ P)[:, 0] / A)), n).ravel()
    if shells[0] is t:
        KG = G[0][0]
    else:
        r = [(sp.coo_matrix(g), np.asarray(t._places(i))) for i, (g, _) in enumerate(G)]
        KG = sp.coo_matrix((np.concatenate([g.data for g, _ in r]), (np.concatenate([a[g.row] for g, a in r]), np.concatenate([a[g.col] for g, a in r]))), shape=(t.n, t.n)).tocsr()
    f1 = t.frequencies(3).values                        # the motion along x is free
    Z = sp.csc_matrix(Z)[:, np.setdiff1d(np.arange(Z.shape[1]), sp.csr_matrix(Z)[0].indices)]       # for the rest one point is held along x
    Kr = (Z.T @ K @ Z).tocsr()
    F = Factor(Kr, pivoting=False)
    b = Z.T @ f
    if corrected:                                       # without the error by the penalty of the joints, to the first order
        from structiga.refinement import _bonds, _joint_shift
        J, k = _bonds(t), int(np.flatnonzero(f1 > 1)[0])
        J = 0 * K if J is None else J[0]
        w = t.frequencies(3).modes[:, k]
        e, V = buckling(Kr, (Z.T @ KG @ Z).tocsr(), 2, F)
        v, d = Z @ V[:, 0], Z @ F.solve(b)
        return dict(buckling=abs(e[0]) + v @ (J @ v) / abs(v @ (KG @ v)), frequency=f1[k] + (_joint_shift(t, w, f1[k], t.calc_M(), None) if len(shells) > 1 else 0), compliance=b @ F.solve(b) - d @ (J @ d))
    return dict(buckling=abs(buckling(Kr, (Z.T @ KG @ Z).tocsr(), 2, F)[0][0]), frequency=f1[f1 > 1][0], compliance=b @ F.solve(b))


def theories():
    """The panel in thin and shear theory, and what the assumptions of Quad4 change: only the normal displacement in the geometric stiffness, no condition on the shear strain along the joints."""
    for t, o in (("thin", {}), ("shear", {}), ("shear", dict(normal_only=True)), ("shear", dict(free_kink=True)), ("shear", dict(free_kink=True, normal_only=True))):
        x = exact("panel", t, 10, range(1, 9), **o)
        print(f"exact, {t} theory {o}: end force {x['buckling'] * E * (.45 * .002 + 3 * .03 * .003):.1f} N, {x['waves']} half waves, frequency {x['frequency']:.4f}", flush=True)


def quad4(ns=(1, 2, 4)):
    """The panel with diaphragms as ends, in Quad4 elements of structfea under the exact stresses, to compare with `theories`; with all displacements in the geometric stiffness or, as in Quad4, the normal one alone."""
    import structfea_reference as ref
    from structfea_modes import inside
    from scipy.sparse.linalg import eigsh
    r = []
    for n in ns:
        m, *_ = ref.panel(n, -1e-5)
        x, y, z = m.X.T
        u = np.zeros(m.n)
        u[0::6], u[1::6], u[2::6] = -x, NU * y, NU * z
        ends, side, foot = (x < 1e-9) | (x > A - 1e-9), (y < 1e-9) | (y > .45 - 1e-9), np.abs(z) < 1e-9
        held = np.r_[(6 * np.flatnonzero(ends)[:, None] + [1, 2, 3]).ravel(), 6 * np.flatnonzero(side) + 2, 6 * np.flatnonzero(side) + 4, 6 * np.flatnonzero(y < 1e-9) + 1]
        i = np.setdiff1d(np.arange(m.n), held)
        j = np.setdiff1d(i, [0])                        # one point held along x
        G = m.update(u, False)[1]
        cells = np.array([[getattr(e, f"n{k}") for k in (1, 2, 3, 4)] for e, _ in m.el])
        P = E * (.45 * .002 + 3 * .03 * .003)
        full = G + inside(cells, m.X, np.array([p.h for _, p in m.el]), u, m.n)
        low = [P / eigsh(-g.tocsr()[j][:, j], 1, m.K[j][:, j].tocsc(), which="LA", Minv=sp.linalg.LinearOperator((len(j),) * 2, sp.linalg.splu(m.K[j][:, j].tocsc()).solve))[0][0] for g in (G, full)]
        r.append(low + [np.sqrt(np.sort(eigsh(m.K[i][:, i], 2, m.M[i][:, i], sigma=-1e4)[0])[1])])
        print(f"Quad4 {20 * n} x {18 * n}: end force {r[-1][0]:.1f}, with all displacements in the geometric stiffness {r[-1][1]:.1f}, frequency {r[-1][2]:.4f}", flush=True)
    a, b, c = np.array(r[-3:])
    q = (a - b) / (b - c)
    print("extrapolated with the measured ratio", (c - (b - c) / (q - 1)).round(4), "ratios", q.round(2))


def order(cases, degrees=(2, 3, 4), sizes=(4, 8, 16), theory="thin", corrected=False, **options):
    for c in cases:
        x = exact(c, theory)
        for p in degrees:
            v = [results(c, model(c, p, n, theory, **options), x["waves"], corrected) for n in sizes]
            for k in ("buckling", "frequency", "compliance"):
                r = np.array([y[k] / x[k] - 1 for y in v])
                print(f"{c:8s} {theory} p = {p} {k:11s}" + " ".join(f"{e:10.1e}" for e in r) + "   orders " + " ".join(f"{o:5.1f}" for o in np.log2(np.abs(r[:-1] / r[1:]))), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    si.threads(2)
    {"exact": check, "order": order, "quad4": lambda c: quad4(), "theories": lambda c: theories(), "corrected": lambda c: order(c, corrected=True, coupling="penalty")}[sys.argv[1]](sys.argv[2:] or CASES)

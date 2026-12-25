"""Short check of an installed package: a plate in bending, its frequency and a gradient. Used for every wheel."""
import numpy as np

import structiga as si

assert "site-packages" in si.__file__, si.__file__
E, nu, h, rho = 70e9, 0.3, 0.01, 2700.0


def plate(a):
    p = si.Patch(1, 1, [0, 0, 1, 1], [0, 0, 1, 1], [[(0, 0, 0), (0, 1, 0)], [(a, 0, 0), (a, 1, 0)]])
    s = si.Shell(p.refine(degree=(4, 4), elements=(6, 6)), si.isotropic(E=E, nu=nu, h=h, rho=rho))
    for e in ("u0", "u1", "v0", "v1"):
        s.fix(e, "xyz")
    return s


r = plate(1.0).frequencies(1)
c = np.pi**2 * np.sqrt(E * h**3 / 12 / (1 - nu**2) / (rho * h))      # frequency (1 / a^2 + 1) c of a simply supported plate
assert abs(np.ravel(r.values)[0] / (2 * c) - 1) < 1e-4
# derivative with respect to the side a: every control point moves by its x
P = np.asarray(plate(1.0).patch.P)
dw = float((np.asarray(r.gradient(0).P).reshape(P.shape)[..., 0] * P[..., 0]).sum())
assert abs(dw / (-2 * c) - 1) < 1e-3
print("structiga", si.__version__, "ok")

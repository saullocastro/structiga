"""Times of the assembly and of the gradients: python verification/timing.py [elements per side] [degree] [threads] [thin | shear] [greville]."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from shapes import roof, si  # noqa: E402
from structiga import gradients as gr  # noqa: E402

n, p = (int(sys.argv[1]) if len(sys.argv) > 1 else 100), (int(sys.argv[2]) if len(sys.argv) > 2 else 3)
theory = "shear" if "shear" in sys.argv else "thin"
s = si.Shell(roof(25, .7, 50, p, n, n), si.isotropic(4.32e8, 0, .25, 1.0), "greville" if "greville" in sys.argv else None, theory)
s.add_pressure(1.0, follower=True)
d = 1e-3 * np.random.default_rng(0).standard_normal(s.n)
si.threads(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
print(f"{theory}, degree {p}, {n} x {n} elements, {s.n} unknowns, {si.threads()} threads")
for name, f in (("fint", lambda: s.calc_fint(d)), ("K0", s.calc_K0), ("KT", lambda: s.calc_KT(d)), ("KG", lambda: s.calc_KG(d)), ("M", s.calc_M), ("load stiffness", lambda: s.calc_KL(d)), ("strains at all points", lambda: s.strains(d, s.points[0])),
                ("a'(dfint/dP), all P", lambda: gr.d_fint(s, d, d)), ("a'(dK/dP)b, all P", lambda: gr.d_KT(s, d, d, d)), ("a'(dKG/dP)b, all P", lambda: gr.d_KG(s, d, d, d)),
                ("a'(dM/dP)b, all P", lambda: gr.d_M(s, d, d)), ("dK/dp, one p", lambda: gr.dK_dp(s, (s.patch.P, None))), ("dKG/dp, one p", lambda: gr.dKG_dp(s, (s.patch.P, None), d))):
    t = []
    for _ in range(3):
        t0 = time.perf_counter()
        f()
        t.append(time.perf_counter() - t0)
    print(f"{name:24s}{min(t):8.3f} s{1e6 * min(t) / n**2:9.1f} us per element")

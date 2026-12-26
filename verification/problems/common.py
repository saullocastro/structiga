"""Problems with known answers, solved with the public interface only. Each is a function that makes a model; `Problem` compares the result with two references, on several meshes, its estimated error with the true one,
and its derivatives with respect to a length, a thickness and a modulus with differences of models built again."""
import dataclasses
import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
from shapes import si  # noqa: E402  the package in place or the installed one
import structcad as sc  # noqa: E402,F401
from structiga import refinement as rf  # noqa: E402

PROBLEMS = {}


@dataclasses.dataclass
class Problem:
    model: Any                       # function (n, **values) -> Shell or Structure
    values: dict                     # geometry, thickness and modulus, by the names of the parameters
    goal: Any                        # a result of structiga.refinement, whose error is estimated, or a function of the model
    references: tuple                # at least two (number, where it comes from), the first is the one to compare with
    meshes: tuple = (4, 8, 16)
    scale: Any = lambda r, v: r      # turns the result into the number of the reference
    tol: float = 1e-3                # on the finest mesh, relative
    slope: float = 1e-3              # of the derivatives against differences
    agree: float = 2e-3              # of the references with each other

    def result(self, n, v):
        """Result and its derivatives by the names of the parameters."""
        m, g = self.model(n, **v), self.goal
        if callable(g):                                                 # any other result: a function that returns something with `value` and `parameters`
            r = g(m)
        elif isinstance(g, rf.Displacement):
            s = m.static()
            r = s.displacement_gradient(g.uv, g.direction, shell=g.shell)
        elif type(g) is rf.Compliance:
            r = m.static().compliance_gradient()
        elif type(g) is rf.PointResult:
            r = m.static().measure_gradient(g.measure, g.uv, g.shell) if isinstance(m, si.Structure) else m.static().measure_gradient(g.measure, g.uv)
        else:
            e = m.buckling(g.number + 4) if type(g) is rf.BucklingLoad else m.frequencies(g.number + 4)
            try:
                r = e.gradient(g.number)
            except si.RepeatedEigenvalueError:                          # the mean of the group
                r = e.cluster_gradient(g.number)
                r = r[0] if isinstance(r, tuple) else r
        return m, float(r.value), r.parameters

    def run(self):
        v, ref = self.values, self.references[0][0]
        rows, first = [], None
        for n in self.meshes:
            m, r, d = self.result(n, v)
            if first is None:
                first = m, r, d, n
            rows.append(self.scale(r, v) / ref - 1)
        m, r, d, n = first
        e = None if callable(self.goal) else rf.estimate(m, self.goal)
        true = r / (1 + rows[0]) - r                                    # what has to be added to the result, as in Estimate.error
        slopes = {}
        for k in v:                                                     # the best of several steps, relative to the derivative
            q = [(self.result(n, {**v, k: v[k] * (1 + s)})[1] - self.result(n, {**v, k: v[k] * (1 - s)})[1]) / (2 * s * v[k]) for s in (1e-3, 1e-4)]
            slopes[k] = min(abs(x - d[k]) for x in q) / max(abs(d[k]), 1e-3 * abs(r / v[k]))
        spread = max(abs(x[0] / ref - 1) for x in self.references)
        ok = abs(rows[-1]) < self.tol and spread < self.agree and max(slopes.values()) < self.slope
        return dict(ok=ok, value=ref * (1 + rows[-1]), reference=ref, spread=spread, errors=rows, slopes=slopes, **(dict(estimate=float(e.error), margin=float(e.margin), true=float(true)) if e else {}))


def problem(f):
    PROBLEMS[f.__name__] = f
    return f


def isotropic(E, h, nu=.3, rho=1., **k):
    """Section whose thickness and modulus are design parameters."""
    return si.isotropic(si.Value(E, {"E": 1}), nu, h, rho, h_name="h", **k)


def rect(a, b, n, p=3):
    """Rectangle a x b in the plane z = 0; the side a is a parameter."""
    m = sc.Model(a=a)
    return si.Patch.from_face(m.rect(m["a"], b).faces[0]).refine(p, n)


def main(words):
    bad = 0
    for name, f in PROBLEMS.items():
        if words and not any(w in name for w in words):
            continue
        try:
            r = f()
            r = r.run() if isinstance(r, Problem) else r
        except Exception as e:                                          # the others shall still run
            print(f"{name:26s} FAILED {type(e).__name__}: {e}", flush=True)
            bad += 1
            continue
        bad += not r["ok"]
        print(f"{name:26s} {'ok  ' if r['ok'] else 'FAIL'} {r['value']:.7g} / {r['reference']:.7g} ({r['spread']:.0e})  errors " + " ".join(f"{e:.1e}" for e in r["errors"])
              + (f"  estimate {r['estimate'] / r['true']:.2f} margin {r['margin'] / abs(r['true']):.2f}" if r.get("true") else "") + "  slopes " + " ".join(f"{k} {e:.0e}" for k, e in r.get("slopes", {}).items()), flush=True)
    return bad

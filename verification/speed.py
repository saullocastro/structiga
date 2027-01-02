"""Times and memory of the analyses on models of the size of design work.

    python verification/speed.py run [words ...] [--threads 4] [--package folder] [--out file]    all cases whose names contain all words
    python verification/speed.py table before.json after.json                                      compare two files as a table

A case is model-size-task, for example "wing-m-buckling". Each runs in a process of its own, so the peak memory belongs to it. `--package` is the folder with another structiga, for a comparison
of versions on the same models. The time of a task has no part of the model, which stands beside it. A result of each task is stored with 15 digits: versions must agree in it.
Sizes: s, m, l with about 10 000, 50 000 and 200 000 unknowns that are free; functions outside of a trimmed shell do not count. A case is stopped after `--limit` seconds."""
import argparse
import datetime
import json
import os
import platform
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = {"stiffened": dict(s=.0162, m=.0063, l=.0022), "wing": dict(s=.052, m=.02, l=.0098), "trimmed": dict(s=.0115, m=.0043, l=.0021)}
TASKS = ["assembly", "static", "buckling", "frequencies", "nonlinear", "contact", "gradient10", "gradient1000"]


def near(axis, x):
    return lambda e: abs(e.midpoint[axis] - x) < 1e-6


def model(name, size, contact=False, field=None):
    import cad_shapes as cs
    import numpy as np
    import structcad as sc
    import structiga as si
    h = SIZES[name][size]
    if name == "stiffened":
        m = sc.Model(h=.03)
        shape, t = m.fragment([m.rect(.6, .4).tag("skin")] + [m.line((0, y, 0), (.6, y, 0)).extrude((0, 0, m["h"])).tag("blade") for y in (.05, .15, .25, .35)]), {"skin": .002, "blade": .003}
    else:
        shape, t = cs.wing() if name == "wing" else cs.panel()
    sec = {k: si.isotropic(cs.E, cs.NU, float(getattr(x, "value", x)), cs.RHO) for k, x in t.items()}
    if field:                                                   # the thickness of the skin as a function with 10 or 1000 control values
        size_ = (1.0, 2.0) if name == "wing" else (.6, .4)
        t = si.SplineField("t", np.full(field, float(getattr(t["skin"], "value", t["skin"]))), chart=si.PlaneChart((0, 0, 0), (1, 0, 0), (0, 1, 0)), domain=((-.001, size_[0] + .001), (-.001, size_[1] + .001)))
        ply = si.Ply(t, E1=cs.E, E2=cs.E, nu12=cs.NU, G12=cs.E / 2 / (1 + cs.NU), G13=cs.E / 2 / (1 + cs.NU), G23=cs.E / 2 / (1 + cs.NU), rho=cs.RHO)
        sec["skin"] = si.Laminate([ply], direction=(1, 0, 0) if name != "wing" else (0, 1, 0))
    s = si.Structure.from_shape(shape, sec, size=h, coupling=os.environ.get("SPEED_COUPLING"))
    if name == "wing":
        s.fix(near(1, 0.)), s.add_edge_force(near(1, 2.), (0, 0, 300.)), s.add_pressure("rib", 800.)
    elif contact:                                               # a pressure pushes the panel onto a round support
        s.clamp(near(0, 0.)), s.clamp(near(0, .6)), s.add_pressure("skin", -2e4)
        s.add_contact(0, si.contact.Cylinder(.2, (.3, 0, -.2015), (0, 1, 0))) if name == "stiffened" else [s.add_contact(k, si.contact.Cylinder(.2, (.12, 0, -.2015), (0, 1, 0))) for k in s.shells_at("skin")]
    else:
        s.clamp(near(0, 0.)), s.add_edge_force(near(0, .6), (-1e4, 0, 0)), s.add_pressure("skin", -100.)
    return s


def task(s, what):
    """The task: its result, and times of parts if there are any."""
    import numpy as np
    if what == "assembly":
        r, d = {}, None
        d = 1e-6 * np.random.default_rng(0).standard_normal(s.n)
        for n, f in (("fint", lambda: s.calc_fint(d)), ("K0", s.calc_K0), ("KT", lambda: s.calc_KT(d)), ("KG", lambda: s.calc_KG(d)), ("M", s.calc_M)):
            t = []
            for _ in range(2):
                t0 = time.perf_counter()
                x = f()
                t.append(time.perf_counter() - t0)
            r[n] = min(t)
        return float(abs(x).sum()), r
    if what == "static":
        r = s.static()
        return float(r.f @ r.d), dict(accuracy=float(r.accuracy))
    if what == "buckling":
        return s.buckling(5).values.tolist(), {}
    if what == "frequencies":
        return s.frequencies(5).values.tolist(), {}
    if what in ("nonlinear", "contact"):
        r = s.nonlinear(initialInc=.25, maxInc=.25) if what == "nonlinear" else s.nonlinear(initialInc=.25, maxInc=.25, line_search=True)
        return float(s.calc_fext(r.d[-1]) @ r.d[-1]), dict(load=float(r.load_factors[-1]), steps=len(r.d))
    b = s.buckling(3)
    t0 = time.perf_counter()
    g = b.gradient(0, gap=0).fields["t"]
    h = s.static()
    t1 = time.perf_counter()
    c = h.compliance_gradient().fields["t"]
    return [float(np.abs(g).sum()), float(np.abs(c).sum())], dict(buckling_gradient=t1 - t0, variables=int(g.size), compliance_gradient=time.perf_counter() - t1)


def one(case, threads):
    import warnings
    warnings.simplefilter("always" if os.environ.get("SPEED_CHECKS") else "ignore")       # ignored warnings of coarse meshes are not computed
    sys.path.insert(0, os.path.join(HERE, "..", "tests"))
    import structiga as si
    import cad_shapes  # noqa: F401  its paths come after the package that was chosen
    name, size, what = case.split("-")
    si.threads(threads)
    t0 = time.perf_counter()
    s = model(name, size, what == "contact", {"gradient10": (5, 2), "gradient1000": (40, 25)}.get(what))
    s.reduction
    t1 = time.perf_counter()
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    value, parts = task(s, what)
    print("RESULT " + json.dumps(dict(unknowns=s.reduction[0].shape[1], model=t1 - t0, seconds=time.perf_counter() - t1, memory=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, memory_model=base / 2**20, value=value, parts=parts, package=os.path.dirname(si.__file__))))


def machine():
    import numpy
    import scipy
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l), platform.processor()) if os.path.exists("/proc/cpuinfo") else platform.processor()
    return dict(date=datetime.datetime.now().isoformat(" ", "minutes"), processor=cpu, system=platform.platform(), python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, load=os.getloadavg()[0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["run", "one", "table"]), p.add_argument("words", nargs="*")
    p.add_argument("--threads", type=int, default=4), p.add_argument("--package", default=os.path.join(HERE, "..", "python")), p.add_argument("--out"), p.add_argument("--limit", type=float, default=280)
    p.add_argument("--coupling", choices=["nitsche", "penalty"]), p.add_argument("--repeat", type=int, default=1, help="the shortest time of so many runs")
    p.add_argument("--checks", action="store_true", help="with the estimates behind the warnings of coarse meshes, as a user has them by default")
    a = p.parse_args()
    if a.checks:
        os.environ["SPEED_CHECKS"] = "1"
    if a.what == "one":
        return one(a.words[0], a.threads)
    if a.what == "table":
        x, y = ({k: v for k, v in json.load(open(f)).items() if k != "machine"} for f in a.words)
        print(f"{'case':28s}{'unknowns':>9s}{'before s':>10s}{'after s':>9s}{'ratio':>7s}{'before GB':>11s}{'after GB':>10s}   largest relative difference of the results")
        for k in sorted(set(x) | set(y)):
            u, v = x.get(k, {}), y.get(k, {})
            f = lambda r, n, w: f"{r[n]:{w}.2f}" if n in r else f"{r.get('error', '-'):>{w}s}"
            both = "seconds" in u and "seconds" in v
            e = ""
            if both:
                p_, q_ = (r["value"] if isinstance(r["value"], list) else [r["value"]] for r in (u, v))
                e = f"{max(abs(i / j - 1) for i, j in zip(p_, q_)):.1e}"
            print(f"{k:28s}{(v if 'unknowns' in v else u).get('unknowns', 0):9d}{f(u, 'seconds', 10)}{f(v, 'seconds', 9)}{u['seconds'] / v['seconds'] if both else float('nan'):7.1f}{f(u, 'memory', 11)}{f(v, 'memory', 10)}   {e}")
        return None
    cases = [c for n in SIZES for z in "sml" for t in TASKS for c in [f"{n}-{z}-{t}"] if not (n == "wing" and t == "contact") and all(w in c.split("-") + [c] for w in a.words)]
    old = json.load(open(a.out)) if a.out and os.path.exists(a.out) else {}
    old["machine"] = dict(machine(), threads=a.threads)
    for c in cases:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.abspath(a.package)] + [q for q in [os.environ.get("PYTHONPATH")] if q]), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        if a.coupling:
            env["SPEED_COUPLING"] = a.coupling
        try:
            r = [subprocess.run([sys.executable, os.path.abspath(__file__), "one", c, "--threads", str(a.threads)], env=env, capture_output=True, text=True, timeout=a.limit) for _ in range(a.repeat)]
            r = min(r, key=lambda q: next((json.loads(l[7:])["seconds"] for l in q.stdout.splitlines() if l.startswith("RESULT ")), float("inf")))
            line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
            old[c] = json.loads(line[0][7:]) if line else dict(error="failed", text=r.stderr[-300:])
        except subprocess.TimeoutExpired:
            old[c] = dict(error=f">{a.limit:.0f}")
        q = old[c]
        print(c, q.get("error") or f"{q['unknowns']} unknowns, model {q['model']:.2f} s, task {q['seconds']:.2f} s, {q['memory']:.2f} GB {({k: round(v, 3) for k, v in q['parts'].items()})}", q.get("text", ""), flush=True)
        if a.out:
            json.dump(old, open(a.out, "w"), indent=1)
    return None


if __name__ == "__main__":
    main()

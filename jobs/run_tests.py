"""All checks, three processes side by side (or as many as the variable NP says): python jobs/run_tests.py [options of pytest]. The exit code is 1 if one fails.

The parts below wait in one queue, the longest first. Tests that share a reference which is computed once stay in one part. Every test runs once: the first part takes the files that are not named, and a long test that has its own part is left out of the others by the same words.
Each part is a copy (fork) of this process, which has loaded the libraries already."""
import contextlib
import os
import re
import signal
import sys
import tempfile
import time

LIMIT, SIDE_BY_SIDE = 280, int(os.environ.get("NP", 3))            # seconds for a part, processes
G, C, P = "tests/test_trimmed_gradients.py", "tests/test_contact.py", "tests/test_postbuckling.py"
NAMED = [G, C, P] + [f"tests/test_{n}.py" for n in ("nitsche_orders", "nonlinear", "imperfect", "structure_gradients", "shear_gradients", "structure_nonlinear", "varying", "critical_points", "strength", "flutter", "interlaminar_varying", "refinement", "dynamics", "vibration", "panel_flutter", "transfer", "sliding", "resolution", "bodies", "default_joints", "placed", "checks_and_view")]
FIRST, JOINED, OTHERS = ([f"tests/test_{n}.py" for n in names] for names in (
    ("docs", "problems", "silent_faults", "silent_faults_2"),
    ("nitsche", "nitsche_kinds", "nitsche_supports", "robust_joints", "trimmed", "audit_trimmed"),
    ("material", "condensed", "benchmarks", "sparse", "poles", "accuracy", "hold_loads", "thermal_relief")))
NAMED += FIRST + JOINED + OTHERS
PARTS = [
    FIRST,
    JOINED,
    OTHERS,
    ["tests"] + [f"--ignore={f}" for f in NAMED],
    [G, "-k", "built_again and wing or high_order"],
    ["tests/test_nitsche_orders.py", "-k", "fields"],
    ["tests/test_default_joints.py", "-k", "wing or ribs"],
    ["tests/test_default_joints.py", "-k", "not wing and not ribs"],
    ["tests/test_nitsche_orders.py", "-k", "not fields"],
    [P, "tests/test_imperfect.py", "-k", "not cylinder_structfea"],
    ["tests/test_structure_gradients.py", "tests/test_shear_gradients.py"],
    ["tests/test_varying.py", "-k", "not gradients"],
    [G, "-k", "nonlinear_wing"],
    ["tests/test_structure_nonlinear.py", C],
    [G, "-k", "built_again and not wing"],
    [P, "-k", "cylinder_structfea"],
    [G, "-k", "not high_order and not built_again and not nonlinear_wing"],
    ["tests/test_strength.py", "tests/test_interlaminar_varying.py"],
    ["tests/test_resolution.py"],
    ["tests/test_bodies.py"],
    ["tests/test_dynamics.py"],
    ["tests/test_sliding.py", "-k", "gradients or itself"],
    ["tests/test_sliding.py", "-k", "not gradients and not itself"],
    ["tests/test_vibration.py", "tests/test_panel_flutter.py", "tests/test_transfer.py"],
    ["tests/test_critical_points.py"],
    ["tests/test_refinement.py"],
    ["tests/test_flutter.py"],
    ["tests/test_placed.py", "-k", "cad"],
    ["tests/test_placed.py", "-k", "not cad"],
    ["tests/test_checks_and_view.py"],
    ["tests/test_nonlinear.py"],
    ["tests/test_varying.py", "-k", "gradients"]]


def start(part, options, name):
    """Run a part in a copy of this process; its output goes to the file `name`."""
    pid = os.fork()
    if pid:
        return pid
    code = 1
    try:
        signal.alarm(LIMIT)
        f = os.open(name, os.O_WRONLY | os.O_CREAT)
        os.dup2(f, 1), os.dup2(f, 2)
        import pytest
        code = int(pytest.main(["-q", "-p", "no:cacheprovider", *part, *options]))
        sys.stdout.flush()
    finally:
        os._exit(code)


def main(options):
    sys.path[:0] = ["tests"]
    import cad_shapes  # noqa: F401  loads structcad, structiga, numpy and scipy
    import pytest  # noqa: F401
    import scipy.integrate  # noqa: F401
    import structsolve  # noqa: F401
    t, bad, queue, run = time.time(), False, list(PARTS), {}
    with tempfile.TemporaryDirectory() as folder:
        while queue or run:
            while queue and len(run) < SIDE_BY_SIDE:
                part = queue.pop(0)
                name = os.path.join(folder, str(len(queue)))
                run[start(part, options, name)] = part, name
            pid, status = os.wait()
            part, name = run.pop(pid)
            text = ""
            with contextlib.suppress(FileNotFoundError), open(name) as f:
                text = f.read()
            print(f"{(text.strip().splitlines() or ['no output'])[-1]}: {' '.join(part)}"[:200], flush=True)
            if status:
                bad = True
                print("\n".join(re.findall(r"^E  .*", text, re.M)[:40] + re.findall(r"^(?:FAILED|ERROR).*", text, re.M)) or f"ended with the status {status}: more than {LIMIT} s, or a crash", flush=True)
            if options:
                print("\n".join(re.findall(r"^[0-9.]+s .*", text, re.M)), flush=True)
    print(f"{time.time() - t:.0f} s, " + ("FAILED" if bad else "all passed"))
    return int(bad)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

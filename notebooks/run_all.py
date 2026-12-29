"""Execute the notebooks of this folder and store their outputs: python run_all.py [--check] [part of a name ...]

With --check the files stay as they are, and a notebook fails if it prints something else than what is stored. The printed digits are those that do not depend on the number of threads (STRUCTIGA_THREADS); on another kind of processor the last ones may differ.

Needs nbclient, ipykernel, matplotlib, structsolve and structCAD. The notebooks run side by side, at most three. The exit code is 1 if a cell fails; each
notebook compares its results with known values and raises an error if one is wrong."""
import difflib
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import nbformat
from nbclient import NotebookClient

here = os.path.dirname(os.path.abspath(__file__))
os.environ["PYTHONPATH"] = os.pathsep.join([os.path.join(here, "..", "python")] + [p for p in [os.environ.get("PYTHONPATH")] if p])


class Client(NotebookClient):
    def create_kernel_manager(self):
        km = super().create_kernel_manager()
        self.sockets = tempfile.TemporaryDirectory()            # local sockets in a private folder: no open ports on a shared computer
        km.transport, km.ip = "ipc", os.path.join(self.sockets.name, "k")
        return km


def joined(nb):
    """The outputs without the pieces into which the clock divides a stream, and without the names of temporary files in warnings, which tell about the computer."""
    for c in nb.cells:
        out = []
        for o in c.get("outputs", []):
            if o.output_type == "stream":
                o.text = re.sub(r"\S*ipykernel_\d+\S*?\.py:", "line ", o.text)
            if out and o.output_type == "stream" and out[-1].output_type == "stream" and out[-1].name == o.name:
                out[-1].text += o.text
            else:
                out.append(o)
        if c.cell_type == "code":
            c.outputs = out


def printed(nb):
    """The lines that the cells print, with the numbers of the cells, without what Matplotlib says once on a new computer."""
    return [f"cell {i}: {line}" for i, c in enumerate(nb.cells) for o in c.get("outputs", []) if o.output_type == "stream" for line in o.text.splitlines() if "building the font cache" not in line]


def run(name, check=False):
    path, t = os.path.join(here, name), time.perf_counter()
    nb = nbformat.read(path, as_version=4)
    before = printed(nb)
    try:
        Client(nb, timeout=240, kernel_name="python3", resources={"metadata": {"path": here}}).execute()
    except Exception as e:
        return name, str(e)[-1500:]
    joined(nb)
    if check:
        d = [x for x in difflib.unified_diff(before, printed(nb), "stored", "now", lineterm="", n=0) if not x.startswith("@@")]
        return name, "\n    ".join([f"{len(d) - 2} lines differ"] + d[2:]) if d else f"ok, as stored, {time.perf_counter() - t:.0f} s"
    for c in nb.cells:
        c.metadata.pop("execution", None)                       # times would change the file at every run
    nbformat.write(nb, path)
    return name, f"ok, {time.perf_counter() - t:.0f} s"


if __name__ == "__main__":
    check, names = "--check" in sys.argv, [a for a in sys.argv[1:] if a != "--check"]
    todo = [f for f in sorted(os.listdir(here)) if f.endswith(".ipynb") and (not names or any(a in f for a in names))]
    with ThreadPoolExecutor(3) as pool:
        r = list(pool.map(run, todo, [check] * len(todo)))
    for name, text in r:
        print(name, text)
    sys.exit(any(not t.startswith("ok") for _, t in r))

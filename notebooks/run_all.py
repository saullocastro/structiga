"""Execute the notebooks of this folder and store their outputs: python run_all.py [part of a name ...]

Needs nbclient, ipykernel, matplotlib, structsolve and structCAD. The notebooks run side by side, at most three. The exit code is 1 if a cell fails; each
notebook compares its results with known values and raises an error if one is wrong."""
import os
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


def run(name):
    path, t = os.path.join(here, name), time.perf_counter()
    nb = nbformat.read(path, as_version=4)
    try:
        Client(nb, timeout=240, kernel_name="python3", resources={"metadata": {"path": here}}).execute()
    except Exception as e:
        return name, str(e)[-1500:]
    for c in nb.cells:
        c.metadata.pop("execution", None)                       # times would change the file at every run
    nbformat.write(nb, path)
    return name, f"ok, {time.perf_counter() - t:.0f} s"


if __name__ == "__main__":
    todo = [f for f in sorted(os.listdir(here)) if f.endswith(".ipynb") and (len(sys.argv) < 2 or any(a in f for a in sys.argv[1:]))]
    with ThreadPoolExecutor(3) as pool:
        r = list(pool.map(run, todo))
    for name, text in r:
        print(name, text)
    sys.exit(any(not t.startswith("ok") for _, t in r))

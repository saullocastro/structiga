"""Check the docstrings of structiga (levels 1 and 2 of the documentation) and run their examples: python doc/check_docs.py

Every public class, method and function needs a one-line summary, all parameters with types, the returned values, the exceptions raised in its own code,
known sections in the order of numpydoc, and references that are cited and listed. An optional parameter says its default, and a number that is called the default is that of the signature.
Objects of other modules are checked if doc/source/api.rst lists them. The exit code is 1 if something is missing or an example fails."""
import ast
import doctest
import importlib
import importlib.util
import inspect
import os
import re
import sys
import textwrap

try:
    import structiga  # noqa: F401
except ImportError:                             # not installed: the extension built in place by jobs/dev_build.sh
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
MODULES = ["patch", "section", "supports", "measures", "model", "shell", "joints", "structure", "cad", "analyses", "gradients", "strength", "flutter", "linearized", "dynamics", "vibration", "transfer", "contact", "fields", "postbuckling", "varying", "imperfect", "interlaminar", "checks", "view"]
SECTIONS = ["Parameters", "Attributes", "Returns", "Raises", "Warns", "See Also", "Notes", "References", "Examples"]


def listed():
    """The classes, functions and modules in doc/source/api.rst, as module.name or module."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "source", "api.rst"), encoding="utf-8") as f:
        found = set()
        for name in re.findall(r"^\.\. auto\w+:: structiga\.([\w.]+)", f.read(), re.M):
            o = importlib.import_module("structiga")
            for part in name.split("."):
                o = getattr(o, part, None) or importlib.import_module(f"structiga.{name}")
            found.add(name if inspect.ismodule(o) else f"{o.__module__}.{o.__name__}".replace("structiga.", "", 1))
    return found


def public():
    api = listed()
    for m in MODULES + sorted({x.split(".")[0] for x in api} - {*MODULES, "threads"}):
        mod = importlib.import_module("structiga." + m)
        yield m, mod
        for n, o in vars(mod).items():
            if n.startswith("_") or getattr(o, "__module__", "") != mod.__name__ or not callable(o) or m not in MODULES and f"{m}.{n}" not in api:
                continue
            yield f"{m}.{n}", o
            if inspect.isclass(o):
                for k, q in vars(o).items():
                    if not k.startswith("_") and (callable(q) or isinstance(q, (property, classmethod, staticmethod))):
                        yield f"{m}.{n}.{k}", q


def sections(doc):
    lines, out, name, order, i = inspect.cleandoc(doc).split("\n"), {None: []}, None, [], 0
    while i < len(lines):
        if i + 1 < len(lines) and lines[i].strip() and re.fullmatch(r"-{3,}", lines[i + 1].strip()):
            name = lines[i].strip()
            order.append(name)
            out[name] = []
            i += 2
        else:
            out[name].append(lines[i])
            i += 1
    return out, order


def names(lines):
    r = {}
    for x in lines:
        if x and not x[0].isspace():
            a, _, kind = x.partition(" : ")
            r.update({n.strip(): kind.strip() for n in a.split(",")})
    return r


def default_fault(name, text, default):
    """What is wrong with the description of an optional parameter, or None."""
    if default is None or isinstance(default, bool) or not isinstance(default, (int, float, str, tuple)) or default in ((), ""):
        return None
    if isinstance(default, (int, float)):
        said = re.findall(r"(?<!\band )(?<![\w.,])(?<!\d )(-?\d[\d.]*(?:e[-+]?\d+)?) by default", text)
        if said and float(default) not in [float(x.rstrip(".")) for x in said]:
            return f"{name} is {said[0]} by default in the text and {default} in the signature"
    number = isinstance(default, (int, float))
    if str(default) in text or "default" in text or re.search(r"\b(As (in|for|of)|See) ", text) or number and re.search(rf"(?<![\w.]){re.escape(format(default, 'g'))}(?![\w.]*\d)", text):
        return None
    return f"the default {default!r} of {name} is not in the text"


def texts(lines):
    """{parameter: its type and description}."""
    r, now = {}, []
    for x in lines:
        if x and not x[0].isspace():
            a, _, kind = x.partition(" : ")
            now = [n.strip() for n in a.split(",")]
            r.update({n: kind for n in now})
        else:
            r.update({n: r[n] + " " + x.strip() for n in now})
    return r


def faults(name, o):
    if not (o.__doc__ or "").strip():
        return ["no docstring"]
    sec, order = sections(o.__doc__)
    bad = [f"unknown section {s}" for s in order if s not in SECTIONS]
    k = [SECTIONS.index(s) for s in order if s in SECTIONS]
    if k != sorted(set(k)):
        bad.append("sections repeated or out of order")
    head = sec[None]
    if not head[0].rstrip().endswith((".", ":")) or (len(head) > 1 and head[1].strip()):
        bad.append("the summary is not one line that ends with a period")
    cited, listed = set(re.findall(r"\[(\d+)\]_", o.__doc__)), set(re.findall(r"^\.\. \[(\d+)\]", "\n".join(sec.get("References", [])), re.M))
    if cited != listed:
        bad.append(f"cited references {sorted(cited)}, listed {sorted(listed)}")
    if inspect.ismodule(o) or (inspect.isclass(o) and (issubclass(o, Exception) or "__init__" not in vars(o))):
        return bad
    if not isinstance(o, property):
        f = o.__func__ if isinstance(o, (classmethod, staticmethod)) else o.__init__ if inspect.isclass(o) else o
        want = [{p.VAR_KEYWORD: "**", p.VAR_POSITIONAL: "*"}.get(p.kind, "") + p.name for p in inspect.signature(f).parameters.values() if p.name not in ("self", "cls")]
        have = names(sec.get("Parameters", []))
        if list(have) != want and not (inspect.isclass(o) and "Attributes" in sec and not have):       # a result that only the package makes
            bad.append(f"parameters {list(have)}, but the signature has {want}")
        bad += [f"no type for {a}" for a, t in have.items() if not t and not a.startswith("*")]
        said = texts(sec.get("Parameters", []))
        bad += filter(None, (default_fault(p.name, said[p.name], p.default) for p in inspect.signature(f).parameters.values() if p.name in said and p.default is not p.empty))
    if inspect.isclass(o):
        return bad
    f = o.fget if isinstance(o, property) else o.__func__ if isinstance(o, (classmethod, staticmethod)) else o
    todo, value, raised, caught = list(ast.parse(textwrap.dedent(inspect.getsource(f))).body[0].body), False, set(), set()
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.FunctionDef, ast.Lambda)):
            continue
        if isinstance(n, ast.Try):                  # what the function catches itself
            own = {x.id for h in n.handlers if h.type is not None for x in ast.walk(h.type) if isinstance(x, ast.Name)}
            caught |= {id(x) for b in n.body for x in ast.walk(b) if isinstance(x, ast.Raise) and isinstance(x.exc, ast.Call) and getattr(x.exc.func, "id", None) in own}
        value |= isinstance(n, ast.Return) and n.value is not None
        if isinstance(n, ast.Raise) and id(n) not in caught and isinstance(n.exc, ast.Call) and isinstance(n.exc.func, ast.Name):
            raised.add(n.exc.func.id)
        todo.extend(ast.iter_child_nodes(n))
    if value != ("Returns" in sec):
        bad.append("Returns missing or not needed")
    return bad + [f"{e} is raised but not documented" for e in sorted(raised - set(names(sec.get("Raises", []))))]


class Numbers(doctest.OutputChecker):
    """Compares the numbers of an output as numbers, to 1e-12: the last digit and the sign of a zero depend on the system."""

    number = re.compile(r"(?<![\w.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])")

    def check_output(self, want, got, optionflags):
        if super().check_output(want, got, optionflags):
            return True
        a, b = ([float(x) for x in self.number.findall(t)] for t in (want, got))
        text = [" ".join(self.number.sub("#", t).split()) for t in (want, got)]
        return len(a) == len(b) and all(abs(x - y) <= 1e-12 * max(1, abs(x)) for x, y in zip(a, b)) and super().check_output(text[0], text[1], optionflags)


def check():
    """(number of objects, faults, number of examples, number of failed examples)."""
    cad = importlib.util.find_spec("structcad") is not None     # examples with structCAD run where it is installed
    n, bad, runner = 0, [], doctest.DocTestRunner(checker=Numbers())
    for name, o in public():
        n += 1
        bad += [f"{name}: {b}" for b in faults(name, o)]
        t = doctest.DocTestParser().get_doctest(inspect.cleandoc(o.__doc__ or ""), {}, name, None, 0)
        if t.examples and (cad or not any("structcad" in e.source for e in t.examples)):
            runner.run(t)
    r = runner.summarize(verbose=False)
    return n, bad, r.attempted, r.failed


if __name__ == "__main__":
    n, bad, ran, failed = check()
    print("\n".join(bad + [f"{n} public objects, {len(bad)} faults; {ran} examples, {failed} failed"]))
    sys.exit(bool(bad or failed))

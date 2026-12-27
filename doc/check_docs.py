"""Check the docstrings of structiga (levels 1 and 2 of the documentation) and run their examples: python doc/check_docs.py

Every public class, method and function needs a one-line summary, all parameters with types, the returned values, the exceptions raised in its own code,
known sections in the order of numpydoc, and references that are cited and listed. The exit code is 1 if something is missing or an example fails."""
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


def public():
    for m in MODULES:
        mod = importlib.import_module("structiga." + m)
        yield m, mod
        for n, o in vars(mod).items():
            if n.startswith("_") or getattr(o, "__module__", "") != mod.__name__ or not callable(o):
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
        if list(have) != want:
            bad.append(f"parameters {list(have)}, but the signature has {want}")
        bad += [f"no type for {a}" for a, t in have.items() if not t and not a.startswith("*")]
    if inspect.isclass(o):
        return bad
    f = o.fget if isinstance(o, property) else o.__func__ if isinstance(o, (classmethod, staticmethod)) else o
    todo, value, raised = list(ast.parse(textwrap.dedent(inspect.getsource(f))).body[0].body), False, set()
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.FunctionDef, ast.Lambda)):
            continue
        value |= isinstance(n, ast.Return) and n.value is not None
        if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call) and isinstance(n.exc.func, ast.Name):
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

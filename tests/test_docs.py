"""The docstrings are complete and their examples run."""
import os
import sys

import pytest
import shapes  # noqa: F401  (sets the paths)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "doc"))


def test_docstrings():
    import check_docs
    n, bad, ran, failed = check_docs.check()
    assert n > 60 and not bad and ran > 5 and failed == 0


@pytest.mark.skipif(sys.version_info < (3, 12), reason="older versions refuse such a file themselves")
def test_syntax_of_older_versions():
    """Quotes inside a text f"..{x["a"]}.." are an error before Python 3.12."""
    import glob
    import tokenize
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    for name in (n for d in ("python", "tests", "verification", "doc") for n in glob.glob(os.path.join(root, d, "**", "*.py"), recursive=True)):
        around = []
        with open(name, "rb") as f:
            for t in tokenize.tokenize(f.readline):
                if t.type == tokenize.FSTRING_START:
                    around.append(t.string.lstrip("rRfF"))
                elif t.type == tokenize.FSTRING_END:
                    around.pop()
                elif t.type == tokenize.STRING and around:
                    assert t.string.lstrip("rRbBuU")[0] != around[-1], (name, t.start)


def examples(name):
    """The Python blocks of a page, one after the other in one name space."""
    import re
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", *name.split("/")), encoding="utf-8") as f:
        return "\n".join(re.findall(r"```python\n(.*?)```", f.read(), re.S))


@pytest.mark.parametrize("name", ["doc/source/llms.txt", "README.md", "doc/source/installation.md", "doc/source/first_tasks.md"])
def test_first_pages(name):
    """What a new user copies first runs as it is written."""
    if "structcad" in examples(name):
        pytest.importorskip("structcad")
    space = {}
    exec(examples(name), space)
    if name.endswith("installation.md"):
        assert space["shell"].displacement(space["d"], (1, 0.5))[0, 2].round(4) == 0.0188

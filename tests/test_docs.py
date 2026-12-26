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


def examples(name):
    """The Python blocks of a page, one after the other in one name space."""
    import re
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", *name.split("/")), encoding="utf-8") as f:
        return "\n".join(re.findall(r"```python\n(.*?)```", f.read(), re.S))


@pytest.mark.parametrize("name", ["doc/source/llms.txt", "README.md", "doc/source/installation.md"])
def test_first_pages(name):
    """What a new user copies first runs as it is written."""
    space = {}
    exec(examples(name), space)
    if name.endswith("installation.md"):
        assert space["shell"].displacement(space["d"], (1, 0.5))[0, 2].round(4) == 0.0188

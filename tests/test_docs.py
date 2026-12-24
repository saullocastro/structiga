"""The docstrings are complete and their examples run."""
import os
import sys

import shapes  # noqa: F401  (sets the paths)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "doc"))


def test_docstrings():
    import check_docs
    n, bad, ran, failed = check_docs.check()
    assert n > 60 and not bad and ran > 5 and failed == 0

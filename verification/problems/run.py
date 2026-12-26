"""python verification/problems/run.py [words]: all problems, or those whose names contain one of the words."""
import sys

import common
import laminates  # noqa: F401
import nonlinear  # noqa: F401
import plates  # noqa: F401
import shells  # noqa: F401
import structures  # noqa: F401

if __name__ == "__main__":
    sys.exit(bool(common.main(sys.argv[1:])))

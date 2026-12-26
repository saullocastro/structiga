"""Problems with two independent references each, by the public interface alone: result, estimated error, derivatives. All of them: verification/problems/run.py."""
import os
import sys

import pytest
import shapes  # noqa: F401  sets the paths

pytest.importorskip("structcad")
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "verification", *x) for x in ((), ("problems",))]
import common  # noqa: E402
import run  # noqa: E402,F401

QUICK = "supported_pressure", "clamped_frequency", "clamped_compression", "supported_shear", "angle_ply_frequency", "sandwich_pressure", "scordelis_lo", "water_tank", "follower_column", "stiffened_panel", "tank_with_dome"


@pytest.mark.parametrize("name", QUICK)
def test_problem(name):
    r = common.PROBLEMS[name]().run()
    assert r["ok"], r
    if "true" in r and abs(r["true"]) > 1e-4 * r["value"]:                 # the cautious figure is no bound, but of the right size
        assert .5 < r["margin"] / abs(r["true"]) < 5

"""Settings for all tests."""
import numpy as np
import pytest

_first = {}


@pytest.fixture(autouse=True)
def same_numbers(request):
    """Random numbers of a module start anew for each test, so that a test has the same ones alone, in another order and on every system."""
    for name, g in vars(request.module).items():
        if isinstance(g, np.random.Generator):
            g.bit_generator.state = _first.setdefault((request.module.__name__, name), g.bit_generator.state)

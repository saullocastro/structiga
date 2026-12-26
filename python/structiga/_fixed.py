"""Objects whose numbers have been handed on: a later change would have no effect, so it is refused."""
import copy

import numpy as np


class Fixed:
    """Attributes named in `_FIXED` cannot be changed after :meth:`_fix`, neither as a whole nor inside their arrays: the kernel works with copies of them."""

    _FIXED = {}                                                 # names, and what makes an object with another value

    def _fix(self):
        for n in self._FIXED:
            x = self.__dict__.get(n)
            if isinstance(x, np.ndarray):
                x.flags.writeable = False
        self.__dict__["_is_fixed"] = True

    def _loose(self):
        """Copy whose attributes can be set."""
        r = copy.copy(self)
        r.__dict__.pop("_is_fixed", None)
        return r

    def __setattr__(self, name, value):
        if name in self._FIXED and self.__dict__.get("_is_fixed"):
            raise AttributeError(f"{type(self).__name__}.{name} cannot be changed: what was computed from it would stay as it is. {self._FIXED[name]}")
        object.__setattr__(self, name, value)

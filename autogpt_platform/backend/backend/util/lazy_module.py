"""A stand-in for a heavy module that imports it on first use."""

import importlib
from types import ModuleType
from typing import Any


class LazyModule(ModuleType):
    """For a vendor SDK used all over a module that every process loads.

    Pair it with an import under ``TYPE_CHECKING``, so type checkers see the
    real module. Where only a function or two need the SDK, import it there.
    """

    def __getattr__(self, name: str) -> Any:
        return getattr(importlib.import_module(self.__name__), name)

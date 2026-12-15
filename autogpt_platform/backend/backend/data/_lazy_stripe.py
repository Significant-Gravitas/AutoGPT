"""Lazy proxy for the ``stripe`` SDK.

Modules import ``stripe`` from here at runtime (keeping ``import stripe`` under
``TYPE_CHECKING`` for static type checkers), deferring the SDK import until
first attribute access while preserving ``patch``/``monkeypatch`` compatibility
on ``<module>.stripe.*``.
"""

from __future__ import annotations

import importlib
import sys
import threading
from collections.abc import Callable
from types import ModuleType
from typing import Any


class _LazyStripeProxy:
    def __init__(self) -> None:
        object.__setattr__(self, "_lock", threading.RLock())
        object.__setattr__(self, "_module", None)
        object.__setattr__(self, "_initializers", [])
        object.__setattr__(self, "_initialized", False)
        object.__setattr__(self, "_initializing", False)

    def _load(self) -> ModuleType:
        if object.__getattribute__(self, "_initialized"):
            mod: ModuleType | None = object.__getattribute__(self, "_module")
            if mod is not None:
                return mod
        lock: threading.RLock = object.__getattribute__(self, "_lock")
        with lock:
            mod = object.__getattribute__(self, "_module")
            if mod is None:
                mod = importlib.import_module("stripe")
                object.__setattr__(self, "_module", mod)
            if not object.__getattribute__(
                self, "_initialized"
            ) and not object.__getattribute__(self, "_initializing"):
                object.__setattr__(self, "_initializing", True)
                try:
                    initializers: list[Callable[[ModuleType], None]] = (
                        object.__getattribute__(self, "_initializers")
                    )
                    for fn in list(initializers):
                        fn(mod)
                    object.__setattr__(self, "_initialized", True)
                finally:
                    object.__setattr__(self, "_initializing", False)
            return mod

    def __getattr__(self, name: str) -> Any:
        return getattr(self._load(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._load(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(self._load(), name)

    def __dir__(self) -> list[str]:
        return dir(self._load())


stripe: Any = _LazyStripeProxy()


def register_stripe_initializer(fn: Callable[[ModuleType], None]) -> None:
    """Register a one-shot hook run when ``stripe`` is first loaded.

    If ``stripe`` is already in ``sys.modules``, ``fn`` runs immediately without
    importing anything new.
    """
    lock: threading.RLock = object.__getattribute__(stripe, "_lock")
    with lock:
        initializers: list[Callable[[ModuleType], None]] = object.__getattribute__(
            stripe, "_initializers"
        )
        initializers.append(fn)
        if (existing := sys.modules.get("stripe")) is not None:
            object.__setattr__(stripe, "_module", existing)
            if object.__getattribute__(stripe, "_initialized"):
                fn(existing)
            elif not object.__getattribute__(stripe, "_initializing"):
                object.__setattr__(stripe, "_initializing", True)
                try:
                    for pending in list(initializers):
                        pending(existing)
                    object.__setattr__(stripe, "_initialized", True)
                finally:
                    object.__setattr__(stripe, "_initializing", False)

"""Loads the Stripe SDK, about 40 MB, when a process first uses it.

Every service imports modules that import ``stripe``, but few call it.
``backend/__init__.py`` calls ``defer_stripe``, which puts a stand-in where
``import stripe`` looks, ahead of every such import. The first use of the
stand-in loads the SDK and sets its API key and base URL, so they are in place
whichever module makes the first call. Reads and writes then go to the SDK.

What runs on import must not touch ``stripe.<name>``, or the SDK loads at
startup after all: a module that names it in a signature needs
``from __future__ import annotations``.
"""

import importlib
import importlib.util
import sys
import threading
from types import ModuleType
from typing import Any

_loading = threading.Lock()
_sdk: ModuleType | None = None


class _DeferredStripe(ModuleType):
    def __getattr__(self, name: str) -> Any:
        # Tools that look over sys.modules ask for names like __file__.
        # __path__ is asked for by an import of one of the SDK's submodules.
        if name.startswith("__") and name != "__path__":
            raise AttributeError(f"module 'stripe' has no attribute {name!r}")
        return getattr(_load(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(_load(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(_load(), name)


def defer_stripe() -> None:
    if loaded := sys.modules.get("stripe"):
        if not isinstance(loaded, _DeferredStripe):
            _configure(loaded)
        return
    stand_in = _DeferredStripe("stripe")
    stand_in.__dict__["__spec__"] = importlib.util.find_spec("stripe")
    sys.modules["stripe"] = stand_in


def _load() -> ModuleType:
    global _sdk
    with _loading:
        if _sdk is None:
            if isinstance(sys.modules.get("stripe"), _DeferredStripe):
                del sys.modules["stripe"]
            sdk = importlib.import_module("stripe")
            _configure(sdk)
            _sdk = sdk
        return _sdk


def _configure(sdk: Any) -> None:
    from backend.data.stripe_client import api_base_override
    from backend.util.settings import Settings

    settings = Settings()
    sdk.api_key = settings.secrets.stripe_api_key
    if api_base := api_base_override(
        settings.config.stripe_api_base, settings.secrets.stripe_api_key
    ):
        sdk.api_base = api_base

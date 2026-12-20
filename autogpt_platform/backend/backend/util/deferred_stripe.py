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
import logging
import sys
import threading
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)

TEST_KEY_PREFIXES = ("sk_test_", "rk_test_")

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
        # Set up now: whoever imported it may hold it and set a key of their own.
        # import_module waits for an import another thread has not finished.
        if not isinstance(loaded, _DeferredStripe):
            _configure(importlib.import_module("stripe"), _configuration())
        return
    stand_in = _DeferredStripe("stripe")
    stand_in.__dict__["__spec__"] = importlib.util.find_spec("stripe")
    sys.modules["stripe"] = stand_in


def _load() -> ModuleType:
    global _sdk
    with _loading:
        if _sdk is None:
            # Read first, so the SDK is set up the moment others can import it.
            configuration = _configuration()
            if isinstance(sys.modules.get("stripe"), _DeferredStripe):
                del sys.modules["stripe"]
            sdk = importlib.import_module("stripe")
            _configure(sdk, configuration)
            _sdk = sdk
        return _sdk


def _configuration() -> dict[str, str]:
    from backend.util.settings import Settings

    settings = Settings()
    api_key = settings.secrets.stripe_api_key
    api_base = api_base_override(settings.config.stripe_api_base, api_key)
    return {"api_key": api_key, **({"api_base": api_base} if api_base else {})}


def _configure(sdk: ModuleType, configuration: dict[str, str]) -> None:
    for name, value in configuration.items():
        setattr(sdk, name, value)


def api_base_override(api_base: str, api_key: str) -> str | None:
    """Where to send the SDK's requests instead of Stripe, if anywhere.

    ``STRIPE_API_BASE`` is for test stacks that run a fake Stripe, so it is
    applied only beside a test key or no key at all. Any other key, a live
    one or one this can't recognise, keeps the SDK on Stripe: a live key and
    real charges never go anywhere else. The refusal is logged rather than
    raised, so a stray setting can't keep a service from working.
    """
    if not api_base:
        return None
    key = api_key.strip()
    if key and not key.startswith(TEST_KEY_PREFIXES):
        logger.error(
            "STRIPE_API_BASE is ignored: it is applied only with a Stripe test"
            " key (sk_test_ or rk_test_), and requests with any other key only"
            " go to Stripe"
        )
        return None
    return api_base

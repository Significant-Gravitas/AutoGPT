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
    def __init__(self, loaded: ModuleType | None) -> None:
        super().__init__("stripe")
        # The SDK, when something imported it before the backend package.
        self.__dict__["_loaded"] = loaded
        self.__dict__["__spec__"] = (
            loaded.__spec__ if loaded else importlib.util.find_spec("stripe")
        )

    def __getattr__(self, name: str) -> Any:
        # Tools that look over sys.modules ask for names like __file__.
        # __path__ is asked for by an import of one of the SDK's submodules.
        if name.startswith("__") and name != "__path__":
            raise AttributeError(f"module 'stripe' has no attribute {name!r}")
        return getattr(_load(self), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(_load(self), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(_load(self), name)


def defer_stripe() -> None:
    if _sdk is None and not isinstance(sys.modules.get("stripe"), _DeferredStripe):
        sys.modules["stripe"] = _DeferredStripe(sys.modules.get("stripe"))


def _load(stand_in: _DeferredStripe) -> ModuleType:
    global _sdk
    with _loading:
        if _sdk is None:
            if loaded := stand_in.__dict__["_loaded"]:
                sys.modules["stripe"] = loaded
            elif sys.modules.get("stripe") is stand_in:
                del sys.modules["stripe"]
            sdk = importlib.import_module("stripe")
            _configure(sdk)
            _sdk = sdk
        return _sdk


def _configure(sdk: Any) -> None:
    from backend.util.settings import Settings

    settings = Settings()
    sdk.api_key = settings.secrets.stripe_api_key
    if api_base := api_base_override(
        settings.config.stripe_api_base, settings.secrets.stripe_api_key
    ):
        sdk.api_base = api_base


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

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
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import sys
import threading
from types import ModuleType
from typing import Any

logger = logging.getLogger(__name__)

TEST_KEY_PREFIXES = ("sk_test_", "rk_test_")

_loading = threading.RLock()
_sdk: ModuleType | None = None
_loader_thread: int | None = None
_pending_configuration: dict[str, str] | None = None
_finder_installed = False


class _DeferredStripe(ModuleType):
    def __getattr__(self, name: str) -> Any:
        # Tools that look over sys.modules ask for names like __file__.
        # __path__ is set on the stand-in so a submodule import can start
        # without taking the load lock.
        if name.startswith("__"):
            raise AttributeError(f"module 'stripe' has no attribute {name!r}")
        return getattr(_load(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, ModuleType) and getattr(value, "__name__", "").startswith(
            "stripe."
        ):
            self.__dict__[name] = value
            return
        setattr(_load(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(_load(), name)


class _ConfiguringLoader(importlib.abc.Loader):
    """Load the real SDK and set its key before the import lock is released."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
        create = getattr(self.inner, "create_module", None)
        if create is None:
            return None
        return create(spec)

    def exec_module(self, module: ModuleType) -> None:
        global _pending_configuration
        self.inner.exec_module(module)
        configuration = _pending_configuration or _configuration()
        # Once per load: a fresh import may set a key of its own right after.
        _pending_configuration = None
        _configure(module, configuration)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class _StripeFinder:
    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname == "stripe":
            return _stripe_spec(path)
        if fullname.startswith("stripe.") and _should_load_for(fullname):
            return _submodule_spec(fullname, path)
        return None


def defer_stripe() -> None:
    if loaded := sys.modules.get("stripe"):
        # Set up now: whoever imported it may hold it and set a key of their own.
        # import_module waits for an import another thread has not finished.
        if not isinstance(loaded, _DeferredStripe):
            _configure(importlib.import_module("stripe"), _configuration())
        _install_finder()
        return
    stand_in = _DeferredStripe("stripe")
    spec = importlib.util.find_spec("stripe")
    stand_in.__dict__["__spec__"] = spec
    if spec is not None and spec.submodule_search_locations is not None:
        stand_in.__dict__["__path__"] = spec.submodule_search_locations
    sys.modules["stripe"] = stand_in
    _install_finder()


def loaded_stripe() -> ModuleType | None:
    """The SDK if it is loaded all the way, without loading or waiting for it."""
    module = sys.modules.get("stripe")
    if isinstance(module, _DeferredStripe) or _is_initializing(module):
        return None
    return module


def _install_finder() -> None:
    global _finder_installed
    if _finder_installed:
        return
    sys.meta_path.insert(0, _StripeFinder())
    _finder_installed = True


def _stripe_spec(path: Any) -> importlib.machinery.ModuleSpec | None:
    current = sys.modules.get("stripe")
    if isinstance(current, _DeferredStripe) or _sdk is not None:
        return None
    spec = importlib.machinery.PathFinder.find_spec("stripe", path)
    if spec is None or spec.loader is None:
        return spec
    spec.loader = _ConfiguringLoader(spec.loader)
    return spec


def _is_initializing(module: ModuleType | None) -> bool:
    spec = getattr(module, "__spec__", None)
    return bool(getattr(spec, "_initializing", False))


def _should_load_for(fullname: str) -> bool:
    if _sdk is not None or threading.get_ident() == _loader_thread:
        return False
    # The SDK's own import of its submodules must reach the file loader.
    if _is_initializing(sys.modules.get("stripe")):
        return False
    return isinstance(sys.modules.get("stripe"), _DeferredStripe)


def _submodule_spec(fullname: str, path: Any) -> importlib.machinery.ModuleSpec | None:
    # The SDK is not loaded here: find_spec runs under the interpreter's global
    # import lock, which another thread's import can be waiting for while it
    # holds a lock the SDK needs. The loader runs without it.
    spec = importlib.machinery.PathFinder.find_spec(fullname, path)
    if spec is None or spec.loader is None:
        return spec
    spec.loader = _SubmoduleLoader(spec.loader)
    return spec


class _SubmoduleLoader(importlib.abc.Loader):
    """Load the SDK, which imports this submodule too, ahead of the submodule."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
        create = getattr(self.inner, "create_module", None)
        if create is None:
            return None
        return create(spec)

    def exec_module(self, module: ModuleType) -> None:
        name = module.__name__
        # Waiting for another thread's _load here deadlocks: that thread's
        # stripe import needs this submodule's import lock. Load the
        # submodule on its own in that case, as the stand-in's path allows.
        if not _loading.acquire(blocking=False):
            self.inner.exec_module(module)
            return
        try:
            if _sdk is not None or not isinstance(
                sys.modules.get("stripe"), _DeferredStripe
            ):
                self.inner.exec_module(module)
                return
            # The SDK import must not find this half-made module.
            sys.modules.pop(name, None)
            try:
                _load()
            except BaseException:
                sys.modules[name] = module
                raise
            if name not in sys.modules:
                importlib.import_module(name)
        finally:
            _loading.release()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def _load() -> ModuleType:
    global _sdk, _loader_thread, _pending_configuration
    if _sdk is not None:
        return _sdk
    # Import Settings before the load lock: that import can itself import a
    # Stripe submodule, which must not wait on a lock this thread already holds.
    configuration = _configuration()
    with _loading:
        if _sdk is None:
            _pending_configuration = configuration
            _loader_thread = threading.get_ident()
            try:
                if isinstance(sys.modules.get("stripe"), _DeferredStripe):
                    del sys.modules["stripe"]
                sdk = importlib.import_module("stripe")
                if _pending_configuration is not None:
                    _configure(sdk, _pending_configuration)
                _sdk = sdk
            finally:
                _loader_thread = None
                _pending_configuration = None
        assert _sdk is not None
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

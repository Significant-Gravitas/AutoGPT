"""Tests for the build-time lazy block registry and lazy Stripe SDK proxy."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import threading
import types
from pathlib import Path
from unittest.mock import patch

import pytest

import backend.blocks as blocks_mod
from backend.blocks import (
    LazyBlockRegistry,
    _load_lazy_registry_from_manifest,
    _ManifestEntry,
    compute_blocks_source_fingerprint,
)
from backend.blocks._base import BlockType
from backend.data._lazy_stripe import _LazyStripeProxy, register_stripe_initializer


def _run_clean(code: str, *, eager_override: str = "0", timeout: int = 300) -> str:
    env = {**os.environ, "AUTOGPT_EAGER_LOAD_BLOCKS": eager_override}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        timeout=timeout,
    )
    assert result.returncode == 0, (
        f"Subprocess failed (exit {result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    return result.stdout


def test_lazy_block_registry_matches_eager_and_defers_block_imports(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "_manifest.json"
    _run_clean(
        f"""
from pathlib import Path
from scripts.generate_block_manifest import write_manifest

manifest = write_manifest(Path({str(manifest_path)!r}))
assert len(manifest["blocks"]) > 0
assert len(manifest["provider_modules"]) > 0
"""
    )
    if os.name == "posix":
        assert stat.S_IMODE(manifest_path.stat().st_mode) == 0o644

    eager_out = _run_clean(
        """
import json
from backend.blocks import (
    get_blocks,
    get_io_block_ids,
    get_output_block_ids,
    get_webhook_block_ids,
)
from backend.sdk.registry import AutoRegistry

blocks = get_blocks()
print(json.dumps({
    "keys": sorted(blocks.keys()),
    "io": sorted(get_io_block_ids()),
    "out": sorted(get_output_block_ids()),
    "wh": sorted(get_webhook_block_ids()),
    "providers": sorted(AutoRegistry._providers.keys()),
    "webhooks": sorted(AutoRegistry._webhook_managers.keys()),
}))
""",
        eager_override="1",
    )
    eager = json.loads(eager_out.splitlines()[-1])

    lazy_out = _run_clean(
        f"""
import json, sys
from pathlib import Path
import backend.blocks as blocks_mod

blocks_mod.MANIFEST_PATH = Path({str(manifest_path)!r})
blocks = blocks_mod.get_blocks()
assert isinstance(blocks, blocks_mod.LazyBlockRegistry)

io_ids = sorted(blocks_mod.get_io_block_ids())
out_ids = sorted(blocks_mod.get_output_block_ids())
wh_ids = sorted(blocks_mod.get_webhook_block_ids())

for mod_name in (
    "backend.blocks.llm",
    "backend.blocks.discord.bot_blocks",
    "backend.blocks.twitter.tweets.tweets",
    "backend.blocks.exa.search",
):
    assert mod_name not in sys.modules, f"{{mod_name}} was eagerly imported"

from backend.data.block_cost_config import BLOCK_COSTS
from backend.sdk.registry import AutoRegistry

exa_id = next(
    k for k, entry in blocks._entries.items() if entry.class_name == "ExaSearchBlock"
)
assert exa_id in blocks
exa_block = blocks_mod.get_block(exa_id)
assert exa_block is not None
assert type(exa_block) in BLOCK_COSTS
assert "backend.blocks.exa.search" in sys.modules
assert "backend.blocks.discord.bot_blocks" not in sys.modules
assert "backend.blocks.llm" not in sys.modules

print(json.dumps({{
    "keys": sorted(blocks.keys()),
    "io": io_ids,
    "out": out_ids,
    "wh": wh_ids,
    "providers": sorted(AutoRegistry._providers.keys()),
    "webhooks": sorted(AutoRegistry._webhook_managers.keys()),
}}))
"""
    )
    lazy = json.loads(lazy_out.splitlines()[-1])

    for key in ("keys", "io", "out", "wh", "providers", "webhooks"):
        assert lazy[key] == eager[key], f"Mismatch on {key}"

    # Direct block run parent must materialize block modules before gc.freeze()
    # so forked children inherit loaded modules instead of importing per run.
    _run_clean(
        f"""
import sys
from pathlib import Path
import backend.blocks as blocks_mod
from backend.executor import direct_block_run_parent

blocks_mod.MANIFEST_PATH = Path({str(manifest_path)!r})
direct_block_run_parent.load_blocks()
blocks = blocks_mod.get_blocks()
assert isinstance(blocks, blocks_mod.LazyBlockRegistry)
assert "backend.blocks.llm" in sys.modules
assert "backend.blocks.exa.search" in sys.modules
assert len(blocks._loaded) == len(blocks)
"""
    )


def test_corrupt_manifest_falls_back_to_eager_block_loading(tmp_path: Path) -> None:
    bad_manifest = tmp_path / "_manifest.json"
    bad_manifest.write_text("{not valid json", encoding="utf-8")

    _run_clean(
        f"""
from pathlib import Path
import backend.blocks as blocks_mod

blocks_mod.MANIFEST_PATH = Path({str(bad_manifest)!r})
blocks = blocks_mod.get_blocks()
assert isinstance(blocks, dict)
assert len(blocks) > 0
"""
    )


def test_manifest_validation_and_lazy_registry_in_process(tmp_path: Path) -> None:
    assert (
        _load_lazy_registry_from_manifest(
            tmp_path / "missing.json", load_examples=False
        )
        is None
    )

    valid_fp = compute_blocks_source_fingerprint()
    invalid_payloads = [
        "{not valid json",
        json.dumps({"version": 1}),
        json.dumps(
            {
                "version": 1,
                "sources_fingerprint": valid_fp,
                "provider_modules": [],
                "blocks": {"id": None},
            }
        ),
        json.dumps(
            {
                "version": 1,
                "sources_fingerprint": valid_fp,
                "provider_modules": ["os"],
                "blocks": {
                    "b1": {
                        "module": "backend.blocks.basic",
                        "class_name": "StoreValueBlock",
                        "block_type": BlockType.STANDARD.value,
                    }
                },
            }
        ),
        json.dumps(
            {
                "version": 1,
                "sources_fingerprint": valid_fp,
                "provider_modules": [],
                "blocks": {
                    "b1": {
                        "module": "os.path",
                        "class_name": "StoreValueBlock",
                        "block_type": BlockType.STANDARD.value,
                    }
                },
            }
        ),
        json.dumps(
            {
                "version": 1,
                "sources_fingerprint": "stale-fingerprint",
                "provider_modules": [],
                "blocks": {
                    "b1": {
                        "module": "backend.blocks.basic",
                        "class_name": "StoreValueBlock",
                        "block_type": BlockType.STANDARD.value,
                    }
                },
            }
        ),
        json.dumps(
            {
                "version": 1,
                "sources_fingerprint": valid_fp,
                "provider_modules": ["backend.blocks.nonexistent_provider_xyz"],
                "blocks": {
                    "b1": {
                        "module": "backend.blocks.basic",
                        "class_name": "StoreValueBlock",
                        "block_type": BlockType.STANDARD.value,
                    }
                },
            }
        ),
    ]
    for idx, payload in enumerate(invalid_payloads):
        path = tmp_path / f"bad_{idx}.json"
        path.write_text(payload, encoding="utf-8")
        assert _load_lazy_registry_from_manifest(path, load_examples=False) is None

    valid_path = tmp_path / "valid.json"
    valid_path.write_text(
        json.dumps(
            {
                "version": 1,
                "sources_fingerprint": valid_fp,
                "provider_modules": [],
                "blocks": {
                    "b-std": {
                        "module": "backend.blocks.basic",
                        "class_name": "StoreValueBlock",
                        "block_type": BlockType.STANDARD.value,
                        "is_example": False,
                        "credential_providers": [],
                    },
                    "b-example": {
                        "module": "backend.blocks.basic",
                        "class_name": "StoreValueBlock",
                        "block_type": BlockType.OUTPUT.value,
                        "is_example": True,
                        "credential_providers": [],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    registry = _load_lazy_registry_from_manifest(valid_path, load_examples=False)
    assert isinstance(registry, LazyBlockRegistry)
    assert list(registry) == ["b-std"]
    assert len(registry) == 1
    assert "b-std" in registry
    assert registry.block_ids_of_type(BlockType.STANDARD) == ["b-std"]
    assert registry.block_ids_of_type(BlockType.OUTPUT) == []
    registry.materialize()
    assert registry["b-std"].__name__ == "StoreValueBlock"

    broken_registry = LazyBlockRegistry(
        {
            "broken": _ManifestEntry(
                module="backend.blocks.nonexistent_mod_xyz",
                class_name="MissingBlock",
                block_type=BlockType.STANDARD.value,
            ),
            "valid": _ManifestEntry(
                module="backend.blocks.basic",
                class_name="StoreValueBlock",
                block_type=BlockType.STANDARD.value,
            ),
        }
    )
    assert broken_registry.get("broken") is None
    assert "broken" not in broken_registry
    assert len(broken_registry) == 1
    with pytest.raises(KeyError):
        _ = broken_registry["broken"]
    assert [bid for bid, _ in broken_registry.items()] == ["valid"]
    assert [cls.__name__ for cls in broken_registry.values()] == ["StoreValueBlock"]
    broken_registry.materialize()
    assert "valid" in broken_registry._loaded

    with patch.object(blocks_mod, "get_blocks", return_value=registry):
        assert blocks_mod._block_ids_of_type(BlockType.STANDARD) == ["b-std"]


def test_lazy_stripe_proxy_waits_for_concurrent_initializers_in_process() -> None:
    fake_stripe = types.ModuleType("stripe")
    setattr(fake_stripe, "api_key", None)
    proxy = _LazyStripeProxy()

    init_started = threading.Event()
    t2_waiting = threading.Event()
    allow_finish = threading.Event()

    real_lock = object.__getattribute__(proxy, "_lock")
    seen_keys: list[object] = []

    def access_stripe() -> None:
        seen_keys.append(proxy.api_key)

    t1 = threading.Thread(target=access_stripe)
    t2 = threading.Thread(target=access_stripe)

    class _ObservedLock:
        def __enter__(self) -> None:
            if threading.current_thread() is t2:
                t2_waiting.set()
            real_lock.acquire()

        def __exit__(self, *_args: object) -> None:
            real_lock.release()

    object.__setattr__(proxy, "_lock", _ObservedLock())

    def slow_init(mod: types.ModuleType) -> None:
        init_started.set()
        assert allow_finish.wait(timeout=5.0)
        setattr(mod, "api_key", "sk_test_configured")

    object.__getattribute__(proxy, "_initializers").append(slow_init)

    with patch.dict(sys.modules, {"stripe": fake_stripe}):
        try:
            t1.start()
            assert init_started.wait(timeout=5.0)
            t2.start()
            assert t2_waiting.wait(timeout=5.0)
            allow_finish.set()
        finally:
            allow_finish.set()
            if t1.is_alive():
                t1.join(timeout=5.0)
            if t2.is_alive():
                t2.join(timeout=5.0)

    assert seen_keys == ["sk_test_configured", "sk_test_configured"]
    proxy.custom_attr = "hello"
    assert getattr(fake_stripe, "custom_attr") == "hello"
    assert "custom_attr" in dir(proxy)
    del proxy.custom_attr
    assert not hasattr(fake_stripe, "custom_attr")

    # Verify register_stripe_initializer invokes pending hooks when already imported.
    isolated_proxy = _LazyStripeProxy()
    called: list[str] = []
    object.__getattribute__(isolated_proxy, "_initializers").append(
        lambda _mod: called.append("earlier")
    )
    with (
        patch("backend.data._lazy_stripe.stripe", isolated_proxy),
        patch.dict(sys.modules, {"stripe": fake_stripe}),
    ):
        register_stripe_initializer(lambda _mod: called.append("later"))
        register_stripe_initializer(lambda _mod: called.append("after_init"))
    assert called == ["earlier", "later", "after_init"]


def test_stripe_import_is_deferred_across_billing_modules() -> None:
    _run_clean(
        """
import os
import sys
from unittest.mock import AsyncMock, patch

os.environ["STRIPE_API_KEY"] = "sk_test_lazy_stripe_init"

for mod_name in (
    "backend.api.external.v2.credits",
    "backend.api.features.account_deletion.service",
    "backend.api.features.billing.subscriptions.routes",
    "backend.api.features.subscription_activation_routes",
    "backend.api.features.subscription_trial_routes",
    "backend.data.account_erasure.subscriptions",
    "backend.data.credit",
    "backend.data.org_credit",
    "backend.data.posthog_lifecycle_sync",
    "backend.data.stripe_authentication",
    "backend.data.stripe_client",
    "backend.data.stripe_invoice_payments",
    "backend.data.stripe_reconciliation",
    "backend.data.subscription_activation",
    "backend.data.subscription_activation_checkout",
    "backend.data.subscription_activation_events",
    "backend.data.subscription_activation_evidence",
    "backend.data.subscription_activation_return",
    "backend.data.subscription_activation_stripe",
    "backend.data.subscription_checkout",
    "backend.data.subscription_lookup_cache",
    "backend.data.subscription_payment_failure",
    "backend.data.subscription_trial_billing",
    "backend.data.subscription_trial_cancel",
    "backend.data.subscription_trial_checkout",
    "backend.data.subscription_trial_conversion",
    "backend.data.subscription_trial_eligibility",
    "backend.data.subscription_trial_invoice",
    "backend.data.subscription_trial_payment",
    "backend.data.subscription_trial_stripe",
    "backend.data.subscription_upgrade",
    "backend.data.subscription_wallet_payment",
    "backend.notifications.lifecycle",
    "backend.notifications.payment_failure_analytics",
    "backend.notifications.trial",
):
    __import__(mod_name)

assert "stripe" not in sys.modules, "stripe was eagerly imported at module load time"

# Accessing stripe through any module proxy loads real stripe, runs registered
# initializers (setting stripe.api_key), and supports patching.
import backend.api.features.subscription_trial_routes as trial_routes
with patch.object(trial_routes.stripe.Subscription, "retrieve_async", AsyncMock()) as mock_get:
    assert "stripe" in sys.modules
    import stripe as real_stripe
    assert real_stripe.api_key == "sk_test_lazy_stripe_init"
    assert real_stripe.Subscription.retrieve_async is mock_get
"""
    )

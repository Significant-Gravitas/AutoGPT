"""Tests for the build-time lazy block registry and lazy Stripe SDK proxy."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.generate_block_manifest import write_manifest


def _run_clean(code: str, *, timeout: int = 120) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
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
    manifest = write_manifest(manifest_path)
    assert len(manifest["blocks"]) > 0
    assert len(manifest["provider_modules"]) > 0

    eager_out = _run_clean(
        """
import json, os
os.environ["AUTOGPT_EAGER_LOAD_BLOCKS"] = "1"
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
"""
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


def test_stripe_import_is_deferred_across_billing_modules() -> None:
    _run_clean(
        """
import sys
from unittest.mock import AsyncMock, patch

for mod_name in (
    "backend.data.credit",
    "backend.data.org_credit",
    "backend.data.posthog_lifecycle_sync",
    "backend.data.stripe_authentication",
    "backend.data.stripe_client",
    "backend.data.stripe_invoice_payments",
    "backend.data.stripe_reconciliation",
    "backend.data.subscription_activation",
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
    "backend.api.features.billing.subscriptions.routes",
    "backend.api.features.subscription_activation_routes",
    "backend.api.features.subscription_trial_routes",
):
    __import__(mod_name)

assert "stripe" not in sys.modules, "stripe was eagerly imported at module load time"

# Accessing stripe through any module proxy loads real stripe and supports patching.
import backend.api.features.subscription_trial_routes as trial_routes
with patch.object(trial_routes.stripe.Subscription, "retrieve_async", AsyncMock()) as mock_get:
    assert "stripe" in sys.modules
    import stripe as real_stripe
    assert real_stripe.Subscription.retrieve_async is mock_get
"""
    )

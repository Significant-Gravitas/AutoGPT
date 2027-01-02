"""Tests for the single-door Stripe helper."""

import asyncio
import logging
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import stripe
from prometheus_client import REGISTRY

import backend
from backend.data.stripe_client import (
    api_base_override,
    set_up_sdk,
    stripe_call,
    stripe_call_timeout,
    stripe_dict,
    stripe_list_items,
)
from backend.util.settings import Settings

FAKE_STRIPE = "http://fake-stripe.invalid"


@pytest.mark.parametrize(
    "caller",
    ["backend.data.posthog_lifecycle_sync", "backend.data.top_up_payment"],
)
def test_a_caller_gets_the_key_and_base_url_without_the_credit_module(caller: str):
    code = (
        f"import sys\nimport {caller}\nimport stripe\n"
        "assert 'backend.data.credit' not in sys.modules\n"
        "assert stripe.api_key == 'sk_test_fake', stripe.api_key\n"
        f"assert stripe.api_base == {FAKE_STRIPE!r}, stripe.api_base\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(backend.__file__).resolve().parents[1],
        env={
            **os.environ,
            "STRIPE_API_KEY": "sk_test_fake",
            "STRIPE_API_BASE": FAKE_STRIPE,
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "api_key, api_base",
    [("sk_test_fake", FAKE_STRIPE), ("sk_live_fake", "https://api.stripe.com")],
)
def test_setting_up_the_sdk(
    api_key: str, api_base: str, monkeypatch: pytest.MonkeyPatch
):
    settings = Settings()
    settings.secrets.stripe_api_key = api_key
    settings.config.stripe_api_base = FAKE_STRIPE
    monkeypatch.setattr(stripe, "api_key", None)
    monkeypatch.setattr(stripe, "api_base", "https://api.stripe.com")

    with patch("backend.data.stripe_client.Settings", return_value=settings):
        set_up_sdk()

    assert (stripe.api_key, stripe.api_base) == (api_key, api_base)


def _n(resource: str, method: str, outcome: str) -> float:
    return (
        REGISTRY.get_sample_value(
            "autogpt_stripe_requests_total",
            {"resource": resource, "method": method, "outcome": outcome},
        )
        or 0.0
    )


class _Fake:
    """Stands in for a stripe resource class; __qualname__ drives the labels."""

    @staticmethod
    async def list_async(*, customer: str):
        return {"customer": customer}

    @staticmethod
    async def create_async(**_):
        raise stripe.RateLimitError("slow down")

    @staticmethod
    async def modify_async(*_a, **_k):
        raise stripe.InvalidRequestError("bad", "param")

    @staticmethod
    async def retrieve_async(*_a, **_k):
        await asyncio.sleep(10)


for _f in (
    _Fake.list_async,
    _Fake.create_async,
    _Fake.modify_async,
    _Fake.retrieve_async,
):
    _f.__qualname__ = f"Subscription.{_f.__name__}"


@pytest.mark.asyncio
async def test_ok_returns_result_and_counts():
    before = _n("Subscription", "list", "ok")
    assert await stripe_call(_Fake.list_async, customer="cus_1") == {
        "customer": "cus_1"
    }
    assert _n("Subscription", "list", "ok") == before + 1


@pytest.mark.asyncio
async def test_rate_limit_is_its_own_outcome_and_reraised_unchanged():
    before = _n("Subscription", "create", "rate_limited")
    with pytest.raises(stripe.RateLimitError):
        await stripe_call(_Fake.create_async, customer="cus_1")
    assert _n("Subscription", "create", "rate_limited") == before + 1


@pytest.mark.asyncio
async def test_other_stripe_errors_keep_their_type():
    """Callers branch on stripe.InvalidRequestError; the wrapper must not mask it."""
    before = _n("Subscription", "modify", "api_error")
    with pytest.raises(stripe.InvalidRequestError):
        await stripe_call(_Fake.modify_async, "sub_1", cancel_at_period_end=True)
    assert _n("Subscription", "modify", "api_error") == before + 1


@pytest.mark.asyncio
async def test_timeout_is_bounded_and_counted():
    before = _n("Subscription", "retrieve", "timeout")
    with pytest.raises(stripe.APIConnectionError) as info:
        await stripe_call_timeout(0.05, _Fake.retrieve_async, "sub_1")
    assert isinstance(info.value, stripe.StripeError)
    assert "exceeded 0.05s" in str(info.value)
    assert info.value.should_retry is False
    assert _n("Subscription", "retrieve", "timeout") == before + 1


@pytest.mark.asyncio
async def test_pagination_preserves_all_items():
    first = stripe.ListObject.construct_from(
        {"data": [{"id": "first"}], "has_more": True}, "test-key"
    )
    second = stripe.ListObject.construct_from(
        {"data": [{"id": "second"}], "has_more": False}, "test-key"
    )
    with patch.object(
        stripe.ListObject, "next_page_async", AsyncMock(return_value=second)
    ) as next_page:
        assert [item.id async for item in stripe_list_items(first)] == [
            "first",
            "second",
        ]
    next_page.assert_awaited_once()


@pytest.mark.asyncio
async def test_incomplete_empty_page_is_not_treated_as_exhaustive_history():
    page = stripe.ListObject.construct_from({"data": [], "has_more": True}, "test-key")
    with pytest.raises(ValueError, match="empty page"):
        _ = [item async for item in stripe_list_items(page)]


@pytest.mark.parametrize(
    "api_key, applied",
    [
        ("sk_test_fake", True),
        ("rk_test_fake", True),
        ("  sk_test_fake\n", True),
        ("", True),
        ("   ", True),
        ("sk_live_fake", False),
        ("rk_live_fake", False),
        ("sk_org_live_fake", False),
        ("  sk_live_fake", False),
        ('"sk_live_fake"', False),
        ("pk_test_fake", False),
        ("something_else", False),
    ],
)
def test_api_base_is_applied_only_with_a_test_key(
    api_key: str, applied: bool, caplog: pytest.LogCaptureFixture
):
    base = "http://scripted_model:4010/stripe"
    with caplog.at_level(logging.ERROR, logger="backend.data.stripe_client"):
        assert api_base_override(base, api_key) == (base if applied else None)
    assert ("STRIPE_API_BASE is ignored" in caplog.text) is not applied


def test_a_blank_api_base_keeps_stripes_own():
    assert api_base_override("", "sk_live_fake") is None


def test_a_stripe_object_becomes_the_plain_dict_stripe_sent():
    sent = {
        "id": "sub_1",
        "object": "subscription",
        "metadata": {},
        "items": {
            "object": "list",
            "data": [{"price": {"object": "price", "unit_amount_decimal": "12.5"}}],
        },
    }
    subscription = stripe.Subscription.construct_from(sent, "sk_test_not_in_the_dict")

    plain = stripe_dict(subscription)

    assert plain == sent
    assert type(plain["items"]) is type(plain["items"]["data"][0]) is dict


@pytest.mark.parametrize("value,expected", [(None, {}), ({"a": 1}, {"a": 1})])
def test_stripe_dict_takes_a_missing_field_or_a_dict(value, expected):
    assert stripe_dict(value) == expected

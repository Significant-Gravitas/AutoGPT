import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from fastapi import HTTPException
from prisma.enums import SubscriptionTier
from redis.cluster import key_slot
from redis.exceptions import RedisClusterException, RedisError

from backend.api.features.onboarding_dump import rate_limit
from backend.monitoring.instrumentation import (
    ONBOARDING_VOICE_REFUSALS,
    RATE_LIMIT_HITS,
)
from backend.util.settings import BehaveAs


@pytest.fixture
def admission(mocker, set_platform_payment):
    mocker.patch.object(rate_limit.settings.config, "behave_as", BehaveAs.CLOUD)
    set_platform_payment(True)
    tier_lookup = mocker.patch.object(
        rate_limit,
        "get_user_subscription_tier",
        new=AsyncMock(return_value=SubscriptionTier.NO_TIER),
    )
    redis = MagicMock()
    redis.eval = AsyncMock(return_value=0)
    connect = mocker.patch.object(
        rate_limit, "get_redis_async", new=AsyncMock(return_value=redis)
    )
    return set_platform_payment, tier_lookup, redis, connect


@pytest.mark.asyncio
async def test_admitted_personalization_uses_one_atomic_budget(admission):
    _, _, redis, _ = admission
    await rate_limit.enforce_personalization_budget("user-1")
    redis.eval.assert_awaited_once()
    args = redis.eval.await_args.args
    assert args[1] == 2
    assert key_slot(args[2].encode()) == key_slot(args[3].encode())
    assert "user-1" not in args[2]
    assert args[4:6] == ("10", "30")


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_after", [1, 3600, 86400])
async def test_quota_rejection_exposes_retry_after(admission, retry_after):
    _, _, redis, _ = admission
    redis.eval.return_value = retry_after
    with pytest.raises(HTTPException) as caught:
        await rate_limit.enforce_personalization_budget("user-1")
    assert caught.value.status_code == 429
    assert caught.value.headers == {"Retry-After": str(retry_after)}


@pytest.mark.asyncio
async def test_active_plan_does_not_use_budget(admission):
    _, tier_lookup, _, connect = admission
    tier_lookup.return_value = SubscriptionTier.PRO
    await rate_limit.enforce_personalization_budget("user-1")
    connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_self_host_does_not_read_tier_or_use_budget(admission, mocker):
    _, tier_lookup, _, connect = admission
    mocker.patch.object(rate_limit.settings.config, "behave_as", BehaveAs.LOCAL)
    await rate_limit.enforce_personalization_budget("user-1")
    tier_lookup.assert_not_awaited()
    connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_disabled_payments_do_not_use_budget(admission):
    set_payment, _, _, connect = admission
    set_payment(False)
    await rate_limit.enforce_personalization_budget("user-1")
    connect.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RedisError("down"), RedisClusterException("down")])
async def test_redis_error_blocks_new_paid_work_with_retry(admission, error):
    _, _, redis, _ = admission
    redis.eval.side_effect = error
    with pytest.raises(HTTPException) as caught:
        await rate_limit.enforce_personalization_budget("user-1")
    assert caught.value.status_code == 503
    assert caught.value.headers == {"Retry-After": "30"}


@pytest.mark.asyncio
async def test_entitlement_error_cannot_bypass_budget(admission):
    _, tier_lookup, _, connect = admission
    tier_lookup.side_effect = RuntimeError("tier unavailable")
    with pytest.raises(HTTPException) as caught:
        await rate_limit.enforce_personalization_budget("user-1")
    assert caught.value.status_code == 503
    connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_redis_timeout_is_bounded(admission, mocker):
    _, _, _, connect = admission

    async def stalled():
        await asyncio.sleep(10)

    connect.side_effect = stalled
    mocker.patch.object(rate_limit, "REDIS_TIMEOUT_SECONDS", 0.01)
    with pytest.raises(HTTPException) as caught:
        await asyncio.wait_for(
            rate_limit.enforce_personalization_budget("user-1"), timeout=1
        )
    assert caught.value.status_code == 503


def test_windows_are_per_user_and_roll_over_independently():
    now = datetime(2026, 10, 6, 12, 30, tzinfo=UTC)
    hour_later = datetime(2026, 10, 6, 13, 30, tzinfo=UTC)
    tomorrow = datetime(2026, 10, 7, 12, 30, tzinfo=UTC)
    first = rate_limit._budget_windows("user-1", now)
    other = rate_limit._budget_windows("user-2", now)
    later = rate_limit._budget_windows("user-1", hour_later)
    next_day = rate_limit._budget_windows("user-1", tomorrow)
    assert first[0] != other[0]
    assert first[1] != other[1]
    assert first[0] != later[0]
    assert first[1] == later[1]
    assert first[1] != next_day[1]
    assert first[2:] == (1800, 41400)


# ---------- the onboarding interview's turns ----------


@pytest.mark.asyncio
async def test_an_interview_turn_uses_its_own_atomic_budget(admission):
    _, _, redis, _ = admission
    await rate_limit.enforce_interview_turn_budget("user-1")
    redis.eval.assert_awaited_once()
    args = redis.eval.await_args.args
    assert key_slot(args[2].encode()) == key_slot(args[3].encode())
    assert "user-1" not in args[2]
    assert args[2].startswith("onboarding:interview:")
    assert args[4:6] == (
        str(rate_limit.INTERVIEW_HOURLY_TURNS),
        str(rate_limit.INTERVIEW_DAILY_TURNS),
    )


def test_interview_turns_never_spend_personalization_attempts():
    now = datetime(2026, 10, 6, 12, 30, tzinfo=UTC)
    personalization = rate_limit._budget_windows("user-1", now)
    interview = rate_limit._budget_windows("user-1", now, "interview")
    assert personalization[:2] != interview[:2]
    assert personalization[0].startswith("onboarding:personalization:")


def test_a_whole_interview_fits_in_an_hour_of_the_budget():
    from backend.copilot.onboarding_interview import INTERVIEW_TURN_CAP

    assert rate_limit.INTERVIEW_HOURLY_TURNS > INTERVIEW_TURN_CAP
    assert rate_limit.INTERVIEW_DAILY_TURNS >= rate_limit.INTERVIEW_HOURLY_TURNS


@pytest.mark.asyncio
async def test_a_spent_interview_budget_is_a_429_with_retry_after(admission):
    _, _, redis, _ = admission
    redis.eval.return_value = 600
    with pytest.raises(HTTPException) as caught:
        await rate_limit.enforce_interview_turn_budget("user-1")
    assert caught.value.status_code == 429
    assert caught.value.headers == {"Retry-After": "600"}


@pytest.mark.asyncio
async def test_an_unreadable_interview_budget_is_a_503(admission):
    _, _, redis, _ = admission
    redis.eval.side_effect = RedisError("down")
    with pytest.raises(HTTPException) as caught:
        await rate_limit.enforce_interview_turn_budget("user-1")
    assert caught.value.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize("tier", list(SubscriptionTier))
async def test_an_interview_uses_its_budget_on_every_tier(admission, tier):
    """One counter for everyone, whatever their plan."""
    _, tier_lookup, redis, _ = admission
    tier_lookup.return_value = tier
    await rate_limit.enforce_interview_turn_budget("user-1")
    redis.eval.assert_awaited_once()
    assert redis.eval.await_args.args[2].startswith("onboarding:interview:")
    tier_lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_paying_person_s_personalization_still_uses_no_budget(admission):
    _, tier_lookup, _, connect = admission
    tier_lookup.return_value = SubscriptionTier.PRO
    await rate_limit.enforce_personalization_budget("user-1")
    connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_self_hosted_interview_is_never_counted(admission, mocker):
    _, tier_lookup, _, connect = admission
    mocker.patch.object(rate_limit.settings.config, "behave_as", BehaveAs.LOCAL)
    await rate_limit.enforce_interview_turn_budget("user-1")
    tier_lookup.assert_not_awaited()
    connect.assert_not_awaited()


# ---------- the onboarding voice interview's account budget ----------


@pytest.fixture
async def voice_counters(admission, mocker):
    """The voice budgets' keys in a Redis of their own."""
    redis = FakeRedis(server=FakeServer(), decode_responses=True)
    mocker.patch.object(
        rate_limit, "get_redis_async", new=AsyncMock(return_value=redis)
    )
    yield redis
    await redis.aclose()


@pytest.fixture
def budget(mocker):
    """Set the account's voice budget for one test."""

    def set_budget(usd: float) -> None:
        mocker.patch.object(
            rate_limit.settings.config, "voice_interview_user_budget_usd", usd
        )

    set_budget(0.50)
    return set_budget


@pytest.mark.asyncio
@pytest.mark.parametrize("tier", list(SubscriptionTier))
async def test_an_account_with_nothing_spent_may_call_on_every_tier(
    voice_counters, budget, admission, tier
):
    _, tier_lookup, _, _ = admission
    tier_lookup.return_value = tier

    await rate_limit.enforce_voice_call_budget("user-1")

    tier_lookup.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("spent", [0.20, 0.39, 0.40])
async def test_a_call_starts_while_at_least_the_minimum_is_left(
    voice_counters, budget, spent
):
    await rate_limit.add_voice_spend(voice_counters, "user-1", spent)

    await rate_limit.enforce_voice_call_budget("user-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spent",
    [0.41, 0.4999, 0.50, 0.75],
    ids=["inside-minimum", "a-hair-under", "at", "past"],
)
async def test_a_call_with_too_little_left_is_refused_with_its_code_and_no_wait(
    voice_counters, budget, spent
):
    await rate_limit.add_voice_spend(voice_counters, "user-1", spent)

    with pytest.raises(HTTPException) as caught:
        await rate_limit.enforce_voice_call_budget("user-1")

    assert caught.value.status_code == 429
    assert caught.value.detail == {
        "code": rate_limit.VOICE_BUDGET_SPENT,
        "message": "You have used your voice time with Otto. Your progress is "
        "saved; you can type instead.",
    }
    assert not caught.value.headers


@pytest.mark.asyncio
async def test_a_budget_smaller_than_the_minimum_admits_a_call_only_while_whole(
    voice_counters, budget
):
    budget(0.05)
    await rate_limit.enforce_voice_call_budget("user-1")

    await rate_limit.add_voice_spend(voice_counters, "user-1", 0.01)

    with pytest.raises(HTTPException) as caught:
        await rate_limit.enforce_voice_call_budget("user-1")
    assert caught.value.status_code == 429


@pytest.mark.asyncio
async def test_a_budget_of_zero_refuses_every_call(voice_counters, budget):
    budget(0.0)

    with pytest.raises(HTTPException) as caught:
        await rate_limit.enforce_voice_call_budget("user-1")

    assert caught.value.status_code == 429


@pytest.mark.asyncio
async def test_another_account_s_spend_is_its_own(voice_counters, budget):
    await rate_limit.add_voice_spend(voice_counters, "user-1", 0.50)

    await rate_limit.enforce_voice_call_budget("user-2")


@pytest.mark.asyncio
async def test_reading_the_voice_budget_counts_nothing(voice_counters, budget):
    for _ in range(3):
        await rate_limit.enforce_voice_call_budget("user-1")

    assert await voice_counters.keys("*") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [RedisError("down"), asyncio.TimeoutError()], ids=["error", "timeout"]
)
async def test_a_voice_spend_that_cannot_be_read_is_a_503(admission, failure):
    _, _, redis, _ = admission
    redis.get = AsyncMock(side_effect=failure)

    with pytest.raises(HTTPException) as caught:
        await rate_limit.enforce_voice_call_budget("user-1")

    assert caught.value.status_code == 503
    assert caught.value.headers == {"Retry-After": "30"}
    assert caught.value.detail == rate_limit._VOICE_INTERVIEW.unavailable


@pytest.mark.asyncio
async def test_a_self_hosted_voice_call_reads_no_budget(admission, mocker, budget):
    _, _, _, connect = admission
    mocker.patch.object(rate_limit.settings.config, "behave_as", BehaveAs.LOCAL)
    budget(0.0)

    await rate_limit.enforce_voice_call_budget("user-1")

    connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_with_payments_off_a_voice_call_reads_no_budget(admission, budget):
    set_payment, _, _, connect = admission
    set_payment(False)
    budget(0.0)

    await rate_limit.enforce_voice_call_budget("user-1")

    connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_adds_to_the_voice_spend_accumulate_on_one_key_with_a_sliding_year(
    voice_counters,
):
    await rate_limit.add_voice_spend(voice_counters, "user-1", 0.125)
    key = rate_limit.voice_spend_key("user-1")
    await voice_counters.expire(key, 60)

    await rate_limit.add_voice_spend(voice_counters, "user-1", 0.25)

    assert await voice_counters.keys("*") == [key]
    assert await rate_limit.voice_spend_usd(voice_counters, "user-1") == 0.375
    assert 364 * 86_400 < await voice_counters.ttl(key) <= 365 * 86_400


def test_the_voice_spend_key_is_hash_tagged_and_names_no_user_id():
    key = rate_limit.voice_spend_key("user-1")

    assert key.startswith("onboarding:voice_spend:{")
    assert key.endswith("}")
    assert "user-1" not in key
    assert key == rate_limit.voice_spend_key("user-1")
    assert key != rate_limit.voice_spend_key("user-2")


@pytest.mark.asyncio
async def test_voice_spend_is_added_wherever_the_budget_does_not_apply(
    voice_counters, mocker
):
    mocker.patch.object(rate_limit.settings.config, "behave_as", BehaveAs.LOCAL)

    await rate_limit.add_voice_spend(voice_counters, "user-1", 0.1)

    assert await rate_limit.voice_spend_usd(voice_counters, "user-1") == 0.1


@pytest.mark.asyncio
async def test_what_is_left_is_the_budget_less_the_spend_and_never_below_zero(
    voice_counters, budget
):
    assert await rate_limit.voice_budget_left(voice_counters, "user-1") == 0.50
    await rate_limit.add_voice_spend(voice_counters, "user-1", 0.40)
    assert await rate_limit.voice_budget_left(voice_counters, "user-1") == 0.10
    await rate_limit.add_voice_spend(voice_counters, "user-1", 0.40)
    assert await rate_limit.voice_budget_left(voice_counters, "user-1") == 0.0


@pytest.mark.asyncio
async def test_what_is_left_is_none_where_the_budget_does_not_apply(
    voice_counters, mocker
):
    mocker.patch.object(rate_limit.settings.config, "behave_as", BehaveAs.LOCAL)

    assert await rate_limit.voice_budget_left(voice_counters, "user-1") is None


def test_voice_calls_never_spend_typed_interview_turns():
    now = datetime(2026, 11, 9, 12, 30, tzinfo=UTC)
    typed = rate_limit._budget_windows("user-1", now, "interview")
    starts = rate_limit._budget_windows("user-1", now, "voice_start")
    assert typed[:2] != starts[:2]
    assert rate_limit.voice_spend_key("user-1") not in typed[:2] + starts[:2]


# ---------- the onboarding voice interview's starts ----------


class _MidHour(datetime):
    """The rate limiter's clock, held halfway through an hour, so counts made
    one after another all land in the same windows."""

    @classmethod
    def now(cls, tz=None):
        return cls(2026, 11, 9, 12, 30, tzinfo=tz or UTC)


@pytest.fixture
def mid_hour(mocker):
    mocker.patch.object(rate_limit, "datetime", _MidHour)


@pytest.mark.asyncio
async def test_starts_count_on_their_own_budget_and_one_past_it_waits(
    voice_counters, mid_hour, mocker
):
    mocker.patch.object(rate_limit.settings.config, "voice_interview_hourly_starts", 3)
    for _ in range(3):
        await rate_limit.enforce_voice_start_budget("user-1")

    with pytest.raises(HTTPException) as caught:
        await rate_limit.enforce_voice_start_budget("user-1")

    assert caught.value.status_code == 429
    assert int(caught.value.headers["Retry-After"]) == 1800
    assert caught.value.detail == rate_limit._VOICE_INTERVIEW.starts_exhausted
    # Starts spend nothing of the account's voice budget.
    assert await voice_counters.keys("onboarding:voice_spend:*") == []
    assert len(await voice_counters.keys("onboarding:voice_start:*")) == 2
    # Another person's starts are their own.
    await rate_limit.enforce_voice_start_budget("user-2")


def _refusals(scope: str, window: str) -> float:
    return ONBOARDING_VOICE_REFUSALS.labels(scope=scope, window=window)._value.get()


@pytest.mark.asyncio
async def test_a_refusal_at_the_voice_budget_is_counted_as_lifetime(
    voice_counters, budget
):
    budget(0.0)
    before = _refusals("voice_interview", "lifetime")
    hits = RATE_LIMIT_HITS.labels(endpoint=rate_limit._VOICE_INTERVIEW.route)
    hits_before = hits._value.get()

    with pytest.raises(HTTPException):
        await rate_limit.enforce_voice_call_budget("user-1")

    assert _refusals("voice_interview", "lifetime") == before + 1
    assert hits._value.get() == hits_before + 1


@pytest.mark.asyncio
async def test_a_voice_start_past_its_hour_is_counted_as_the_hour_s(
    voice_counters, mid_hour, mocker
):
    mocker.patch.object(rate_limit.settings.config, "voice_interview_hourly_starts", 1)
    await rate_limit.enforce_voice_start_budget("user-1")
    before = _refusals("voice_start", "hour")

    with pytest.raises(HTTPException):
        await rate_limit.enforce_voice_start_budget("user-1")

    assert _refusals("voice_start", "hour") == before + 1


@pytest.mark.asyncio
async def test_a_voice_start_past_its_day_is_counted_as_the_day_s(
    voice_counters, mid_hour, mocker
):
    mocker.patch.object(rate_limit.settings.config, "voice_interview_daily_starts", 1)
    await rate_limit.enforce_voice_start_budget("user-1")
    before = _refusals("voice_start", "day")

    with pytest.raises(HTTPException) as caught:
        await rate_limit.enforce_voice_start_budget("user-1")

    assert _refusals("voice_start", "day") == before + 1
    assert int(caught.value.headers["Retry-After"]) > 3600


@pytest.mark.asyncio
async def test_other_budgets_refusals_are_not_counted_as_voice_refusals(admission):
    _, _, redis, _ = admission
    redis.eval.return_value = 600
    before = {
        (scope, window): _refusals(scope, window)
        for scope in ("voice_interview", "voice_start")
        for window in ("hour", "day", "lifetime")
    }

    for enforce in (
        rate_limit.enforce_personalization_budget,
        rate_limit.enforce_interview_turn_budget,
    ):
        with pytest.raises(HTTPException):
            await enforce("user-1")

    assert before == {key: _refusals(*key) for key in before}

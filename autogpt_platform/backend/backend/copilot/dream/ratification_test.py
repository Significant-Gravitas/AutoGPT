"""Ratification pass tests — mock Graphiti driver + Redis at the
boundary, verify each tentative-edge outcome produces the right
Cypher / guarded supersede call and the right counters.

These tests do NOT touch FalkorDB or a live Redis. ratification.py
opens a driver via ``open_driver`` for its own Cypher and calls
``supersede_unless_recalled`` (``graphiti/guarded_writes.py``) for
supersessions; both are patched at the module surface so the dispatch logic
can be exercised in isolation.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.graphiti.guarded_writes import WriteOutcome
from backend.copilot.graphiti.recall_stamp import parse_stamp
from backend.copilot.graphiti.scope import MemoryScope

from . import ratification as ratification_mod
from . import recall_guard
from .ratification import (
    RATIFICATION_GRACE_PERIOD,
    RatificationResult,
    run_ratification_pass,
)
from .ratification_hits import record_memory_hit


def _make_driver(records_for_list: list[dict], records_for_promote=None):
    """Build a MagicMock driver whose execute_query returns the rows we want.

    The ratification module issues two Cypher shapes:
      * the PROMOTE query (SET ratified_at)   → return ``records_for_promote``
      * the LIST query (status='tentative')   → return ``records_for_list``

    We dispatch by inspecting the first arg of execute_query; the promote
    query is checked first because its guard also names 'tentative'.
    """
    driver = MagicMock()
    driver.close = AsyncMock(return_value=None)

    async def fake_execute(query: str, **kwargs):
        if "ratified_at" in query:
            # Promote query — default to one-row response unless caller said otherwise.
            rows = (
                records_for_promote
                if records_for_promote is not None
                else [{"uuid": kwargs.get("uuid")}]
            )
            return (list(rows), None, None)
        if "status = 'tentative'" in query:
            return (list(records_for_list), None, None)
        return ([], None, None)

    driver.execute_query = AsyncMock(side_effect=fake_execute)
    return driver


@pytest.fixture(autouse=True)
def _patch_driver_constructor(mocker):
    """Default to a no-tentative-edges driver; individual tests override."""
    driver = _make_driver(records_for_list=[])
    mocker.patch.object(
        ratification_mod,
        "open_driver",
        MagicMock(return_value=driver),
    )
    return driver


@pytest.fixture
def stub_supersede(mocker):
    """Stub the guarded supersede so we can assert it was (or wasn't) called;
    every edge it is given is superseded unless a test says otherwise."""
    stub = AsyncMock(
        side_effect=lambda driver, uuids, **kw: [WriteOutcome.CHANGED] * len(uuids)
    )
    mocker.patch.object(ratification_mod, "supersede_unless_recalled", stub)
    return stub


@pytest.fixture
def fake_redis(mocker):
    """Stub the Redis client used by the hit-count read path.

    Tests set ``fake_redis.hits[edge_uuid] = N`` to control the count
    a given edge sees. Default is zero.
    """

    class FakeRedis:
        def __init__(self):
            self.hits: dict[str, int] = {}
            self.get_calls: list[str] = []
            self.expire_calls: list[tuple[str, int]] = []

        async def get(self, key: str):
            self.get_calls.append(key)
            # Keys are ``mem:hits:{scope_key}:{edge_uuid}`` — split off the uuid.
            edge_uuid = key.rsplit(":", 1)[-1]
            value = self.hits.get(edge_uuid, 0)
            return str(value).encode() if value else None

        async def set(self, key: str, value, **kwargs):
            return True

        async def incr(self, key: str):
            edge_uuid = key.rsplit(":", 1)[-1]
            self.hits[edge_uuid] = self.hits.get(edge_uuid, 0) + 1
            return self.hits[edge_uuid]

        async def expire(self, key: str, ttl_seconds: int):
            self.expire_calls.append((key, ttl_seconds))
            return True

    redis = FakeRedis()
    mocker.patch(
        "backend.data.redis_client.get_redis_async",
        AsyncMock(return_value=redis),
    )
    return redis


@pytest.mark.asyncio
async def test_tentative_edge_with_hits_is_ratified_to_active(
    mocker, fake_redis, stub_supersede
):
    """Hit count >= 1 → flip to active via the promote Cypher; no demotion."""
    edge = {"uuid": "edge-hot", "created_at": _hours_ago(2)}
    driver = _make_driver(records_for_list=[edge])
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))
    fake_redis.hits["edge-hot"] = 3

    result = await run_ratification_pass("u-ratified")

    assert isinstance(result, RatificationResult)
    assert result.ratified_count == 1
    assert result.superseded_count == 0
    assert result.examined_count == 1
    assert result.error is None
    # Promote query was issued
    promote_calls = [
        call
        for call in driver.execute_query.await_args_list
        if "ratified_at" in call.args[0]
    ]
    assert len(promote_calls) == 1
    # ``now`` is bound from Python because FalkorDB doesn't implement
    # Cypher's no-arg ``datetime()``; assert it's present without
    # pinning the actual timestamp value.
    assert promote_calls[0].kwargs["uuid"] == "edge-hot"
    assert "now" in promote_calls[0].kwargs
    # And demotion was NOT called
    stub_supersede.assert_not_awaited()


@pytest.mark.asyncio
async def test_tentative_edge_without_hits_past_grace_is_superseded_as_unratified(
    mocker, fake_redis, stub_supersede
):
    """Zero hits, edge older than the grace window → superseded with
    reason='unratified' through the guarded write."""
    edge = {
        "uuid": "edge-stale",
        "created_at": _days_ago(RATIFICATION_GRACE_PERIOD.days + 2),
    }
    driver = _make_driver(records_for_list=[edge])
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))

    result = await run_ratification_pass("u-stale")

    assert result.superseded_count == 1
    assert result.ratified_count == 0
    assert result.accounting_complete is True
    stub_supersede.assert_awaited_once()
    call = stub_supersede.await_args
    assert call.args[1] == ["edge-stale"]
    assert call.kwargs["reason"] == "unratified"
    assert call.kwargs["new_status"] == "superseded"
    # Only while it is still an unexpired tentative edge: a forget that
    # landed after the listing is not overwritten.
    assert call.kwargs["expected_status"] == "tentative"
    # Nor once it is labelled as awaiting the user after the listing.
    assert call.kwargs["spare_awaiting_user"] is True


@pytest.mark.asyncio
async def test_sweep_promotion_keeps_a_forget_that_landed_after_the_listing(
    mocker, fake_redis, stub_supersede
):
    """Hits say promote, but the user retracted the edge after the sweep
    listed it: the guarded write matches nothing, so the retraction stays."""
    edge = {"uuid": "edge-forgotten", "created_at": _hours_ago(2)}
    driver = _make_driver(records_for_list=[edge], records_for_promote=[])
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))
    fake_redis.hits["edge-forgotten"] = 2

    result = await run_ratification_pass("u-raced")

    assert result.ratified_count == 0
    [promote] = [
        call
        for call in driver.execute_query.await_args_list
        if "ratified_at" in call.args[0]
    ]
    assert "WHERE e.status = 'tentative' AND e.expired_at IS NULL" in promote.args[0]
    assert "AND e.forgotten_at IS NULL" in promote.args[0]
    stub_supersede.assert_not_awaited()
    # Matching nothing is a known outcome: no error, and the counts stand.
    assert (result.per_edge_errors, result.accounting_complete) == ([], True)


@pytest.mark.asyncio
async def test_a_promotion_whose_outcome_is_unknown_leaves_the_counts_provisional(
    mocker, fake_redis, stub_supersede
):
    """Hits say promote, and the promotion's write raises. It may have
    committed, never arrived, or still land, so the edge is neither counted
    as ratified nor as a failure, and the sweep's counts are provisional."""
    edges = [
        {"uuid": "edge-lost", "created_at": _hours_ago(2)},
        {"uuid": "edge-hot", "created_at": _hours_ago(2)},
    ]
    driver = _make_driver(records_for_list=edges)
    answer = driver.execute_query.side_effect

    async def lose_one_promotion(query: str, **kwargs):
        if "ratified_at" in query and kwargs.get("uuid") == "edge-lost":
            raise TimeoutError("the promotion's reply was lost")
        return await answer(query, **kwargs)

    driver.execute_query.side_effect = lose_one_promotion
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))
    fake_redis.hits.update({"edge-lost": 1, "edge-hot": 1})

    result = await run_ratification_pass("u-lost")

    assert result.ratified_count == 1
    assert result.per_edge_errors == ["edge-lost: promote_outcome_unknown"]
    assert result.accounting_complete is False
    stub_supersede.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome, error, complete",
    [
        (WriteOutcome.UNMATCHED, "supersede_failed", True),
        (WriteOutcome.UNKNOWN, "supersede_outcome_unknown", False),
    ],
    ids=["unmatched", "unknown"],
)
async def test_supersede_failure_is_reported_not_silently_dropped(
    mocker, fake_redis, outcome: WriteOutcome, error: str, complete: bool
):
    """An edge the group-scoped supersede can't match (legacy write without a
    group_id property) must land in per_edge_errors — otherwise it is silently
    re-examined by every future sweep forever. A write that raised may have
    committed, never arrived, or still land, so it is reported as unknown,
    never as superseded or failed, and the sweep's counts are provisional."""
    edge = {
        "uuid": "edge-legacy",
        "created_at": _days_ago(RATIFICATION_GRACE_PERIOD.days + 2),
    }
    driver = _make_driver(records_for_list=[edge])
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))
    mocker.patch.object(
        ratification_mod,
        "supersede_unless_recalled",
        AsyncMock(return_value=[outcome]),
    )

    result = await run_ratification_pass("u-legacy")

    assert (result.superseded_count, result.protected_count) == (0, 0)
    assert result.per_edge_errors == [f"edge-legacy: {error}"]
    assert result.accounting_complete is complete


@pytest.mark.asyncio
async def test_tentative_edge_within_grace_without_hits_is_untouched(
    mocker, fake_redis, stub_supersede
):
    """Zero hits but still inside the grace window → no promote, no demote."""
    edge = {"uuid": "edge-young", "created_at": _hours_ago(6)}
    driver = _make_driver(records_for_list=[edge])
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))

    result = await run_ratification_pass("u-young")

    assert result.ratified_count == 0
    assert result.superseded_count == 0
    assert result.examined_count == 1
    stub_supersede.assert_not_awaited()
    # No promote query was issued either
    promote_calls = [
        call
        for call in driver.execute_query.await_args_list
        if "ratified_at" in call.args[0]
    ]
    assert promote_calls == []


@pytest.mark.asyncio
async def test_expert_ratification_uses_expert_graph_and_scoped_hit_key(
    mocker, fake_redis, stub_supersede
):
    edge = {
        "uuid": "edge-expert",
        "created_at": _days_ago(RATIFICATION_GRACE_PERIOD.days + 2),
    }
    driver = _make_driver(records_for_list=[edge])
    driver_factory = MagicMock(return_value=driver)
    mocker.patch.object(ratification_mod, "open_driver", driver_factory)

    result = await run_ratification_pass("user-1", expert_id="expert-1")

    assert result.superseded_count == 1
    scope = driver_factory.call_args.args[0]
    assert scope == MemoryScope.for_expert("user-1", "expert-1")
    group_id = scope.group_id
    assert group_id.startswith("expert_")
    assert stub_supersede.call_args.kwargs["group_id"] == group_id
    assert fake_redis.get_calls == [f"mem:hits:{group_id}:edge-expert"]


@pytest.mark.asyncio
async def test_a_proposal_recalled_within_the_window_stays_tentative(
    mocker, fake_redis, stub_supersede
):
    """Its hit count was lost (no hits in Redis), but the user recalled it
    within the protection window: the guarded write spares it, the sweep
    counts it as protected, and it is neither superseded nor an error."""
    edge = {
        "uuid": "edge-recalled",
        "created_at": _days_ago(RATIFICATION_GRACE_PERIOD.days + 2),
    }
    driver = _make_driver(records_for_list=[edge])
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))
    stub_supersede.side_effect = None
    stub_supersede.return_value = [WriteOutcome.SPARED]

    result = await run_ratification_pass("u-recalled")

    assert (result.superseded_count, result.protected_count) == (0, 1)
    assert result.per_edge_errors == []
    assert result.accounting_complete is True


@pytest.mark.asyncio
async def test_the_supersession_carries_the_guard_with_no_override(
    mocker, fake_redis, stub_supersede
):
    """The window starts ``Config.dream_demotion_protect_days`` before the
    sweep ran, and 'unratified' overrides nothing."""
    edge = {
        "uuid": "edge-stale",
        "created_at": _days_ago(RATIFICATION_GRACE_PERIOD.days + 2),
    }
    driver = _make_driver(records_for_list=[edge])
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))
    before = datetime.now(timezone.utc)

    await run_ratification_pass("u-guarded")

    after = datetime.now(timezone.utc)
    protection = stub_supersede.await_args.kwargs["protection"]
    assert (protection.override, protection.cited) == (False, None)
    start = parse_stamp(protection.recalled_since)
    assert start is not None
    assert before - timedelta(days=30) <= start <= after - timedelta(days=30)


@pytest.mark.asyncio
async def test_a_zero_window_supersedes_with_no_protection(
    mocker, fake_redis, stub_supersede
):
    mocker.patch.object(
        recall_guard,
        "Settings",
        return_value=SimpleNamespace(
            config=SimpleNamespace(dream_demotion_protect_days=0)
        ),
    )
    edge = {
        "uuid": "edge-stale",
        "created_at": _days_ago(RATIFICATION_GRACE_PERIOD.days + 2),
    }
    driver = _make_driver(records_for_list=[edge])
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))

    await run_ratification_pass("u-no-window")

    assert stub_supersede.await_args.kwargs["protection"].recalled_since is None


def test_grace_period_is_thirty_days_per_spec():
    """Spec §5: tentative edges get 30 days to earn a hit before they
    are superseded. Pin the constant so a shorter window (which would
    silently drop correct memories for low-cadence users) can't sneak
    back in."""
    assert RATIFICATION_GRACE_PERIOD == timedelta(days=30)


@pytest.mark.asyncio
async def test_unhit_edge_just_inside_grace_window_is_untouched(
    mocker, fake_redis, stub_supersede
):
    """Boundary: zero hits with one hour of grace left → still a no-op.
    Derived from RATIFICATION_GRACE_PERIOD so the boundary moves with
    the constant rather than re-encoding a day count."""
    created_at = datetime.now(timezone.utc) - (
        RATIFICATION_GRACE_PERIOD - timedelta(hours=1)
    )
    edge = {"uuid": "edge-near-boundary", "created_at": created_at}
    driver = _make_driver(records_for_list=[edge])
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))

    result = await run_ratification_pass("u-near-boundary")

    assert result.ratified_count == 0
    assert result.superseded_count == 0
    assert result.examined_count == 1
    stub_supersede.assert_not_awaited()


@pytest.mark.asyncio
async def test_already_active_edges_are_not_in_scope_of_the_listing_query(
    mocker, fake_redis, stub_supersede
):
    """The list query filters ``status='tentative'`` so active edges are
    invisible to the pass — no examined, no ratified, no superseded."""
    # The default fixture returns zero tentative edges. An already-active
    # edge would not show up in the list query; we model that by leaving
    # the list empty here.
    driver = _make_driver(records_for_list=[])
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))

    result = await run_ratification_pass("u-only-active")

    assert result.examined_count == 0
    assert result.ratified_count == 0
    assert result.superseded_count == 0
    stub_supersede.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_user_with_no_tentative_edges_returns_zero_counts_no_error(
    fake_redis, stub_supersede
):
    """User with no tentative edges → counts all zero, no error, completed_at set."""
    result = await run_ratification_pass("u-empty")

    assert result.error is None
    assert result.examined_count == 0
    assert result.ratified_count == 0
    assert result.superseded_count == 0
    assert result.completed_at is not None
    stub_supersede.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("expert_id", [None, "expert-poison"])
async def test_per_edge_failure_does_not_kill_the_rest_of_the_pass(
    mocker, fake_redis, stub_supersede, expert_id
):
    """A poison-pill edge raises mid-pass; the others still get processed,
    and the failure is captured in ``per_edge_errors`` rather than raised."""
    edges = [
        {"uuid": "edge-good-hot", "created_at": _hours_ago(2)},
        {"uuid": "edge-poison", "created_at": _hours_ago(2)},
        {
            "uuid": "edge-good-stale",
            "created_at": _days_ago(RATIFICATION_GRACE_PERIOD.days + 2),
        },
    ]
    driver = _make_driver(records_for_list=edges)
    mocker.patch.object(ratification_mod, "open_driver", MagicMock(return_value=driver))
    fake_redis.hits["edge-good-hot"] = 5
    # edge-poison: any hit-count read for this edge raises so the
    # per-edge try/except can catch it without breaking the others.
    original_get_hit_count = ratification_mod._get_hit_count

    async def hit_count_with_poison(scope: MemoryScope, edge_uuid: str) -> int:
        if edge_uuid == "edge-poison":
            raise RuntimeError("simulated redis explosion")
        return await original_get_hit_count(scope, edge_uuid)

    mocker.patch.object(
        ratification_mod, "_get_hit_count", side_effect=hit_count_with_poison
    )

    result = await run_ratification_pass("u-mixed", expert_id=expert_id)

    assert result.examined_count == 3
    # The hot edge got ratified, the stale edge got superseded, the
    # poison edge contributed to per_edge_errors.
    assert result.ratified_count == 1
    assert result.superseded_count == 1
    assert len(result.per_edge_errors) == 1
    assert "edge-poison" in result.per_edge_errors[0]
    # The poison edge failed before any write (its hit count could not be
    # read): a known outcome, so the counts stand.
    assert result.accounting_complete is True
    scope = MemoryScope.build("u-mixed", expert_id)
    assert fake_redis.get_calls == [
        scope.redis_key("hits", edge_uuid="edge-good-hot"),
        scope.redis_key("hits", edge_uuid="edge-good-stale"),
    ]


# ---------------------------------------------------------------------------
# record_memory_hit — Redis hit tracker (ratification_hits.py)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hit_refreshes_ttl_to_full_grace_period(fake_redis):
    """Every hit — not just the first — must reset the counter's TTL to
    the full grace period. Without the EXPIRE after INCR, the TTL set
    by the initial SET NX EX runs out mid-window and the nightly sweep
    falsely reads zero hits for an edge that was being used."""
    grace_seconds = int(RATIFICATION_GRACE_PERIOD.total_seconds())
    scope = MemoryScope.for_user("u-ttl")

    await record_memory_hit(scope, "edge-busy")
    await record_memory_hit(scope, "edge-busy")
    await record_memory_hit(scope, "edge-busy")

    key = scope.redis_key("hits", edge_uuid="edge-busy")
    assert fake_redis.expire_calls == [(key, grace_seconds)] * 3
    assert fake_redis.hits["edge-busy"] == 3


@pytest.mark.asyncio
async def test_record_memory_hit_swallows_ttl_refresh_failure(fake_redis):
    """A failing EXPIRE must not propagate to the chat path — the hit
    itself was still counted, and the next call site refreshes the TTL."""

    async def exploding_expire(key: str, ttl_seconds: int):
        raise RuntimeError("simulated redis explosion")

    fake_redis.expire = exploding_expire

    await record_memory_hit(MemoryScope.for_user("u-ttl"), "edge-busy")

    assert fake_redis.hits["edge-busy"] == 1


# ---------------------------------------------------------------------------
# try_ratify_on_hit — sync hit-hook fired from warm-context retrieval
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_try_ratify_on_hit_empty_edge_list_returns_zero_without_redis_or_cypher(
    mocker,
):
    """No edges retrieved → no Redis hit recording, no driver opened."""
    record_spy = mocker.patch.object(
        ratification_mod, "record_memory_hit", new=AsyncMock()
    )
    driver_spy = mocker.patch.object(ratification_mod, "open_driver")

    promoted = await ratification_mod.try_ratify_on_hit(MemoryScope.for_user("u1"), [])

    assert (promoted.promoted_count, promoted.accounting_complete) == (0, True)
    record_spy.assert_not_called()
    driver_spy.assert_not_called()


@pytest.mark.asyncio
async def test_try_ratify_on_hit_records_hits_for_every_retrieved_edge(mocker):
    """Hit counters get bumped for ALL retrieved uuids — the Cypher
    filter (status='tentative') decides which ones flip; the counter
    is a separate signal the nightly sweep also reads."""
    record_spy = AsyncMock()
    mocker.patch.object(ratification_mod, "record_memory_hit", new=record_spy)
    # Driver returns no promotions (everything already-active).
    driver = _make_driver(records_for_list=[], records_for_promote=[])
    mocker.patch.object(ratification_mod, "open_driver", return_value=driver)

    await ratification_mod.try_ratify_on_hit(
        MemoryScope.for_user("u1"), ["edge-a", "edge-b", "edge-c"]
    )

    assert record_spy.await_count == 3
    called_uuids = [c.args[1] for c in record_spy.await_args_list]
    assert called_uuids == ["edge-a", "edge-b", "edge-c"]


@pytest.mark.asyncio
async def test_try_ratify_on_hit_returns_count_of_actually_promoted_edges(mocker):
    """Cypher's WHERE clause filters to status='tentative' only — the
    returned count is the number that actually flipped, not the
    number we attempted."""
    mocker.patch.object(ratification_mod, "record_memory_hit", new=AsyncMock())

    promote_results = iter(
        [
            # First uuid promotes (was tentative)
            [{"uuid": "edge-1"}],
            # Second uuid: already active, Cypher WHERE filters → no row
            [],
            # Third uuid promotes
            [{"uuid": "edge-3"}],
        ]
    )

    driver = MagicMock()
    driver.close = AsyncMock(return_value=None)

    async def fake_execute(query: str, **kwargs):
        if "recall_count" in query:
            return ([{"stamped": 3}], None, None)
        return (list(next(promote_results)), None, None)

    driver.execute_query = AsyncMock(side_effect=fake_execute)
    mocker.patch.object(ratification_mod, "open_driver", return_value=driver)

    promoted = await ratification_mod.try_ratify_on_hit(
        MemoryScope.for_user("u1"), ["edge-1", "edge-2", "edge-3"]
    )

    assert (promoted.promoted_count, promoted.accounting_complete) == (2, True)


@pytest.mark.asyncio
async def test_try_ratify_on_hit_swallows_per_edge_cypher_failures(mocker):
    """One bad Cypher call mustn't poison the rest of the retrieved
    edges — log + continue. Its promotion may have committed, never arrived,
    or still land, so the count is provisional."""
    mocker.patch.object(ratification_mod, "record_memory_hit", new=AsyncMock())

    calls = {"n": 0}

    async def fake_execute(query: str, **kwargs):
        calls["n"] += 1
        if kwargs.get("uuid") == "edge-poison":
            raise RuntimeError("simulated cypher explosion")
        return ([{"uuid": kwargs.get("uuid")}], None, None)

    driver = MagicMock()
    driver.close = AsyncMock(return_value=None)
    driver.execute_query = AsyncMock(side_effect=fake_execute)
    mocker.patch.object(ratification_mod, "open_driver", return_value=driver)

    promoted = await ratification_mod.try_ratify_on_hit(
        MemoryScope.for_user("u1"), ["edge-a", "edge-poison", "edge-c"]
    )

    # The poison edge errored; the others promoted.
    assert (promoted.promoted_count, promoted.accounting_complete) == (2, False)
    # One batched recall stamp, then all three promotions attempted; one raised.
    assert calls["n"] == 4


@pytest.mark.asyncio
async def test_try_ratify_on_hit_stays_in_the_given_scope(mocker):
    """The hit counter and the promotion driver both use the scope the
    caller built, so an expert's retrieval never touches the account's
    counters or graph."""
    record_spy = AsyncMock()
    mocker.patch.object(ratification_mod, "record_memory_hit", new=record_spy)
    driver = _make_driver(records_for_list=[], records_for_promote=[])
    open_driver = mocker.patch.object(
        ratification_mod, "open_driver", return_value=driver
    )
    scope = MemoryScope.for_expert("u1", "expert-1")

    await ratification_mod.try_ratify_on_hit(scope, ["edge-a"])

    record_spy.assert_awaited_once_with(scope, "edge-a")
    open_driver.assert_called_once_with(scope)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hours_ago(n: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(hours=n)


def _days_ago(n: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=n)


@pytest.mark.asyncio
async def test_only_a_restatement_promotes_a_fact_awaiting_the_user() -> None:
    """A fact taken from the assistant's own replies is ratified by the user
    stating it, never by a recall (``try_ratify_on_hit`` and the sweep)."""
    driver = MagicMock()
    driver.execute_query = AsyncMock(return_value=([], None, None))

    await ratification_mod._promote_if_tentative(driver, "e1")
    await ratification_mod._promote_if_tentative(driver, "e1", restated=True)

    recalled, restated = (c.args[0] for c in driver.execute_query.await_args_list)
    awaiting = "NOT coalesce(e.derived_from = 'finding', false)"
    assert awaiting in recalled
    assert awaiting not in restated
    assert restated == recalled.replace(f" AND {awaiting}", "")


@pytest.mark.asyncio
async def test_the_sweep_lists_no_fact_awaiting_the_user(
    _patch_driver_constructor, fake_redis
) -> None:
    """So it neither promotes nor retires one, however old and unrecalled."""
    await run_ratification_pass("u-findings")

    [listing] = [
        c.args[0] for c in _patch_driver_constructor.execute_query.await_args_list
    ]
    assert "NOT coalesce(e.derived_from = 'finding', false)" in listing

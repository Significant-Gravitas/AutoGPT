"""Background work on a memory scope, a maintenance pass or a phase of a dream
pass, starts only where the organization rollout lets work its owner set up
run without them, and while their access to the scope's organization stands
(`memory_scope_access`). It then runs under an access guard, holding no
lock."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from prometheus_client import REGISTRY

from backend.data.db_accessors import LiveResourceAccessGuard

from . import scope_resolution
from .scope import MemoryScope

_SCOPE = MemoryScope.build("owner-1", None, "org-1")


def _refused(reason: str) -> float:
    return (
        REGISTRY.get_sample_value(
            "autogpt_background_starts_refused_total",
            {"start": "memory", "reason": reason},
        )
        or 0.0
    )


@pytest.fixture
def scope_db(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The owner owns the scope, the rollout lets the work start, and the
    access read says yes, unless a test says otherwise."""
    db = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    monkeypatch.setattr(scope_resolution, "credit_db", lambda: db)
    monkeypatch.setattr(
        scope_resolution, "owns_memory_scope", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        scope_resolution, "background_start_refusal", AsyncMock(return_value=None)
    )
    return db


async def test_work_on_a_scope_runs_under_a_guard_of_its_owners_access(scope_db):
    async with scope_resolution.memory_scope_access(_SCOPE) as allowed:
        assert isinstance(allowed, LiveResourceAccessGuard)

    scope_db.has_live_resource_access.assert_awaited_once_with(
        "owner-1", "org-1", None, "create"
    )


async def test_work_the_rollout_refuses_never_starts_and_is_counted(
    scope_db, monkeypatch: pytest.MonkeyPatch
):
    refusal = AsyncMock(return_value="off")
    monkeypatch.setattr(scope_resolution, "background_start_refusal", refusal)
    before = _refused("off")

    async with scope_resolution.memory_scope_access(_SCOPE) as allowed:
        assert allowed is None

    refusal.assert_awaited_once_with("owner-1", "org-1", None)
    assert _refused("off") - before == 1
    scope_db.has_live_resource_access.assert_not_awaited()


async def test_work_whose_owner_lost_access_never_starts(scope_db):
    scope_db.has_live_resource_access.return_value = False

    async with scope_resolution.memory_scope_access(_SCOPE) as allowed:
        assert allowed is None


async def test_work_on_a_scope_its_owner_no_longer_owns_never_starts(
    scope_db, monkeypatch: pytest.MonkeyPatch
):
    refusal = AsyncMock(return_value=None)
    monkeypatch.setattr(scope_resolution, "background_start_refusal", refusal)
    monkeypatch.setattr(
        scope_resolution, "owns_memory_scope", AsyncMock(return_value=False)
    )

    async with scope_resolution.memory_scope_access(_SCOPE) as allowed:
        assert allowed is None

    refusal.assert_not_awaited()
    scope_db.has_live_resource_access.assert_not_awaited()

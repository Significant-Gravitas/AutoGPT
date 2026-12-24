"""Background work on a memory scope, a maintenance pass or a phase of a dream
pass, runs while its owner's access to the scope's organization stands
(`memory_scope_access`), under an access guard, holding no lock. Only work
starting in a saved organization's scope asks the organization rollout too."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from prometheus_client import REGISTRY

from backend.data.db_accessors import LiveResourceAccessGuard

from . import scope_resolution
from .scope import MemoryScope

_SCOPE = MemoryScope.build("owner-1", None, "org-1")
_PERSONAL = MemoryScope.build("owner-1")
_REASONS = ("off", "flag_unanswered", "flag_unconfigured", "unreadable")


def _refused(reason: str) -> float:
    return (
        REGISTRY.get_sample_value(
            "autogpt_background_starts_refused_total",
            {"start": "memory", "reason": reason},
        )
        or 0.0
    )


def _refusals() -> dict[str, float]:
    return {reason: _refused(reason) for reason in _REASONS}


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
    async with scope_resolution.memory_scope_access(_SCOPE, starting=True) as allowed:
        assert isinstance(allowed, LiveResourceAccessGuard)
        # The guard checks the same access the start did.
        await allowed.validate()

    assert [
        call.args for call in scope_db.has_live_resource_access.await_args_list
    ] == [("owner-1", "org-1", None, "create")] * 2


async def test_work_the_rollout_refuses_never_starts_and_is_counted(
    scope_db, monkeypatch: pytest.MonkeyPatch
):
    refusal = AsyncMock(return_value="off")
    monkeypatch.setattr(scope_resolution, "background_start_refusal", refusal)
    before = _refused("off")

    async with scope_resolution.memory_scope_access(_SCOPE, starting=True) as allowed:
        assert allowed is None

    refusal.assert_awaited_once_with("owner-1", "org-1", None)
    assert _refused("off") - before == 1
    scope_db.has_live_resource_access.assert_not_awaited()


async def test_a_rollout_that_cannot_be_read_skips_the_start_and_is_counted(
    scope_db, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """Nothing has been spent yet, so the scope waits for its next night.
    Logged as an error, which Sentry files, so a rollout that stays
    unreadable, skipping the scope every night, is seen."""
    monkeypatch.setattr(
        scope_resolution,
        "background_start_refusal",
        AsyncMock(side_effect=RuntimeError("the flag could not be read")),
    )
    before = _refused("unreadable")

    with caplog.at_level("ERROR", logger=scope_resolution.logger.name):
        async with scope_resolution.memory_scope_access(
            _SCOPE, starting=True
        ) as allowed:
            assert allowed is None

    assert _refused("unreadable") - before == 1
    scope_db.has_live_resource_access.assert_not_awaited()
    assert [
        record.getMessage() for record in caplog.records if record.levelname == "ERROR"
    ] == [
        "Memory work for ...owner-1 in org-1 skipped tonight: could not read "
        "whether its owner may start work there"
    ]


@pytest.mark.parametrize("rollout", ["off", "flag_unanswered", "unreadable"])
async def test_a_phase_of_a_running_pass_never_asks_the_rollout(
    scope_db, monkeypatch: pytest.MonkeyPatch, rollout: str
):
    """A dream pass passed the rollout when its batch was submitted and paid
    for: its phases carry on, whatever the rollout says since."""
    refusal = (
        AsyncMock(side_effect=RuntimeError("the flag could not be read"))
        if rollout == "unreadable"
        else AsyncMock(return_value=rollout)
    )
    monkeypatch.setattr(scope_resolution, "background_start_refusal", refusal)
    before = _refusals()

    async with scope_resolution.memory_scope_access(_SCOPE, starting=False) as allowed:
        assert isinstance(allowed, LiveResourceAccessGuard)

    refusal.assert_not_awaited()
    assert _refusals() == before
    scope_db.has_live_resource_access.assert_awaited_once_with(
        "owner-1", "org-1", None, "create"
    )


async def test_a_personal_scope_never_asks_the_rollout(
    scope_db, monkeypatch: pytest.MonkeyPatch
):
    """An account that converted its personal org into a team org keeps its
    personal memory in its pinned personal memory organization, no longer its
    personal org: its own maintenance starts whatever the rollout says."""
    refusal = AsyncMock(return_value="off")
    monkeypatch.setattr(scope_resolution, "background_start_refusal", refusal)
    monkeypatch.setattr(
        scope_resolution,
        "memory_organization_id",
        AsyncMock(return_value="pinned-personal-org"),
    )

    async with scope_resolution.memory_scope_access(
        _PERSONAL, starting=True
    ) as allowed:
        assert isinstance(allowed, LiveResourceAccessGuard)

    refusal.assert_not_awaited()
    scope_db.has_live_resource_access.assert_awaited_once_with(
        "owner-1", "pinned-personal-org", None, "create"
    )


@pytest.mark.parametrize("starting", [True, False])
async def test_work_whose_owner_lost_access_never_starts(scope_db, starting: bool):
    """Lost access ends the work without counting a rollout refusal."""
    scope_db.has_live_resource_access.return_value = False
    before = _refusals()

    async with scope_resolution.memory_scope_access(
        _SCOPE, starting=starting
    ) as allowed:
        assert allowed is None

    assert _refusals() == before


async def test_work_on_a_scope_its_owner_no_longer_owns_never_starts(
    scope_db, monkeypatch: pytest.MonkeyPatch
):
    refusal = AsyncMock(return_value=None)
    monkeypatch.setattr(scope_resolution, "background_start_refusal", refusal)
    monkeypatch.setattr(
        scope_resolution, "owns_memory_scope", AsyncMock(return_value=False)
    )

    async with scope_resolution.memory_scope_access(_SCOPE, starting=True) as allowed:
        assert allowed is None

    refusal.assert_not_awaited()
    scope_db.has_live_resource_access.assert_not_awaited()

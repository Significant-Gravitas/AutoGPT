"""Fixtures shared by every copilot test."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.credit_billing import CreditBilledTurn
from backend.copilot.credit_turn_holds import LedgerHolds
from backend.copilot.turn_pause import TurnPause


@pytest.fixture(autouse=True)
def _no_bans(mocker):
    """No owner is banned or closed unless a test says so. Without this the
    lookup goes to a DatabaseManager these tests don't run, and waits out its
    retries."""
    for module in (
        "backend.copilot.turn_queue",
        "backend.copilot.briefing.generate",
    ):
        mocker.patch(
            f"{module}.is_user_refused", new=mocker.AsyncMock(return_value=False)
        )
    mocker.patch(
        "backend.copilot.executor.processor.account_refusal",
        new=mocker.AsyncMock(return_value=None),
    )


@pytest.fixture(autouse=True)
def _tasks_off(mocker):
    """Tasks are off in every turn unless a test says so. Without this each
    turn asks for the user's stored test arm through a DatabaseManager these
    tests don't run, and waits out the read's time limit. The switch itself is
    tested in ``tasks/gating_test.py``."""
    for module in (
        "backend.copilot.sdk.service",
        "backend.copilot.baseline.service",
        "backend.copilot.tools.handoff_to_expert",
        "backend.copilot.tasks.keeper",
        "backend.copilot.tasks.wake_line",
        "backend.copilot.tasks.context",
        "backend.copilot.tools.offer_next_step",
        "backend.copilot.tools.list_team_tasks",
    ):
        mocker.patch(
            f"{module}.tasks_enabled", new=mocker.AsyncMock(return_value=False)
        )


@pytest.fixture(autouse=True)
def _no_teams_experts(mocker):
    """No expert is a team's, for the same reason: whose it is would be asked of
    a DatabaseManager these tests don't run. A team's experts are tested on a
    real one, in ``api/request_path/team_expert_connections_test.py``."""
    mocker.patch(
        "backend.integrations.expert_connections._is_teams",
        new=mocker.AsyncMock(return_value=False),
    )


@pytest.fixture(autouse=True)
def _no_ended_org_plans(mocker):
    """No organization's plan has ended unless a test says so, for the same
    reason: the lookup would wait on a DatabaseManager these tests don't run."""
    mocker.patch(
        "backend.copilot.turn_queue.org_plan_has_ended",
        new=mocker.AsyncMock(return_value=False),
    )


@pytest.fixture(autouse=True)
def _no_company_text(mocker):
    """No company says anything about itself unless a test says so, for the same
    reason: a first message with an organization would ask a DatabaseManager
    these tests don't run. The real read is in
    ``api/request_path/company_context_test.py``."""
    mocker.patch(
        "backend.copilot.company_context._read_profile",
        new=mocker.AsyncMock(return_value=None),
    )


@pytest.fixture(autouse=True)
def _no_shadow_judges(mocker):
    """No judge runs beside the action gate's shadow unless a test says so:
    they call real models in the background, past the test's end. Tests of
    them patch ``shadow_arms.rates`` back themselves."""
    mocker.patch("backend.copilot.gate.shadow_arms.rates", return_value={})


@pytest.fixture(autouse=True)
def _no_cli_prelaunch(mocker):
    """No turn spawns a real CLI ahead of its query unless a test says so: a
    mocked ``ClaudeSDKClient`` would take the process and never stop it.
    Tests of the prelaunch patch ``service.CLIPrelaunch`` back themselves."""
    mocker.patch("backend.copilot.sdk.service.CLIPrelaunch", _NoCLIPrelaunch)


class _NoCLIPrelaunch:
    @staticmethod
    async def start(options, log_prefix):
        return None


@pytest.fixture
def live_workspace_access(mocker) -> MagicMock:
    """A turn ``CoPilotProcessor`` runs starts after a check of its user's
    access to its chat's workspace (``credit_db``) and streams under checks
    of that access (``_guard_stream_with_live_access``). Both are granted
    here, the stream passed through as it comes, for suites that drive the
    processor to test something else; without this they reach the tenancy
    tables, or a DatabaseManager these tests don't run. A stopped reply isn't
    marked in the chat store either. Returns the store that answers the check."""
    store = MagicMock()
    store.has_live_resource_access = AsyncMock(return_value=True)
    mocker.patch("backend.copilot.executor.processor.credit_db", return_value=store)
    mocker.patch(
        "backend.copilot.executor.processor._guard_stream_with_live_access",
        _unguarded_stream,
    )
    mocker.patch(
        "backend.copilot.executor.stopped_reply.extend_saved_session", AsyncMock()
    )
    return store


async def _unguarded_stream(stream, *_scope, on_event=None):
    try:
        async for event in stream:
            if on_event is not None:
                on_event(event)
            yield event
    finally:
        await stream.aclose()


class OwnHolds:
    """``LedgerHolds`` for suites that bill turns but test something else:
    each turn alone on its ledger, holding nothing on Redis."""

    made: list["OwnHolds"] = []

    def __init__(self, ledger_id: str, lifetime_seconds: int) -> None:
        self.ledger_id = ledger_id
        self.held = 0
        self.taken: list[int] = []
        self.lowered: list[int] = []
        self.released = 0
        OwnHolds.made.append(self)

    async def hold(
        self, turn_id: str, *, read_balance, credits: int, at_least: int = 1
    ) -> int:
        added = min(await read_balance() - self.held, credits)
        if added < at_least:
            return 0
        self.held += added
        self.taken.append(added)
        return added

    async def lower(self, turn_id: str, credits: int) -> None:
        self.held = credits
        self.lowered.append(credits)

    async def release(self, turn_id: str) -> None:
        self.released += 1


@pytest.fixture
def own_ledger_holds(mocker) -> type[OwnHolds]:
    """Credit-billed turns that hold nothing on the shared Redis, so a run
    that ends one without releasing it can't block a later run for 6 h."""
    OwnHolds.made.clear()
    mocker.patch("backend.copilot.credit_billing.LedgerHolds", OwnHolds)
    return OwnHolds


class _LedgerWithRoom(LedgerHolds):
    """A ledger with a fixed number of credits left to hold, off Redis."""

    def __init__(self, room: int) -> None:
        super().__init__("test-ledger", lifetime_seconds=60)
        self.room = room

    async def hold(
        self, turn_id: str, *, read_balance, credits: int, at_least: int = 1
    ) -> int:
        added = min(self.room, credits)
        if added < at_least:
            return 0
        self.room -= added
        return added

    async def lower(self, turn_id: str, credits: int) -> None:
        pass

    async def release(self, turn_id: str) -> None:
        pass


@pytest.fixture
def growing_turn() -> CreditBilledTurn:
    """A credit-billed turn holding $1 of the $5 it may hold, on a ledger with
    $1 more free."""
    return CreditBilledTurn(
        user_id="u-1",
        session_id="s1",
        cap_credits=500,
        refusal=TurnPause(reason="daily", started=False),
        holds=_LedgerWithRoom(room=100),
        turn_id="turn-1",
        held_credits=100,
    )

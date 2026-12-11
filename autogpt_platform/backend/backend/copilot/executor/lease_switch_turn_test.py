"""An Otto turn, taken by the copilot executor on a database manager replica
in Kubernetes that has no pod address to route leases by.

Every turn starts under a lease on its chat's workspace. With every lease
held, that replica refuses it, so no turn would start for any account. With
leases off, or held for team orgs only, a turn in a personal account runs: the
lease is only the check of its user's access. Held for team orgs only, a turn
in a team org is refused like any other whose lease is held. The lease is
taken and checked for real, against the membership tables; the model, the
stream the browser reads and the allowance are stood in for.
"""

import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from backend.api.features.orgs.db import create_org, get_user_default_team
from backend.copilot.executor.processor import CoPilotProcessor
from backend.copilot.executor.utils import CoPilotExecutionEntry, CoPilotLogMetadata
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.response_model import StreamTextDelta
from backend.data import db_manager
from backend.data.db import prisma
from backend.data.lease_holder import LeaseRoutingUnavailable
from backend.data.lease_mode import is_unheld
from backend.util.settings import LiveLeaseMode

_PROC = "backend.copilot.executor.processor"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures(
        "server", "own_ledger_holds", "kubernetes_replica_without_address"
    ),
]


@pytest.fixture(autouse=True)
def no_trial_attribution(mocker) -> None:
    store = MagicMock()
    store.get_usage_activation_state = AsyncMock(
        side_effect=lambda user_id: SimpleNamespace(
            user_id=user_id, generation=None, trial_id=None, ready=True
        )
    )
    mocker.patch(
        "backend.copilot.usage_activation.pro_activation_db", return_value=store
    )


@pytest.mark.parametrize("mode", [LiveLeaseMode.OFF, LiveLeaseMode.TEAM_ORGS])
async def test_an_otto_turn_in_a_personal_account_runs(
    set_live_leases, mocker, mode
) -> None:
    set_live_leases(mode)
    lease = mocker.spy(db_manager, "acquire_live_resource_lease")
    turn = await _Turn.in_personal_org()

    await turn.run()

    assert turn.engine.call_count == 1
    assert turn.answered == ["Hello from Otto."]
    turn.complete.assert_awaited_once()
    assert turn.complete.await_args.kwargs.get("error_message") is None
    # Its workspace lease was the access check, holding nothing.
    assert is_unheld(lease.spy_return)


@pytest.mark.parametrize(
    ("mode", "in_team_org"),
    [(LiveLeaseMode.ALL, False), (LiveLeaseMode.TEAM_ORGS, True)],
    ids=["every-lease-held", "team-org-turn"],
)
async def test_a_turn_whose_workspace_lease_is_held_never_starts(
    set_live_leases, mode, in_team_org: bool
) -> None:
    """With every lease held, or in a team org under team_orgs, the turn's
    workspace lease is held, which this replica refuses."""
    set_live_leases(mode)
    turn = await (_Turn.in_team_org() if in_team_org else _Turn.in_personal_org())

    with pytest.raises(LeaseRoutingUnavailable):
        await turn.run()

    turn.engine.assert_not_called()
    turn.complete.assert_awaited_once()
    assert turn.complete.await_args.kwargs.get("error_message")


class _Turn:
    """A turn in a user's workspace, run by ``_execute_async``."""

    def __init__(self, session: ChatSession) -> None:
        self.session = session
        self.answered: list[str] = []
        self.complete = AsyncMock()
        self.engine = MagicMock(side_effect=lambda **_kwargs: _answer())

    @classmethod
    async def in_personal_org(cls) -> "_Turn":
        user_id = await cls._new_user()
        org_id, team_id = await get_user_default_team(user_id)
        return cls._in(user_id, org_id, team_id)

    @classmethod
    async def in_team_org(cls) -> "_Turn":
        """In the default team of a team org its user owns."""
        user_id = await cls._new_user()
        org = await create_org("Lease turn", f"lease-turn-{uuid4()}", user_id)
        team = await prisma.team.find_first(where={"orgId": org.id, "isDefault": True})
        assert team is not None
        return cls._in(user_id, org.id, team.id)

    @staticmethod
    async def _new_user() -> str:
        user_id = f"lease-switch-turn-{uuid4()}"
        await prisma.user.create(
            data={"id": user_id, "email": f"{user_id}@example.com"}
        )
        return user_id

    @classmethod
    def _in(cls, user_id: str, org_id: str | None, team_id: str | None) -> "_Turn":
        session = ChatSession.new(
            user_id, dry_run=False, organization_id=org_id, team_id=team_id
        )
        session.messages = [ChatMessage(role="user", content="Hello?")]
        return cls(session)

    async def run(self) -> None:
        entry = CoPilotExecutionEntry(
            session_id=self.session.session_id,
            turn_id=str(uuid4()),
            user_id=self.session.user_id,
            message="Hello?",
            organization_id=self.session.organization_id,
            team_id=self.session.team_id,
        )
        with (
            patch(f"{_PROC}.refusal_for", AsyncMock(return_value=None)),
            patch(f"{_PROC}.stream_registry.publish_chunk", AsyncMock()),
            patch(f"{_PROC}.stream_registry.mark_session_completed", self.complete),
            patch(f"{_PROC}.stream_registry.stream_and_publish", self._publish),
            patch(f"{_PROC}.ChatConfig", return_value=MagicMock(test_mode=True)),
            patch(f"{_PROC}.stream_chat_completion_dummy", self.engine),
            patch(
                "backend.copilot.model.get_chat_session",
                AsyncMock(return_value=self.session),
            ),
            patch("backend.copilot.budget_gate.upsert_chat_session", AsyncMock()),
        ):
            await CoPilotProcessor()._execute_async(
                entry,
                threading.Event(),
                MagicMock(),
                CoPilotLogMetadata(logger=logging.getLogger("lease-switch-turn")),
            )

    def _publish(self, *, stream, **_kwargs):
        """What reaches the browser: the turn's stream, its answer kept."""

        async def published():
            try:
                async for event in stream:
                    if isinstance(event, StreamTextDelta):
                        self.answered.append(event.delta)
                    yield event
            finally:
                await stream.aclose()

        return published()


async def _answer():
    """The model's side of the turn: one short answer."""
    yield StreamTextDelta(id="text-1", delta="Hello from Otto.")

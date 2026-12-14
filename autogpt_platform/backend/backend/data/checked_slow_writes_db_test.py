"""Writes that do slow work outside the database, checked where they write,
against Postgres, through the database manager's own app and the retrying
client its callers use (`backend.data.scoped_writes.checked_writes`).

A workflow save checks its credentials, and may refresh a token with its
provider; a webhook trigger's setup registers the webhook with its provider.
That work runs before the barrier the write takes around its database
writes, and deregistering a webhook runs after it, so none of it holds the
scope's locks: a slow provider doesn't keep a membership change waiting, or
make the check outlive its bound. A refusal at the barrier deregisters a
webhook registered before it, and a failed deregistration after a save
doesn't fail the save.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from backend.api.features.library import _schedule_info
from backend.api.features.library import db as library_db
from backend.api.features.library import model as library_model
from backend.api.features.library import triggers
from backend.api.request_path.conftest import Accounts
from backend.data import graph as graph_db
from backend.data import tenancy
from backend.data.acting_for import acting_for
from backend.data.checked_writes_test_helpers import (
    SHORT_BOUND,
    calls,
    database_manager,
)
from backend.data.db import prisma
from backend.data.db_accessors import LiveResourceAccessRevoked

pytestmark = pytest.mark.asyncio(loop_scope="session")

# Longer than the check's bound: slow work that ran under the check would
# keep its transaction past it.
SLOW = SHORT_BOUND.total_seconds() * 1.5


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


@pytest.fixture(autouse=True)
def _bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The check's transaction bounded at ``SHORT_BOUND``, and no scheduler:
    a library entry's read asks it for schedules, and there are none."""
    monkeypatch.setattr(tenancy, "TRANSACTION_TIMEOUT", SHORT_BOUND)
    scheduler = SimpleNamespace(
        get_graph_execution_schedules=AsyncMock(return_value=[])
    )
    monkeypatch.setattr(_schedule_info, "get_scheduler_client", lambda: scheduler)


async def _a_member(accounts: Accounts) -> tuple[str, str, str]:
    """A member of a team org, whose check holds the scope's locks: the
    member, the org and its team."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    return member.user_id, org_id, team_id


async def _remove(user_id: str, org_id: str) -> None:
    await prisma.orgmember.update(
        where={"orgId_userId": {"orgId": org_id, "userId": user_id}},
        data={"status": "REMOVED"},
    )


def _deltas(method: str, before: dict[str, float]) -> dict[str, float]:
    return {outcome: calls(method, outcome) - before[outcome] for outcome in before}


def _counts(method: str) -> dict[str, float]:
    return {outcome: calls(method, outcome) for outcome in ("checked", "overran")}


async def test_a_save_whose_credentials_take_long_holds_no_lock_meanwhile(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A member saves a version of their workflow whose credential check, a
    token refresh with its provider, takes longer than the check's bound.
    It runs before the check: the save is answered once with the version,
    checked, and its check's transaction never outlived its bound."""
    user_id, org_id, team_id = await _a_member(accounts)
    workflow, _ = await library_db.create_graph_in_library(
        graph_db.Graph(name="Saved", description=""),
        user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    checks = library_db.before_graph_activate

    async def slow_token_refresh(graph: Any, user_id: str) -> Any:
        await asyncio.sleep(SLOW)
        return await checks(graph, user_id=user_id)

    monkeypatch.setattr(library_db, "before_graph_activate", slow_token_refresh)
    before = _counts("update_graph_in_library")

    async with database_manager(monkeypatch) as (client, transport):
        with acting_for(user_id, org_id, team_id, "create"):
            saved, _ = await client.update_graph_in_library(
                graph_db.Graph(id=workflow.id, name="Saved", description="Edited"),
                user_id,
                organization_id=org_id,
                team_id=team_id,
            )

    assert {
        "answers": transport.statuses,
        "version": saved.version,
        "calls": _deltas("update_graph_in_library", before),
    } == {"answers": [200], "version": 2, "calls": {"checked": 1, "overran": 0}}


async def test_a_save_whose_replaced_version_fails_to_deactivate_is_still_made(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The version a save replaces gives up its webhooks after the save,
    outside its check. Deregistering them fails here: the save has been
    made, so it is answered all the same, and the new version is active."""
    user_id, org_id, team_id = await _a_member(accounts)
    workflow, _ = await library_db.create_graph_in_library(
        graph_db.Graph(name="Saved", description=""),
        user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    deactivate = AsyncMock(side_effect=RuntimeError("the provider is down"))
    monkeypatch.setattr(library_db, "on_graph_deactivate", deactivate)

    async with database_manager(monkeypatch) as (client, transport):
        with acting_for(user_id, org_id, team_id, "create"):
            saved, _ = await client.update_graph_in_library(
                graph_db.Graph(id=workflow.id, name="Saved", description="Edited"),
                user_id,
                organization_id=org_id,
                team_id=team_id,
            )

    active = await prisma.agentgraph.find_first_or_raise(
        where={"id": workflow.id, "isActive": True}
    )
    assert {
        "answers": transport.statuses,
        "active": active.version,
        "deactivated": [call.args[0].version for call in deactivate.await_args_list],
    } == {"answers": [200], "active": saved.version, "deactivated": [1]}


class _Trigger:
    """A webhook trigger's setup through the database manager, with what it
    reaches outside the database stood in for: its graph, the provider's
    registration, the preset write it ends with, and the prune of a webhook
    left behind. The barrier and the membership it reads are real."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, user_id: str, org_id: str, team_id: str
    ) -> None:
        self.user_id, self.org_id, self.team_id = user_id, org_id, team_id
        self.registered = AsyncMock(
            return_value=(SimpleNamespace(id=f"wh-{uuid.uuid4().hex[:8]}"), None)
        )
        self.pruned: list[str] = []
        self.created: list[library_model.LibraryAgentPresetCreatable] = []
        node = MagicMock(id="trigger-node")
        graph = MagicMock(
            id="graph-1",
            version=1,
            user_id="publisher",
            organization_id=org_id,
            team_id=team_id,
            webhook_input_node=node,
        )
        monkeypatch.setattr(triggers, "get_graph", AsyncMock(return_value=graph))
        monkeypatch.setattr(
            triggers, "make_node_credentials_input_map", lambda *_args: {}
        )
        monkeypatch.setattr(
            triggers, "validate_and_construct_node_execution_input", AsyncMock()
        )
        monkeypatch.setattr(triggers, "setup_webhook_for_block", self.registered)
        monkeypatch.setattr(triggers, "_prune_dangling_webhook", self._prune)
        monkeypatch.setattr(
            triggers.db,
            "get_library_agent_by_graph_id",
            AsyncMock(return_value=MagicMock(organization_id=org_id, team_id=team_id)),
        )
        monkeypatch.setattr(triggers.db, "create_preset", self._create)

    async def _prune(self, _user_id: str, webhook_id: str) -> None:
        self.pruned.append(webhook_id)

    async def _create(
        self, *, user_id: str, preset: Any, webhook_id: str, **kwargs: Any
    ) -> library_model.LibraryAgentPreset:
        self.created.append(preset)
        now = datetime.now(UTC)
        return library_model.LibraryAgentPreset(
            **preset.model_dump(),
            id="preset-1",
            user_id=user_id,
            created_at=now,
            updated_at=now,
            webhook_id=webhook_id,
            webhook=None,
            organization_id=kwargs.get("organization_id"),
            team_id=kwargs.get("team_id"),
        )

    async def set_up(self, client: Any) -> library_model.LibraryAgentPreset:
        with acting_for(self.user_id, self.org_id, self.team_id, "create"):
            return await client.setup_triggered_preset(
                user_id=self.user_id,
                graph_id="graph-1",
                graph_version=1,
                name="On a push",
                description="",
                trigger_config={},
                agent_credentials={},
                organization_id=self.org_id,
                team_id=self.team_id,
            )


async def test_a_trigger_whose_provider_takes_long_holds_no_lock_meanwhile(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A member sets up a webhook trigger whose provider takes longer than
    the check's bound to register the webhook. It registers before the
    check: the preset is written, checked, and the check's transaction never
    outlived its bound."""
    trigger = _Trigger(monkeypatch, *await _a_member(accounts))
    registered = trigger.registered.return_value

    async def slow_provider(*_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(SLOW)
        return registered

    trigger.registered.side_effect = slow_provider
    before = _counts("setup_triggered_preset")

    async with database_manager(monkeypatch) as (client, transport):
        preset = await trigger.set_up(client)

    assert {
        "answers": transport.statuses,
        "webhook": preset.webhook_id,
        "pruned": trigger.pruned,
        "calls": _deltas("setup_triggered_preset", before),
    } == {
        "answers": [200],
        "webhook": registered[0].id,
        "pruned": [],
        "calls": {"checked": 1, "overran": 0},
    }


async def test_a_trigger_refused_after_its_webhook_registered_deregisters_it(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The member is removed while the provider registers the webhook. The
    check refuses the preset's write, and the webhook registered for it is
    deregistered: nothing is left attached to nothing."""
    user_id, org_id, team_id = await _a_member(accounts)
    trigger = _Trigger(monkeypatch, user_id, org_id, team_id)
    registered = trigger.registered.return_value

    async def removed_meanwhile(*_args: Any, **_kwargs: Any) -> Any:
        await _remove(user_id, org_id)
        return registered

    trigger.registered.side_effect = removed_meanwhile

    async with database_manager(monkeypatch) as (client, transport):
        with pytest.raises(LiveResourceAccessRevoked):
            await trigger.set_up(client)

    assert {
        "answers": transport.statuses,
        "created": trigger.created,
        "pruned": trigger.pruned,
    } == {"answers": [403], "created": [], "pruned": [registered[0].id]}


async def test_a_member_already_removed_registers_no_webhook(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A caller whose access is already gone is refused before any slow
    work, with the answer the call's check gives (a final 403): no webhook
    is registered with the provider."""
    user_id, org_id, team_id = await _a_member(accounts)
    trigger = _Trigger(monkeypatch, user_id, org_id, team_id)
    await _remove(user_id, org_id)

    async with database_manager(monkeypatch) as (client, transport):
        with pytest.raises(LiveResourceAccessRevoked):
            await trigger.set_up(client)

    trigger.registered.assert_not_awaited()
    assert {"answers": transport.statuses, "pruned": trigger.pruned} == {
        "answers": [403],
        "pruned": [],
    }

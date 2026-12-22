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
from pydantic import SecretStr

from backend.api.features.library import _schedule_info
from backend.api.features.library import db as library_db
from backend.api.features.library import model as library_model
from backend.api.features.library import triggers
from backend.api.request_path.conftest import Accounts
from backend.blocks.telegram.triggers import TelegramMessageTriggerBlock
from backend.data import graph as graph_db
from backend.data import integrations, tenancy
from backend.data.acting_for import acting_for
from backend.data.checked_writes_test_support import (
    SHORT_BOUND,
    calls,
    database_manager,
)
from backend.data.db import prisma
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.model import APIKeyCredentials
from backend.integrations.providers import ProviderName
from backend.integrations.webhooks import utils as webhook_utils
from backend.integrations.webhooks.telegram import TelegramWebhooksManager
from backend.util.exceptions import WebhookRegistrationError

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


async def _a_team_admin(accounts: Accounts) -> tuple[str, str, str]:
    """`_a_member` who is also their team's admin, so may delete there."""
    user_id, org_id, team_id = await _a_member(accounts)
    await prisma.teammember.update_many(
        where={"userId": user_id, "teamId": team_id}, data={"isAdmin": True}
    )
    return user_id, org_id, team_id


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
        self.written: list[str] = []
        self.slow_prune = False
        self.replaced = f"wh-old-{uuid.uuid4().hex[:8]}"
        node = MagicMock(id="trigger-node")
        # A provider that registers a webhook of its own rather than changing
        # one already live (`CHANGES_LIVE_WEBHOOK_IN_PLACE`): it registers
        # before the check.
        node.block.webhook_config = SimpleNamespace(provider=ProviderName.GITHUB)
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
        monkeypatch.setattr(triggers.db, "get_preset", self._current)
        monkeypatch.setattr(triggers.db, "update_preset", self._update)
        monkeypatch.setattr(triggers.db, "replace_preset_webhook", self._attach)
        monkeypatch.setattr(triggers, "_delete_preset_locked", self._delete)

    async def _prune(self, _user_id: str, webhook_id: str) -> None:
        if self.slow_prune:
            await asyncio.sleep(SLOW)
        self.pruned.append(webhook_id)

    async def _current(self, *_args: Any, **_kwargs: Any) -> Any:
        """The preset being changed: triggered, its webhook ``replaced``."""
        return SimpleNamespace(
            id="preset-1",
            webhook_id=self.replaced,
            graph_id="graph-1",
            graph_version=1,
            expert_id=None,
            organization_id=self.org_id,
            team_id=self.team_id,
            inputs={library_model.node_input_mask_key("trigger-node"): {}},
        )

    def _preset(self, webhook_id: str) -> library_model.LibraryAgentPreset:
        now = datetime.now(UTC)
        return library_model.LibraryAgentPreset(
            id="preset-1",
            user_id=self.user_id,
            graph_id="graph-1",
            graph_version=1,
            name="On a push",
            description="",
            inputs={},
            credentials={},
            is_active=True,
            created_at=now,
            updated_at=now,
            webhook_id=webhook_id,
            webhook=None,
            organization_id=self.org_id,
            team_id=self.team_id,
        )

    async def _update(self, **_kwargs: Any) -> library_model.LibraryAgentPreset:
        self.written.append("preset")
        return self._preset(self.replaced)

    async def _attach(
        self, _user_id: str, _preset_id: str, webhook_id: str, *_args: Any
    ) -> tuple[library_model.LibraryAgentPreset, str]:
        self.written.append(f"webhook {webhook_id}")
        return self._preset(webhook_id), self.replaced

    async def _delete(self, *, detached: list[str], **_kwargs: Any) -> None:
        self.written.append("deleted")
        detached.append(self.replaced)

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

    async def update(self, client: Any) -> library_model.LibraryAgentPreset:
        """Reconfigure the preset's trigger, so a new webhook is registered."""
        with acting_for(self.user_id, self.org_id, self.team_id, "create"):
            return await client.update_triggered_preset(
                user_id=self.user_id,
                preset_id="preset-1",
                inputs={library_model.node_input_mask_key("trigger-node"): {}},
                credentials={},
                organization_id=self.org_id,
                team_id=self.team_id,
            )

    async def delete(self, client: Any) -> None:
        with acting_for(self.user_id, self.org_id, self.team_id, "delete"):
            await client.delete_preset_with_webhook_cleanup(
                user_id=self.user_id,
                preset_id="preset-1",
                organization_id=self.org_id,
                team_id=self.team_id,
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


async def test_an_update_whose_provider_takes_long_holds_no_lock_meanwhile(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """An update's new webhook takes the provider longer than the check's
    bound to register. It registers before the check: the preset is
    written, checked, the check's transaction never outlived its bound, and
    the webhook it replaced is pruned after it."""
    trigger = _Trigger(monkeypatch, *await _a_member(accounts))
    registered = trigger.registered.return_value

    async def slow_provider(*_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(SLOW)
        return registered

    trigger.registered.side_effect = slow_provider
    before = _counts("update_triggered_preset")

    async with database_manager(monkeypatch) as (client, transport):
        await trigger.update(client)

    assert {
        "answers": transport.statuses,
        "written": trigger.written,
        "pruned": trigger.pruned,
        "calls": _deltas("update_triggered_preset", before),
    } == {
        "answers": [200],
        "written": ["preset", f"webhook {registered[0].id}"],
        "pruned": [trigger.replaced],
        "calls": {"checked": 1, "overran": 0},
    }


async def test_an_update_refused_after_its_webhook_registered_deregisters_it(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The member is removed while the provider registers the update's new
    webhook: the check refuses the update, nothing is written, and the new
    webhook is deregistered while the old one is kept."""
    user_id, org_id, team_id = await _a_member(accounts)
    trigger = _Trigger(monkeypatch, user_id, org_id, team_id)
    registered = trigger.registered.return_value

    async def removed_meanwhile(*_args: Any, **_kwargs: Any) -> Any:
        await _remove(user_id, org_id)
        return registered

    trigger.registered.side_effect = removed_meanwhile

    async with database_manager(monkeypatch) as (client, transport):
        with pytest.raises(LiveResourceAccessRevoked):
            await trigger.update(client)

    assert {
        "answers": transport.statuses,
        "written": trigger.written,
        "pruned": trigger.pruned,
    } == {"answers": [403], "written": [], "pruned": [registered[0].id]}


async def test_an_update_prunes_the_webhook_it_replaced_after_its_check(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Deregistering the replaced webhook takes longer than the check's
    bound: it runs once the check has let go, so the check never outlived
    its bound."""
    trigger = _Trigger(monkeypatch, *await _a_member(accounts))
    trigger.slow_prune = True
    before = _counts("update_triggered_preset")

    async with database_manager(monkeypatch) as (client, transport):
        await trigger.update(client)

    assert {
        "answers": transport.statuses,
        "pruned": trigger.pruned,
        "calls": _deltas("update_triggered_preset", before),
    } == {
        "answers": [200],
        "pruned": [trigger.replaced],
        "calls": {"checked": 1, "overran": 0},
    }


async def test_a_delete_prunes_its_webhook_after_its_check(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Deregistering a deleted preset's webhook takes longer than the
    check's bound: the preset is deleted under the check, and the webhook
    pruned once the check has let go."""
    trigger = _Trigger(monkeypatch, *await _a_team_admin(accounts))
    trigger.slow_prune = True
    before = _counts("delete_preset_with_webhook_cleanup")

    async with database_manager(monkeypatch) as (client, transport):
        await trigger.delete(client)

    assert {
        "answers": transport.statuses,
        "written": trigger.written,
        "pruned": trigger.pruned,
        "calls": _deltas("delete_preset_with_webhook_cleanup", before),
    } == {
        "answers": [200],
        "written": ["deleted"],
        "pruned": [trigger.replaced],
        "calls": {"checked": 1, "overran": 0},
    }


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


# A provider that changes a live webhook in place: Telegram, whose bot has one
# webhook, updated in place when a trigger's events change. Its setup runs
# inside the check, so a refused write never reaches the provider.

_EDITS_AND_TEXT = {"text": True, "edited_message": True}
# Events the live webhook doesn't cover, so Telegram is called to change it.
_PHOTOS_ONLY = {"photo": True}


class _TelegramBot:
    """A member's Telegram bot, whose one webhook is live, with Telegram's
    `setWebhook` stood in for (each call recorded, and held while ``pause``
    is unset when given) and so is the credential lease. The Telegram
    manager, the webhook's row, the barrier and the membership it reads are
    real; so is the trigger block, which decides what a delivery matches."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, user_id: str, org_id: str, team_id: str
    ) -> None:
        self.user_id, self.org_id, self.team_id = user_id, org_id, team_id
        self.block = TelegramMessageTriggerBlock()
        credentials = APIKeyCredentials(
            id=f"bot-{uuid.uuid4().hex[:8]}",
            provider="telegram",
            api_key=SecretStr("123456:bot-token"),
            title="Launch bot",
        )
        self.credentials_input = {
            "provider": "telegram",
            "id": credentials.id,
            "type": "api_key",
            "title": credentials.title,
        }
        self.set_webhook: list[list[str]] = []
        self.pause: asyncio.Event | None = None
        self.paused = asyncio.Event()
        self.order: list[str] = []
        self.pruned: list[str] = []
        self.created: list[Any] = []
        self.written: list[dict[str, Any]] = []
        self.webhook_id = ""
        self.validated = AsyncMock()
        node = SimpleNamespace(id="trigger-node", block=self.block)
        graph = MagicMock(
            id="graph-1",
            version=1,
            user_id=user_id,
            organization_id=org_id,
            team_id=team_id,
            webhook_input_node=node,
        )
        lease = SimpleNamespace(credentials=credentials, release=AsyncMock())

        async def guarded(action: Any, _leases: Any) -> Any:
            return await action

        monkeypatch.setenv("PLATFORM_BASE_URL", "https://platform.example")
        monkeypatch.setattr(triggers, "get_graph", AsyncMock(return_value=graph))
        monkeypatch.setattr(
            triggers,
            "make_node_credentials_input_map",
            lambda *_args: {"trigger-node": {"credentials": self.credentials_input}},
        )
        monkeypatch.setattr(
            triggers, "validate_and_construct_node_execution_input", self.validated
        )
        monkeypatch.setattr(triggers, "_prune_dangling_webhook", self._prune)
        monkeypatch.setattr(
            webhook_utils,
            "credentials_manager",
            SimpleNamespace(
                scoped=lambda _org: SimpleNamespace(
                    acquire_lease=AsyncMock(return_value=lease)
                )
            ),
        )
        monkeypatch.setattr(webhook_utils, "run_with_credential_lease_guard", guarded)
        monkeypatch.setattr(TelegramWebhooksManager, "_register_webhook", self._called)
        monkeypatch.setattr(
            triggers.db,
            "get_library_agent_by_graph_id",
            AsyncMock(return_value=MagicMock(organization_id=org_id, team_id=team_id)),
        )
        monkeypatch.setattr(triggers.db, "create_preset", self._create)
        monkeypatch.setattr(triggers.db, "get_preset", self._current)
        monkeypatch.setattr(triggers.db, "update_preset", self._update)
        monkeypatch.setattr(triggers.db, "replace_preset_webhook", self._attach)

    async def live_webhook(self) -> integrations.Webhook:
        """The bot's webhook, live for edits and text, as a preset set it up."""
        webhook = await integrations.create_webhook(
            integrations.Webhook(
                id=str(uuid.uuid4()),
                user_id=self.user_id,
                provider=ProviderName.TELEGRAM,
                credentials_id=self.credentials_input["id"],
                webhook_type="bot",
                resource="bot",
                events=["message.edited_message", "message.text"],
                config={"allowed_updates": ["edited_message", "message"]},
                secret="webhook-secret",
                provider_webhook_id="",
                organization_id=self.org_id,
                team_id=self.team_id,
            )
        )
        self.webhook_id = webhook.id
        return webhook

    async def stored(self) -> integrations.Webhook:
        return await integrations.get_webhook(self.webhook_id)

    async def _called(
        self, _credentials: Any, _type: Any, _resource: str, events: list[str], *_: Any
    ) -> tuple[str, dict[str, Any]]:
        self.set_webhook.append(sorted(events))
        self.order.append("setWebhook")
        if self.pause is not None:
            self.paused.set()
            await self.pause.wait()
        return "", {"allowed_updates": sorted(events)}

    async def _prune(self, _user_id: str, webhook_id: str) -> None:
        self.pruned.append(webhook_id)

    def _mask(self, events: dict[str, bool]) -> dict[str, Any]:
        return {"events": events, "credentials": self.credentials_input}

    async def _current(self, *_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            id="preset-1",
            webhook_id=self.webhook_id,
            graph_id="graph-1",
            graph_version=1,
            expert_id=None,
            organization_id=self.org_id,
            team_id=self.team_id,
            inputs={
                library_model.node_input_mask_key("trigger-node"): self._mask(
                    _EDITS_AND_TEXT
                )
            },
        )

    def _preset(self, inputs: dict[str, Any]) -> library_model.LibraryAgentPreset:
        now = datetime.now(UTC)
        return library_model.LibraryAgentPreset(
            id="preset-1",
            user_id=self.user_id,
            graph_id="graph-1",
            graph_version=1,
            name="On a message",
            description="",
            inputs=inputs,
            credentials={},
            is_active=True,
            created_at=now,
            updated_at=now,
            webhook_id=self.webhook_id,
            webhook=None,
            organization_id=self.org_id,
            team_id=self.team_id,
        )

    async def _create(self, *, preset: Any, **_kwargs: Any) -> Any:
        self.created.append(preset)
        return self._preset(preset.inputs)

    async def _update(self, *, inputs: Any = None, **_kwargs: Any) -> Any:
        self.written.append(inputs)
        self.order.append("preset written")
        return self._preset(inputs or {})

    async def _attach(self, *_args: Any, **_kwargs: Any) -> Any:
        return self._preset({}), self.webhook_id

    async def update_to_photos_only(self, client: Any) -> Any:
        with acting_for(self.user_id, self.org_id, self.team_id, "create"):
            return await client.update_triggered_preset(
                user_id=self.user_id,
                preset_id="preset-1",
                inputs={
                    library_model.node_input_mask_key("trigger-node"): {
                        "events": _PHOTOS_ONLY
                    }
                },
                credentials={"credentials": self.credentials_input},
                organization_id=self.org_id,
                team_id=self.team_id,
            )

    async def set_up_photos_only(self, client: Any) -> Any:
        with acting_for(self.user_id, self.org_id, self.team_id, "create"):
            return await client.setup_triggered_preset(
                user_id=self.user_id,
                graph_id="graph-1",
                graph_version=1,
                name="On a message",
                description="",
                trigger_config={"events": _PHOTOS_ONLY},
                agent_credentials={},
                organization_id=self.org_id,
                team_id=self.team_id,
            )


@pytest_asyncio.fixture(loop_scope="session")
async def bot(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[_TelegramBot]:
    made = _TelegramBot(monkeypatch, *await _a_member(accounts))
    await made.live_webhook()
    try:
        yield made
    finally:
        await prisma.integrationwebhook.delete_many(where={"userId": made.user_id})


async def _remove_under_the_scopes_lock(
    user_id: str, org_id: str, connection: list[int]
) -> None:
    """A removal as membership changes make it: under the exclusive side of
    the lock a check holds the shared side of. Its connection's backend is
    added to *connection* before it asks for the lock."""
    async with prisma.tx() as tx:
        backend = await tx.query_raw("SELECT pg_backend_pid() AS pid")
        connection.append(backend[0]["pid"])
        await tx.execute_raw(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            f"tenancy:org-user:{org_id}:{user_id}",
        )
        await tx.orgmember.update(
            where={"orgId_userId": {"orgId": org_id, "userId": user_id}},
            data={"status": "REMOVED"},
        )


async def _until_it_waits_for_a_lock(connection: list[int]) -> None:
    """Until the removal's own connection waits for an advisory lock, so
    another test's lock wait never stands in for it."""
    for _ in range(200):
        if connection:
            waiting = await prisma.query_raw(
                "SELECT count(*)::int AS waiting FROM pg_locks "
                "WHERE pid = $1 AND locktype = 'advisory' AND NOT granted",
                connection[0],
            )
            if waiting[0]["waiting"]:
                return
        await asyncio.sleep(0.05)
    raise AssertionError("The removal never waited for the check's locks")


async def _stopped(*tasks: "asyncio.Task[Any] | None") -> None:
    """Cancel *tasks* and wait for them to end, so none outlives its test: a
    removal waiting on a lock holds a transaction and a connection."""
    started = [task for task in tasks if task is not None]
    for task in started:
        task.cancel()
    async with asyncio.timeout(30):
        await asyncio.gather(*started, return_exceptions=True)


async def test_a_removal_while_telegram_updates_the_webhook_waits_for_the_update(
    bot: _TelegramBot, monkeypatch: pytest.MonkeyPatch
):
    """The member is removed while Telegram's `setWebhook` is paused: the
    update holds the check, so the removal waits. The update completes with
    the preset and the webhook agreeing, then the removal lands."""
    bot.pause = asyncio.Event()
    connection: list[int] = []

    async with database_manager(monkeypatch) as (client, transport):
        update = asyncio.create_task(bot.update_to_photos_only(client))
        removal = None
        try:
            await asyncio.wait_for(bot.paused.wait(), timeout=30)
            removal = asyncio.create_task(
                _remove_under_the_scopes_lock(bot.user_id, bot.org_id, connection)
            )
            await _until_it_waits_for_a_lock(connection)
            removed_while_paused = removal.done()
        except BaseException:
            # Released, and both stopped, so a failure here never leaves the
            # update waiting on Telegram or the removal holding its lock.
            bot.pause.set()
            await _stopped(update, removal)
            raise
        bot.pause.set()
        await update
        await removal
    bot.order.append("removed")
    stored = await bot.stored()

    assert {
        "answers": transport.statuses,
        "removed while paused": removed_while_paused,
        "order": bot.order,
        "webhook": sorted(stored.events),
        "preset": [
            written
            and written.get(library_model.node_input_mask_key("trigger-node"), {}).get(
                "events"
            )
            for written in bot.written
        ],
    } == {
        "answers": [200],
        "removed while paused": False,
        "order": ["setWebhook", "preset written", "removed"],
        "webhook": ["message.photo"],
        "preset": [_PHOTOS_ONLY],
    }


async def test_a_telegram_update_refused_by_the_check_leaves_the_live_webhook(
    bot: _TelegramBot, monkeypatch: pytest.MonkeyPatch
):
    """The member is removed after the plain check, before the barrier: the
    update is refused before Telegram is called, the bot's webhook keeps its
    events and config, and an edited message still matches the old trigger."""
    before = await bot.stored()

    async def removed_meanwhile(*_args: Any, **_kwargs: Any) -> None:
        await _remove(bot.user_id, bot.org_id)

    bot.validated.side_effect = removed_meanwhile

    async with database_manager(monkeypatch) as (client, transport):
        with pytest.raises(LiveResourceAccessRevoked):
            await bot.update_to_photos_only(client)
    after = await bot.stored()
    trigger = (await bot._current()).inputs[
        library_model.node_input_mask_key("trigger-node")
    ]

    assert {
        "answers": transport.statuses,
        "setWebhook": bot.set_webhook,
        "webhook": (after.events, after.config),
        "edits matched": "message.edited_message" in after.events
        and bot.block.is_triggered_by_event_type(trigger, "message.edited_message"),
        "pruned": bot.pruned,
    } == {
        "answers": [403],
        "setWebhook": [],
        "webhook": (before.events, before.config),
        "edits matched": True,
        "pruned": [],
    }


async def test_a_telegram_setup_refused_by_the_check_leaves_the_shared_webhook(
    bot: _TelegramBot, monkeypatch: pytest.MonkeyPatch
):
    """A second preset on the same bot, its member removed after the plain
    check: refused before Telegram is called, the webhook the first preset
    uses keeps its events and config, and nothing prunes it."""
    before = await bot.stored()

    async def removed_meanwhile(*_args: Any, **_kwargs: Any) -> None:
        await _remove(bot.user_id, bot.org_id)

    bot.validated.side_effect = removed_meanwhile

    async with database_manager(monkeypatch) as (client, transport):
        with pytest.raises(LiveResourceAccessRevoked):
            await bot.set_up_photos_only(client)
    after = await bot.stored()

    assert {
        "answers": transport.statuses,
        "setWebhook": bot.set_webhook,
        "webhook": (after.events, after.config),
        "pruned": bot.pruned,
        "created": bot.created,
    } == {
        "answers": [403],
        "setWebhook": [],
        "webhook": (before.events, before.config),
        "pruned": [],
        "created": [],
    }


async def test_a_telegram_change_that_outlasts_its_bound_fails_once_and_writes_nothing(
    bot: _TelegramBot, monkeypatch: pytest.MonkeyPatch
):
    """Telegram holds `setWebhook` past the in-place bound, two thirds of the
    check's own. The update fails for good, answered once: sent again, it
    would take the scope's locks and call Telegram again. Nothing is
    written: the preset and the webhook's row keep what they had."""
    bot.pause = asyncio.Event()

    async with database_manager(monkeypatch) as (client, transport):
        try:
            # Ten times the bound, so a setup the bound never stops fails
            # here instead of hanging.
            async with asyncio.timeout(triggers._in_place_setup_timeout() * 10):
                with pytest.raises(WebhookRegistrationError, match="too long"):
                    await bot.update_to_photos_only(client)
        finally:
            bot.pause.set()
    stored = await bot.stored()

    assert {
        "answers": len(transport.statuses),
        "setWebhook": bot.set_webhook,
        "preset written": bot.written,
        "webhook": sorted(stored.events),
    } == {
        "answers": 1,
        "setWebhook": [["message.photo"]],
        "preset written": [],
        "webhook": ["message.edited_message", "message.text"],
    }


# The sessions waiting for a row this session holds locked, read live from
# `pg_locks` on its own connection, where `pg_stat_activity` keeps one
# snapshot for the transaction.
_WAITING_FOR_A_ROW_THIS_HOLDS = """
SELECT count(*)::int AS n FROM pg_locks
WHERE NOT granted AND locktype IN ('transactionid', 'tuple')
AND pg_backend_pid() = ANY(pg_blocking_pids(pid))
"""


async def test_two_updates_at_once_leave_one_webhook_registered_and_none_orphaned(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Two reconfigurations of one preset run at once. Both read it attached
    to the same webhook, and each registers a new one before its check. The
    second to attach replaces the first's: each prunes the webhook it
    replaced, so only the attached one stays registered with the provider."""
    user_id, org_id, team_id = await _a_member(accounts)
    workflow, _ = await library_db.create_graph_in_library(
        graph_db.Graph(name="On a push", description=""),
        user_id,
        organization_id=org_id,
        team_id=team_id,
    )

    async def a_webhook() -> integrations.Webhook:
        return await integrations.create_webhook(
            integrations.Webhook(
                id=str(uuid.uuid4()),
                user_id=user_id,
                provider=ProviderName.GITHUB,
                credentials_id="",
                webhook_type="repo",
                resource="owner/repo",
                events=["pull_request.opened"],
                config={},
                secret="webhook-secret",
                provider_webhook_id="",
                organization_id=org_id,
                team_id=team_id,
            )
        )

    first = await a_webhook()
    preset = await prisma.agentpreset.create(
        data={
            "name": "On a push",
            "description": "",
            "userId": user_id,
            "agentGraphId": workflow.id,
            "agentGraphVersion": workflow.version,
            "webhookId": first.id,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    node = MagicMock(id="trigger-node")
    node.block.webhook_config = SimpleNamespace(provider=ProviderName.GITHUB)
    graph = MagicMock(id=workflow.id, version=workflow.version, webhook_input_node=node)
    registered: list[str] = []
    pruned: list[str] = []
    # Both have read the preset, and registered, before either attaches.
    both_registered = asyncio.Barrier(2)

    async def register(**_kwargs: Any) -> Any:
        webhook = await a_webhook()
        registered.append(webhook.id)
        await both_registered.wait()
        return webhook, None

    async def prune(_user_id: str, webhook_id: str) -> None:
        pruned.append(webhook_id)

    monkeypatch.setattr(triggers, "get_graph", AsyncMock(return_value=graph))
    monkeypatch.setattr(triggers, "make_node_credentials_input_map", lambda *_: {})
    monkeypatch.setattr(
        triggers, "validate_and_construct_node_execution_input", AsyncMock()
    )
    attached_webhook = library_db._attached_webhook
    read: list[str | None] = []

    async def read_then_wait_for_the_other(tx: Any, preset_id: str) -> str | None:
        """What the swap read under the row lock. The first to read writes
        only once the other has read too, or waits for the row this one
        holds: only a missing lock lets both read before either writes."""
        held = await attached_webhook(tx, preset_id)
        read.append(held)
        try:
            async with asyncio.timeout(SHORT_BOUND.total_seconds() / 2):
                while len(read) < 2:
                    (row,) = await tx.query_raw(_WAITING_FOR_A_ROW_THIS_HOLDS)
                    if row["n"]:
                        break
                    await asyncio.sleep(0.05)
        except TimeoutError:
            raise AssertionError(
                "The other update neither read nor waited for the row"
            ) from None
        return held

    monkeypatch.setattr(triggers, "setup_webhook_for_block", register)
    monkeypatch.setattr(triggers, "_prune_dangling_webhook", prune)
    monkeypatch.setattr(library_db, "_attached_webhook", read_then_wait_for_the_other)
    # The preset's other fields aren't what the two race on.
    monkeypatch.setattr(triggers.db, "update_preset", AsyncMock())

    async def reconfigure() -> Any:
        return await triggers.update_triggered_preset(
            user_id=user_id,
            preset_id=preset.id,
            inputs={library_model.node_input_mask_key("trigger-node"): {}},
            credentials={},
            organization_id=org_id,
            team_id=team_id,
        )

    try:
        async with asyncio.timeout(30):
            await asyncio.gather(reconfigure(), reconfigure())
        attached = (
            await prisma.agentpreset.find_unique_or_raise(where={"id": preset.id})
        ).webhookId
    finally:
        # Ahead of the accounts' clean-up: the preset holds its workflow.
        await prisma.agentpreset.delete(where={"id": preset.id})
        await prisma.integrationwebhook.delete_many(where={"userId": user_id})

    assert {
        "attached a new one": attached in registered,
        "pruned": sorted(pruned),
    } == {
        "attached a new one": True,
        "pruned": sorted({first.id, *registered} - {attached}),
    }

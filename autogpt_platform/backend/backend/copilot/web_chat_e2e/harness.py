"""The real app as a browser reaches it, the accounts and chats a scenario
needs, and the turns the app hands the copilot executor.

Nothing of the app's is replaced: each request runs every middleware,
dependency and route, and a scenario makes its state through the app's own
routes and data layer. The app is configured as the hosted platform runs it
(``BEHAVE_AS=cloud``, payment on). Two things stand in for what is not ours.
The sign-in token's claims are taken as verified, as Better Auth signs them
in production. No copilot executor runs, so a turn the app starts stays
running until a scenario ends it the way the executor does.
"""

import asyncio
import gc
import inspect
import json
import sys
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import prisma.models
import pytest
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.enums import OwnerType, ResourceVisibility, SubscriptionTier
from pydantic import BaseModel

from backend.api.features.experts import experts_db
from backend.api.features.orgs.db import create_org, get_user_default_team
from backend.api.rest_api import app
from backend.copilot import participants_db, rate_limit, stream_registry
from backend.copilot.chat_client import ChatClient
from backend.copilot.chats import outside
from backend.copilot.chats.models import ChatCaller
from backend.copilot.config import ChatConfig
from backend.copilot.model import (
    ChatMessage,
    LocalExecutionTargetMetadata,
    append_and_save_message,
    create_chat_session,
    invalidate_session_cache,
)
from backend.copilot.pending_messages import peek_pending_messages
from backend.copilot.rate_limit import record_cost_usage
from backend.copilot.token_tracking import (
    drain_pending_cost_logs,
    persist_and_record_usage,
)
from backend.data import entitlement_limits
from backend.data.org_plan import forget_org_plan
from backend.data.personal_scope import personal_org_ids
from backend.data.user import get_or_create_user
from backend.util.background import _background_tasks
from backend.util.settings import BehaveAs, Settings

from .computer_test_support import connected_computer, register_local_pc_app
from .records import UNRECORDED_HEADERS, recorded
from .transport import StreamingASGITransport, opens_a_turn, read_frames
from .turns import TurnTap

# How long the background work a scenario started may take to settle.
SETTLE_SECONDS = 120

_TODAY_AT_NOON = datetime.now(UTC).replace(hour=12, minute=0, second=0, microsecond=0)


class _Noon(datetime):
    """``datetime`` with ``now()`` held at noon (UTC) of the day the sweep ran."""

    @classmethod
    def now(cls, tz=None):
        return _TODAY_AT_NOON.astimezone(tz)


def hosted(environment: pytest.MonkeyPatch) -> None:
    """Run as the hosted platform does: ``BEHAVE_AS=cloud`` for the settings
    read from here on, and in every module's settings, read at import."""
    environment.setenv("BEHAVE_AS", BehaveAs.CLOUD.value)
    for module in list(sys.modules.values()):
        settings = vars(module).get("settings")
        if isinstance(settings, Settings):
            environment.setattr(settings.config, "behave_as", BehaveAs.CLOUD)


class Account(BaseModel):
    user_id: str
    email: str
    label: str
    role: str = "user"

    def claims(self) -> dict[str, str]:
        return {"sub": self.user_id, "role": self.role, "email": self.email}


class Workspace(BaseModel):
    """A team organization a scenario made, and one of its teams."""

    org_id: str
    team_id: str

    def team(self) -> dict[str, str]:
        """The headers of a request made in the team."""
        return {"X-Org-Id": self.org_id, "X-Team-Id": self.team_id}

    def home(self) -> dict[str, str]:
        """The headers of a request made at the organization's home."""
        return {"X-Org-Id": self.org_id}


class World:
    """One scenario's accounts and chats, the app it talks to, and the turns
    the app hands the executor for them."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        turns: TurnTap,
        set_payment: Callable[[bool], None],
        environment: pytest.MonkeyPatch,
        new_template: Callable[[str], Awaitable[str]],
    ) -> None:
        self._client = client
        self._turns = turns
        self._new_template = new_template
        self._names: dict[str, str] = {}
        self._users: list[str] = []
        self._templates: list[str] = []
        self._experts: list[str] = []
        self._orgs: list[str] = []
        # The computer each Local PC chat works on, and the Local PC app when
        # the scenario registered it.
        self._computers: dict[str, str] = {}
        self._local_pc_app: str | None = None
        self.chats: set[str] = set()
        # Settings an operator sets: payment on the platform's model, and the
        # environment's per-flag overrides.
        self.set_payment = set_payment
        self.environment = environment

    @classmethod
    @asynccontextmanager
    async def opened(
        cls,
        set_payment: Callable[[bool], None],
        environment: pytest.MonkeyPatch,
        new_template: Callable[[str], Awaitable[str]],
    ) -> AsyncIterator["World"]:
        """``new_template(name)`` adds a roster template and returns its id.

        Each step of the clean-up runs even when one before it fails, and the
        app's sign-in overrides come back last, whatever failed."""
        async with AsyncExitStack() as cleanup:
            overrides = dict(app.dependency_overrides)
            cleanup.callback(_restore_overrides, overrides)
            # The session's SpinTestServer answers every request as one test
            # user; here each request is signed in as the account a scenario
            # names.
            app.dependency_overrides.pop(get_user_id, None)
            app.dependency_overrides.pop(get_optional_user_id, None)
            turns = await TurnTap.opened()
            client = httpx.AsyncClient(
                transport=StreamingASGITransport(app), base_url="http://test"
            )
            world = cls(client, turns, set_payment, environment, new_template)
            # Run in the reverse order: the client closes first, the rows go last.
            cleanup.push_async_callback(world._delete_everything)
            cleanup.push_async_callback(turns.close, world.chats)
            cleanup.push_async_callback(world._settle)
            cleanup.push_async_callback(world._stop_listeners)
            cleanup.push_async_callback(client.aclose)
            yield world

    def name(self, value: str, label: str) -> str:
        """Record ``value`` as ``label`` wherever it appears."""
        self._names[value] = label
        return value

    async def account(
        self,
        label: str = "user",
        *,
        tier: SubscriptionTier = SubscriptionTier.PRO,
        role: str = "user",
    ) -> Account:
        """A new account on ``tier``, as signing up and subscribing make one."""
        email = f"web-chat-e2e-{uuid.uuid4().hex[:12]}@example.com"
        user = await get_or_create_user(
            {"sub": str(uuid.uuid4()), "email": email, "name": label}
        )
        await prisma.models.User.prisma().update(
            where={"id": user.id}, data={"subscriptionTier": tier}
        )
        self._users.append(user.id)
        # Signing up made their personal organization, which outlives them.
        self._orgs.extend(await personal_org_ids(user.id))
        self.name(user.id, f"<{label}>")
        self.name(email, f"<{label}'s email>")
        return Account(user_id=user.id, email=email, label=label, role=role)

    async def expert(
        self,
        owner: Account,
        label: str = "expert",
        *,
        workspace: Workspace | None = None,
    ) -> str:
        """An expert ``owner`` hired, into ``workspace``'s organization or
        their own, with the work a hire starts settled."""
        suffix = uuid.uuid4().hex[:12]
        template_id = await self._new_template(f"Frankie {suffix}")
        self._templates.append(template_id)
        self.name(suffix, "<name>")
        hired = await experts_db.hire_expert(
            owner.user_id,
            template_id,
            None,
            organization_id=workspace.org_id if workspace else None,
        )
        # Its setup and memory registration run under the expert's id.
        self._experts.append(hired.expert.id)
        await self._settle()
        return self.name(hired.expert.id, f"<{label}>")

    async def team_expert(
        self,
        workspace: Workspace,
        label: str = "team's expert",
        *,
        mode: str = "ask_first",
    ) -> str:
        """An expert ``workspace``'s team owns, on the approval mode its
        managers set (*mode*), made in the data layer as a team's admin makes
        one."""
        expert = await prisma.models.Expert.prisma().create(
            data={
                "name": "Ada",
                "role": "Analyst",
                "identity": "You are Ada.",
                "ownerType": OwnerType.TEAM,
                "visibility": ResourceVisibility.TEAM,
                "organizationId": workspace.org_id,
                "teamId": workspace.team_id,
                "autopilotMode": mode,
            }
        )
        self._experts.append(expert.id)
        return self.name(expert.id, f"<{label}>")

    async def organization(
        self,
        owner: Account,
        *members: Account,
        label: str = "team",
        plan: str | None = "BUSINESS",
    ) -> Workspace:
        """A team organization ``owner`` made, with ``members`` active in it
        and its default team, on the plan ``plan`` an admin gave it (None for
        none); organizations are on for every account from here on."""
        self.environment.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
        suffix = uuid.uuid4().hex[:8]
        org = await create_org(
            f"Team {suffix}", f"web-chat-e2e-{suffix}", owner.user_id
        )
        self._orgs.append(org.id)
        self.name(suffix, "<suffix>")
        team = await prisma.models.Team.prisma().find_first_or_raise(
            where={"orgId": org.id, "isDefault": True}
        )
        for member in members:
            await prisma.models.OrgMember.prisma().create(
                data={"orgId": org.id, "userId": member.user_id, "status": "ACTIVE"}
            )
            await self._join(member, team.id)
        if plan is not None:
            await prisma.models.OrganizationSubscription.prisma().create(
                data={
                    "organizationId": org.id,
                    "planTier": plan,
                    "status": "active",
                    "seats": 5,
                }
            )
            # As an admin's write does, so no process reads a snapshot from
            # before it.
            forget_org_plan(org.id)
        self.name(org.id, f"<{label} organization>")
        self.name(team.id, f"<{label}>")
        return Workspace(org_id=org.id, team_id=team.id)

    async def another_team(
        self, workspace: Workspace, *members: Account, label: str = "other team"
    ) -> Workspace:
        """A second team in ``workspace``'s organization, with ``members``."""
        team = await prisma.models.Team.prisma().create(
            data={"orgId": workspace.org_id, "name": label}
        )
        for member in members:
            await self._join(member, team.id)
        self.name(team.id, f"<{label}>")
        return Workspace(org_id=workspace.org_id, team_id=team.id)

    async def leave_team(self, member: Account, workspace: Workspace) -> None:
        """``member`` taken out of ``workspace``'s team, still in its
        organization."""
        await prisma.models.TeamMember.prisma().update_many(
            where={"teamId": workspace.team_id, "userId": member.user_id},
            data={"status": "REMOVED"},
        )

    async def end_plan(self, workspace: Workspace) -> None:
        """The organization's plan ended yesterday, as an admin ends one:
        every process reads the ended plan from here on."""
        await prisma.models.OrganizationSubscription.prisma().update(
            where={"organizationId": workspace.org_id},
            data={"endsAt": datetime.now(UTC) - timedelta(days=1)},
        )
        forget_org_plan(workspace.org_id)

    async def add_to_chat(self, owner: Account, chat_id: str, *people: Account) -> None:
        """``people`` added to ``owner``'s chat, making it multiplayer. Made in
        the data layer, as the web app has no route that adds people yet; the
        chat's cached copy is dropped, as adding them would drop it."""
        await participants_db.add_chat_participants(
            chat_id,
            owner.user_id,
            owner.user_id,
            [person.user_id for person in people],
        )
        await invalidate_session_cache(chat_id)

    async def _join(self, member: Account, team_id: str) -> None:
        await prisma.models.TeamMember.prisma().create(
            data={"teamId": team_id, "userId": member.user_id, "status": "ACTIVE"}
        )

    async def chat(
        self,
        owner: Account,
        label: str,
        *,
        headers: dict[str, str] | None = None,
        **create: Any,
    ) -> str:
        """A chat ``owner`` makes from the web chat, as ``label``."""
        made = await self.request(owner, "POST", "/api/chat/sessions", create, headers)
        assert made["status"] == 200, made
        chat_id = made["body"]["id"]
        self.chats.add(chat_id)
        await self._name_workspace(owner, chat_id)
        return self.name(chat_id, f"<{label}>")

    async def chat_on_chatgpt(
        self, owner: Account, label: str, workspace: Workspace
    ) -> str:
        """A chat of ``owner``'s in ``workspace``'s team on their own ChatGPT
        connection, made in the data layer: no ChatGPT account answers here."""
        made = await create_chat_session(
            owner.user_id,
            dry_run=False,
            organization_id=workspace.org_id,
            team_id=workspace.team_id,
            llm_auth_provider="codex",
            llm_credential_id=self.name(str(uuid.uuid4()), "<ChatGPT connection>"),
        )
        self.chats.add(made.session_id)
        return self.name(made.session_id, f"<{label}>")

    async def chat_on_local_pc(self, owner: Account, label: str) -> str:
        """A Local PC chat of ``owner``'s, working in a folder on their
        computer, made in the data layer: picking the folder takes the
        desktop app."""
        machine_id = self.name(f"machine-{uuid.uuid4().hex[:12]}", "<computer>")
        made = await create_chat_session(
            owner.user_id,
            dry_run=False,
            execution_target=LocalExecutionTargetMetadata(
                machine_id=machine_id,
                directory_ref=self.name(str(uuid.uuid4()), "<folder>"),
                allowed_root="/home/you/work",
                root_fingerprint="0" * 64,
                root_grant="folder-grant",
            ),
        )
        self.chats.add(made.session_id)
        self._computers[made.session_id] = machine_id
        await self._name_workspace(owner, made.session_id)
        return self.name(made.session_id, f"<{label}>")

    @asynccontextmanager
    async def computer(self, owner: Account, chat_id: str) -> AsyncIterator[None]:
        """The computer ``owner``'s Local PC chat works on, connected as the
        desktop app connects it for as long as the block runs, then gone."""
        if self._local_pc_app is None:
            self._local_pc_app = await register_local_pc_app()
        async with connected_computer(app, owner.user_id, self._computers[chat_id]):
            yield

    async def outside(
        self,
        account: Account,
        client: ChatClient,
        workspace: Workspace | None = None,
    ) -> ChatCaller:
        """``account`` acting through the outside app ``client``, in
        ``workspace``'s team or their own: the caller an MCP tool or API
        route builds from the app's credential."""
        if workspace is not None:
            return ChatCaller.app(
                account.user_id, workspace.org_id, workspace.team_id, client
            )
        org_id, team_id = await get_user_default_team(account.user_id)
        assert org_id is not None, account
        return ChatCaller.app(account.user_id, org_id, team_id, client)

    async def sent_as(self, client: ChatClient) -> list[str]:
        """The text of every message this world's people stored, or queued in
        its chats, as the outside app ``client``."""
        stamp = outside.stamp(client)["client"]
        stored = await prisma.models.ChatMessage.prisma().find_many(
            where={"Session": {"is": {"userId": {"in": self._users}}}}
        )
        queued = [m for chat in self.chats for m in await peek_pending_messages(chat)]
        return [
            *(row.content or "" for row in stored if _stamp(row.metadata) == stamp),
            *(m.content for m in queued if _stamp(m.metadata) == stamp),
        ]

    async def handed_turns(self) -> list[dict[str, Any]]:
        """The turns handed to the executor for the scenario's chats since
        the last look."""
        return await self._turns.taken(self.chats)

    async def _name_workspace(self, owner: Account, chat_id: str) -> None:
        """Name the organization and team the chat was made in after its
        owner, wherever the records show them, unless they have a name: a
        team organization a scenario made has its own."""
        row = await prisma.models.ChatSession.prisma().find_unique(
            where={"id": chat_id}
        )
        assert row is not None
        if row.organizationId and row.organizationId not in self._names:
            self.name(row.organizationId, f"<{owner.label}'s organization>")
        if row.teamId and row.teamId not in self._names:
            self.name(row.teamId, f"<{owner.label}'s team>")

    async def start(
        self,
        sender: Account,
        chat_id: str,
        text: str,
        *,
        headers: dict[str, str] | None = None,
        **body: Any,
    ) -> dict[str, Any]:
        """A send that must start a new turn, for the state a scenario needs."""
        answer = await self.send(sender, chat_id, {"message": text, **body}, headers)
        assert answer["status"] == 200, answer
        assert opens_a_turn(answer["stream"]), answer
        return answer

    async def send(
        self,
        sender: Account | None,
        chat_id: str,
        body: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return await self.request(
            sender, "POST", f"/api/chat/sessions/{chat_id}/stream", body, headers
        )

    async def finish_turn(
        self, owner: Account, chat_id: str, reply: str | None = None
    ) -> None:
        """End the chat's running turn as the executor does: its reply saved,
        then the turn marked completed."""
        running, _ = await stream_registry.get_active_session(chat_id, owner.user_id)
        assert running is not None, "the chat has no running turn to finish"
        if reply is not None:
            await append_and_save_message(
                chat_id, ChatMessage(role="assistant", content=reply)
            )
        await stream_registry.mark_session_completed(chat_id, turn_id=running.turn_id)
        await self._settle()

    async def spend_the_days_allowance(self, account: Account) -> None:
        """Spend as much today as the platform allows ``account`` in a day, on
        their own counters (no organization names a team's).

        The day's counter is keyed by its UTC date, so the platform's clock
        stays at noon for the rest of the scenario: a run that crossed
        midnight would check the next day's empty counter."""
        self.environment.setattr(rate_limit, "datetime", _Noon)
        config = ChatConfig()
        daily, _, _ = await entitlement_limits.get_global_rate_limits(
            account.user_id,
            config.daily_cost_limit_microdollars,
            config.weekly_cost_limit_microdollars,
        )
        await record_cost_usage(account.user_id, daily)

    async def spend_the_days_allowance_in(
        self, account: Account, workspace: Workspace
    ) -> None:
        """Spend as much today as ``workspace``'s organization allows
        ``account`` in a day, as Otto's turns there record it; their own
        allowance stays untouched. The clock stays at noon, as above."""
        self.environment.setattr(rate_limit, "datetime", _Noon)
        config = ChatConfig()
        daily, _, _ = await entitlement_limits.get_global_rate_limits(
            account.user_id,
            config.daily_cost_limit_microdollars,
            config.weekly_cost_limit_microdollars,
            workspace.org_id,
        )
        await persist_and_record_usage(
            session=None,
            user_id=account.user_id,
            prompt_tokens=1,
            completion_tokens=1,
            cost_usd=daily / 1_000_000,
            org_id=workspace.org_id,
        )
        # Its cost log is written in the background; it lands now, so the
        # cleanup finds it and nothing writes for a deleted account.
        await drain_pending_cost_logs(timeout=SETTLE_SECONDS)

    async def observe(
        self,
        sender: Account | None,
        chat_id: str,
        body: dict[str, Any],
        *,
        reader: Account | None,
        headers: dict[str, str] | None = None,
        reader_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """The send under test: what the sender got, the turns it handed the
        executor, and the chat as ``reader`` (its owner) reads it afterwards,
        from where ``reader_headers`` say."""
        await self._turns.taken(self.chats)
        observed: dict[str, Any] = {
            "answer": await self.send(sender, chat_id, body, headers),
            "turns": await self._turns.taken(self.chats),
        }
        if reader is not None:
            observed["chat"] = await self.read_chat(reader, chat_id, reader_headers)
        return self.recorded(observed)

    async def observe_create(
        self,
        creator: Account,
        body: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """The create under test: what the creator got, and the chat it made
        as they then load it."""
        observed: dict[str, Any] = {
            "answer": await self.request(
                creator, "POST", "/api/chat/sessions", body, headers
            )
        }
        if observed["answer"]["status"] == 200:
            chat_id = observed["answer"]["body"]["id"]
            self.chats.add(chat_id)
            if chat_id not in self._names:
                self.name(chat_id, "<new chat>")
            await self._name_workspace(creator, chat_id)
            observed["chat"] = await self.read_chat(creator, chat_id, headers)
        return self.recorded(observed)

    async def read_chat(
        self,
        reader: Account,
        chat_id: str,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """The chat as the web chat loads it: its messages and running turn,
        and the follow-ups queued for that turn."""
        path = f"/api/chat/sessions/{chat_id}"
        return {
            "session": await self.request(reader, "GET", path, headers=headers),
            "queued_follow_ups": await self.request(
                reader, "GET", f"{path}/messages/pending", headers=headers
            ),
        }

    async def request(
        self,
        account: Account | None,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """One request as ``account`` (signed out for None), answered as a
        browser reads it."""
        if account is None:
            app.dependency_overrides.pop(get_jwt_payload, None)
        else:
            app.dependency_overrides[get_jwt_payload] = account.claims
        async with self._client.stream(
            method, path, json=body, headers=headers or {}
        ) as response:
            answer: dict[str, Any] = {
                "status": response.status_code,
                "headers": {
                    name: value
                    for name, value in sorted(response.headers.items())
                    if name not in UNRECORDED_HEADERS
                },
            }
            if response.headers.get("content-type", "").startswith("text/event-stream"):
                answer["stream"] = await read_frames(response)
            else:
                raw = await response.aread()
                answer["body"] = json.loads(raw) if raw else None
        await self._settle()
        return answer

    def recorded(self, value: Any) -> Any:
        """``value`` with every id and time named by what it is, keys sorted."""
        return recorded(value, self._names)

    async def _settle(self) -> None:
        """Wait out the background work the app started for these accounts,
        chats and experts, such as a morning briefing's registration or a
        hire's setup. Work still running after ``SETTLE_SECONDS`` is cancelled,
        so none outlives the scenario, and fails it."""
        # A task's name carries an id whole or its first 12 characters.
        mine = {key[:12] for key in (*self._users, *self.chats, *self._experts)}
        tasks = [
            task
            for task in list(_background_tasks)
            if any(key in task.get_name() for key in mine)
        ]
        if not tasks:
            return
        _, running = await asyncio.wait(tasks, timeout=SETTLE_SECONDS)
        if running:
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)
            names = ", ".join(sorted(task.get_name() for task in running))
            raise AssertionError(
                f"background work still running after {SETTLE_SECONDS} s: {names}"
            )

    async def _stop_listeners(self) -> None:
        """Stop the stream listeners of the scenario's chats still reading
        when it ends.

        The chat stream route stops its turn's listener when the stream's
        generator closes. A browser that leaves only drops that generator, and
        on Python 3.11 it can stay open until the loop shuts down. With no
        executor to end a turn, its listener then polls Redis until the
        session's event loop closes and cuts it off mid-command, which leaves
        the loop's Redis client open and fails the session's last test.
        Collecting closes the dropped generators, as a running app eventually
        does. Every listener of the scenario's chats still reading after that
        is cancelled; another test's listeners are left to that test, so the
        sweep holds wherever it runs in its shard. A cancel that doesn't land
        is sent again; a listener still reading after ``SETTLE_SECONDS`` fails
        the scenario."""
        gc.collect()
        for _ in range(3):
            await asyncio.sleep(0)  # let the closes the collection scheduled run
        deadline = asyncio.get_running_loop().time() + SETTLE_SECONDS
        while listeners := _running_listeners(self.chats):
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError(
                    f"{len(listeners)} stream listener(s) still reading after "
                    f"{SETTLE_SECONDS} s of cancels"
                )
            for task in listeners:
                task.cancel()
            await asyncio.wait(listeners, timeout=1)

    async def _delete_everything(self) -> None:
        sessions = prisma.models.ChatSession.prisma()
        await sessions.delete_many(where={"userId": {"in": self._users}})
        # The experts the scenario hired, and its roster templates; any other
        # expert of its accounts goes with them.
        await prisma.models.Expert.prisma().delete_many(
            where={"id": {"in": [*self._experts, *self._templates]}}
        )
        await prisma.models.AgentPreset.prisma().delete_many(
            where={"userId": {"in": self._users}}
        )
        await prisma.models.LibraryAgent.prisma().delete_many(
            where={"userId": {"in": self._users}}
        )
        # Deleting an account keeps its cost logs, with no account.
        await prisma.models.PlatformCostLog.prisma().delete_many(
            where={"userId": {"in": self._users}}
        )
        await prisma.models.User.prisma().delete_many(where={"id": {"in": self._users}})
        await prisma.models.Organization.prisma().delete_many(
            where={"id": {"in": self._orgs}}
        )
        # Only a Local PC app this scenario registered; its tokens went with
        # their accounts.
        if self._local_pc_app is not None:
            await prisma.models.OAuthApplication.prisma().delete_many(
                where={"id": self._local_pc_app}
            )


def _running_listeners(chats: set[str]) -> list[asyncio.Task[Any]]:
    """Every task reading the stream of one of *chats* for a subscriber,
    whether or not the registry still lists it. An unsubscribe takes the
    listener out of the registry before it cancels it, so one whose cancel
    didn't land reads on unlisted."""
    listener = stream_registry._without_child_spans.__code__
    return [
        task
        for task in asyncio.all_tasks()
        if not task.done()
        and getattr(task.get_coro(), "cr_code", None) is listener
        and _listened_chat(task) in chats
    ]


def _listened_chat(task: asyncio.Task[Any]) -> str:
    """The chat a listener task reads: the ``session_id`` its inner
    ``_stream_listener`` was called with. A listener that keeps none there
    fails the scenario: the registry's listener has changed shape, and the
    scenario's own listeners would be left reading."""
    outer = task.get_coro()
    inner = (
        inspect.getcoroutinelocals(outer).get("listener")
        if inspect.iscoroutine(outer)
        else None
    )
    chat = (
        inspect.getcoroutinelocals(inner).get("session_id")
        if inspect.iscoroutine(inner)
        else None
    )
    if chat is None:
        raise AssertionError(f"A stream listener keeps no chat id: {task!r}")
    return chat


def _restore_overrides(overrides: dict[Any, Any]) -> None:
    app.dependency_overrides.clear()
    app.dependency_overrides.update(overrides)


def _stamp(metadata: Any) -> Any:
    """The outside app a message's metadata names, if any."""
    return (metadata or {}).get("client")

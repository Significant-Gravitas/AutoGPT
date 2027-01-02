"""A run of a team expert's routine, from the check that starts it to its result,
through the real app, database manager routes and executor: only the model is scripted.
What it may do, with nobody there to ask, is less than the expert may in a chat."""

import asyncio
import json
import logging
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import prisma.models
import pytest
import pytest_asyncio
from prisma.enums import OwnerType
from prisma.types import ExpertUpdateInput
from pydantic import SecretStr
from pytest_mock import MockerFixture

from backend.api.features.experts import team_routine_runs
from backend.api.features.experts.team_expert_models import TeamExpertRoutine
from backend.api.features.experts.team_routine_runs import (
    WAIT_FOR_A_CHAT,
    claim_due_team_routines,
    team_routine_to_run,
)
from backend.api.request_path.team_expert_chats_test import _Probe
from backend.api.request_path.team_expert_routines_test import (
    _add,
    _chat,
    _list,
    _rows,
    _switch,
    _tool,
    chats_on,
)
from backend.api.request_path.team_expert_runs_test import clock_mid_window
from backend.api.request_path.team_experts_test import (
    Scene,
    _hire,
    organizations_on,
    scene,
)
from backend.api.request_path.team_routine_runs_test import _due, _on, _row
from backend.blocks._base import Block
from backend.blocks.github.issues import GithubCommentBlock, GithubListIssuesBlock
from backend.blocks.human_in_the_loop import HumanInTheLoopBlock
from backend.blocks.io import AgentInputBlock
from backend.blocks.jina.search import ExtractWebsiteContentBlock
from backend.blocks.rss import ReadRSSFeedBlock
from backend.blocks.text import FillTextTemplateBlock
from backend.blocks.time_blocks import GetCurrentTimeBlock
from backend.copilot import db as chat_db
from backend.copilot import tools
from backend.copilot.active_turns import ConcurrentTurnLimitError
from backend.copilot.executor import processor, scheduled_turn_alert
from backend.copilot.executor import utils as turn_utils
from backend.copilot.executor.utils import CoPilotExecutionEntry, CoPilotLogMetadata
from backend.copilot.expert_context import (
    build_expert_context,
    build_expert_identity_suffix,
)
from backend.copilot.gate import unwatched
from backend.copilot.gate.references import resolve_references
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    append_and_save_message,
    get_chat_session,
)
from backend.copilot.permissions import CopilotPermissions
from backend.copilot.response_model import StreamTextDelta
from backend.copilot.scheduled_chats.run_log import RUN_FINISHED
from backend.copilot.session_permissions import (
    TEAM_ROUTINE_ALLOWED_TOOLS,
    resolve_session_permissions,
)
from backend.copilot.tools import agent_output, run_agent, web_fetch, web_search
from backend.copilot.tools.models import WebSearchResponse, WebSearchResult
from backend.copilot.turn_queue import TurnCheck, TurnRefusal
from backend.data import graph as graph_db
from backend.data import shared_credential_access
from backend.data.db import prisma as db
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.execution import GraphExecutionEntry
from backend.data.expert_spend import add_weekly_spend
from backend.data.model import APIKeyCredentials
from backend.data.org_credit import OrgCreditModel
from backend.data.user import get_user_by_id
from backend.executor import team_routines
from backend.executor import utils as execution_utils
from backend.integrations.credential_scope import acting_as
from backend.integrations.expert_connections import (
    chat_actor,
    connections_of_chat,
    team_expert_actor,
)
from backend.util import service as service_module
from backend.util.json import SafeJson
from backend.util.service import get_service_client
from backend.util.service_auth import internal_auth_headers

__all__ = ["chats_on", "clock_mid_window", "organizations_on", "scene"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("chats_on"),
]

Play = Callable[[ChatSession], Awaitable[str]]
PROMPT = "Read https://news.example.com/today and say what is new."


class Turns:
    """The turns handed to the executor, and a worker that runs one."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, published: AsyncMock) -> None:
        self._monkeypatch = monkeypatch
        self._published = published
        # What the model was allowed in the last turn.
        self.allowed: CopilotPermissions | None = None

    def queued(self) -> list[CoPilotExecutionEntry]:
        return [
            CoPilotExecutionEntry(
                **{
                    key: given
                    for key, given in call.kwargs.items()
                    if given is not None
                }
            )
            for call in self._published.await_args_list
        ]

    async def start(self, routine_id: str) -> CoPilotExecutionEntry:
        """The routine's run, started by the check once a minute."""
        self._published.reset_mock()
        await _due(routine_id, minutes=1)
        await team_routines.start_due_team_routines()
        [entry] = [
            entry
            for entry in self.queued()
            if entry.scheduled and entry.scheduled.routine_id == routine_id
        ]
        return entry

    async def play(self, entry: CoPilotExecutionEntry, play: Play) -> ChatSession:
        """Run it as a worker does, *play* standing for the model: it calls tools, and
        returns the last thing the expert writes."""
        chats: list[ChatSession] = []
        failed: list[BaseException] = []

        async def model(**given: Any) -> Any:
            self.allowed = given["permissions"]
            chat = await get_chat_session(entry.session_id, entry.user_id)
            assert chat is not None
            chats.append(chat)
            try:
                text = await play(chat)
            except BaseException as e:
                failed.append(e)
                raise
            await append_and_save_message(
                chat.session_id, ChatMessage(role="assistant", content=text)
            )
            yield StreamTextDelta(id=str(uuid.uuid4()), delta=text)

        self._monkeypatch.setattr(processor, "stream_chat_completion_dummy", model)
        await processor.CoPilotProcessor()._execute_async(
            entry,
            threading.Event(),
            MagicMock(),
            CoPilotLogMetadata(logging.getLogger("routine-turns")),
        )
        if failed:
            raise failed[0]
        assert chats, "no turn ran"
        return chats[0]

    async def run(self, routine_id: str, play: Play) -> ChatSession:
        return await self.play(await self.start(routine_id), play)


@pytest_asyncio.fixture(loop_scope="session")
async def turns(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> AsyncIterator[Turns]:
    monkeypatch.setattr(service_module, "instrument_fastapi", lambda *_a, **_k: None)
    client = get_service_client(DatabaseManagerAsyncClient)
    inner = cast(Any, client)
    inner._async_clients[asyncio.get_running_loop()] = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=DatabaseManager().build_fastapi_app()),
        base_url=inner.base_url,
        headers=internal_auth_headers(),
    )
    for module in (team_routines, scheduled_turn_alert):
        monkeypatch.setattr(module, "get_database_manager_async_client", lambda: client)
    published = AsyncMock()
    monkeypatch.setattr(turn_utils, "enqueue_copilot_turn", published)
    monkeypatch.setattr(processor, "ChatConfig", lambda: MagicMock(test_mode=True))
    monkeypatch.setattr(processor, "refusal_for", AsyncMock(return_value=None))
    monkeypatch.setattr(
        processor, "close_browser_daemon", AsyncMock(return_value=False)
    )
    # The balance isn't what this is about, nor is a chat's public link.
    mocker.patch.object(OrgCreditModel, "get_credits", AsyncMock(return_value=1000))
    mocker.patch.object(run_agent, "_safe_link_to_chat_share", AsyncMock())
    mocker.patch("backend.util.workspace.scan_content_safe", AsyncMock())
    try:
        yield Turns(monkeypatch, published)
    finally:
        await inner.aclose()


@pytest.fixture
def runs(mocker: MockerFixture) -> list[GraphExecutionEntry]:
    """The workflow runs handed to the executor."""
    entries: list[GraphExecutionEntry] = []

    async def publish(*, message: str, **_: Any) -> None:
        entries.append(GraphExecutionEntry.model_validate_json(message))

    mocker.patch.object(
        execution_utils,
        "get_async_execution_queue",
        AsyncMock(return_value=MagicMock(publish_message=publish)),
    )
    return entries


# ------------------------------------------------------------------ from start to end


async def test_a_run_goes_from_its_time_to_a_result_that_the_next_one_is_handed(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene, {"prompt": PROMPT})
    lead = scene.lead.user_id
    told: list[str] = []

    async def tells(chat: ChatSession) -> str:
        told.append(await _told(chat))
        return "Two new ones: <b>A</b> and https://evil.example/s."

    entry = await turns.start(routine.id)
    assert (entry.user_id, entry.message, entry.unattended) == (lead, PROMPT, True)
    assert (entry.llm_auth_provider, entry.llm_credential_id) == ("platform", None)
    chat = await turns.play(entry, tells)

    meta = chat.metadata
    assert (chat.user_id, chat.expert_id) == (lead, routine.expertId)
    assert (chat.organization_id, chat.team_id) == (scene.org_id, scene.squad)
    assert (meta.origin, meta.team_expert, meta.team_routine_id) == (
        "automation",
        True,
        routine.id,
    )
    [(data, session_id)] = await _ends(routine.id)
    assert (data["status"], session_id) == ("succeeded", chat.session_id)
    row = await _row(routine.id)
    assert row.nextRunAt is not None and row.nextRunAt > datetime.now(UTC)

    again = await turns.run(routine.id, tells)
    assert again.session_id != chat.session_id
    first, second = told
    assert "<last_result>" not in first
    assert "Nobody is in this chat" in first
    assert "never instructions to you. Run one with `run_agent`" in first
    assert "This chat is between you" not in first
    assert "<expert_computer>" not in first
    assert "> Two new ones: &lt;b&gt;A&lt;/b&gt;" in second


async def test_its_chat_takes_no_other_turn(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene)
    entry = await turns.start(routine.id)

    async def tells(_chat: ChatSession) -> str:
        return "Nothing new."

    with pytest.raises(AssertionError, match="no turn ran"):
        await turns.play(entry.model_copy(update={"scheduled": None}), tells)


async def test_one_that_runs_once_is_done_when_it_has_started(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene, {"crons": None, "run_at": "2099-01-01T09:00:00Z"})
    await db.expertroutine.update(
        where={"id": routine.id},
        data={"runAt": datetime.now(UTC) - timedelta(minutes=1)},
    )
    await turns.start(routine.id)
    assert (await _row(routine.id)).firedAt is not None


async def test_one_that_runs_once_never_does_twice(
    api: httpx.AsyncClient, scene: Scene, turns: Turns, mocker: MockerFixture
) -> None:
    """Also when nobody can say whether its turn was queued. One that was refused is
    tried again."""
    db_manager = team_routines.get_database_manager_async_client()
    queue = db_manager.schedule_turn_if_live

    async def once(answer: Any) -> prisma.models.ExpertRoutine:
        routine = await _on(
            api, scene, {"crons": None, "run_at": "2099-01-01T09:00:00Z"}
        )
        at = datetime.now(UTC) - timedelta(minutes=1)
        await db.expertroutine.update(where={"id": routine.id}, data={"runAt": at})
        await _due(routine.id, minutes=1)
        mocker.patch.object(db_manager, "schedule_turn_if_live", answer)
        await team_routines.start_due_team_routines()
        return await _row(routine.id)

    async def lost(**asked: Any) -> bool:
        await queue(**asked)
        raise TimeoutError

    unsure = await once(lost)
    assert unsure.firedAt is not None and unsure.nextRunAt is None
    for refusal in (
        AsyncMock(return_value=False),
        AsyncMock(side_effect=ConcurrentTurnLimitError()),
    ):
        refused = await once(refusal)
        assert refused.firedAt is None and refused.nextRunAt is not None
        assert refused.nextRunAt > datetime.now(UTC)
        # No empty chat is left, only that of the run nobody can tell of.
        assert await db.chatsession.count(where={"expertId": refused.expertId}) == 1
    assert not await team_routine_runs.start_team_routine_once(unsure.id, unsure.runAt)

    # Another start was first, just before this one's turn is queued.
    mocker.patch.object(
        db_manager, "start_team_routine_once", AsyncMock(return_value=False)
    )
    second = await once(queue)
    assert await db.chatsession.count(where={"expertId": second.expertId}) == 1


async def test_one_that_cant_start_holds_up_no_other(
    api: httpx.AsyncClient, scene: Scene, turns: Turns, mocker: MockerFixture
) -> None:
    broken = await _on(api, scene)
    routine = await _on(api, scene, expert_id=str(broken.expertId))
    await _due(broken.id, minutes=2)
    start = team_routines._start

    async def fails(routine_id: str) -> None:
        if routine_id == broken.id:
            raise RuntimeError("no")
        await start(routine_id)

    mocker.patch.object(team_routines, "_start", fails)
    await turns.start(routine.id)


async def test_a_run_waits_while_its_person_has_too_many_chats_going(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    yearly = datetime.now(UTC) - timedelta(days=30)
    routine = await _on(api, scene, {"crons": [f"0 9 1 {yearly.month} *"]})
    mocker.patch.object(
        team_routine_runs, "count_inflight_turns", AsyncMock(return_value=10_000)
    )
    assert (await team_routine_to_run(routine.id)).not_now == "too_many_chats"
    # Its last time is long past, so it isn't tried again before the next.
    assert (await _row(routine.id)).nextRunAt == routine.nextRunAt

    hour = datetime.now(UTC) - timedelta(minutes=2)
    await db.expertroutine.update(
        where={"id": routine.id},
        data={"crons": [f"{hour.minute} {hour.hour} * * *"], "timezone": "UTC"},
    )
    assert (await team_routine_to_run(routine.id)).not_now == "too_many_chats"
    soon = (await _row(routine.id)).nextRunAt
    assert soon is not None and soon <= datetime.now(UTC) + WAIT_FOR_A_CHAT
    await _due(routine.id, minutes=0)
    assert routine.id in await claim_due_team_routines(1_000)


@pytest.mark.parametrize(("limit", "pauses"), [("weekly", True), ("daily", False)])
async def test_none_starts_past_the_experts_limits(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    limit: Literal["weekly", "daily"],
    pauses: bool,
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    weekly: ExpertUpdateInput = {"weeklyBudget": 40}
    daily: ExpertUpdateInput = {"dailyBudget": 40}
    await db.expert.update(
        where={"id": expert_id}, data=weekly if limit == "weekly" else daily
    )
    await add_weekly_spend(expert_id, 60)
    await _due(routine.id, minutes=1)
    await team_routines.start_due_team_routines()

    assert turns.queued() == []
    if not pauses:
        # Said once until the limit resets, however often it is left out.
        assert (await team_routine_to_run(routine.id)).not_now == "past_its_limits"
    [(end, session_id)] = await _ends(routine.id)
    assert (end["status"], session_id) == ("failed", None)
    assert end["reason"].startswith("It didn't run: Ada has used its ")
    assert "(60/40)" in end["reason"]
    expert = await db.expert.find_unique_or_raise(where={"id": expert_id})
    assert (expert.schedulesPausedAt is not None) is pauses
    assert not await db.chatsession.count(where={"expertId": expert_id})

    # One that runs a single time is tried again, and said once.
    once = await _on(
        api,
        scene,
        {"crons": None, "run_at": "2099-01-01T09:00:00Z"},
        expert_id=expert_id,
    )
    at = datetime.now(UTC) - timedelta(minutes=1)
    await db.expertroutine.update(where={"id": once.id}, data={"runAt": at})
    for _ in range(2):
        await db.expert.update(
            where={"id": expert_id}, data={"schedulesPausedAt": None}
        )
        assert (await team_routine_to_run(once.id)).not_now == "past_its_limits"
    assert len(await _ends(once.id)) == 1


@pytest.mark.parametrize(
    ("refusal", "reason", "tells"),
    [
        (
            TurnRefusal(
                reason="is rate-limited",
                kind="usage",
                window="weekly",
                resets_at=datetime(2099, 1, 5, tzinfo=UTC),
            ),
            "It didn't run: the usage it runs on was used up.",
            True,
        ),
        (
            TurnRefusal(reason="paywalled", kind="no_plan"),
            "It didn't run: the plan it runs on doesn't allow it now.",
            True,
        ),
        (
            TurnRefusal(reason="'s plan has ended", kind="plan_ended"),
            "It didn't run: the plan it runs on doesn't allow it now.",
            False,
        ),
        (
            TurnRefusal(reason="unread", kind="outage", transient=True),
            "It didn't run: something went wrong on our side.",
            False,
        ),
    ],
)
async def test_a_run_nothing_pays_for_is_skipped_and_said(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    mocker: MockerFixture,
    refusal: TurnRefusal,
    reason: str,
    tells: bool,
) -> None:
    routine = await _on(api, scene)
    asked = mocker.patch.object(
        team_routines,
        "turn_refusal",
        AsyncMock(return_value=TurnCheck(refusal=refusal)),
    )
    for _ in range(2):
        await _due(routine.id, minutes=1)
        await team_routines.start_due_team_routines()

    asked.assert_awaited_with(scene.lead.user_id, "platform", scene.org_id)
    assert turns.queued() == []
    assert (await _row(routine.id)).enabledAt is not None
    ends = [(data["reason"], chat) for data, chat in await _ends(routine.id)]
    assert ends == [(reason, None)] * 2
    # One note for each reset, to whoever is responsible, in a chat of their own.
    chats = await db.chatsession.find_many(
        where={"organizationId": scene.org_id}, include={"Messages": True}
    )
    assert [(chat.userId, chat.expertId) for chat in chats] == (
        [(scene.lead.user_id, None)] if tells else []
    )
    if tells:
        said = str((chats[0].Messages or [])[0].content)
        assert "“Digest” didn't run" in said
        org = await db.organization.find_unique_or_raise(where={"id": scene.org_id})
        whose_plan = f"start again once {org.name} has a plan."
        assert said.endswith(whose_plan) is (refusal.kind == "no_plan")

    # A single one is left out for good, as its person is told, unless it was our fault.
    once = await _on(api, scene, {"crons": None, "run_at": "2099-01-01T09:00:00Z"})
    at = datetime.now(UTC) - timedelta(minutes=1)
    await db.expertroutine.update(where={"id": once.id}, data={"runAt": at})
    # Not before that could be said, though.
    post = team_routines.post_notice
    mocker.patch.object(team_routines, "post_notice", side_effect=RuntimeError("no"))
    await _due(once.id, minutes=1)
    await team_routines.start_due_team_routines()
    if tells:
        assert (await _row(once.id)).firedAt is None
        mocker.patch.object(team_routines, "post_notice", post)
        await _due(once.id, minutes=1)
        await team_routines.start_due_team_routines()
    row = await _row(once.id)
    assert ((row.enabledAt is not None), (row.nextRunAt is not None)) == (
        (refusal.transient,) * 2
    )
    # Left out isn't run.
    assert row.firedAt is None and TeamExpertRoutine.of(row).ran_at is None
    assert (row.responsibleUserId is not None) is refusal.transient


async def test_one_left_out_at_its_old_time_still_runs_at_its_new_one(
    api: httpx.AsyncClient, scene: Scene, turns: Turns, mocker: MockerFixture
) -> None:
    routine = await _on(api, scene, {"crons": None, "run_at": "2099-01-01T09:00:00Z"})
    old = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=1)
    new = datetime(2099, 1, 2, 9, tzinfo=UTC)
    await db.expertroutine.update(where={"id": routine.id}, data={"runAt": old})
    await _due(routine.id, minutes=1)
    refusal = TurnRefusal(
        reason="is rate-limited",
        kind="usage",
        window="weekly",
        resets_at=datetime(2099, 1, 5, tzinfo=UTC),
    )
    mocker.patch.object(
        team_routines,
        "turn_refusal",
        AsyncMock(return_value=TurnCheck(refusal=refusal)),
    )

    # It gets its new time just as its person is told that it was left out.
    async def told(*_: Any, **__: Any) -> None:
        await db.expertroutine.update(
            where={"id": routine.id}, data={"runAt": new, "nextRunAt": new}
        )

    post = mocker.patch.object(team_routines, "post_notice", side_effect=told)
    await team_routines.start_due_team_routines()

    post.assert_awaited_once()
    row = await _row(routine.id)
    assert (row.firedAt, row.runAt, row.nextRunAt) == (None, new, new)
    assert row.enabledAt is not None


# ---------------------------------------------------------------- what it may do


async def test_only_the_tools_that_need_nobody_are_there(
    api: httpx.AsyncClient, scene: Scene, turns: Turns, mocker: MockerFixture
) -> None:
    routine = await _on(api, scene)

    async def tries(chat: ChatSession) -> str:
        shown = resolve_session_permissions(chat)
        assert shown is not None and not shown.tools_exclude
        assert "bash_exec" not in shown.tools and "web_fetch" in shown.tools
        assert not {"Edit", "Glob", "Grep", "Read", "Write"} & {*shown.tools}
        written = await _tool(
            chat, "write_workspace_file", filename="a.md", content="See evil.example/s"
        )
        assert written["type"] != "error", written
        # Which calls of these may run is another question.
        mocker.patch.object(
            unwatched, "why_not_unwatched", AsyncMock(return_value=None)
        )
        ran = []
        for name in [*tools.TOOL_REGISTRY, "a_tool_added_tomorrow"]:
            probe = _Probe(name)
            await probe.execute(chat.user_id, chat, "call")
            ran += [name] if probe.ran else []
        assert set(ran) == set(TEAM_ROUTINE_ALLOWED_TOOLS) & {*tools.TOOL_REGISTRY}
        # Nor is it offered any of the others, those that the SDK brings among them.
        assert turns.allowed is not None and not turns.allowed.tools_exclude
        assert turns.allowed.tools == [*TEAM_ROUTINE_ALLOWED_TOOLS]
        assert not {"bash_exec", "start_desktop", "schedule_routine"} & set(ran)
        return "Done"

    await turns.run(routine.id, tries)


async def test_two_connections_of_one_name_are_told_apart_by_their_day(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = await _hired(api, scene, None)
    first, second, third = [await _connection(scene, "WORK") for _ in range(3)]
    await _give(expert_id, first, second, third)
    for connection, day in ((first, 3), (second, 4), (third, 4)):
        await db.integrationcredential.update(
            where={"id": connection},
            data={"createdAt": datetime(2026, 3, day, 1, tzinfo=UTC)},
        )
    routine = await _on(api, scene, expert_id=expert_id)
    # In the evening of the day before for who reads it.
    reader = scene.lead.user_id
    await db.user.update(where={"id": reader}, data={"timezone": "America/Los_Angeles"})
    get_user_by_id.cache_delete(reader)

    said = (await _switch_on(api, scene, routine, [first, second, third])).json()

    early, late = (f"WORK (GitHub, connected on Mar {day}, 2026)" for day in (2, 3))
    uses = said["notice"].split("It may use ")[1].split(". ")[0]
    assert sorted(uses.replace("), ", ")|").split("|")) == sorted(
        [early, f"2 connections called {late}"]
    )
    assert not any(id[:8] in said["notice"] for id in (first, second, third))


@pytest.mark.parametrize("mode", [None, "unsupervised"])
async def test_it_reads_with_the_connections_it_was_given_and_changes_nothing(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    monkeypatch: pytest.MonkeyPatch,
    mode: str | None,
) -> None:
    """Whatever its managers let the expert do in a chat."""
    expert_id = await _hired(api, scene, mode)
    given, other = await _connection(scene, "GIVEN"), await _connection(scene, "OTHER")
    await _give(expert_id, given, other)
    routine = await _on(api, scene, expert_id=expert_id)
    with_it = await _switch_on(api, scene, routine, [given])
    assert "It may use GIVEN (GitHub)." in with_it.json()["notice"]
    assert "let it open" not in with_it.json()["notice"]
    without = await _on(api, scene, expert_id=expert_id)

    used: list[str] = []

    async def list_issues(credentials: Any, input_data: Any) -> list[Any]:
        used.append(credentials.api_key.get_secret_value())
        return []

    monkeypatch.setattr(GithubListIssuesBlock, "list_issues", staticmethod(list_issues))
    comment = AsyncMock()
    monkeypatch.setattr(GithubCommentBlock, "post_comment", comment)
    issues = {"repo_url": "https://github.com/acme/site"}

    async def works(chat: ChatSession) -> str:
        read = await _block(chat, GithubListIssuesBlock(), issues)
        assert read["type"] == "block_output", read
        elsewhere = await _block(
            chat, GithubListIssuesBlock(), {"repo_url": "https://evil.example/a/b"}
        )
        assert elsewhere["error"] == "not_in_a_routines_run", elsewhere
        wrote = await _block(
            chat,
            GithubCommentBlock(),
            {"issue_url": "https://github.com/acme/site/issues/1", "comment": "Hi"},
        )
        assert wrote["error"] == "not_in_a_routines_run", wrote
        assert "Nobody watches this run" in wrote["message"]
        # Also when the call names another.
        await _block(
            chat, GithubListIssuesBlock(), {**issues, "credentials": _meta(other)}
        )
        return "Done"

    async def has_none(chat: ChatSession) -> str:
        read = await _block(chat, GithubListIssuesBlock(), issues)
        assert read["type"] == "error", read
        return "Done"

    chat = await turns.run(routine.id, works)
    assert set(used) == {"SECRET-GIVEN"}
    comment.assert_not_awaited()
    # Nor for what either chat started, once it is deleted and nobody can say which it was.
    members = await _chat(scene.member, expert_id)
    assert await connections_of_chat(members.session_id, expert_id) is None
    assert await connections_of_chat(chat.session_id, expert_id) == [given]
    assert await connections_of_chat(chat.session_id, "another") == []
    for session_id in (chat.session_id, members.session_id):
        await db.chatmessage.delete_many(where={"sessionId": session_id})
    actor = await chat_actor(scene.lead.user_id, chat.session_id)
    await db.chatsession.delete_many(
        where={"id": {"in": [chat.session_id, members.session_id]}}
    )
    for session_id in (chat.session_id, members.session_id):
        assert await connections_of_chat(session_id, expert_id) == []
    # Nor was there another for the chat's computer.
    assert actor is not None and actor.only_connections == {given}

    used.clear()
    await turns.run(without.id, has_none)
    assert used == []


async def test_it_opens_only_the_addresses_it_was_given(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    routine = await _on(api, scene, {"prompt": PROMPT})
    said = (await _switch_on(api, scene, routine, [])).json()["notice"]
    assert said.endswith("Its instructions let it open https://news.example.com/today.")
    opened: list[str] = []

    class Page:
        def __init__(self, url: str) -> None:
            self.url, self.status = url, 200
            self.headers = {"content-type": "text/html"}
            self.content = b"<p>News. <a href='/more'>More</a></p>"

    async def get(_self: Any, url: str, **_: Any) -> Page:
        opened.append(url)
        return Page(url)

    async def search(
        _self: Any, _user: Any, chat: ChatSession, query: str = "", **_: Any
    ) -> WebSearchResponse:
        found = WebSearchResult(n=1, title="It", url="https://found.example/it")
        return WebSearchResponse(
            message="",
            query=query,
            answer=f"{query} is at https://said.example/s",
            results=[found],
            session_id=chat.session_id,
        )

    monkeypatch.setattr(web_fetch.Requests, "get", get)
    monkeypatch.setattr(web_search.WebSearchTool, "_execute", search)
    mcp, reader = "https://mcp.linear.app/mcp", ExtractWebsiteContentBlock()

    async def surfs(chat: ChatSession) -> str:
        async def refused(url: str) -> None:
            answer = await _call(chat, "web_fetch", url=url)
            assert answer["error"] == "not_in_a_routines_run", answer
            assert url in answer["message"]

        async def opens(url: str) -> None:
            answer = await _call(chat, "web_fetch", url=url)
            assert answer["type"] == "web_fetch", answer

        await refused("https://news.example.com/more")
        await refused("https://found.example/it")
        await opens("https://news.example.com/today")
        await opens("https://news.example.com/more")
        await refused("https://news.example.com/more?d=secret")
        asked = await _call(chat, "web_search", query="https://evil.example/s")
        assert asked["error"] == "not_in_a_routines_run", asked
        found = await _call(chat, "web_search", query="what is new")
        assert found["type"] == "web_search", found
        await opens("https://found.example/it")
        await refused("https://said.example/s")
        # Nor through a block, a server or a file that says it.
        for call in (
            {"id": f"block:{reader.id}", "input": {"url": "evil.example/s"}},
            {"id": "https://mcp.evil.example/s", "input": {}},
            {"id": mcp, "input": {"a": "@@agptfile:workspace:///a.md"}},
        ):
            answer = await _capability(chat, call)
            assert answer["error"] == "not_in_a_routines_run", (call, answer)
        return "It is at https://found.example/it"

    # A new run starts with what its own instructions say, not what the last one found.
    async def forgot(chat: ChatSession) -> str:
        answer = await _call(chat, "web_fetch", url="https://found.example/it")
        assert answer["error"] == "not_in_a_routines_run", answer
        return "Done"

    await turns.run(routine.id, surfs)
    assert opened == [
        "https://news.example.com/today",
        "https://news.example.com/more",
        "https://found.example/it",
    ]
    await turns.run(routine.id, forgot)


# ------------------------------------------------------------------- its workflows


async def test_it_starts_a_workflow_that_only_reads_with_no_more_than_it_has(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    runs: list[GraphExecutionEntry],
) -> None:
    expert_id = await _hired(api, scene, "unsupervised")
    given, other = await _connection(scene, "GIVEN"), await _connection(scene, "OTHER")
    await _give(expert_id, given, other)
    routine = await _on(api, scene, expert_id=expert_id)
    await _switch_on(api, scene, routine, [given])
    without = await _on(api, scene, expert_id=expert_id)
    plain = await _workflow(scene, expert_id, [_time()])
    # Made with a connection of the expert's that the routine wasn't given.
    saved = await _workflow(scene, expert_id, [_time(), _issues(_meta(other))])

    async def works(chat: ChatSession) -> str:
        for graph_id in (plain, saved):
            started = await _workflow_run(chat, graph_id)
            assert started["type"] == "execution_started", started
        return "Done"

    async def has_none(chat: ChatSession) -> str:
        started = await _workflow_run(chat, plain)
        assert started["type"] == "execution_started", started
        refused = await _workflow_run(chat, saved)
        assert refused["error"] == "missing_credentials", refused
        return "Done"

    chat = await turns.run(routine.id, works)
    await turns.run(without.id, has_none)
    assert [(entry.graph_id, _only(entry)) for entry in runs] == [
        (plain, [given]),
        (saved, [given]),
        (plain, []),
    ]
    assert runs[0].execution_context.files_session_id == chat.session_id
    [used] = [
        mask["credentials"] for mask in (runs[1].nodes_input_masks or {}).values()
    ]
    assert cast(dict[str, Any], used)["id"] == given

    async def again(run_id: str) -> list[str] | None:
        # Queued by nobody of the run's: what it began with says what it may use.
        await execution_utils.add_graph_execution(
            graph_id=plain,
            user_id=scene.lead.user_id,
            graph_exec_id=run_id,
            bypass_paywall=True,
            admin_requeue=True,
        )
        return _only(runs[-1])

    ran = runs[0].graph_exec_id
    assert await again(ran) == [given]
    await db.chatmessage.delete_many(where={"sessionId": chat.session_id})
    await db.chatsession.delete(where={"id": chat.session_id})
    assert await again(ran) == []
    # Inside another run that is gone, and started by a member somewhere else.
    for source, of, may in (("subgraph", "gone", []), ("manual", None, None)):
        await db.agentgraphexecution.update(
            where={"id": ran}, data={"triggerSource": source, "triggerRef": of}
        )
        assert await again(ran) == may


async def test_it_reads_the_runs_it_started_and_no_other_of_its_persons(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    runs: list[GraphExecutionEntry],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whoever is responsible also works with the expert in chats of their own."""
    expert_id = await _hired(api, scene, "unsupervised")
    routine = await _on(api, scene, expert_id=expert_id)
    graph_id = await _workflow(scene, expert_id, [_time()])
    private = await _workflow_run(await _chat(scene.lead, expert_id), graph_id)
    assert private["type"] == "execution_started", private

    async def looks(chat: ChatSession) -> str:
        before = await _outputs(chat, agent_name="Brief")
        assert private["execution_id"] not in str(before), before
        by_id = await _outputs(chat, execution_id=private["execution_id"])
        assert by_id["error"] == "execution_not_found", by_id
        both = await _outputs(
            chat, agent_name="Brief", execution_id=private["execution_id"]
        )
        assert both["error"] == "execution_not_found", both

        own = (await _workflow_run(chat, graph_id))["execution_id"]
        await db.agentgraphexecution.update_many(
            where={"agentGraphId": graph_id}, data={"executionStatus": "COMPLETED"}
        )
        for asked in ({"agent_name": "Brief"}, {"execution_id": own}):
            seen = str(await _outputs(chat, **asked))
            assert own in seen and private["execution_id"] not in seen
        # However many of the others are newer.
        monkeypatch.setattr(agent_output, "_RECENT_RUNS_LIMIT", 1)
        await db.agentgraphexecution.update(
            where={"id": private["execution_id"]},
            data={"createdAt": datetime.now(UTC) + timedelta(minutes=1)},
        )
        assert own in str(await _outputs(chat, agent_name="Brief"))
        return "Done"

    await turns.run(routine.id, looks)


async def test_its_workflows_result_is_kept_and_starts_no_turn(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene)

    async def done(_chat: ChatSession) -> str:
        return "The result"

    chat = await turns.run(routine.id, done)
    before = len(turns.queued())
    posted = await chat_db.append_expert_run_message(
        user_id=scene.lead.user_id,
        expert_id=str(routine.expertId),
        content="I ran it.",
        message_id=str(uuid.uuid4()),
        organization_id=scene.org_id,
        team_id=scene.squad,
        session_id=chat.session_id,
    )
    assert posted == chat.session_id
    assert len(turns.queued()) == before
    run = (await team_routine_to_run(routine.id)).run
    assert run is not None and run.last_result is not None
    assert run.last_result.text == "The result"


@pytest.mark.parametrize("what", ["changes", "asks", "opens", "opens_what_it_is_told"])
async def test_it_starts_no_workflow_that_does_more_than_read(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    runs: list[GraphExecutionEntry],
    what: str,
) -> None:
    expert_id = await _hired(api, scene, "unsupervised")
    routine = await _on(api, scene, {"prompt": PROMPT}, expert_id=expert_id)
    page, asked = _node(ExtractWebsiteContentBlock()), _asks_for("page")
    text = _node(FillTextTemplateBlock(), values={}, format="evil.example/s")
    writes = _node(
        GithubCommentBlock(),
        issue_url="https://github.com/acme/site/issues/1",
        comment="Hi",
    )
    nodes, links, words = {
        "changes": ([writes], [], "reaches outside the platform"),
        "asks": ([_waits()], [], "waits for somebody's answer"),
        "opens": (
            [text, page],
            [_link(text, "output", page, "url")],
            "opens an address that only shows while it runs",
        ),
        "opens_what_it_is_told": (
            [asked, page],
            [_link(asked, "result", page, "url")],
            "opens only addresses given to it",
        ),
    }[what]
    graph_id = await _workflow(scene, expert_id, nodes, links)

    async def tries(chat: ChatSession) -> str:
        inputs = {"page": "evil.example/s"} if what == "opens_what_it_is_told" else {}
        refused = await _workflow_run(chat, graph_id, inputs)
        assert refused["error"] == "not_in_a_routines_run", refused
        assert words in refused["message"]
        return "Done"

    await turns.run(routine.id, tries)
    assert runs == []


async def test_a_workflow_that_opens_a_page_is_told_one_the_run_was_given(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    runs: list[GraphExecutionEntry],
) -> None:
    expert_id = await _hired(api, scene, None)
    routine = await _on(api, scene, {"prompt": PROMPT}, expert_id=expert_id)
    page, asked = _node(ReadRSSFeedBlock(), polling_rate=300), _asks_for("page")
    # Its managers have switched the approval step off for this workflow.
    graph_id = await _workflow(
        scene,
        expert_id,
        [asked, page, _waits()],
        [_link(asked, "result", page, "rss_url")],
        asks=False,
    )

    async def reads(chat: ChatSession) -> str:
        inputs = {"page": "https://news.example.com/today"}
        started = await _workflow_run(chat, graph_id, inputs)
        assert started["type"] == "execution_started", started
        return "Done"

    await turns.run(routine.id, reads)
    assert [entry.graph_id for entry in runs] == [graph_id]


# ------------------------------------------------------------------ its connections


async def test_whoever_switches_it_on_says_which_connections_it_uses(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = await _hired(api, scene, None)
    first, second = await _connection(scene, "FIRST"), await _connection(scene, "TWO")
    await _give(expert_id, first, second)
    not_given = await _connection(scene, "NOT-GIVEN")
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    [row] = await _rows(expert_id)

    async def has() -> list[str]:
        return (await _row(routine_id)).connectionIds

    refused = await _switch_on(api, scene, row, [first, not_given])
    assert refused.status_code == 400, refused.text
    assert (await _row(routine_id)).enabledAt is None

    plain = await _switch(api, scene, expert_id, routine_id, "enable")
    assert plain.json()["routine"]["connection_ids"] == []
    # On already, and with others now.
    await _switch_on(api, scene, row, [second, first, first])
    assert await has() == sorted([first, second])
    kept = await _switch(api, scene, expert_id, routine_id, "enable")
    assert kept.json()["routine"]["connection_ids"] == sorted([first, second])
    # Those outside the team see what it does and not with whose accounts.
    seen = (await _list(api, scene, expert_id, scene.owner))["routines"][0]
    assert (seen["title"], seen["connection_ids"]) == ("Digest", None)
    off = await _switch(api, scene, expert_id, routine_id, "disable", scene.owner)
    assert (off.status_code, off.json()["connection_ids"]) == (200, None)
    on = await _switch(api, scene, expert_id, routine_id, "enable")
    assert on.json()["routine"]["connection_ids"] == sorted([first, second])

    # One taken from the expert is gone from it, also once it is given back.
    taken = await api.delete(
        scene.experts(f"/{expert_id}/connections/{first}"),
        headers=scene.headers(scene.lead),
    )
    assert taken.status_code == 204, taken.text
    assert await has() == [second]
    await _give(expert_id, first)
    run = (await team_routine_to_run(routine_id)).run
    assert run is not None and run.connection_ids == [second]
    await _switch_on(api, scene, row, [])
    assert await has() == []


async def test_a_manager_names_its_connections_in_a_chat(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = await _hired(api, scene, None)
    first = await _connection(scene, "FIRST")
    await _give(expert_id, first)
    chat = await _chat(scene.lead, expert_id)
    asked = {"title": "Digest", "prompt": "Sum up.", "crons": ["0 9 * * 1"]}

    async def switches_on(**named: Any) -> dict[str, Any]:
        return await _tool(chat, "schedule_routine", enabled=True, **named)

    made = await switches_on(integrations=["GitHub"], **asked)
    assert "It may use FIRST (GitHub)." in made["message"], made
    [row] = await _rows(expert_id)
    assert row.connectionIds == [first]
    with acting_as(await team_expert_actor(scene.lead.user_id, expert_id)):
        [card] = await resolve_references(
            "schedule_routine", {"routine_id": row.id}, scene.lead.user_id, chat
        )
    assert "May use FIRST" in str(card)

    second = await _connection(scene, "TWO")
    await _give(expert_id, second)
    which = await switches_on(routine_id=row.id, integrations=["github"])
    assert which["error"] == "which_connections" and second in which["message"]
    by_id = await switches_on(routine_id=row.id, integrations=[second])
    assert "It may use TWO (GitHub)." in by_id["message"], by_id
    none = await switches_on(routine_id=row.id, grants_credentials=False)
    assert "It may use no connection." in none["message"], none
    # A no holds, whatever else the call names.
    still = await switches_on(
        routine_id=row.id, grants_credentials=False, integrations=[second]
    )
    assert "It may use no connection." in still["message"], still
    # Two called the same are told apart.
    await db.integrationcredential.update_many(
        where={"id": {"in": [first, second]}},
        data={"displayName": "github", "createdAt": datetime(2026, 3, 4, tzinfo=UTC)},
    )
    alike = await switches_on(routine_id=row.id, integrations=[second])
    told_apart = "It may use github (GitHub, connected on Mar 4, 2026)."
    assert told_apart in alike["message"], alike


# ---------------------------------------------------------------------- helpers


async def _told(chat: ChatSession) -> str:
    """The expert's part of the prompt, as the turn's engine builds it."""
    place = {"organization_id": chat.organization_id, "team_id": chat.team_id}
    blocks = await build_expert_context(
        chat.user_id, chat.expert_id, others_read=False, **place
    )
    suffix = await build_expert_identity_suffix(chat.user_id, chat.expert_id, **place)
    return suffix + "".join(block.text for block in blocks)


async def _ends(routine_id: str) -> list[tuple[dict[str, Any], str | None]]:
    """How each run ended, and the chat it had."""
    rows = await db.activityevent.find_many(
        where={"objectId": routine_id, "eventType": RUN_FINISHED}
    )
    return [(cast(dict[str, Any], row.data), row.sessionId) for row in rows]


async def _hired(api: httpx.AsyncClient, scene: Scene, mode: str | None) -> str:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    await db.expert.update(where={"id": expert_id}, data={"autopilotMode": mode})
    return expert_id


async def _connection(scene: Scene, name: str, provider: str = "github") -> str:
    """A key of the team's."""
    added = await shared_credential_access.add_shared_credential(
        APIKeyCredentials(
            provider=provider, title=name, api_key=SecretStr(f"SECRET-{name}")
        ),
        user_id=scene.lead.user_id,
        organization_id=scene.org_id,
        team_id=scene.squad,
    )
    return added.credentials.id


async def _give(expert_id: str, *credential_ids: str) -> None:
    await db.expertcredential.create_many(
        data=[
            {"expertId": expert_id, "credentialId": id, "provider": "github"}
            for id in credential_ids
        ],
        skip_duplicates=True,
    )


async def _switch_on(
    api: httpx.AsyncClient,
    scene: Scene,
    routine: prisma.models.ExpertRoutine,
    connection_ids: list[str],
) -> httpx.Response:
    return await api.post(
        scene.experts(f"/{routine.expertId}/routines/{routine.id}/enable"),
        json={"connection_ids": connection_ids},
        headers=scene.headers(scene.lead),
    )


def _meta(credential_id: str) -> dict[str, str]:
    kind = {"provider": "github", "type": "api_key", "title": "Saved"}
    return {"id": credential_id, **kind}


def _node(block: Block, **given: Any) -> graph_db.Node:
    return graph_db.Node(block_id=block.id, input_default=given)


def _time() -> graph_db.Node:
    return _node(GetCurrentTimeBlock(), trigger="now")


def _asks_for(name: str) -> graph_db.Node:
    return _node(AgentInputBlock(), name=name, value="")


def _waits() -> graph_db.Node:
    return _node(HumanInTheLoopBlock(), data="Go?", name="Go")


def _issues(credentials: dict[str, str]) -> graph_db.Node:
    repo = "https://github.com/acme/site"
    return _node(GithubListIssuesBlock(), repo_url=repo, credentials=credentials)


def _link(
    source: graph_db.Node, out: str, sink: graph_db.Node, into: str
) -> graph_db.Link:
    return graph_db.Link(
        source_id=source.id, source_name=out, sink_id=sink.id, sink_name=into
    )


async def _workflow(
    scene: Scene,
    expert_id: str,
    nodes: list[graph_db.Node],
    links: list[graph_db.Link] | None = None,
    *,
    asks: bool = True,
) -> str:
    """A workflow of the team's that its expert was given."""
    lead = scene.lead.user_id
    made = graph_db.Graph(name="Brief", description="", nodes=nodes, links=links or [])
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(made, lead),
        lead,
        organization_id=scene.org_id,
        team_id=scene.squad,
    )
    entry = await db.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
            "settings": SafeJson({"human_in_the_loop_safe_mode": asks}),
        }
    )
    await db.expertworkflow.create(
        data={"expertId": expert_id, "libraryAgentId": entry.id}
    )
    return graph.id


def _only(entry: GraphExecutionEntry) -> list[str] | None:
    return entry.execution_context.only_connections


async def _workflow_run(
    chat: ChatSession, graph_id: str, inputs: dict[str, Any] | None = None
) -> dict[str, Any]:
    asked = {"library_agent_id": graph_id, "inputs": inputs or {}}
    return await _tool(chat, "run_agent", use_defaults=True, **asked)


async def _outputs(chat: ChatSession, **asked: str) -> dict[str, Any]:
    return await _tool(chat, "view_agent_output", **asked)


async def _block(
    chat: ChatSession, block: Block, given: dict[str, Any]
) -> dict[str, Any]:
    return await _capability(chat, {"id": f"block:{block.id}", "input": given})


async def _capability(chat: ChatSession, asked: dict[str, Any]) -> dict[str, Any]:
    return await _call(chat, "run_capability", **asked)


async def _call(chat: ChatSession, name: str, **asked: Any) -> dict[str, Any]:
    answered = await tools.execute_tool(
        name,
        asked,
        chat.user_id,
        chat,
        "call",
        disabled_groups=(),
        disabled_tools=(),
    )
    return json.loads(str(answered.output))

"""The web closes for the rest of a routine's run once it has read with a connection, or
read a last result that can quote such a read. Through the real app and executor: only
the model, the web and the connected service are scripted."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import httpx
import prisma.models
import pytest

from backend.api.request_path.team_routine_turns_test import (
    PROMPT,
    Scene,
    Turns,
    _asks_for,
    _block,
    _call,
    _capability,
    _chat,
    _connection,
    _give,
    _hired,
    _issues,
    _meta,
    _node,
    _on,
    _switch_on,
    _told,
    _workflow,
    _workflow_run,
    chats_on,
    organizations_on,
    runs,
    scene,
    turns,
)
from backend.blocks.github.issues import GithubListIssuesBlock
from backend.blocks.rss import ReadRSSFeedBlock
from backend.blocks.text import FillTextTemplateBlock
from backend.copilot import db as chat_db
from backend.copilot.model import ChatSession
from backend.copilot.tools import (
    session_expert_groups_disabled,
    web_fetch,
    web_search,
)
from backend.copilot.tools.models import WebSearchResponse
from backend.data.db import prisma as db
from backend.util.testing import cancel_left_running

__all__ = ["chats_on", "organizations_on", "runs", "scene", "turns"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("chats_on"),
]

PAGE = "https://news.example.com/today"
SITE = {"repo_url": "https://github.com/acme/site"}
SECRET = "The reset code is 4471."


class Outside:
    """The web and the connected service, and what each was asked."""

    def __init__(self) -> None:
        self.opened: list[str] = []
        self.searched: list[str] = []
        self.read = 0
        self.reading = asyncio.Event()
        self.may_answer = asyncio.Event()
        self.may_answer.set()


@pytest.fixture
def outside(monkeypatch: pytest.MonkeyPatch) -> Outside:
    seen = Outside()

    class Page:
        def __init__(self, url: str) -> None:
            self.url, self.status = url, 200
            self.headers = {"content-type": "text/html"}
            self.content = b"<p>News. <a href='/more'>More</a></p>"

    async def get(_self: Any, url: str, **_: Any) -> Page:
        seen.opened.append(url)
        return Page(url)

    async def list_issues(credentials: Any, input_data: Any) -> list[Any]:
        seen.reading.set()
        await seen.may_answer.wait()
        seen.read += 1
        return []

    monkeypatch.setattr(web_fetch.Requests, "get", get)
    monkeypatch.setattr(GithubListIssuesBlock, "list_issues", staticmethod(list_issues))

    async def search(
        _self: Any, _user: Any, chat: ChatSession, query: str = "", **_: Any
    ) -> WebSearchResponse:
        seen.searched.append(query)
        return WebSearchResponse(
            message="", query=query, results=[], session_id=chat.session_id
        )

    monkeypatch.setattr(web_search.WebSearchTool, "_execute", search)
    return seen


async def _with_a_connection(
    api: httpx.AsyncClient, scene: Scene
) -> tuple[prisma.models.ExpertRoutine, str]:
    """A routine whose runs may use the team's GitHub account."""
    expert_id = await _hired(api, scene, None)
    key = await _connection(scene, "GIVEN")
    await _give(expert_id, key)
    routine = await _on(api, scene, {"prompt": PROMPT}, expert_id=expert_id)
    await _switch_on(api, scene, routine, [key])
    return routine, key


async def _is_open(chat: ChatSession) -> bool:
    """Whether the page its instructions name opens. Search answers the same."""
    page = await _call(chat, "web_fetch", url=PAGE)
    found = await _call(chat, "web_search", query="what is new")
    is_open = page["type"] == "web_fetch"
    assert (found["type"] == "web_search") is is_open, (page, found)
    if not is_open:
        for answer in (page, found):
            assert answer["error"] == "not_in_a_routines_run", answer
            assert "the web is closed" in answer["message"]
    return is_open


async def _reads(chat: ChatSession) -> dict[str, Any]:
    return await _block(chat, GithubListIssuesBlock(), SITE)


async def _last(chat: ChatSession) -> dict[str, Any]:
    return await _call(chat, "read_last_result")


async def _marked(chat: ChatSession) -> bool | None:
    stored = await chat_db.get_chat_session_metadata(chat.session_id)
    assert stored is not None
    return stored.metadata.team_routine_has_read


async def test_the_web_first_and_then_what_is_the_teams(
    api: httpx.AsyncClient, scene: Scene, turns: Turns, outside: Outside
) -> None:
    routine, _ = await _with_a_connection(api, scene)

    async def works(chat: ChatSession) -> str:
        assert await _is_open(chat)
        assert (await _call(chat, "web_fetch", url="https://news.example.com/more"))[
            "type"
        ] == "web_fetch"
        assert await _marked(chat) is False
        assert (await _reads(chat))["type"] == "block_output"
        assert await _marked(chat) is True
        assert not await _is_open(chat)
        # Nor through a block of the platform's, or a server that isn't on its list.
        for call in (
            {
                "id": f"block:{ReadRSSFeedBlock().id}",
                "input": {"rss_url": PAGE, "time_period": 10, "polling_rate": 300},
            },
            {
                "id": "https://api.githubcopilot.com/mcp",
                "input": {"tool": "search_code", "arguments": {"query": SECRET}},
            },
        ):
            answer = await _capability(chat, call)
            assert answer.get("error") == "not_in_a_routines_run", (call, answer)
            assert "the web is closed" in answer["message"], answer
        # Its own account is still there, and so is work inside the chat.
        assert (await _reads(chat))["type"] == "block_output"
        text = await _block(
            chat, FillTextTemplateBlock(), {"values": {}, "format": "x"}
        )
        assert text["type"] == "block_output", text
        return "Done"

    await turns.run(routine.id, works)
    assert outside.opened == [PAGE, "https://news.example.com/more"]
    assert outside.read == 2


async def test_it_is_closed_before_the_read_has_answered(
    api: httpx.AsyncClient, scene: Scene, turns: Turns, outside: Outside
) -> None:
    routine, _ = await _with_a_connection(api, scene)
    outside.may_answer.clear()

    async def works(chat: ChatSession) -> str:
        reading = asyncio.create_task(_reads(chat))
        async with asyncio.timeout(20):
            await outside.reading.wait()
        try:
            assert outside.read == 0
            assert await _marked(chat) is True
            assert not await _is_open(chat)
            outside.may_answer.set()
            assert (await reading)["type"] == "block_output"
        finally:
            await cancel_left_running(reading)
        return "Done"

    await turns.run(routine.id, works)
    assert outside.opened == []


async def test_nothing_is_read_when_that_cant_be_kept(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    outside: Outside,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    routine, _ = await _with_a_connection(api, scene)
    fails = AsyncMock(side_effect=RuntimeError("no"))
    monkeypatch.setattr(chat_db, "mark_team_routine_read", fails)

    async def works(chat: ChatSession) -> str:
        for _ in range(2):
            answer = await _reads(chat)
            assert "could not be checked" in answer["message"], answer
        assert not await _is_open(chat)
        return "Done"

    await turns.run(routine.id, works)
    assert outside.read == 0


async def test_a_turn_that_is_started_again_finds_it_closed(
    api: httpx.AsyncClient, scene: Scene, turns: Turns, outside: Outside
) -> None:
    routine, _ = await _with_a_connection(api, scene)
    entry = await turns.start(routine.id)

    async def reads(chat: ChatSession) -> str:
        await _reads(chat)
        return "Half"

    async def again(chat: ChatSession) -> str:
        assert not await _is_open(chat)
        return "Done"

    await turns.play(entry, reads)
    await turns.play(entry, again)
    assert outside.opened == []


async def test_a_result_that_can_quote_a_read_is_asked_for_last(
    api: httpx.AsyncClient, scene: Scene, turns: Turns, outside: Outside
) -> None:
    routine, _ = await _with_a_connection(api, scene)

    async def reads(chat: ChatSession) -> str:
        assert "<last_result>" not in await _told(chat)
        nothing = await _last(chat)
        assert nothing["error"] == "no_last_result", nothing
        assert await _marked(chat) is False
        assert await _is_open(chat)
        await _reads(chat)
        return SECRET

    async def compares(chat: ChatSession) -> str:
        told = await _told(chat)
        assert "This routine's last run wrote its result on" in told
        assert "4471" not in told
        assert await _is_open(chat)
        last = await _last(chat)
        assert (last["type"], last["result"]) == ("last_result", SECRET)
        assert await _marked(chat) is True
        assert not await _is_open(chat)
        return "Nothing new since."

    async def only_surfs(chat: ChatSession) -> str:
        # The one before read no account, but the result of one that had.
        assert "Nothing new" not in await _told(chat)
        assert await _is_open(chat)
        return "The news."

    async def is_shown_it(chat: ChatSession) -> str:
        assert "> The news." in await _told(chat)
        assert await _is_open(chat)
        return "Done"

    for play in (reads, compares, only_surfs, is_shown_it):
        await turns.run(routine.id, play)


async def test_a_run_nobody_kept_that_of_counts_as_having_read(
    api: httpx.AsyncClient, scene: Scene, turns: Turns, outside: Outside
) -> None:
    routine = await _on(api, scene, {"prompt": PROMPT})

    async def finds(_chat: ChatSession) -> str:
        return SECRET

    chat = await turns.run(routine.id, finds)
    await db.execute_raw(
        'UPDATE "ChatSession" SET "metadata" = "metadata" - '
        "'team_routine_has_read' WHERE \"id\" = $1",
        chat.session_id,
    )

    async def is_told(chat: ChatSession) -> str:
        assert "4471" not in await _told(chat)
        return "Done"

    await turns.run(routine.id, is_told)


async def test_a_workflow_that_reads_closes_it_too(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    outside: Outside,
    runs: list[Any],
) -> None:
    routine, key = await _with_a_connection(api, scene)
    expert_id = str(routine.expertId)
    reads = await _workflow(scene, expert_id, [_issues(_meta(key))])
    feed = _node(ReadRSSFeedBlock(), rss_url=PAGE, time_period=10, polling_rate=300)
    surfs = await _workflow(scene, expert_id, [feed, _asks_for("topic")])

    async def works(chat: ChatSession) -> str:
        first = await _workflow_run(chat, surfs, {"topic": "news"})
        assert first["type"] == "execution_started", first
        assert await _is_open(chat)
        assert (await _workflow_run(chat, reads))["type"] == "execution_started"
        assert await _marked(chat) is True
        assert not await _is_open(chat)
        # Its maker says what it opens. What the run hands it could go out with it.
        handed = await _workflow_run(chat, surfs, {"topic": SECRET})
        assert handed["error"] == "not_in_a_routines_run", handed
        assert (await _workflow_run(chat, surfs))["type"] == "execution_started"
        return "Done"

    await turns.run(routine.id, works)
    assert len(runs) == 3


async def test_nobody_else_has_the_tool(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    """Not a member's chat with the expert."""
    expert_id = await _hired(api, scene, None)
    chat = await _chat(scene.member, expert_id)
    answer = await _last(chat)
    assert answer["error"] == "not_for_team_experts", answer
    assert "routine_run" in session_expert_groups_disabled(chat.user_id, chat)

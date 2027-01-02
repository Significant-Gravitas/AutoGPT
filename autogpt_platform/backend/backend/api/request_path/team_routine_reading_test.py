"""The runs of a team expert's routines, read by its team through the real app: only the
model is scripted. The chats of a run are one member's, and every other chat of theirs
stays theirs alone."""

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.api.features.experts.team_routine_reading import MAX_RESULT_SHOWN
from backend.api.request_path.conftest import Account
from backend.api.request_path.team_routine_turns_test import (
    Scene,
    Turns,
    _due,
    _on,
    chats_on,
    organizations_on,
    scene,
    turns,
)
from backend.copilot.executor.scheduled_turn_alert import ScheduledTurnWatch
from backend.copilot.executor.utils import CoPilotExecutionEntry
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    append_and_save_message,
    create_chat_session,
)
from backend.copilot.response_model import StreamTurnPaused
from backend.copilot.turn_queue import TurnCheck, TurnRefusal
from backend.data.db import prisma as db
from backend.executor import team_routines

__all__ = ["chats_on", "organizations_on", "scene", "turns"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("chats_on"),
]

FOUND = "Two new ones: **A** and **B**."


async def test_every_member_reads_what_a_run_found_and_how(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    chat = await turns.run(routine.id, _finds)

    for person in (scene.lead, scene.member):
        [run] = await _runs(api, scene, expert_id, person)
        assert (run["routine_id"], run["title"]) == (routine.id, "Digest")
        assert (run["status"], run["reason"]) == ("succeeded", None)
        # As times: in text "…09Z" comes after "…09.083Z".
        started, ended = [
            datetime.fromisoformat(run[key]) for key in ("started_at", "ended_at")
        ]
        assert started <= ended
        assert run["responsible_user_id"] == scene.lead.user_id
        assert run["result"] == FOUND
        assert run["session_id"] == chat.session_id

        read = await _read(api, scene, expert_id, chat.session_id, person)
        assert read.status_code == 200, read.text
        page = read.json()
        assert [m["role"] for m in page["messages"]] == [
            "user",
            "assistant",
            "tool",
            "assistant",
        ]
        assert page["messages"][0]["content"] == "Sum up the week."
        assert page["messages"][-1]["content"] == FOUND
        assert page["messages"][-1]["id"] == run["result_message_id"]
        # Read as any shared chat is: without values kept under a secret's name.
        assert "SECRET-KEY" not in read.text
        assert "metadata" not in page["messages"][0]


async def test_who_may_read_is_asked_each_time(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    chat = await turns.run(routine.id, _finds)

    async def answers(person: Account) -> tuple[int, int]:
        listed = await _list_runs(api, scene, expert_id, person)
        read = await _read(api, scene, expert_id, chat.session_id, person)
        return listed.status_code, read.status_code

    # The organization's owner isn't in the team, and the outsider can't see it.
    assert await answers(scene.owner) == (403, 403)
    assert await answers(scene.outsider) == (404, 404)
    assert await answers(scene.stranger) == (403, 403)
    assert await answers(scene.member) == (200, 200)

    where = {"userId": scene.member.user_id, "teamId": scene.squad}
    await db.teammember.update_many(where=where, data={"status": "REMOVED"})
    assert await answers(scene.member) == (404, 404)
    await db.teammember.update_many(where=where, data={"status": "ACTIVE"})
    await db.expert.update(where={"id": expert_id}, data={"isArchived": True})
    assert await answers(scene.member) == (404, 404)
    assert await answers(scene.lead) == (404, 404)


async def test_only_a_run_of_this_expert_is_read(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    """Not the responsible person's own chat with it, not another expert's run, and
    not through another team."""
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    run = await turns.run(routine.id, _finds)
    own = await create_chat_session(
        scene.lead.user_id, dry_run=False, expert_id=expert_id
    )
    plain = await create_chat_session(scene.lead.user_id, dry_run=False)
    raised = await api.post(
        scene.experts("/raise"),
        json={"name": "Ada", "role": "Research"},
        headers=scene.headers(scene.lead),
    )
    assert raised.status_code == 200, raised.text
    other_expert = str(raised.json()["expert"]["id"])

    async def status(expert: str, session_id: str) -> int:
        read = await _read(api, scene, expert, session_id, scene.member)
        return read.status_code

    assert await status(expert_id, run.session_id) == 200
    assert await status(expert_id, own.session_id) == 404
    assert await status(expert_id, plain.session_id) == 404
    assert await status(expert_id, "no-such-chat") == 404
    assert await status(other_expert, run.session_id) == 404
    assert await _runs(api, scene, other_expert, scene.member) == []
    elsewhere = f"/api/orgs/{scene.org_id}/workspaces/{scene.general}/experts"
    for path in ("runs", f"runs/{run.session_id}/messages"):
        refused = await api.get(
            f"{elsewhere}/{expert_id}/{path}", headers=scene.headers(scene.member)
        )
        assert refused.status_code == 404


async def test_a_reader_gets_no_more_of_the_chat_than_its_words(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene)
    run = await turns.run(routine.id, _finds)
    chat = f"/api/chat/sessions/{run.session_id}"
    theirs = scene.member.headers(scene.org_id, scene.squad)
    for path in ("", "/stream"):
        assert (await api.get(chat + path, headers=theirs)).status_code == 404
    said = await api.post(chat + "/stream", json={"message": "And?"}, headers=theirs)
    assert said.status_code == 404
    # Nor does its owner write in it, who reads it as one of their chats.
    mine = scene.lead.headers(scene.org_id, scene.squad)
    opened = await api.get(chat, headers=mine)
    assert opened.status_code == 200, opened.text
    assert opened.json()["metadata"]["team_routine_run"] is True
    said = await api.post(chat + "/stream", json={"message": "And?"}, headers=mine)
    assert said.status_code == 409


async def test_the_list_goes_back_a_page_at_a_time(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    other = await _on(api, scene, {"title": "Inbox"}, expert_id=expert_id)
    chats = [(await turns.run(routine.id, _finds)).session_id for _ in range(3)]
    third = (await turns.run(other.id, _finds)).session_id
    newest_first = [third, *reversed(chats)]

    seen: list[str] = []
    before: dict[str, str] = {}
    for more in (True, False):
        page = await _list_runs(api, scene, expert_id, limit=2, **before)
        assert page.json()["has_more"] is more
        runs = page.json()["runs"]
        seen += [run["session_id"] for run in runs]
        assert {run["status"] for run in runs} == {"succeeded"}
        next_before = page.json()["next_before"]
        assert next_before == (runs[-1]["id"] if more else None)
        before = {"before": next_before}
    assert seen == newest_first

    [run] = await _runs(api, scene, expert_id, scene.member, routine_id=other.id)
    assert (run["session_id"], run["title"]) == (third, "Inbox")
    # Entries that can't be read are left out, and the way past them is known.
    for _ in range(2):
        await db.activityevent.create(
            data={
                "User": {"connect": {"id": scene.lead.user_id}},
                "expertId": expert_id,
                "category": "RUN",
                "eventType": "routine.run.started",
                "title": "Broken",
            }
        )
    broken = (await _list_runs(api, scene, expert_id, limit=2)).json()
    assert (broken["runs"], broken["has_more"]) == ([], True)
    older = await _list_runs(
        api, scene, expert_id, limit=2, before=broken["next_before"]
    )
    assert [run["session_id"] for run in older.json()["runs"]] == newest_first[:2]
    # From no run of the list, there is nothing older: one that isn't there, one of
    # another routine, or an entry that is no run of this expert's.
    elsewhere = await db.activityevent.create(
        data={
            "User": {"connect": {"id": scene.lead.user_id}},
            "category": "RUN",
            "eventType": "routine.run.started",
            "title": "Theirs",
        }
    )
    for id, asked in (
        ("no-such-run", {}),
        (elsewhere.id, {}),
        (run["id"], {"routine_id": routine.id}),
    ):
        page = await _list_runs(api, scene, expert_id, before=id, **asked)
        assert page.json() == {"runs": [], "has_more": False, "next_before": None}


async def test_a_run_whose_chat_is_archived_is_listed_without_it(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    chat = await turns.run(routine.id, _finds)
    await db.chatsession.update(
        where={"id": chat.session_id}, data={"archivedAt": datetime.now(UTC)}
    )
    [run] = await _runs(api, scene, expert_id, scene.member)
    assert run["status"] == "succeeded"
    for gone in ("session_id", "result", "result_message_id"):
        assert run[gone] is None
    read = await _read(api, scene, expert_id, chat.session_id, scene.member)
    assert read.status_code == 404


async def test_a_run_that_didnt_start_is_listed_with_its_reason(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    routine = await _on(api, scene)
    used_up = TurnRefusal(
        reason="has no usage left", kind="usage", detail="", transient=False
    )
    monkeypatch.setattr(
        team_routines,
        "turn_refusal",
        AsyncMock(return_value=TurnCheck(refusal=used_up)),
    )
    monkeypatch.setattr(team_routines, "post_notice", AsyncMock())
    await _due(routine.id, minutes=1)
    await team_routines.start_due_team_routines()

    [run] = await _runs(api, scene, str(routine.expertId), scene.member)
    assert (run["status"], run["started"], run["session_id"]) == ("failed", False, None)
    assert run["reason"] == "It didn't run: the usage it runs on was used up."
    one = await _get_run(api, scene, str(routine.expertId), run["id"])
    assert one.json() == run


async def test_a_run_is_said_as_it_is(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    """Running, stopped by the usage it runs on, never heard of again, and one whose
    routine and chat are gone."""
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)

    async def now() -> dict[str, Any]:
        [run, *_] = await _runs(api, scene, expert_id, scene.member)
        return run

    entry = await turns.start(routine.id)
    watch = _watch(entry)
    await watch.start()
    run = await now()
    assert (run["status"], run["ended_at"], run["result"]) == ("running", None, None)
    assert run["started"] is True
    assert run["session_id"] == entry.session_id

    watch.observe(StreamTurnPaused(pause={"reason": "usage", "started": False}))
    await watch.record("stopped")
    run = await now()
    assert (run["status"], run["reason"]) == (
        "failed",
        "The usage it runs on was used up.",
    )

    entry = await turns.start(routine.id)
    await _watch(entry).start()
    long_ago = datetime.now(UTC) + timedelta(seconds=1) - timedelta(days=2)
    await db.activityevent.update_many(
        where={"sessionId": entry.session_id}, data={"createdAt": long_ago}
    )
    runs = await _runs(api, scene, expert_id, scene.member)
    [lost] = [run for run in runs if run["session_id"] == entry.session_id]
    assert (lost["status"], lost["reason"]) == (
        "failed",
        "It stopped before it finished.",
    )

    chat = await turns.run(routine.id, _finds)
    await db.chatmessage.delete_many(where={"sessionId": chat.session_id})
    await db.chatsession.delete(where={"id": chat.session_id})
    await db.expertroutine.delete(where={"id": routine.id})
    run = await now()
    assert (run["session_id"], run["result"]) == (None, None)
    assert run["title"] == "Sum up the week."
    assert run["started"] is True


async def test_one_run_is_read_by_its_id_as_the_list_has_it(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    for _ in range(2):
        await turns.run(routine.id, _finds)
    listed = await _runs(api, scene, expert_id, scene.member)
    assert len(listed) == 2

    for run in listed:
        for person in (scene.lead, scene.member):
            answer = await _get_run(api, scene, expert_id, run["id"], person)
            assert (answer.status_code, answer.json()) == (200, run)


async def test_a_run_that_isnt_there_and_one_not_theirs_are_the_same_answer(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    await turns.run(routine.id, _finds)
    [run] = await _runs(api, scene, expert_id, scene.member)
    raised = await api.post(
        scene.experts("/raise"),
        json={"name": "Ada", "role": "Research"},
        headers=scene.headers(scene.lead),
    )
    assert raised.status_code == 200, raised.text
    other_expert = str(raised.json()["expert"]["id"])
    end = await db.activityevent.find_first_or_raise(
        where={"expertId": expert_id, "eventType": "routine.run.finished"}
    )
    broken = await db.activityevent.create(
        data={
            "User": {"connect": {"id": scene.lead.user_id}},
            "expertId": expert_id,
            "category": "RUN",
            "eventType": "routine.run.started",
            "title": "Broken",
        }
    )

    for expert, run_id, person in (
        (expert_id, "no-such-run", scene.member),
        # The end of a run, and an entry the list leaves out.
        (expert_id, end.id, scene.member),
        (expert_id, broken.id, scene.member),
        (other_expert, run["id"], scene.member),
        ("no-such-expert", run["id"], scene.member),
        (expert_id, run["id"], scene.outsider),
        (expert_id, "no-such-run", scene.outsider),
    ):
        answer = await _get_run(api, scene, expert, run_id, person)
        assert (answer.status_code, answer.json()["detail"]) == (404, "No such run")
    # Who only looks at the team, or isn't in the organization, as for the list,
    # whether or not there is such a run.
    for person in (scene.owner, scene.stranger):
        listed = await _list_runs(api, scene, expert_id, person)
        assert listed.status_code == 403
        for run_id in (run["id"], "no-such-run"):
            answer = await _get_run(api, scene, expert_id, run_id, person)
            assert (answer.status_code, answer.json()["detail"]) == (
                403,
                listed.json()["detail"],
            )


async def test_a_long_result_is_cut_in_the_list(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene)
    long = "word " * MAX_RESULT_SHOWN

    async def writes(_chat: ChatSession) -> str:
        return long

    chat = await turns.run(routine.id, writes)
    expert_id = str(routine.expertId)
    [run] = await _runs(api, scene, expert_id, scene.member)
    assert run["result"] == long[:MAX_RESULT_SHOWN]
    read = await _read(api, scene, expert_id, chat.session_id, scene.member)
    assert read.json()["messages"][-1]["content"].strip() == long.strip()


async def _finds(chat: ChatSession) -> str:
    """The expert is given its work, calls a tool and writes what it found."""
    given = "<user_context>\nThe lead's own.\n</user_context>\n\nSum up the week."
    call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "web_search", "arguments": '{"query": "news"}'},
    }
    for message in (
        ChatMessage(role="user", content=given),
        ChatMessage(role="assistant", content="I look.", tool_calls=[call]),
        ChatMessage(
            role="tool", content='{"api_key": "SECRET-KEY"}', tool_call_id="call-1"
        ),
    ):
        await append_and_save_message(chat.session_id, message)
    return FOUND


def _watch(entry: CoPilotExecutionEntry) -> ScheduledTurnWatch:
    watch = ScheduledTurnWatch.for_entry(entry)
    assert watch is not None
    return watch


async def _list_runs(
    api: httpx.AsyncClient,
    scene: Scene,
    expert_id: str,
    person: Account | None = None,
    **asked: Any,
) -> httpx.Response:
    return await api.get(
        scene.experts(f"/{expert_id}/runs"),
        params=asked,
        headers=scene.headers(person or scene.member),
    )


async def _runs(
    api: httpx.AsyncClient,
    scene: Scene,
    expert_id: str,
    person: Account,
    **asked: Any,
) -> list[dict[str, Any]]:
    listed = await _list_runs(api, scene, expert_id, person, **asked)
    assert listed.status_code == 200, listed.text
    return listed.json()["runs"]


async def _get_run(
    api: httpx.AsyncClient,
    scene: Scene,
    expert_id: str,
    run_id: str,
    person: Account | None = None,
) -> httpx.Response:
    return await api.get(
        scene.experts(f"/{expert_id}/runs/{run_id}"),
        headers=scene.headers(person or scene.member),
    )


async def _read(
    api: httpx.AsyncClient,
    scene: Scene,
    expert_id: str,
    session_id: str,
    person: Account,
) -> httpx.Response:
    return await api.get(
        scene.experts(f"/{expert_id}/runs/{session_id}/messages"),
        headers=scene.headers(person),
    )

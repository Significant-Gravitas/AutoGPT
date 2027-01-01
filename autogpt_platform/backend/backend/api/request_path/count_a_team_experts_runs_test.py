"""How many runs a team's expert had since a moment, counted as its list has them.
Through the real app: only the model is scripted."""

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from prisma import Json

from backend.api.request_path.conftest import Account
from backend.api.request_path.team_routine_reading_test import _finds, _runs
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
from backend.copilot.turn_queue import TurnCheck, TurnRefusal
from backend.data.db import prisma as db
from backend.executor import team_routines

__all__ = ["chats_on", "organizations_on", "scene", "turns"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("chats_on"),
]


async def test_it_counts_the_runs_of_the_list_since_then(
    api: httpx.AsyncClient,
    scene: Scene,
    turns: Turns,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    other = await _on(api, scene, {"title": "Inbox"}, expert_id=expert_id)
    assert await _count(api, scene, expert_id) == (0, 0)
    old = await turns.run(routine.id, _finds)
    await db.activityevent.update_many(
        where={"sessionId": old.session_id},
        data={"createdAt": datetime.now(UTC) - timedelta(days=9)},
    )
    for each in (routine, routine, other):
        await turns.run(each.id, _finds)
    refused = TurnRefusal(
        reason="has no usage left", kind="usage", detail="", transient=False
    )
    monkeypatch.setattr(
        team_routines,
        "turn_refusal",
        AsyncMock(return_value=TurnCheck(refusal=refused)),
    )
    monkeypatch.setattr(team_routines, "post_notice", AsyncMock())
    await _due(routine.id, minutes=1)
    await team_routines.start_due_team_routines()
    # Entries the list leaves out: those of a run that can't be read, and of others.
    whole = {"category": "RUN", "objectId": routine.id, "data": Json({"turn_id": "t"})}
    for differs in ({"objectId": None}, {"data": Json({})}, {"category": "SCHEDULE"}):
        entry: Any = {**whole, **differs}
        await db.activityevent.create(
            data={
                "User": {"connect": {"id": scene.lead.user_id}},
                "expertId": expert_id,
                "eventType": "routine.run.started",
                "title": "Broken",
                **entry,
            }
        )

    assert len(await _runs(api, scene, expert_id, scene.member)) == 5
    assert await _count(api, scene, expert_id) == (4, 1)
    assert await _count(api, scene, expert_id, days=10) == (5, 1)

    # By what the list says of each. One whose chat is deleted has started all the same.
    async def started() -> list[bool]:
        runs = await _runs(api, scene, expert_id, scene.member)
        return sorted(run["started"] for run in runs)

    assert await started() == [False, True, True, True, True]
    await db.chatmessage.delete_many(where={"sessionId": old.session_id})
    await db.chatsession.delete(where={"id": old.session_id})
    # Nor does it go by the chat that the entry names, if that is taken from it.
    await db.activityevent.update_many(
        where={"sessionId": old.session_id, "eventType": "routine.run.started"},
        data={"sessionId": None},
    )
    assert await started() == [False, True, True, True, True]
    assert await _count(api, scene, expert_id, days=10) == (5, 1)

    # They stay when the routine is removed, in the list and in the count.
    removed = await api.delete(
        scene.experts(f"/{expert_id}/routines/{routine.id}"),
        headers=scene.headers(scene.lead),
    )
    assert removed.status_code == 204, removed.text
    assert len(await _runs(api, scene, expert_id, scene.member)) == 5
    assert await _count(api, scene, expert_id) == (4, 1)


async def test_where_the_week_began_is_the_readers_to_say(
    api: httpx.AsyncClient, scene: Scene, turns: Turns
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    run = await turns.run(routine.id, _finds)
    monday = datetime(2026, 12, 28, tzinfo=UTC)
    await db.activityevent.update_many(
        where={"sessionId": run.session_id}, data={"createdAt": monday}
    )

    # Midnight in Berlin is an hour before midnight in UTC, and in New York five after.
    for since, runs in (
        ("2026-12-28T00:00:00+01:00", 1),
        ("2026-12-28T00:00:00Z", 1),
        ("2026-12-28T00:00:00-05:00", 0),
    ):
        answered = await _asks(api, scene, expert_id, since=since)
        assert answered.json() == {"runs": runs, "did_not_run": 0}, since
    # Also a moment only one of Python and the database can write down.
    for since, runs in (
        ("2026-12-28T00:00:00+16:00", 1),
        ("0001-01-01T00:00:00+05:00", 1),
        ("9999-12-31T23:59:59-05:00", 0),
    ):
        answered = await _asks(api, scene, expert_id, since=since)
        assert answered.json() == {"runs": runs, "did_not_run": 0}, since
    for since in ("2026-12-28T00:00:00", "monday"):
        assert (await _asks(api, scene, expert_id, since=since)).status_code == 422


async def test_who_reads_the_list_reads_the_count(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = str((await _on(api, scene)).expertId)
    told = {}
    for name, person in scene.people().items():
        listed = await api.get(
            scene.experts(f"/{expert_id}/runs"), headers=scene.headers(person)
        )
        counted = await _asks(api, scene, expert_id, person)
        assert counted.status_code == listed.status_code
        told[name] = counted.status_code
    assert told == {
        "lead": 200,
        "member": 200,
        "owner": 403,
        "outsider": 404,
        "stranger": 403,
    }


async def _count(
    api: httpx.AsyncClient, scene: Scene, expert_id: str, days: int = 7
) -> tuple[int, int]:
    since = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    answered = await _asks(api, scene, expert_id, since=since)
    assert answered.status_code == 200, answered.text
    counted: dict[str, Any] = answered.json()
    return counted["runs"], counted["did_not_run"]


async def _asks(
    api: httpx.AsyncClient,
    scene: Scene,
    expert_id: str,
    person: Account | None = None,
    *,
    since: str = "2026-12-28T00:00:00Z",
) -> httpx.Response:
    return await api.get(
        scene.experts(f"/{expert_id}/runs/count"),
        params={"since": since},
        headers=scene.headers(person or scene.member),
    )

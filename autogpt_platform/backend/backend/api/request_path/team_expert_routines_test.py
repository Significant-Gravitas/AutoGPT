"""What a team's expert does on its own, set up through the real app and Postgres:
by whoever manages the team's experts, on their page's routes or in a chat."""

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import httpx
import prisma.models
import pytest
from pytest_mock import MockerFixture

from backend.api.features.experts import (
    routine_jobs,
    seed,
    team_expert_routines,
)
from backend.api.features.experts.team_expert_models import (
    LATEST,
    AddTeamExpertRoutineRequest,
)
from backend.api.features.experts.team_routine_runs import claim_due_team_routines
from backend.api.request_path.conftest import LOCK_WAIT, Account
from backend.api.request_path.team_expert_runs_test import _waiting_for_a_row
from backend.api.request_path.team_experts_test import (
    Scene,
    _audited,
    _hire,
    organizations_on,
    scene,
)
from backend.copilot import tools
from backend.copilot.context import set_execution_context
from backend.copilot.gate.references import resolve_references
from backend.copilot.model import ChatSession, create_chat_session
from backend.copilot.permissions import denied_tool_names
from backend.copilot.session_permissions import resolve_session_permissions
from backend.copilot.tools import team_routines
from backend.data.checked_writes_test_support import sessions_waiting_behind
from backend.data.db import prisma as db
from backend.data.org_plan import forget_org_plan
from backend.data.user import get_user_by_id
from backend.integrations.credential_scope import acting_as
from backend.integrations.expert_connections import team_expert_actor
from backend.util.testing import cancel_left_running, migration_sql, sql_statements

__all__ = ["organizations_on", "scene"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    # A routine is switched on only by somebody it can run for.
    pytest.mark.usefixtures("chats_on"),
]

HIRED_BEFORE = "20261227060100_routines_of_hired_team_experts"
DIGEST = {"title": "Digest", "prompt": "Sum up the week.", "crons": ["H 9 * * 1"]}


async def test_a_hire_gets_the_rosters_routines_switched_off(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _offer(scene, "digest", "Weekly digest", asks=["Which channel?"])
    await _offer(scene, "sweep", "Inbox sweep")

    hired = await _hire(api, scene)
    assert hired.json()["expert"]["setup_failures"] == []
    expert_id = hired.json()["expert"]["id"]
    again = await _hire(api, scene)
    assert again.json()["expert"]["id"] == expert_id

    listed = await _list(api, scene, expert_id, scene.member)
    assert [
        (r["title"], r["asks"], r["enabled"], r["from_roster"], r["crons"])
        for r in listed["routines"]
    ] == [
        ("Weekly digest", ["Which channel?"], False, True, ["H 9 * * 1"]),
        ("Inbox sweep", [], False, True, ["H 9 * * 1"]),
    ]
    assert listed["permissions"]["can_manage"] is False
    for row in await _rows(expert_id):
        assert (row.sessionMode, row.sessionId) == ("FRESH", None)
        assert (row.grantsCredentials, row.scheduleIds) == (False, [])


async def test_a_new_roster_rewords_only_what_nobody_touched(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _offer(scene, "digest", "Weekly digest")
    await _offer(scene, "sweep", "Inbox sweep")
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    digest, sweep = await _rows(expert_id)
    renamed = await _change(api, scene, expert_id, sweep.id, {"title": "Ours"})
    assert renamed.status_code == 200, renamed.text

    entry: Any = {"routines": [_offered(key) for key in ("digest", "sweep")]}
    assert await seed._sync_hired_routines(scene.template_id, entry) == 1

    digest, sweep = await _rows(expert_id)
    assert (digest.title, digest.sessionMode) == ("New words", "FRESH")
    assert sweep.title == "Ours"


async def test_a_new_roster_doesnt_reword_one_that_was_ever_switched_on(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _offer(scene, "digest", "Weekly digest")
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    [row] = await _rows(expert_id)
    await _switch(api, scene, expert_id, row.id, "enable")
    await _switch(api, scene, expert_id, row.id, "disable")
    entry: Any = {"routines": [_offered("digest")]}
    assert await seed._sync_hired_routines(scene.template_id, entry) == 0
    assert (await _rows(expert_id))[0].title == "Weekly digest"


async def test_a_new_roster_keeps_a_persons_own_hire_in_its_thread(
    scene: Scene,
) -> None:
    own = await db.expert.create(
        data={
            "name": "Own",
            "role": "",
            "identity": "You are Own.",
            "ownerUserId": scene.lead.user_id,
            "sourceTemplateId": scene.template_id,
            "Routines": {
                "create": [{"key": "digest", "title": "Old", "prompt": "Old."}]
            },
        }
    )
    try:
        entry: Any = {"routines": [_offered("digest")]}
        assert await seed._sync_hired_routines(scene.template_id, entry) == 1
        [row] = await _rows(own.id)
        assert (row.title, row.sessionMode) == ("New words", "THREAD")
    finally:
        await db.expert.delete(where={"id": own.id})


async def test_a_new_roster_waits_for_a_routine_that_is_being_switched_on(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    """And then leaves it, with the questions it would have added."""
    await _offer(scene, "digest", "Weekly digest")
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    [offer] = await _rows(expert_id)
    read, publishing = team_expert_routines._locked_routine, []

    async def once_read(*args: Any) -> prisma.models.ExpertRoutine:
        row = await read(*args)
        entry: Any = {"routines": [{**_offered("digest"), "asks": ["Which one?"]}]}
        publishing.append(
            asyncio.create_task(seed._sync_hired_routines(scene.template_id, entry))
        )
        async with asyncio.timeout(LOCK_WAIT):
            while not await _waiting_for_a_row():
                await asyncio.sleep(0.02)
        return row

    mocker.patch.object(team_expert_routines, "_locked_routine", once_read)
    try:
        switched = await _switch(api, scene, expert_id, offer.id, "enable")
        assert switched.status_code == 200, switched.text
        assert await asyncio.wait_for(publishing[0], LOCK_WAIT) == 0
    finally:
        await cancel_left_running(*publishing)
    [row] = await _rows(expert_id)
    assert (row.title, row.asks) == ("Weekly digest", [])
    assert row.enabledAt is not None


async def test_a_routine_isnt_removed_while_a_setup_reads_what_there_is(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    """Another one waits for it, and then finds what it added; a removal in between
    would be undone by whichever read before it."""
    await _offer(scene, "digest", "Weekly digest")
    await _offer(scene, "sweep", "Inbox sweep")
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    digest, sweep = await _rows(expert_id)
    await db.expertroutine.delete(where={"id": sweep.id})
    install = team_expert_routines.install_roster_routines
    read = team_expert_routines._removed_roster_routines
    waiting: list[asyncio.Task[Any]] = []

    async def meanwhile(*args: Any) -> set[str]:
        removed = await read(*args)
        if not waiting:
            path = _path(scene, expert_id, f"/{digest.id}")
            waiting.append(
                asyncio.create_task(api.delete(path, headers=scene.headers(scene.lead)))
            )
            async with asyncio.timeout(LOCK_WAIT):
                while not await _waiting_for_a_row():
                    await asyncio.sleep(0.02)
        return removed

    mocker.patch.object(team_expert_routines, "_removed_roster_routines", meanwhile)
    try:
        assert await install(expert_id, scene.template_id) == []
        removed = await asyncio.wait_for(waiting[0], LOCK_WAIT)
        assert removed.status_code == 204, removed.text
    finally:
        await cancel_left_running(*waiting)
    assert await install(expert_id, scene.template_id) == []
    assert [row.key for row in await _rows(expert_id)] == ["sweep"]


async def test_two_setups_at_once_add_each_routine_once(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    await _offer(scene, "digest", "Weekly digest")
    await _offer(scene, "sweep", "Inbox sweep")
    install = team_expert_routines.install_roster_routines
    read = team_expert_routines._removed_roster_routines
    others: list[asyncio.Task[list[str]]] = []

    async def meanwhile(*args: Any) -> set[str]:
        removed = await read(*args)
        if not others:
            others.append(asyncio.create_task(install(expert_id, scene.template_id)))
            async with asyncio.timeout(LOCK_WAIT):
                while not await _waiting_for_a_row():
                    await asyncio.sleep(0.02)
        return removed

    mocker.patch.object(team_expert_routines, "_removed_roster_routines", meanwhile)
    try:
        assert await install(expert_id, scene.template_id) == []
        assert await asyncio.wait_for(others[0], LOCK_WAIT) == []
    finally:
        await cancel_left_running(*others)
    assert [row.key for row in await _rows(expert_id)] == ["digest", "sweep"]


async def test_a_hire_names_the_routines_it_couldnt_get(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    await _offer(scene, "digest", "Weekly digest")
    fails = AsyncMock(side_effect=RuntimeError("no"))
    patched = mocker.patch.object(
        team_expert_routines, "_removed_roster_routines", fails
    )
    hired = (await _hire(api, scene)).json()["expert"]
    assert hired["setup_failures"] == [team_expert_routines.ITS_ROUTINES]
    mocker.stop(patched)
    again = (await _hire(api, scene)).json()["expert"]
    assert (again["id"], again["setup_failures"]) == (hired["id"], [])
    assert len(await _rows(hired["id"])) == 1


async def test_a_setup_tried_again_brings_back_what_failed_and_not_what_was_removed(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Also when another setup of the same hire has just added it."""
    await _offer(scene, "digest", "Weekly digest")
    await _offer(scene, "sweep", "Inbox sweep")
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    digest, sweep = await _rows(expert_id)
    await api.delete(
        _path(scene, expert_id, f"/{digest.id}"), headers=scene.headers(scene.lead)
    )
    await db.expertroutine.delete(where={"id": sweep.id})

    async def set_up_again() -> dict[str, Any]:
        await db.expert.update(where={"id": expert_id}, data={"setupStatus": "FAILED"})
        return (await _hire(api, scene)).json()["expert"]

    assert (await set_up_again())["setup_failures"] == []
    [back] = await _rows(expert_id)
    assert back.key == "sweep"

    ours = await _change(api, scene, expert_id, back.id, {"title": "Ours"})
    assert ours.status_code == 200, ours.text
    await _offer(scene, "monthly", "Monthly report")
    for _ in range(2):
        again = team_expert_routines.install_roster_routines(
            expert_id, scene.template_id
        )
        assert await again == []
    titles = [row.title for row in await _rows(expert_id)]
    assert titles == ["Ours", "Monthly report"]


async def test_experts_hired_before_get_the_rosters_routines_once(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    own = await db.expert.create(
        data={
            "name": "Own",
            "role": "",
            "identity": "You are Own.",
            "ownerUserId": scene.lead.user_id,
            "sourceTemplateId": scene.template_id,
        }
    )
    await _offer(scene, "digest", "Weekly digest", asks=["Which channel?"])
    await _offer(scene, "sweep", "Inbox sweep")
    insert = sql_statements(migration_sql(HIRED_BEFORE))[-1]

    try:
        await db.execute_raw(insert)
        first = await _rows(expert_id)
        await db.execute_raw(insert)

        assert [row.id for row in await _rows(expert_id)] == [row.id for row in first]
        assert [(row.key, row.title, row.asks) for row in first] == [
            ("digest", "Weekly digest", ["Which channel?"]),
            ("sweep", "Inbox sweep", []),
        ]
        for row in first:
            assert (row.sessionMode, row.source) == ("FRESH", "TEMPLATE")
            assert (row.enabledAt, row.grantsCredentials) == (None, False)
        assert await _rows(own.id) == []
    finally:
        await db.expert.delete(where={"id": own.id})


async def test_what_each_person_may_do_with_its_routines(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await db.team.update(where={"id": scene.squad}, data={"joinPolicy": "OPEN"})
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    calls: dict[str, tuple[str, str, dict[str, Any] | None]] = {
        "list": ("GET", "", None),
        "add": ("POST", "", DIGEST),
        "change": ("PATCH", f"/{routine_id}", {"title": "Other"}),
        "on": ("POST", f"/{routine_id}/enable", None),
        "off": ("POST", f"/{routine_id}/disable", None),
        "remove": ("DELETE", f"/{routine_id}", None),
    }

    answers = {}
    for name in ("stranger", "outsider", "member", "owner", "lead"):
        person = scene.people()[name]
        answers[name] = {
            call: (
                await api.request(
                    method,
                    _path(scene, expert_id, path),
                    json=body,
                    headers=scene.headers(person),
                )
            ).status_code
            for call, (method, path, body) in calls.items()
        }
    refused = dict.fromkeys(calls, 403)
    assert answers == {
        "stranger": refused,
        # They may see the team, and only its members and who may stop its
        # experts see what those do on their own.
        "outsider": refused,
        "member": {**refused, "list": 200},
        "owner": {**refused, "list": 200, "off": 200},
        "lead": {**dict.fromkeys(calls, 200), "remove": 204},
    }


async def test_whoever_switches_it_on_or_changes_what_it_does_is_responsible(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    added = await _add(api, scene, expert_id)
    assert added.status_code == 200, added.text
    routine = added.json()
    assert (routine["enabled"], routine["responsible_user_id"]) == (False, None)
    assert routine["crons"][0].endswith(" 9 * * 1") and "H" not in routine["crons"][0]

    async def responsible() -> str | None:
        [routine] = (await _list(api, scene, expert_id))["routines"]
        return routine["responsible_user_id"]

    lead, member = scene.lead, scene.member
    switched = await _switch(api, scene, expert_id, routine["id"], "enable", lead)
    assert switched.status_code == 200, switched.text
    org = await db.organization.find_unique_or_raise(where={"id": scene.org_id})
    assert switched.json()["notice"] == (
        f"It runs on your usage in {org.name}, and everyone in the team who can work "
        "with Ada can read its runs. It reads and writes its result, and sends or "
        "changes nothing. It may use no connection."
    )
    assert await responsible() == lead.user_id
    await _change(api, scene, expert_id, routine["id"], {"title": "Ours"}, member)
    assert await responsible() == lead.user_id
    await _change(api, scene, expert_id, routine["id"], {"prompt": "More."}, member)
    assert await responsible() == member.user_id
    await _switch(api, scene, expert_id, routine["id"], "enable", member)
    await _switch(api, scene, expert_id, routine["id"], "enable", lead)
    assert await responsible() == lead.user_id

    # The organization's owner isn't in the team, and may stop its experts.
    for _ in range(2):
        off = await _switch(
            api, scene, expert_id, routine["id"], "disable", scene.owner
        )
        assert off.json()["enabled"] is False
    # Changed while it is off, it makes nobody responsible.
    await _change(api, scene, expert_id, routine["id"], {"prompt": "Less."}, member)
    [row] = await _rows(expert_id)
    assert (row.responsibleUserId, row.prompt) == (None, "Less.")

    routines = [a for a in await _audited(expert_id) if "ROUTINE" in a[0]]
    assert routines == [
        ("TEAM_EXPERT_ROUTINE_ADDED", lead.user_id, False),
        ("TEAM_EXPERT_ROUTINE_SWITCHED_ON", lead.user_id, False),
        ("TEAM_EXPERT_ROUTINE_CHANGED", member.user_id, False),
        ("TEAM_EXPERT_ROUTINE_CHANGED", member.user_id, False),
        ("TEAM_EXPERT_ROUTINE_SWITCHED_ON", lead.user_id, False),
        ("TEAM_EXPERT_ROUTINE_SWITCHED_OFF", scene.owner.user_id, True),
        ("TEAM_EXPERT_ROUTINE_CHANGED", member.user_id, False),
    ]


async def test_its_hour_stays_when_somebody_else_becomes_responsible(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """The time zone is of whoever set the times, not of whoever switched it on."""
    await _every_member_manages(scene)
    await _offer(scene, "digest", "Weekly digest")
    for person, timezone in (
        (scene.lead, "Europe/Berlin"),
        (scene.member, "America/New_York"),
    ):
        await db.user.update(where={"id": person.user_id}, data={"timezone": timezone})
        get_user_by_id.cache_delete(person.user_id)
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    ours = (await _add(api, scene, expert_id)).json()
    [theirs] = [
        routine
        for routine in (await _list(api, scene, expert_id))["routines"]
        if routine["from_roster"]
    ]
    assert (ours["timezone"], theirs["timezone"]) == ("Europe/Berlin", None)

    async def zones() -> dict[str, str | None]:
        listed = (await _list(api, scene, expert_id))["routines"]
        return {routine["title"]: routine["timezone"] for routine in listed}

    for routine in (ours, theirs):
        await _switch(api, scene, expert_id, routine["id"], "enable", scene.lead)
        reworded = await _change(
            api, scene, expert_id, routine["id"], {"prompt": "More."}, scene.member
        )
        assert reworded.json()["routine"]["responsible_user_id"] == scene.member.user_id
        await _switch(api, scene, expert_id, routine["id"], "enable", scene.lead)
        await _switch(api, scene, expert_id, routine["id"], "enable", scene.member)
    assert await zones() == dict.fromkeys(("Digest", "Weekly digest"), "Europe/Berlin")

    moved = {"crons": ["0 8 * * 1"]}
    await _change(api, scene, expert_id, ours["id"], moved, scene.member)
    once = {"run_at": "2099-01-01T09:00:00Z"}
    await _change(api, scene, expert_id, theirs["id"], once, scene.member)
    assert await zones() == {"Digest": "America/New_York", "Weekly digest": None}


async def test_switching_one_on_makes_no_job(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    scheduler = mocker.patch.object(routine_jobs, "get_scheduler_client")
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    await _switch(api, scene, expert_id, routine_id, "enable")
    [row] = await _rows(expert_id)
    assert row.enabledAt is not None
    assert (row.scheduleIds, row.sessionId) == ([], None)
    scheduler.assert_not_called()


async def test_what_it_asks_is_answered_before_it_is_switched_on(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _offer(scene, "digest", "Weekly digest", asks=["Which channel?"])
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    [row] = await _rows(expert_id)

    async def on() -> httpx.Response:
        return await _switch(api, scene, expert_id, row.id, "enable")

    await _change(api, scene, expert_id, row.id, {"title": "Ours"})
    refused = await on()
    assert refused.status_code == 409
    assert "Which channel?" in refused.json()["detail"]
    changed = await _change(api, scene, expert_id, row.id, {"prompt": "To #general."})
    assert changed.json()["routine"]["asks"] == []
    switched = await on()
    assert switched.status_code == 200, switched.text
    assert "H" not in switched.json()["routine"]["crons"][0]


@pytest.mark.parametrize(
    ("given", "status"),
    [
        ({"session_mode": "THREAD"}, 422),
        ({"session_mode": "PINNED"}, 422),
        ({"session_mode": "FRESH"}, 200),
        ({"crons": None}, 422),
        ({"crons": []}, 422),
        ({"crons": ["0 9 * * 1"] * 25}, 422),
        ({"crons": ["every monday"]}, 400),
        ({"crons": ["0 0 31 2 *"]}, 400),
        ({"run_at": "2099-01-01T09:00:00Z"}, 422),
        ({"crons": None, "run_at": "2099-01-01T09:00:00Z"}, 200),
        ({"crons": None, "run_at": "2099-01-01T09:00:00"}, 422),
        ({"crons": None, "run_at": "2020-01-01T09:00:00Z"}, 400),
        ({"title": " "}, 422),
        ({"prompt": ""}, 422),
    ],
)
async def test_a_routine_that_cant_work_isnt_added(
    api: httpx.AsyncClient, scene: Scene, given: dict[str, Any], status: int
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    added = await _add(api, scene, expert_id, {**DIGEST, **given})
    assert added.status_code == status, added.text
    assert len(await _rows(expert_id)) == (status == 200)


@pytest.mark.parametrize(
    "times", [{"crons": ["every monday"]}, {"run_at": "2020-01-01T09:00:00Z"}]
)
async def test_it_isnt_changed_to_times_that_dont_work(
    api: httpx.AsyncClient, scene: Scene, times: dict[str, Any]
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    before = await _rows(expert_id)

    changed = await _change(api, scene, expert_id, routine_id, {"title": "New"} | times)

    assert changed.status_code == 400, changed.text
    assert await _rows(expert_id) == before


async def test_a_time_that_has_passed_as_it_is_stored_is_refused(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    """The column keeps milliseconds, so one that is less than that ahead has passed."""
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    now = datetime(2099, 1, 1, 9, 0, 0, 100_100, tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return now

    mocker.patch.object(team_expert_routines, "datetime", Clock)
    for micros, status in ((100_900, 400), (101_100, 200)):
        once = {"run_at": now.replace(microsecond=micros).isoformat()}
        changed = await _change(api, scene, expert_id, routine_id, once)
        assert changed.status_code == status, changed.text


async def test_one_whose_only_time_has_passed_needs_a_new_one(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    past = datetime.now(UTC) - timedelta(minutes=1)
    await db.expertroutine.update(
        where={"id": routine_id},
        data={"crons": [], "runAt": past, "enabledAt": past, "firedAt": past},
    )
    [spent] = (await _list(api, scene, expert_id))["routines"]
    assert spent["enabled"] is False

    refused = await _switch(api, scene, expert_id, routine_id, "enable")
    assert refused.status_code == 400
    again = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    await _change(api, scene, expert_id, routine_id, {"run_at": again})
    switched = await _switch(api, scene, expert_id, routine_id, "enable")
    assert switched.json()["routine"]["enabled"] is True


async def test_an_expert_hired_again_comes_back_with_its_routines_off(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    await _switch(api, scene, expert_id, routine_id, "enable")
    await api.delete(scene.experts(f"/{expert_id}"), headers=scene.headers(scene.owner))
    gone = await _switch(api, scene, expert_id, routine_id, "enable")
    assert gone.status_code == 404
    [row] = await _rows(expert_id)
    assert (row.enabledAt, row.responsibleUserId) == (None, None)

    assert (await _hire(api, scene)).json()["expert"]["id"] == expert_id
    [routine] = (await _list(api, scene, expert_id))["routines"]
    assert (routine["enabled"], routine["responsible_user_id"]) == (False, None)


async def test_deleting_the_team_switches_its_experts_routines_off(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    await _switch(api, scene, expert_id, routine_id, "enable")
    deleted = await api.delete(
        f"/api/orgs/{scene.org_id}/workspaces/{scene.squad}",
        headers=scene.headers(scene.owner),
    )
    assert deleted.status_code == 204, deleted.text
    [row] = await _rows(expert_id)
    assert (row.enabledAt, row.responsibleUserId) == (None, None)


async def test_a_routine_is_changed_only_through_its_own_expert(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    raised = await api.post(
        scene.experts("/raise"),
        json={"name": "Bo"},
        headers=scene.headers(scene.lead),
    )
    other = raised.json()["expert"]["id"]
    for answered in (
        await _switch(api, scene, other, routine_id, "enable"),
        await _switch(api, scene, other, routine_id, "disable"),
        await _change(api, scene, other, routine_id, {"title": "Mine"}),
        await api.delete(
            _path(scene, other, f"/{routine_id}"), headers=scene.headers(scene.lead)
        ),
    ):
        assert answered.status_code == 404
    [row] = await _rows(expert_id)
    assert (row.title, row.enabledAt) == ("Digest", None)


@pytest.mark.parametrize("way", ["change", "remove", "enable"])
@pytest.mark.parametrize("meanwhile", ["words", "time", "takes it over", "nothing"])
async def test_what_was_decided_on_an_older_routine_does_nothing(
    api: httpx.AsyncClient, scene: Scene, way: str, meanwhile: str
) -> None:
    await _every_member_manages(scene)
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    opened = (await _add(api, scene, expert_id)).json()
    routine_id = opened["id"]
    colleague = scene.member
    if meanwhile == "takes it over":
        await _switch(api, scene, expert_id, routine_id, "enable", colleague)
    elif meanwhile != "nothing":
        body = (
            {"prompt": "Theirs."} if meanwhile == "words" else {"crons": ["0 7 * * *"]}
        )
        await _change(api, scene, expert_id, routine_id, body, colleague)
    [before] = await _rows(expert_id)

    answer = await _decides(api, scene, expert_id, routine_id, way, opened["version"])

    if meanwhile == "nothing":
        assert answer.status_code in (200, 204), answer.text
        now = [(row.prompt, bool(row.enabledAt)) for row in await _rows(expert_id)]
        was = before.prompt
        done = {"change": [("Mine.", False)], "enable": [(was, True)], "remove": []}
        assert now == done[way]
        return
    assert answer.status_code == 409, answer.text
    said = answer.json()
    assert said["code"] == "routine_changed"
    assert said["detail"].startswith("Somebody has changed this routine meanwhile.")
    # As the list shows it now, so the next try can go by it.
    [now] = (await _list(api, scene, expert_id))["routines"]
    assert said["routine"] == now
    assert await _rows(expert_id) == [before]
    again = await _decides(api, scene, expert_id, routine_id, way, now["version"])
    assert again.status_code in (200, 204), again.text


async def test_a_change_written_while_it_was_off_doesnt_reach_it_running(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """It would move who is responsible for a routine that is on, without a word."""
    await _every_member_manages(scene)
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    await _switch(api, scene, expert_id, routine_id, "enable", scene.member)
    # Paused after failures: it stays the one's who can start it again.
    await db.expertroutine.update(where={"id": routine_id}, data={"enabledAt": None})
    [opened] = (await _list(api, scene, expert_id))["routines"]
    await _switch(api, scene, expert_id, routine_id, "enable", scene.member)

    mine = {"prompt": "Mine.", "version": opened["version"]}
    late = await _change(api, scene, expert_id, routine_id, mine)

    assert (late.status_code, late.json()["code"]) == (409, "routine_changed")
    assert late.json()["routine"]["enabled"] is True
    [row] = await _rows(expert_id)
    assert (row.responsibleUserId, row.prompt) == (
        scene.member.user_id,
        DIGEST["prompt"],
    )


@pytest.mark.parametrize("way", ["enable", "disable"])
async def test_who_switches_it_gets_the_version_to_go_on_with(
    api: httpx.AsyncClient, scene: Scene, way: str
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    if way == "disable":
        await _switch(api, scene, expert_id, routine_id, "enable")
    said = (await _switch(api, scene, expert_id, routine_id, way)).json()
    version = said.get("routine", said)["version"]

    mine = {"prompt": "Mine.", "version": version}
    changed = await _change(api, scene, expert_id, routine_id, mine)

    assert changed.status_code == 200, changed.text


async def test_who_names_no_version_changes_it_as_it_is(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    await _change(
        api, scene, expert_id, routine_id, {"prompt": "Theirs."}, scene.member
    )

    changed = await _change(api, scene, expert_id, routine_id, {"title": "Mine"})

    assert changed.status_code == 200, changed.text
    [row] = await _rows(expert_id)
    assert (row.title, row.prompt) == ("Mine", "Theirs.")


async def test_a_change_sent_again_finds_itself_saved(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    opened = (await _add(api, scene, expert_id)).json()
    mine = {"prompt": "Mine.", "crons": ["H 7 * * *"], "version": opened["version"]}
    sent = [
        await _change(api, scene, expert_id, opened["id"], mine, person)
        for person in (scene.lead, scene.lead)
    ]
    assert [answer.status_code for answer in sent] == [200, 200]
    assert sent[0].json()["routine"] == sent[1].json()["routine"]
    records = [record[0] for record in await _audited(expert_id)]
    assert records.count("TEAM_EXPERT_ROUTINE_CHANGED") == 1

    # Anything else is another change, and not saved.
    for other in ({"prompt": "Other."}, {"title": "Other"}, {"crons": ["0 9 * * *"]}):
        late = await _change(api, scene, expert_id, opened["id"], mine | other)
        assert late.status_code == 409, late.text

    # Once it is a colleague's to answer for, the same words would take it over.
    await _switch(api, scene, expert_id, opened["id"], "enable", scene.member)
    late = await _change(api, scene, expert_id, opened["id"], mine)
    assert late.status_code == 409, late.text

    # It stays theirs when it is paused.
    await db.expertroutine.update(where={"id": opened["id"]}, data={"enabledAt": None})
    late = await _change(api, scene, expert_id, opened["id"], mine)
    assert late.status_code == 409, late.text

    # On with nobody responsible, as their account is gone, it would become the caller's.
    await db.expertroutine.update(
        where={"id": opened["id"]},
        data={"enabledAt": datetime.now(UTC), "Responsible": {"disconnect": True}},
    )
    late = await _change(api, scene, expert_id, opened["id"], mine)
    assert late.status_code == 409, late.text


async def test_a_new_name_or_a_single_time_sent_again_finds_itself_saved_too(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    opened = (await _add(api, scene, expert_id)).json()
    routine_id = opened["id"]
    # Finer than the column keeps.
    when = datetime.now(UTC).replace(microsecond=123456) + timedelta(days=2)

    once = {"run_at": when.isoformat(), "version": opened["version"]}
    first = await _change(api, scene, expert_id, routine_id, once)
    again = await _change(api, scene, expert_id, routine_id, once)
    assert (first.status_code, again.status_code) == (200, 200), again.text
    other = once | {"run_at": (when + timedelta(hours=1)).isoformat()}
    late = await _change(api, scene, expert_id, routine_id, other)
    assert late.status_code == 409, late.text

    # A new name makes nobody responsible, so it may be a colleague's by now.
    name = {"title": "Mine", "version": first.json()["routine"]["version"]}
    await _change(api, scene, expert_id, routine_id, name)
    await _switch(api, scene, expert_id, routine_id, "enable", scene.member)
    again = await _change(api, scene, expert_id, routine_id, name)
    assert again.status_code == 200, again.text


async def test_a_new_single_time_decided_on_an_older_routine_is_refused(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """A new time for one that runs once goes through switching it on."""
    await _every_member_manages(scene)
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    at = datetime.now(UTC).replace(microsecond=0) + timedelta(days=2)
    once = {"crons": None, "run_at": at.isoformat()}
    opened = (await _add(api, scene, expert_id, DIGEST | once)).json()
    await _change(
        api, scene, expert_id, opened["id"], {"prompt": "Theirs."}, scene.member
    )
    [before] = await _rows(expert_id)

    async def anew(version: str) -> httpx.Response:
        later = (at + timedelta(hours=1)).isoformat()
        return await api.post(
            _path(scene, expert_id, f"/{opened['id']}/enable"),
            json={"version": version, "run_at": later},
            headers=scene.headers(scene.lead),
        )

    late = await anew(opened["version"])
    assert (late.status_code, late.json()["code"]) == (409, "routine_changed")
    assert await _rows(expert_id) == [before]

    assert (await anew(late.json()["routine"]["version"])).status_code == 200
    [row] = await _rows(expert_id)
    assert (row.prompt, row.runAt) == ("Theirs.", at + timedelta(hours=1))


@pytest.mark.parametrize("way", ["change", "remove", "enable"])
async def test_one_removed_as_it_is_refused_comes_without_the_routine(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture, way: str
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    opened = (await _add(api, scene, expert_id)).json()
    await _change(api, scene, expert_id, opened["id"], {"prompt": "Newer."})
    listed = team_expert_routines.list_team_routines

    async def once_removed(*args: str) -> Any:
        await db.expertroutine.delete(where={"id": opened["id"]})
        return await listed(*args)

    mocker.patch.object(team_expert_routines, "list_team_routines", once_removed)
    late = await _decides(api, scene, expert_id, opened["id"], way, opened["version"])

    assert late.status_code == 409, late.text
    assert (late.json()["code"], late.json()["routine"]) == ("routine_changed", None)


async def test_the_same_words_arent_saved_while_it_still_asks(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Saving them would have settled its questions."""
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    opened = (await _add(api, scene, expert_id)).json()
    await db.expertroutine.update(
        where={"id": opened["id"]}, data={"title": "Newer", "asks": ["Which list?"]}
    )

    same = {"prompt": opened["prompt"], "version": opened["version"]}
    late = await _change(api, scene, expert_id, opened["id"], same)

    assert late.status_code == 409, late.text


async def test_an_older_change_with_times_that_dont_work_hears_of_the_newer_one(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    opened = (await _add(api, scene, expert_id)).json()
    await _change(api, scene, expert_id, opened["id"], {"prompt": "Newer."})

    mine = {"crons": ["0 7 * * 8"], "version": opened["version"]}
    late = await _change(api, scene, expert_id, opened["id"], mine)
    assert (late.status_code, late.json()["code"]) == (409, "routine_changed")

    mine["version"] = late.json()["routine"]["version"]
    again = await _change(api, scene, expert_id, opened["id"], mine)
    assert again.status_code == 400, again.text


@pytest.mark.parametrize("second", ["change", "remove", "enable"])
async def test_of_two_at_once_on_one_version_exactly_one_goes_through(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture, second: str
) -> None:
    """The second is asked while the first has read the routine and not yet written: it
    stands at the lock, and reads what the first has saved."""
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    opened = (await _add(api, scene, expert_id)).json()
    routine_id, version = opened["id"], opened["version"]
    read = team_expert_routines._locked_routine
    others: list[asyncio.Task[httpx.Response]] = []

    async def once_read(change: Any, *args: Any) -> prisma.models.ExpertRoutine:
        row = await read(change, *args)
        if not others:
            others.append(
                asyncio.create_task(
                    _decides(api, scene, expert_id, routine_id, second, version)
                )
            )
            async with asyncio.timeout(LOCK_WAIT):
                while not await sessions_waiting_behind(change.tx):
                    assert not others[0].done(), "it didn't wait"
                    await asyncio.sleep(0.02)
        return row

    mocker.patch.object(team_expert_routines, "_locked_routine", once_read)
    try:
        first = await _change(
            api,
            scene,
            expert_id,
            routine_id,
            {"prompt": "The first.", "version": version},
        )
        late = await asyncio.wait_for(others[0], LOCK_WAIT)
    finally:
        await cancel_left_running(*others)

    assert (first.status_code, late.status_code) == (200, 409), late.text
    assert late.json()["routine"]["prompt"] == "The first."
    [row] = await _rows(expert_id)
    assert (row.prompt, row.enabledAt) == ("The first.", None)


async def test_it_stays_when_the_account_responsible_for_it_goes(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    await _switch(api, scene, expert_id, routine_id, "enable", scene.member)

    await db.user.delete(where={"id": scene.member.user_id})

    [routine] = (await _list(api, scene, expert_id))["routines"]
    assert (routine["enabled"], routine["responsible_user_id"]) == (True, None)


async def test_the_organizations_plan_decides_what_starts_work(
    api: httpx.AsyncClient,
    scene: Scene,
    real_entitlement: None,
    set_platform_payment: Callable[[bool], None],
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    set_platform_payment(True)
    forget_org_plan(scene.org_id)

    added = await _add(api, scene, expert_id)
    switched = await _switch(api, scene, expert_id, routine_id, "enable")
    assert (added.status_code, switched.status_code) == (402, 402)
    changed = await _change(api, scene, expert_id, routine_id, {"title": "Ours"})
    off = await _switch(api, scene, expert_id, routine_id, "disable")
    removed = await api.delete(
        _path(scene, expert_id, f"/{routine_id}"), headers=scene.headers(scene.lead)
    )
    assert (changed.status_code, off.status_code) == (200, 200)
    assert removed.status_code == 204


async def test_a_manager_sets_one_up_in_a_chat(
    api: httpx.AsyncClient, scene: Scene, chats_on: None
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    chat = await _chat(scene.lead, expert_id)

    made = await _tool(chat, "schedule_routine", enabled=True, **DIGEST)
    assert made["type"] == "routine", made
    assert "It runs on your usage in" in made["message"]
    assert "It may use no connection." in made["message"]
    [row] = await _rows(expert_id)
    assert (row.title, row.responsibleUserId) == ("Digest", scene.lead.user_id)
    assert (row.sessionMode, row.grantsCredentials) == ("FRESH", False)

    listed = await _tool(chat, "list_routines")
    assert "1 switched on, 1 of them by the user" in listed["message"]
    assert listed["routines"][0]["timezone"] == row.timezone
    assert listed["routines"][0]["responsible_user_id"] == scene.lead.user_id
    off = await _tool(
        chat, "schedule_routine", routine_id=row.id, enabled=False, title="Ours"
    )
    assert "switched off" in off["message"]
    [row] = await _rows(expert_id)
    assert (row.title, row.enabledAt) == ("Ours", None)
    # It is the team's: nothing of it is among the person's own.
    assert not await db.expertroutine.count(where={"userId": scene.lead.user_id})


async def test_a_chat_hides_the_tools_its_expert_doesnt_have(
    api: httpx.AsyncClient, scene: Scene, chats_on: None
) -> None:
    """As a turn of it does, which leaves it the routines and no other expert tool."""
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    chat = await _chat(scene.lead, expert_id)
    hidden = tools.tool_names_in_groups(
        tools.session_expert_groups_disabled(chat.user_id, chat)
    )
    assert not {"list_routines", "schedule_routine"} & hidden
    assert {"install_expert_workflow", "hire_expert", "delegate_to_expert"} <= hidden
    refused = await _tool(chat, "list_expert_workflows")
    assert refused["error"] == "not_for_team_experts", refused
    nobody = tools.session_expert_groups_disabled(None, chat)
    assert "schedule_routine" in tools.tool_names_in_groups(nobody)


async def test_a_change_refused_as_it_is_switched_on_in_a_chat_isnt_made(
    api: httpx.AsyncClient, scene: Scene, chats_on: None
) -> None:
    await _offer(scene, "digest", "Weekly digest", asks=["Which channel?"])
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    [offer] = await _rows(expert_id)
    chat = await _chat(scene.lead, expert_id)

    refused = await _tool(
        chat, "schedule_routine", routine_id=offer.id, enabled=True, title="Ours"
    )
    assert refused["error"] == "unanswered_asks", refused
    [row] = await _rows(expert_id)
    assert (row.title, row.customizedAt) == ("Weekly digest", None)

    answered = await _tool(
        chat, "schedule_routine", routine_id=offer.id, enabled=True, prompt="In #ops."
    )
    assert answered["type"] == "routine", answered
    [row] = await _rows(expert_id)
    assert (row.prompt, row.asks) == ("In #ops.", [])
    assert row.enabledAt is not None


async def test_one_that_runs_once_is_set_up_in_a_chat(
    api: httpx.AsyncClient, scene: Scene, chats_on: None
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    chat = await _chat(scene.lead, expert_id)
    once = {**DIGEST, "crons": None, "delay_seconds": 3600}
    made = await _tool(chat, "schedule_routine", enabled=True, **once)
    [row] = await _rows(expert_id)
    assert row.runAt is not None and row.crons == []
    assert timedelta(minutes=59) < row.runAt - datetime.now(UTC) <= timedelta(hours=1)
    assert f"once at {row.runAt:%Y-%m-%d %H:%M} UTC" in made["message"], made


@pytest.mark.parametrize("given_up", [False, True])
async def test_one_whose_only_time_has_passed_gets_a_new_one_in_a_chat(
    api: httpx.AsyncClient, scene: Scene, chats_on: None, given_up: bool
) -> None:
    """Also by somebody else than whoever was responsible for it, and when it is off by
    then, as it never could start."""
    await _every_member_manages(scene)
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    await _switch(api, scene, expert_id, routine_id, "enable")
    ago = LATEST + timedelta(hours=1) if given_up else timedelta(hours=1)
    passed = datetime.now(UTC).replace(microsecond=0) - ago
    await db.expertroutine.update(
        where={"id": routine_id},
        data={"crons": [], "timezone": None, "runAt": passed, "nextRunAt": passed},
    )
    if given_up:
        assert routine_id not in await claim_due_team_routines(1_000)
        assert (await _rows(expert_id))[0].enabledAt is None
    chat = await _chat(scene.member, expert_id)
    asked = {"routine_id": routine_id, "enabled": True}

    refused = await _tool(chat, "schedule_routine", **asked)
    assert "'delay_seconds'" in refused["message"], refused
    [row] = await _rows(expert_id)
    lead = None if given_up else scene.lead.user_id
    assert (row.runAt, row.responsibleUserId) == (passed, lead)

    taken = await _tool(chat, "schedule_routine", **asked, delay_seconds=3600)
    assert taken["type"] == "routine", taken
    [row] = await _rows(expert_id)
    assert row.enabledAt is not None
    assert row.runAt is not None and row.runAt > datetime.now(UTC)
    assert (row.nextRunAt, row.responsibleUserId) == (row.runAt, scene.member.user_id)


async def test_a_routine_that_cant_be_switched_on_in_a_chat_isnt_added(
    api: httpx.AsyncClient, scene: Scene, chats_on: None, mocker: MockerFixture
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    chat = await _chat(scene.lead, expert_id)
    fails = AsyncMock(side_effect=RuntimeError("no"))
    mocker.patch.object(team_expert_routines, "_notice", fails)
    refused = await _tool(chat, "schedule_routine", enabled=True, **DIGEST)
    assert refused["type"] == "error", refused
    assert await _rows(expert_id) == []


async def test_a_new_name_in_a_chat_leaves_it_with_whoever_is_responsible(
    api: httpx.AsyncClient, scene: Scene, chats_on: None
) -> None:
    await _every_member_manages(scene)
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    await _switch(api, scene, expert_id, routine_id, "enable")
    chat = await _chat(scene.member, expert_id)

    async def named(**asked: Any) -> dict[str, Any]:
        return await _tool(
            chat, "schedule_routine", routine_id=routine_id, enabled=True, **asked
        )

    renamed = await named(title="Ours")
    assert team_expert_routines.GOES_ON in renamed["message"], renamed
    [row] = await _rows(expert_id)
    assert (row.title, row.responsibleUserId) == ("Ours", scene.lead.user_id)
    changed = await named(title="Ours", prompt="More.")
    assert "It runs on your usage in" in changed["message"], changed
    [row] = await _rows(expert_id)
    assert (row.prompt, row.responsibleUserId) == ("More.", scene.member.user_id)


async def test_the_organizations_plan_decides_what_a_chat_sets_up(
    api: httpx.AsyncClient,
    scene: Scene,
    chats_on: None,
    real_entitlement: None,
    set_platform_payment: Callable[[bool], None],
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    chat = await _chat(scene.lead, expert_id)
    set_platform_payment(True)
    forget_org_plan(scene.org_id)

    for asked in ({"enabled": True, **DIGEST}, {"enabled": False, **DIGEST}):
        refused = await _tool(chat, "schedule_routine", **asked)
        assert refused["error"] == "subscription_required", refused
    on = await _tool(chat, "schedule_routine", routine_id=routine_id, enabled=True)
    assert on["error"] == "subscription_required", on
    off = await _tool(chat, "schedule_routine", routine_id=routine_id, enabled=False)
    assert off["type"] == "routine", off
    assert len(await _rows(expert_id)) == 1


async def test_a_member_who_doesnt_manage_is_told_so_in_a_chat(
    api: httpx.AsyncClient, scene: Scene, chats_on: None
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    chat = await _chat(scene.member, expert_id)

    listed = await _tool(chat, "list_routines")
    assert [routine["id"] for routine in listed["routines"]] == [routine_id]
    assert "which the user doesn't" in listed["message"]
    for asked in (
        DIGEST,
        {"routine_id": routine_id},
        {"routine_id": routine_id, "prompt": "Mine."},
    ):
        refused = await _tool(chat, "schedule_routine", enabled=True, **asked)
        assert refused["error"] == "not_a_manager", refused
    [row] = await _rows(expert_id)
    assert (row.prompt, row.enabledAt) == (DIGEST["prompt"], None)


@pytest.mark.parametrize(
    ("asked", "error", "words"),
    [
        (
            {"session_mode": "THREAD"},
            "session_mode_not_available",
            team_routines.ALWAYS_A_NEW_CHAT,
        ),
        (
            {"session_mode": "PINNED", "session_id": "a-chat"},
            "session_mode_not_available",
            team_routines.ALWAYS_A_NEW_CHAT,
        ),
        (
            {"grants_credentials": True},
            "which_connections",
            "It has: none.",
        ),
        ({"integrations": ["github"]}, "which_connections", "It has: none."),
        ({"crons": ["never"]}, "invalid_schedule", "not valid"),
        ({"crons": None}, "invalid_routine", "Say when it runs"),
        ({"title": None, "routine_id": "not-one"}, "routine_not_found", "not-one"),
    ],
)
async def test_what_a_chat_cant_set_up_is_said(
    api: httpx.AsyncClient,
    scene: Scene,
    chats_on: None,
    asked: dict[str, Any],
    error: str,
    words: str,
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    chat = await _chat(scene.lead, expert_id)
    refused = await _tool(chat, "schedule_routine", enabled=True, **{**DIGEST, **asked})
    assert refused["error"] == error, refused
    assert words in refused["message"]
    assert await _rows(expert_id) == []


async def test_a_refused_change_in_a_chat_leaves_the_routine_on(
    api: httpx.AsyncClient, scene: Scene, chats_on: None
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    await _switch(api, scene, expert_id, routine_id, "enable")
    refused = await _tool(
        await _chat(scene.lead, expert_id),
        "schedule_routine",
        routine_id=routine_id,
        enabled=False,
        title=" ",
    )
    assert refused["error"] == "invalid_routine", refused
    assert (await _rows(expert_id))[0].enabledAt is not None


async def test_the_organizations_owner_in_the_team_sets_one_up_in_a_chat(
    api: httpx.AsyncClient, scene: Scene, chats_on: None
) -> None:
    """A plain member of the team, who manages its experts as its admins do."""
    await db.teammember.create(
        data={"teamId": scene.squad, "userId": scene.owner.user_id}
    )
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    await _switch(api, scene, expert_id, routine_id, "enable")
    chat = await _chat(scene.owner, expert_id)

    async def asks(**what: Any) -> dict[str, Any]:
        return await _tool(chat, "schedule_routine", routine_id=routine_id, **what)

    off = await asks(enabled=False)
    assert "switched off" in off["message"], off
    [row] = await _rows(expert_id)
    assert (row.enabledAt, row.title) == (None, "Digest")
    renamed = await asks(enabled=True, title="Ours")
    assert renamed["type"] == "routine", renamed
    [row] = await _rows(expert_id)
    assert row.enabledAt is not None
    assert (row.title, row.responsibleUserId) == ("Ours", scene.owner.user_id)


async def test_its_approval_card_says_in_which_time_zone_it_runs(
    api: httpx.AsyncClient, scene: Scene, chats_on: None
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    routine = (await _add(api, scene, expert_id)).json()
    chat = await _chat(scene.lead, expert_id)
    with acting_as(await team_expert_actor(scene.lead.user_id, expert_id)):
        [card] = await resolve_references(
            "schedule_routine", {"routine_id": routine["id"]}, chat.user_id, chat
        )
    assert card.name == "Digest"
    assert f"Time zone: {routine['timezone']}" in [fact.text for fact in card.meta]


async def test_a_call_sent_again_finds_the_routine_its_first_send_added(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    new = AddTeamExpertRoutineRequest.model_validate(DIGEST)
    routines = [
        await team_expert_routines.add_team_routine(
            scene.lead.user_id,
            scene.org_id,
            scene.squad,
            expert_id,
            new,
            routine_id=f"routine-{expert_id}",
        )
        for _ in range(2)
    ]
    assert routines[0] == routines[1]
    assert len(await _rows(expert_id)) == 1


@pytest.fixture
def chats_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")


async def _offer(
    scene: Scene, key: str, title: str, *, asks: list[str] | None = None
) -> None:
    """A routine that comes with the roster's expert."""
    await db.expertroutine.create(
        data={
            "expertId": scene.template_id,
            "key": key,
            "title": title,
            "prompt": "Sum up the week.",
            "crons": ["H 9 * * 1"],
            "asks": asks or [],
        }
    )


async def _every_member_manages(scene: Scene) -> None:
    await db.team.update(where={"id": scene.squad}, data={"expertManagers": "MEMBERS"})


def _path(scene: Scene, expert_id: str, rest: str = "") -> str:
    return scene.experts(f"/{expert_id}/routines{rest}")


async def _add(
    api: httpx.AsyncClient,
    scene: Scene,
    expert_id: str,
    body: dict[str, Any] | None = None,
) -> httpx.Response:
    return await api.post(
        _path(scene, expert_id),
        json=body or DIGEST,
        headers=scene.headers(scene.lead),
    )


async def _change(
    api: httpx.AsyncClient,
    scene: Scene,
    expert_id: str,
    routine_id: str,
    body: dict[str, Any],
    person: Account | None = None,
) -> httpx.Response:
    return await api.patch(
        _path(scene, expert_id, f"/{routine_id}"),
        json=body,
        headers=scene.headers(person or scene.lead),
    )


async def _decides(
    api: httpx.AsyncClient,
    scene: Scene,
    expert_id: str,
    routine_id: str,
    way: str,
    version: str,
) -> httpx.Response:
    """What the lead does with the routine as it was in *version*."""
    path = _path(scene, expert_id, f"/{routine_id}")
    headers = scene.headers(scene.lead)
    if way == "remove":
        return await api.delete(path, params={"version": version}, headers=headers)
    if way == "enable":
        asked = {"version": version}
        return await api.post(f"{path}/enable", json=asked, headers=headers)
    mine = {"title": "Mine", "prompt": "Mine.", "version": version}
    return await _change(api, scene, expert_id, routine_id, mine)


async def _switch(
    api: httpx.AsyncClient,
    scene: Scene,
    expert_id: str,
    routine_id: str,
    way: str,
    person: Account | None = None,
) -> httpx.Response:
    return await api.post(
        _path(scene, expert_id, f"/{routine_id}/{way}"),
        headers=scene.headers(person or scene.lead),
    )


async def _list(
    api: httpx.AsyncClient,
    scene: Scene,
    expert_id: str,
    person: Account | None = None,
) -> dict[str, Any]:
    listed = await api.get(
        _path(scene, expert_id), headers=scene.headers(person or scene.lead)
    )
    assert listed.status_code == 200, listed.text
    return listed.json()


async def _rows(expert_id: str) -> list[prisma.models.ExpertRoutine]:
    return await db.expertroutine.find_many(
        where={"expertId": expert_id}, order=[{"createdAt": "asc"}, {"id": "asc"}]
    )


async def _chat(person: Account, expert_id: str) -> ChatSession:
    chat = await create_chat_session(person.user_id, dry_run=False, expert_id=expert_id)
    chat.metadata.autopilot_mode = "unsupervised"
    return chat


async def _tool(chat: ChatSession, name: str, **asked: Any) -> dict[str, Any]:
    """What *name* answers in a turn of the chat, which hides what both engines hide."""
    groups = tools.session_expert_groups_disabled(chat.user_id, chat)
    permissions = resolve_session_permissions(chat)
    set_execution_context(
        chat.user_id,
        chat,
        permissions=permissions,
        hidden_tools=tools.tool_names_in_groups(groups)
        | denied_tool_names(permissions),
    )
    try:
        answered = await tools.execute_tool(
            "run_capability",
            {"id": f"tool:{name}", "input": asked},
            chat.user_id,
            chat,
            "call",
            disabled_groups=groups,
            disabled_tools=(),
        )
    finally:
        set_execution_context(None, None)
    return json.loads(str(answered.output))


def _offered(key: str) -> dict[str, Any]:
    """A routine as a new roster words it."""
    return {
        "key": key,
        "title": "New words",
        "prompt": "New.",
        "crons": ["0 7 * * *"],
        "asks": [],
        "session_mode": "THREAD",
    }

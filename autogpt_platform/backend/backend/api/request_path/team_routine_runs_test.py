"""The runs of a team expert's routines, through the real app and Postgres: which are
due, what one needs before it starts, the chat it gets, and what is kept of it."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import httpx
import prisma.models
import pytest
from prisma.enums import OrgMemberStatus, OwnerType, ResourceVisibility
from pytest_mock import MockerFixture

from backend.api.features.experts import team_expert_routines, team_routine_runs
from backend.api.features.experts.team_expert_models import TeamExpertRoutine
from backend.api.features.experts.team_routine_runs import (
    LATEST,
    claim_due_team_routines,
    start_team_routine_once,
    team_routine_result,
    team_routine_to_run,
)
from backend.api.features.schedules import routes as schedule_routes
from backend.api.request_path.conftest import Account, Accounts
from backend.api.request_path.team_expert_routines_test import (
    _add,
    _change,
    _every_member_manages,
    _list,
    _offer,
    _rows,
    _switch,
    chats_on,
)
from backend.api.request_path.team_experts_test import (
    Scene,
    _hire,
    organizations_on,
    scene,
)
from backend.copilot.db import append_expert_run_message
from backend.copilot.executor import processor
from backend.copilot.executor.utils import CoPilotExecutionEntry, ScheduledTurnOrigin
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    append_and_save_message,
    create_chat_session,
)
from backend.copilot.scheduled_chats import service as scheduled_chats
from backend.copilot.scheduled_chats.jobs import (
    jobs_paused,
    pause_jobs,
    resume_jobs,
    team_routine_key,
)
from backend.copilot.scheduled_chats.outcomes import RunFailure, RunOutcome
from backend.copilot.scheduled_chats.run_log import finished_event
from backend.copilot.scheduled_chats.service import ScheduledRun
from backend.data.activity_event import create_activity_event
from backend.data.db import prisma as db
from backend.executor.expert_posts import RUN_METADATA_KIND
from backend.util.testing import migration_sql, sql_statements

__all__ = ["chats_on", "organizations_on", "scene"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("chats_on"),
]

ALL = 1_000
FOLLOWUPS = "/api/schedules/followups"


async def test_its_row_says_when_it_runs_next(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    # Hours from now, whatever the time is.
    soon = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    first, second = soon + timedelta(hours=5), soon + timedelta(hours=9)
    crons = [f"0 {second.hour} * * *", f"0 {first.hour} * * *"]
    routine = await _on(api, scene, {"crons": crons})
    at = routine.nextRunAt
    assert at == first

    expert_id = str(routine.expertId)
    await _change(api, scene, expert_id, routine.id, {"prompt": "More."})
    assert (await _row(routine.id)).nextRunAt == at
    later = "2099-01-01T09:00:00Z"
    await _change(api, scene, expert_id, routine.id, {"run_at": later})
    assert (await _row(routine.id)).nextRunAt == datetime(2099, 1, 1, 9, tzinfo=UTC)
    await _switch(api, scene, expert_id, routine.id, "disable")
    assert (await _row(routine.id)).nextRunAt is None
    # Changed while it is off, it still runs never.
    await _change(api, scene, expert_id, routine.id, {"crons": ["0 9 * * *"]})
    assert (await _row(routine.id)).nextRunAt is None

    await _switch(api, scene, expert_id, routine.id, "enable")
    assert (await _row(routine.id)).nextRunAt is not None
    await api.delete(scene.experts(f"/{expert_id}"), headers=scene.headers(scene.lead))
    assert (await _row(routine.id)).nextRunAt is None


async def test_a_run_that_is_due_is_claimed_once(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    """Also by two that ask at once: both have read it as due before either moves it."""
    routine = await _on(api, scene)
    assert routine.id not in await claim_due_team_routines(ALL)
    await _due(routine.id, minutes=1)

    both_read = asyncio.Barrier(2)
    claimed = team_routine_runs._claimed

    async def once_both_read(row: prisma.models.ExpertRoutine, now: datetime) -> bool:
        if row.id == routine.id:
            await asyncio.wait_for(both_read.wait(), 10)
        return await claimed(row, now)

    mocker.patch.object(team_routine_runs, "_claimed", once_both_read)
    answers = await asyncio.gather(
        claim_due_team_routines(ALL), claim_due_team_routines(ALL)
    )
    mocker.patch.object(team_routine_runs, "_claimed", claimed)

    assert [routine.id in answer for answer in answers].count(True) == 1
    moved = (await _row(routine.id)).nextRunAt
    assert moved is not None and moved > datetime.now(UTC)
    assert routine.id not in await claim_due_team_routines(ALL)


async def test_one_whose_time_is_changed_meanwhile_waits_for_the_new_one(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    routine = await _on(api, scene)
    await _due(routine.id, minutes=1)
    query = team_routine_runs.query_raw_with_schema

    async def then_changed(*asked: Any) -> Any:
        found = await query(*asked)
        await _due(routine.id, minutes=-60)
        return found

    mocker.patch.object(team_routine_runs, "query_raw_with_schema", then_changed)
    assert routine.id not in await claim_due_team_routines(ALL)
    at = (await _row(routine.id)).nextRunAt
    assert at is not None and at < datetime.now(UTC) + timedelta(minutes=61)


@pytest.mark.parametrize(("late", "runs"), [(-10, True), (10, False)])
async def test_a_run_missed_for_long_is_skipped_and_the_next_one_stays(
    api: httpx.AsyncClient, scene: Scene, late: int, runs: bool
) -> None:
    routine = await _on(api, scene)
    await _due(routine.id, minutes=LATEST.total_seconds() / 60 + late)
    assert (routine.id in await claim_due_team_routines(ALL)) is runs
    moved = (await _row(routine.id)).nextRunAt
    assert moved is not None and moved > datetime.now(UTC)


async def test_one_that_runs_once_waits_until_it_could_start(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene, {"crons": None, "run_at": "2099-01-01T09:00:00Z"})
    # The database keeps milliseconds.
    time = datetime.now(UTC).replace(microsecond=0) - timedelta(minutes=1)
    await db.expertroutine.update(
        where={"id": routine.id}, data={"runAt": time, "nextRunAt": time}
    )
    assert routine.id in await claim_due_team_routines(ALL)
    # Refused, say: it is tried again within the hours a late run still happens in.
    waiting = await _row(routine.id)
    assert waiting.firedAt is None and waiting.nextRunAt is not None
    assert waiting.nextRunAt > datetime.now(UTC)
    await _due(routine.id, minutes=1)
    assert routine.id in await claim_due_team_routines(ALL)

    assert await start_team_routine_once(routine.id, time)
    done = await _row(routine.id)
    assert done.firedAt is not None and done.nextRunAt is None
    assert (await team_routine_to_run(routine.id)).not_now == "off"


async def test_one_that_waited_still_runs_at_its_next_time(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Hourly, and started ten minutes late, it doesn't leave the next hour out."""
    routine = await _on(api, scene)
    time = datetime.now(UTC).replace(second=0, microsecond=0) - timedelta(minutes=10)
    await db.expertroutine.update(
        where={"id": routine.id},
        data={"crons": [f"{time.minute} * * * *"], "timezone": "UTC"},
    )
    await _due(routine.id, minutes=0)
    assert routine.id in await claim_due_team_routines(ALL)
    assert (await _row(routine.id)).nextRunAt == time + timedelta(hours=1)


async def test_one_that_never_could_start_is_given_up(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene, {"crons": None, "run_at": "2099-01-01T09:00:00Z"})
    now = datetime.now(UTC).replace(microsecond=0)
    long_ago = now - LATEST - timedelta(minutes=1)
    await db.expertroutine.update(
        where={"id": routine.id}, data={"runAt": long_ago, "nextRunAt": long_ago}
    )
    assert routine.id not in await claim_due_team_routines(ALL)
    row = await _row(routine.id)
    assert (row.enabledAt, row.firedAt, row.nextRunAt) == (None, None, None)
    # Nobody could resume it, as one that failed too often.
    assert row.responsibleUserId is None
    shown = TeamExpertRoutine.of(row)
    assert (shown.enabled, shown.run_at, shown.ran_at) == (False, long_ago, None)


async def test_one_that_ran_its_single_time_says_when(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene, {"crons": None, "run_at": "2099-01-01T09:00:00Z"})
    due = datetime.now(UTC) - timedelta(minutes=5)
    await db.expertroutine.update(
        where={"id": routine.id}, data={"runAt": due, "nextRunAt": due}
    )
    assert TeamExpertRoutine.of(await _row(routine.id)).ran_at is None

    before = datetime.now(UTC)
    assert await start_team_routine_once(routine.id, (await _row(routine.id)).runAt)

    ran = TeamExpertRoutine.of(await _row(routine.id))
    assert not ran.enabled
    assert ran.ran_at is not None and ran.ran_at >= before - timedelta(seconds=1)

    # Given up before that switched it off, long after its time.
    await db.expertroutine.update(
        where={"id": routine.id}, data={"runAt": due - LATEST - timedelta(minutes=1)}
    )
    assert TeamExpertRoutine.of(await _row(routine.id)).ran_at is None

    # Not for a new time, though it isn't switched on yet, nor once it repeats.
    for times in (
        {"runAt": datetime.now(UTC) + timedelta(days=1)},
        {"runAt": None, "crons": ["0 9 * * *"]},
    ):
        await db.expertroutine.update(where={"id": routine.id}, data=times)
        assert TeamExpertRoutine.of(await _row(routine.id)).ran_at is None


async def test_each_organization_has_its_turn(
    api: httpx.AsyncClient, scene: Scene, accounts: Accounts
) -> None:
    """One with many routines, due for longer, doesn't fill the minute."""
    await claim_due_team_routines(ALL)  # Those that other tests left.
    many = [await _on(api, scene)]
    expert_id = str(many[0].expertId)
    many += [await _on(api, scene, expert_id=expert_id) for _ in range(3)]
    for place, routine in enumerate(many):
        await _due(routine.id, minutes=60 - place)
    other_org, other_team = await accounts.team_org(await accounts.personal())
    theirs = await db.expert.create(
        data={
            "name": "Theirs",
            "role": "",
            "identity": "You are Theirs.",
            "ownerType": OwnerType.TEAM,
            "visibility": ResourceVisibility.TEAM,
            "organizationId": other_org,
            "teamId": other_team,
            "Routines": {
                "create": [
                    {
                        "title": "Theirs",
                        "prompt": "Theirs.",
                        "crons": ["0 9 * * *"],
                        "enabledAt": datetime.now(UTC),
                        "nextRunAt": datetime.now(UTC) - timedelta(minutes=1),
                    }
                ]
            },
        },
        include={"Routines": True},
    )
    [other] = theirs.Routines or []

    ours = {routine.id for routine in many}
    first = [id for id in await claim_due_team_routines(2) if id in {*ours, other.id}]
    assert first == [many[0].id, other.id]
    rest = await claim_due_team_routines(ALL)
    assert [id for id in rest if id in ours] == [routine.id for routine in many[1:]]


async def test_starting_a_repeating_one_doesnt_end_it(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    assert await start_team_routine_once(routine.id, None)
    row = await _row(routine.id)
    assert (row.firedAt, row.nextRunAt) == (None, routine.nextRunAt)


async def test_one_switched_on_before_the_row_said_when_gets_its_time(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    # Hours away, so that its next time can't pass meanwhile.
    later = datetime.now(UTC) + timedelta(hours=6)
    routine = await _on(api, scene, {"crons": [f"0 {later.hour} * * *"]})
    expert_id = str(routine.expertId)
    once = await _on(
        api,
        scene,
        {"crons": None, "run_at": "2099-01-01T09:00:00Z"},
        expert_id=expert_id,
    )
    off = await _on(api, scene, expert_id=expert_id)
    await _switch(api, scene, expert_id, off.id, "disable")
    ids = [routine.id, once.id, off.id]
    await db.expertroutine.update_many(
        where={"id": {"in": ids}}, data={"nextRunAt": None}
    )
    [gives] = sql_statements(migration_sql("20261227070200_team_routine_first_time"))
    await db.execute_raw(gives)

    assert not {*ids} & {*await claim_due_team_routines(ALL)}
    assert (await _row(routine.id)).nextRunAt == routine.nextRunAt
    assert (await _row(once.id)).nextRunAt == once.runAt
    assert (await _row(off.id)).nextRunAt is None


async def test_one_whose_times_cant_be_read_holds_up_no_other(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    broken = await _on(api, scene)
    routine = await _on(api, scene, expert_id=str(broken.expertId))
    await _due(broken.id, minutes=2)
    await _due(routine.id, minutes=1)
    await db.expertroutine.update(where={"id": broken.id}, data={"crons": ["never"]})

    claimed = await claim_due_team_routines(ALL)
    assert (broken.id in claimed, routine.id in claimed) == (False, True)
    later = (await _row(broken.id)).nextRunAt
    assert later is not None and later > datetime.now(UTC) + timedelta(minutes=50)


async def test_one_that_is_resumed_runs_at_its_next_time_however_soon(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Nothing has run that it would have to keep away from."""
    routine = await _on(api, scene)
    lead, keys = scene.lead.user_id, [team_routine_key(routine.id)]
    soon = datetime.now(UTC) + timedelta(minutes=30)
    cron = f"{soon.minute} {soon.hour} * * *"
    await db.expertroutine.update(
        where={"id": routine.id},
        data={"crons": [cron], "timezone": "UTC"},
    )
    assert await pause_jobs(lead, keys) == keys
    assert (await _row(routine.id)).nextRunAt is None
    await resume_jobs(lead, keys)
    first = (await _row(routine.id)).nextRunAt
    assert first == soon.replace(second=0, microsecond=0)


async def test_only_what_is_on_and_a_teams_is_claimed(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    await _switch(api, scene, str(routine.expertId), routine.id, "disable")
    due = datetime.now(UTC) - timedelta(minutes=1)
    own = await db.expert.create(
        data={
            "name": "Own",
            "role": "",
            "identity": "You are Own.",
            "ownerUserId": scene.lead.user_id,
            "Routines": {
                "create": [
                    {
                        "title": "Mine",
                        "prompt": "Mine.",
                        "crons": ["0 9 * * *"],
                        "enabledAt": due,
                        "nextRunAt": due,
                    }
                ]
            },
        },
        include={"Routines": True},
    )
    try:
        [mine] = own.Routines or []
        await db.expertroutine.update(where={"id": routine.id}, data={"nextRunAt": due})
        assert not {mine.id, routine.id} & set(await claim_due_team_routines(ALL))
        assert (await team_routine_to_run(mine.id)).not_now == "off"
    finally:
        await db.expert.delete(where={"id": own.id})


async def test_a_run_is_for_whoever_is_responsible(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    run = (await team_routine_to_run(routine.id)).run
    assert run is not None
    assert run.model_dump() == {
        "routine_id": routine.id,
        "expert_id": routine.expertId,
        "organization_id": scene.org_id,
        "team_id": scene.squad,
        "user_id": scene.lead.user_id,
        "title": "Digest",
        "prompt": "Sum up the week.",
        "repeats": True,
        "run_at": None,
        "connection_ids": [],
        "last_result": None,
    }


@pytest.mark.parametrize(
    "gone",
    [
        "nobody_responsible",
        "chats_off",
        "organizations_off",
        "not_a_manager",
        "left_the_team",
        "left_the_organization",
        "expert_paused",
        "team_archived",
        "expert_archived",
    ],
)
async def test_no_run_starts_once_what_it_needs_is_gone(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    routine = await _on(api, scene)
    lead, now = scene.lead.user_id, datetime.now(UTC)
    in_team = {"teamId": scene.squad, "userId": lead}
    expected = gone
    if gone == "nobody_responsible":
        await db.expertroutine.update(
            where={"id": routine.id}, data={"Responsible": {"disconnect": True}}
        )
    elif gone == "chats_off":
        monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    elif gone == "organizations_off":
        monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
        expected = "chats_off"
    elif gone == "not_a_manager":
        await db.teammember.update_many(where=in_team, data={"isAdmin": False})
    elif gone == "left_the_team":
        await db.teammember.delete_many(where=in_team)
        expected = "not_a_manager"
    elif gone == "left_the_organization":
        await db.orgmember.update_many(
            where={"orgId": scene.org_id, "userId": lead},
            data={"status": OrgMemberStatus.SUSPENDED},
        )
        expected = "not_a_manager"
    elif gone == "team_archived":
        await db.team.update(where={"id": scene.squad}, data={"archivedAt": now})
        expected = "not_a_manager"
    else:
        changed = {"expert_paused": {"schedulesPausedAt": now}}.get(gone)
        await db.expert.update(
            where={"id": str(routine.expertId)}, data=changed or {"isArchived": True}
        )
        expected = "expert_paused" if changed else "expert_gone"

    check = await team_routine_to_run(routine.id)
    assert (check.run, check.not_now) == (None, expected)
    # It stays on, and goes on once what it needs is back.
    row = await _row(routine.id)
    assert row.enabledAt is not None and row.nextRunAt == routine.nextRunAt


async def test_a_run_has_a_chat_that_takes_no_persons_message(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    chat = await _run_chat(scene, routine)
    assert chat.metadata.team_expert and chat.metadata.origin == "automation"

    # Of whoever is responsible either, who can read it.
    headers = scene.lead.headers(scene.org_id, scene.squad)
    path = f"/api/chat/sessions/{chat.session_id}"
    assert (await api.get(path, headers=headers)).status_code == 200
    for call, body in (
        ("stream", {"message": "Hi", "is_user_message": True}),
        ("messages/pending", {"message": "Hi"}),
    ):
        refused = await api.post(f"{path}/{call}", json=body, headers=headers)
        assert refused.status_code == 409, refused.text
        assert "a run of a routine" in str(refused.json()["detail"])
    assert not await db.chatmessage.count(where={"sessionId": chat.session_id})


async def test_its_chat_runs_the_routines_turn_and_no_other(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    chat = await _run_chat(scene, routine)
    plain = await create_chat_session(
        scene.lead.user_id, dry_run=False, expert_id=routine.expertId
    )

    def runs(where: ChatSession, scheduled: ScheduledTurnOrigin | None) -> bool:
        entry = CoPilotExecutionEntry(
            session_id=where.session_id,
            user_id=scene.lead.user_id,
            message="Go",
            scheduled=scheduled,
        )
        return processor._may_run_in(where, entry)

    assert runs(chat, ScheduledTurnOrigin(routine_id=routine.id))
    assert not runs(chat, ScheduledTurnOrigin(routine_id=str(uuid.uuid4())))
    assert not runs(chat, ScheduledTurnOrigin(schedule_id="a-follow-up"))
    assert not runs(chat, None)
    assert runs(plain, None)
    # Nor does its turn run in a chat whose copy doesn't say that it is a run.
    assert runs(plain, ScheduledTurnOrigin(routine_id=routine.id))
    its = ScheduledTurnOrigin(routine_id=routine.id, team_expert_id=routine.expertId)
    assert runs(chat, its) and not runs(plain, its)


async def test_only_a_teams_expert_unattended_gets_such_a_chat(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    for how in (
        {"expert_id": routine.expertId, "origin": "interactive"},
        {"origin": "automation"},
    ):
        with pytest.raises(ValueError, match="Only a team's expert"):
            await create_chat_session(
                scene.lead.user_id, dry_run=False, team_routine_id=routine.id, **how
            )


async def test_the_next_run_is_handed_what_the_last_one_that_worked_wrote(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)

    async def ran(status: Any, *said: str) -> None:
        chat = await _run_chat(scene, routine)
        for text in said:
            await append_and_save_message(
                chat.session_id, ChatMessage(role="assistant", content=text)
            )
        # A workflow the run started has answered already.
        await append_expert_run_message(
            user_id=scene.lead.user_id,
            expert_id=str(routine.expertId),
            content="Workflow done",
            message_id=str(uuid.uuid4()),
            organization_id=scene.org_id,
            team_id=scene.squad,
            metadata={"kind": RUN_METADATA_KIND},
            session_id=chat.session_id,
        )
        result = await team_routine_result(chat.session_id)
        event = finished_event(
            routine_id=routine.id,
            turn_id=str(uuid.uuid4()),
            session_id=chat.session_id,
            title="Digest",
            status=status,
            reason=None,
            result_message_id=result,
            team_expert_id=routine.expertId,
        )
        await create_activity_event(scene.lead.user_id, event)

    async def handed() -> str | None:
        run = (await team_routine_to_run(routine.id)).run
        assert run is not None
        return run.last_result.text if run.last_result else None

    await ran("succeeded", "I'll look.", "Nothing new.", "[__COPILOT_SYSTEM_e3b0__] x")
    assert await handed() == "Nothing new."
    await ran("failed", "Half of it")
    assert await handed() == "Nothing new."
    await ran("succeeded", "Two new ones.")
    assert await handed() == "Two new ones."


async def test_a_result_is_read_only_from_the_routines_own_runs(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    private = await create_chat_session(
        scene.lead.user_id, dry_run=False, expert_id=routine.expertId
    )
    said = await append_and_save_message(
        private.session_id, ChatMessage(role="assistant", content="Private")
    )
    assert said is not None
    event = finished_event(
        routine_id=routine.id,
        turn_id="turn",
        session_id=private.session_id,
        title="Digest",
        status="succeeded",
        reason=None,
        result_message_id=await team_routine_result(private.session_id),
        team_expert_id=routine.expertId,
    )
    await create_activity_event(scene.lead.user_id, event)
    run = (await team_routine_to_run(routine.id)).run
    assert run is not None and run.last_result is None


async def test_three_failures_in_a_row_switch_it_off_until_its_manager_resumes_it(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    told = mocker.patch.object(scheduled_chats, "post_notice", AsyncMock())
    routine = await _on(api, scene)
    expert_id, lead = str(routine.expertId), scene.lead.user_id

    async def fails(times: int) -> None:
        for _ in range(times):
            chat = await _run_chat(scene, routine)
            await scheduled_chats.record_scheduled_run(
                ScheduledRun(
                    user_id=lead,
                    schedule_key=routine.id,
                    routine_id=routine.id,
                    session_id=chat.session_id,
                    title="Digest",
                    outcome=RunOutcome(
                        failure=RunFailure(key="turn:budget", kind="budget"),
                        whole_run=True,
                    ),
                )
            )

    await fails(2)
    assert (await _row(routine.id)).enabledAt is not None
    await fails(1)
    off = await _row(routine.id)
    assert (off.enabledAt, off.nextRunAt) == (None, None)
    assert told.await_args is not None
    assert told.await_args.kwargs["user_id"] == lead
    # Whoever is responsible finds and resumes it in the app while they manage the
    # team's experts, and nobody else does.
    mocker.patch.object(schedule_routes, "get_scheduler_client", _no_jobs)
    seat = {"teamId_userId": {"teamId": scene.squad, "userId": lead}}
    # Nor does it start again once a login is connected anew.
    await db.teammember.update(where=seat, data={"isAdmin": False})
    assert not await scheduled_chats.resume_scheduled_chat(lead, routine.id)
    assert len(await scheduled_chats.list_paused_scheduled_chats(lead)) == 1
    for person, leads, finds in (
        (scene.lead, False, False),
        (scene.member, True, False),
        (scene.lead, True, True),
    ):
        await db.teammember.update(where=seat, data={"isAdmin": leads})
        headers = person.headers(scene.org_id, scene.squad)
        listed = await api.get(f"{FOLLOWUPS}/paused", headers=headers)
        assert [(p["schedule_key"], p["routine"]) for p in listed.json()] == (
            [(routine.id, True)] if finds else []
        )
        resumed = await api.post(f"{FOLLOWUPS}/{routine.id}/resume", headers=headers)
        assert resumed.status_code == (200 if finds else 404), resumed.text
    assert (await _row(routine.id)).enabledAt is not None
    assert await scheduled_chats.list_paused_scheduled_chats(lead) == []

    # Paused again, and switched on by somebody else: it is theirs now, and the
    # failures of the one before don't count against it.
    await _every_member_manages(scene)
    await fails(3)
    assert (await _row(routine.id)).enabledAt is None
    await _switch(api, scene, expert_id, routine.id, "enable", scene.member)
    assert await scheduled_chats.list_paused_scheduled_chats(lead) == []
    assert not await scheduled_chats.resume_scheduled_chat(lead, routine.id)
    row = await _row(routine.id)
    assert row.enabledAt is not None and row.responsibleUserId == scene.member.user_id


async def test_one_its_failures_switched_off_isnt_resumed_once_somebody_else_changes_it(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    routine = await _on(api, scene)
    lead, keys = scene.lead.user_id, [team_routine_key(routine.id)]
    assert await pause_jobs(lead, keys) == keys

    async def changed(person: Account, **what: str) -> str | None:
        await _change(api, scene, str(routine.expertId), routine.id, what, person)
        return (await _row(routine.id)).responsibleUserId

    assert await changed(scene.member, title="Ours") == lead
    assert await changed(scene.lead, prompt="More.") == lead
    assert await changed(scene.member, prompt="Less.") is None
    await resume_jobs(lead, keys)
    assert (await _row(routine.id)).enabledAt is None


@pytest.mark.parametrize("how", ["archived", "with its team"])
async def test_archiving_its_expert_ends_its_failures_too(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture, how: str
) -> None:
    mocker.patch.object(scheduled_chats, "post_notice", AsyncMock())
    routine = await _on(api, scene)
    lead = scene.lead.user_id
    await db.scheduledchatstreak.create(
        data={
            "userId": lead,
            "scheduleKey": routine.id,
            "scheduleIds": [team_routine_key(routine.id)],
            "title": "Digest",
            "failureKey": "turn:budget",
            "failureKind": "budget",
            "failures": 3,
            "pausedAt": datetime.now(UTC),
        }
    )
    assert await scheduled_chats.list_paused_scheduled_chats(lead)
    path = scene.experts(f"/{routine.expertId}")
    if how == "with its team":
        path = f"/api/orgs/{scene.org_id}/workspaces/{scene.squad}"
    archived = await api.delete(path, headers=scene.headers(scene.owner))
    assert archived.status_code == 204, archived.text
    assert await scheduled_chats.list_paused_scheduled_chats(lead) == []
    row = await _row(routine.id)
    assert (row.enabledAt, row.nextRunAt, row.responsibleUserId) == (None, None, None)


async def test_the_list_says_which_doesnt_run_until_somebody_switches_it_on(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    off = (await _add(api, scene, expert_id)).json()

    async def stopped() -> dict[str, str | None]:
        listed = await _list(api, scene, expert_id, scene.member)
        return {r["id"]: r["stopped_by"] for r in listed["routines"]}

    assert await stopped() == {routine.id: None, off["id"]: None}
    in_team = {"teamId": scene.squad, "userId": scene.lead.user_id}
    await db.teammember.update_many(where=in_team, data={"isAdmin": False})
    assert await stopped() == {routine.id: None, off["id"]: None}
    await db.team.update(where={"id": scene.squad}, data={"expertManagers": "ADMINS"})
    assert await stopped() == {routine.id: "not_a_manager", off["id"]: None}
    await _every_member_manages(scene)
    await db.teammember.delete_many(where=in_team)
    assert await stopped() == {routine.id: "not_a_manager", off["id"]: None}
    assert (await team_routine_to_run(routine.id)).not_now == "not_a_manager"
    # As erasing their account leaves it.
    await db.expertroutine.update(
        where={"id": routine.id}, data={"Responsible": {"disconnect": True}}
    )
    assert await stopped() == {routine.id: "nobody_responsible", off["id"]: None}
    await _switch(api, scene, expert_id, routine.id, "enable", scene.member)
    assert await stopped() == {routine.id: None, off["id"]: None}


async def test_a_change_that_makes_somebody_responsible_tells_them(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _every_member_manages(scene)
    routine = await _on(api, scene)

    async def notice(person: Account, **change: Any) -> str | None:
        answer = await _change(
            api, scene, str(routine.expertId), routine.id, change, person
        )
        return answer.json()["notice"]

    assert await notice(scene.member, title="Ours") is None
    assert await notice(scene.lead, prompt="More.") is None
    told = await notice(scene.member, prompt="Less.")
    assert told is not None and "It runs on your usage in" in told
    await _switch(api, scene, str(routine.expertId), routine.id, "disable")
    assert await notice(scene.lead, prompt="Even less.") is None


@pytest.mark.parametrize(
    ("crons", "status"),
    [
        (["* * * * *"], 400),
        (["0,30 9 * * 1"], 400),
        (["0 9 * * 1", "30 9 * * 1,2"], 400),
        (["* * 1 2 *"], 400),
        (["0 9 1 2 *", "30 9 1 2 *"], 400),
        # Sunday's last run and Monday's first.
        (["30 23 * * 0", "0 0 * * 1"], 400),
        (["0 * * * *"], 200),
        (["30 8 * * *", "0 13 * * *"], 200),
    ],
)
async def test_it_runs_once_an_hour_at_most(
    api: httpx.AsyncClient, scene: Scene, crons: list[str], status: int
) -> None:
    expert_id = str((await _hire(api, scene)).json()["expert"]["id"])
    given = {"title": "Digest", "prompt": "Sum up.", "crons": crons}
    added = await _add(api, scene, expert_id, given)
    assert added.status_code == status, added.text
    if status == 400:
        assert added.json()["detail"] == team_expert_routines.TOO_OFTEN


async def test_two_times_that_meet_rarely_are_kept_apart_as_they_are_claimed(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    await db.expertroutine.update(
        where={"id": routine.id}, data={"crons": ["* * * * *"], "timezone": "UTC"}
    )
    await _due(routine.id, minutes=3)
    was = (await _row(routine.id)).nextRunAt
    assert routine.id in await claim_due_team_routines(ALL)
    moved = (await _row(routine.id)).nextRunAt
    assert was is not None and moved is not None
    was = was.replace(second=0, microsecond=0)  # its times are whole minutes
    assert timedelta(minutes=59) <= moved - was <= timedelta(minutes=61)


async def test_an_expert_has_only_so_many(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ones it came with don't count."""
    await _offer(scene, "digest", "Weekly digest")
    monkeypatch.setattr(team_expert_routines, "MOST_ROUTINES", 2)
    expert_id = str((await _hire(api, scene)).json()["expert"]["id"])
    added = [(await _add(api, scene, expert_id)).status_code for _ in range(3)]
    assert added == [200, 200, 400]


async def test_whoever_was_responsible_cant_resume_what_was_switched_off(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    routine = await _on(api, scene)
    lead, keys = scene.lead.user_id, [team_routine_key(routine.id)]
    assert await pause_jobs(scene.member.user_id, keys) == []
    assert await pause_jobs(lead, keys) == keys
    assert await pause_jobs(lead, keys) == []
    assert await jobs_paused(lead, keys)
    await _switch(api, scene, str(routine.expertId), routine.id, "disable", scene.owner)
    await resume_jobs(lead, keys)
    assert (await _row(routine.id)).enabledAt is None


def _no_jobs() -> AsyncMock:
    return AsyncMock(get_execution_schedules=AsyncMock(return_value=[]))


async def _on(
    api: httpx.AsyncClient,
    scene: Scene,
    given: dict[str, Any] | None = None,
    *,
    expert_id: str | None = None,
) -> prisma.models.ExpertRoutine:
    """A routine of the team's expert that the lead has switched on."""
    if expert_id is None:
        expert_id = str((await _hire(api, scene)).json()["expert"]["id"])
    body = {
        "title": "Digest",
        "prompt": "Sum up the week.",
        "crons": ["0 9 * * 1"],
        **(given or {}),
    }
    routine_id = (await _add(api, scene, expert_id, body)).json()["id"]
    switched = await _switch(api, scene, expert_id, routine_id, "enable")
    assert switched.status_code == 200, switched.text
    return next(row for row in await _rows(expert_id) if row.id == routine_id)


async def _row(routine_id: str) -> prisma.models.ExpertRoutine:
    return await db.expertroutine.find_unique_or_raise(where={"id": routine_id})


async def _due(routine_id: str, *, minutes: float) -> None:
    at = datetime.now(UTC) - timedelta(minutes=minutes)
    await db.expertroutine.update(where={"id": routine_id}, data={"nextRunAt": at})


async def _run_chat(scene: Scene, routine: prisma.models.ExpertRoutine) -> ChatSession:
    return await create_chat_session(
        scene.lead.user_id,
        dry_run=False,
        expert_id=routine.expertId,
        origin="automation",
        team_routine_id=routine.id,
    )

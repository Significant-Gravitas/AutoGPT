"""A routine of a team's expert runs only where approvals are on for whoever is
responsible for it, so nobody becomes that without them, and it says why it doesn't run."""

from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.api.features.experts import team_routine_runs
from backend.api.features.experts.team_routine_runs import (
    LATEST,
    claim_due_team_routines,
)
from backend.api.features.orgs import rollout
from backend.api.features.schedules import routes as schedule_routes
from backend.api.request_path.conftest import Account
from backend.api.request_path.team_expert_attention_test import _needs, _second_manager
from backend.api.request_path.team_expert_routines_test import (
    _add,
    _change,
    _chat,
    _every_member_manages,
    _list,
    _switch,
    _tool,
    chats_on,
)
from backend.api.request_path.team_experts_test import Scene, organizations_on, scene
from backend.api.request_path.team_routine_runs_test import (
    ALL,
    FOLLOWUPS,
    _due,
    _no_jobs,
    _on,
    _row,
)
from backend.copilot.scheduled_chats.jobs import team_routine_key
from backend.data.db import prisma as db
from backend.util.feature_flag import Flag

__all__ = ["chats_on", "organizations_on", "scene"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("chats_on"),
]

Answer = Literal["on", "off", "unread"]
CANT = "Ada can't run routines for you yet."
COULDNT_CHECK = (
    "We couldn't check whether Ada can run routines for you. Try again in a moment."
)


class Approvals:
    """What PostHog answers about approvals, for each person."""

    def __init__(self) -> None:
        self.of: dict[str, Answer] = {}


@pytest.fixture
def approvals(monkeypatch: pytest.MonkeyPatch) -> Approvals:
    given = Approvals()
    evaluate = rollout.evaluate_feature_flag

    async def answers(flag: Flag, user_id: str, *a: Any, **k: Any) -> tuple[bool, bool]:
        answer = given.of.get(user_id, "on")
        if flag is not Flag.COPILOT_AUTO_MODE:
            return await evaluate(flag, user_id, *a, **k)
        return answer == "on", answer != "unread"

    monkeypatch.setattr(rollout, "evaluate_feature_flag", answers)
    monkeypatch.setattr(rollout, "_flag_backend_configured", lambda: True)
    return given


@pytest.mark.parametrize(
    "answer, status, code, words",
    [
        ("off", 409, "approvals_off", CANT),
        ("unread", 503, "approvals_unread", COULDNT_CHECK),
    ],
)
async def test_nobody_becomes_responsible_without_approvals(
    api: httpx.AsyncClient,
    scene: Scene,
    approvals: Approvals,
    monkeypatch: pytest.MonkeyPatch,
    answer: Answer,
    status: int,
    code: str,
    words: str,
) -> None:
    """By switching one on, taking it over, changing what it does, or resuming it. The
    page knows before."""
    monkeypatch.setattr(schedule_routes, "get_scheduler_client", _no_jobs)
    await _every_member_manages(scene)
    leads = await _on(api, scene)
    expert_id = str(leads.expertId)
    off = (await _add(api, scene, expert_id)).json()
    paused = await _on(api, scene, expert_id=expert_id)
    await _pause(scene.lead, paused.id)
    before = [await _row(id) for id in (leads.id, off["id"], paused.id)]
    approvals.of = {scene.lead.user_id: answer, scene.member.user_id: answer}

    refused = {
        "switch on": await _switch(api, scene, expert_id, off["id"], "enable"),
        "take over": await _switch(
            api, scene, expert_id, leads.id, "enable", scene.member
        ),
        "other instructions": await _change(
            api, scene, expert_id, leads.id, {"prompt": "More."}, scene.member
        ),
        "another time": await _change(
            api, scene, expert_id, leads.id, {"crons": ["0 7 * * *"]}
        ),
        "resume": await _resume(api, scene, paused.id),
    }
    for way, got in refused.items():
        body = got.json()
        assert (got.status_code, body["code"], body["detail"]) == (
            status,
            code,
            words,
        ), way
    assert [await _row(row.id) for row in before] == before
    listed = (await _list(api, scene, expert_id))["permissions"]
    expert = (await _expert(api, scene, expert_id))["permissions"]
    for may in (listed, expert):
        assert (may["can_chat"], may["routines_refused"]) == (False, code)
    # Where the chat's card and the list of follow-ups read it. What isn't known
    # switches nothing off.
    [card] = await _paused(api, scene)
    told = ("approvals_off", CANT) if answer == "off" else (None, None)
    assert (card["refused"], card["refusal"]) == told

    # What makes nobody responsible goes on working.
    for id in (leads.id, off["id"]):
        renamed = await _change(api, scene, expert_id, id, {"title": "News"})
        assert renamed.status_code == 200, renamed.text
    reworded = await _change(api, scene, expert_id, off["id"], {"prompt": "More."})
    assert reworded.status_code == 200, reworded.text
    assert (
        await _switch(api, scene, expert_id, leads.id, "disable")
    ).status_code == 200

    approvals.of = {}
    [card] = await _paused(api, scene)
    assert (card["refused"], card["refusal"]) == (None, None)
    may = (await _list(api, scene, expert_id))["permissions"]
    assert (may["can_chat"], may["routines_refused"]) == (True, None)
    assert (await _switch(api, scene, expert_id, leads.id, "enable")).status_code == 200
    assert (await _resume(api, scene, paused.id)).status_code == 200
    assert (await _row(paused.id)).enabledAt is not None


async def test_who_may_not_manage_them_is_told_that_first(
    api: httpx.AsyncClient, scene: Scene, approvals: Approvals
) -> None:
    routine = await _on(api, scene)
    approvals.of = {scene.member.user_id: "off"}
    got = await _switch(
        api, scene, str(routine.expertId), routine.id, "enable", scene.member
    )
    assert got.status_code == 403, got.text


@pytest.mark.parametrize(
    "answer, code, words",
    [
        ("off", "approvals_off", CANT),
        ("unread", "approvals_unread", COULDNT_CHECK),
    ],
)
async def test_the_expert_says_so_in_a_chat(
    api: httpx.AsyncClient,
    scene: Scene,
    approvals: Approvals,
    answer: Answer,
    code: str,
    words: str,
) -> None:
    """Its chat started while they were on. It adds no routine either."""
    routine = await _on(api, scene)
    chat = await _chat(scene.lead, str(routine.expertId))
    approvals.of = {scene.lead.user_id: answer}
    said = await _tool(
        chat,
        "schedule_routine",
        enabled=True,
        title="News",
        prompt="Sum up.",
        crons=["0 9 * * *"],
    )
    assert (said.get("error"), said["message"]) == (code, words), said
    listed = await _list(api, scene, str(routine.expertId))
    assert [each["id"] for each in listed["routines"]] == [routine.id]


async def test_the_list_says_which_doesnt_run_for_lack_of_approvals(
    api: httpx.AsyncClient, scene: Scene, approvals: Approvals
) -> None:
    """Asked for whoever is responsible, not for the reader. It stays on."""
    routine = await _on(api, scene)
    expert_id, lead = str(routine.expertId), scene.lead.user_id

    async def seen() -> tuple[bool, str | None]:
        """In the list and, if it doesn't run, on the expert's own answer."""
        listed = await _list(api, scene, expert_id, scene.member)
        [one] = listed["routines"]
        stopped = (await _expert(api, scene, expert_id, scene.member))[
            "stopped_routines"
        ]
        assert [(r["id"], r["stopped_by"]) for r in stopped] == (
            [(one["id"], one["stopped_by"])] if one["stopped_by"] else []
        )
        return one["enabled"], one["stopped_by"]

    approvals.of = {scene.member.user_id: "off"}
    assert await seen() == (True, None)
    approvals.of = {lead: "off"}
    assert await seen() == (True, "approvals_off")
    # Nothing is said that isn't known.
    approvals.of = {lead: "unread"}
    assert await seen() == (True, None)
    approvals.of = {lead: "off"}
    in_team = {"teamId": scene.squad, "userId": lead}
    await db.teammember.update_many(where=in_team, data={"isAdmin": False})
    assert await seen() == (True, "not_a_manager")
    # Somebody who only looks at the team isn't told.
    await db.team.update(where={"id": scene.squad}, data={"joinPolicy": "OPEN"})
    assert (await _expert(api, scene, expert_id, scene.outsider))[
        "stopped_routines"
    ] == []
    path = scene.experts(f"/{expert_id}/routines")
    looked = await api.get(path, headers=scene.headers(scene.outsider))
    assert looked.status_code == 403, looked.text


async def test_home_asks_only_those_it_would_run_for_to_take_it_over(
    api: httpx.AsyncClient, scene: Scene, approvals: Approvals
) -> None:
    routine = await _on(api, scene)
    lead, second = scene.lead, await _second_manager(scene)
    await db.user.update(where={"id": lead.user_id}, data={"name": "Nina"})
    assert await _needs(api, scene, second) == []
    approvals.of = {lead.user_id: "off"}

    [item] = await _needs(api, scene, second)
    assert (item["title"], item["description"], item["why_it_matters"]) == (
        "“Digest” isn't running",
        "Ada can't run routines for Nina yet.",
        "Take it over, and it runs for you.",
    )
    action = item["team_expert"]
    assert (action["action"], action["routine_id"]) == ("take_over", routine.id)
    assert (action["refused"], action["refusal"]) == (None, None)
    [stopped] = (await _expert(api, scene, str(routine.expertId), second))[
        "stopped_routines"
    ]
    assert (stopped["title"], stopped["responsible_name"]) == ("Digest", "Nina")
    await db.user.update(where={"id": lead.user_id}, data={"name": None})
    [item] = await _needs(api, scene, second)
    assert item["description"] == (
        "Ada can't run routines yet for whoever is responsible for it."
    )
    # Neither whoever is responsible nor somebody it wouldn't run for either, and
    # nobody while that can't be read for whoever is responsible.
    assert await _needs(api, scene, lead) == []
    approvals.of = {lead.user_id: "off", second.user_id: "off"}
    assert await _needs(api, scene, second) == []
    # It stays for somebody for whom that can't be read: taking it over asks again. Only
    # nothing is promised.
    approvals.of = {lead.user_id: "off", second.user_id: "unread"}
    [item] = await _needs(api, scene, second)
    assert item["why_it_matters"] == "It doesn't run until someone takes it over."
    action = item["team_expert"]
    assert (action["action"], action["refused"], action["refusal"]) == (
        "take_over",
        None,
        None,
    )
    approvals.of = {lead.user_id: "unread"}
    assert await _needs(api, scene, second) == []

    # Nobody is responsible: it stays for a manager who can't take it over, and says so.
    await db.expertroutine.update(
        where={"id": routine.id}, data={"Responsible": {"disconnect": True}}
    )
    approvals.of = {second.user_id: "off"}
    [item] = await _needs(api, scene, second)
    assert item["title"] == "“Digest” needs someone responsible"
    action = item["team_expert"]
    assert (action["refused"], action["refusal"]) == ("approvals_off", CANT)
    [item] = await _needs(api, scene, lead)
    assert item["team_expert"]["refused"] is None


@pytest.mark.parametrize("approved", [False, True])
async def test_one_that_was_to_run_once_says_why_it_never_did(
    api: httpx.AsyncClient, scene: Scene, approvals: Approvals, approved: bool
) -> None:
    at = "2099-01-01T09:00:00Z"
    routine = await _on(api, scene, {"crons": None, "run_at": at})
    expert_id = str(routine.expertId)
    approvals.of = {} if approved else {scene.lead.user_id: "off"}
    passed = datetime.now(UTC) - LATEST - timedelta(minutes=1)
    await db.expertroutine.update(where={"id": routine.id}, data={"runAt": passed})
    await _due(routine.id, minutes=1)
    assert routine.id not in await claim_due_team_routines(ALL)

    async def seen() -> tuple[bool, str | None]:
        [one] = (await _list(api, scene, expert_id))["routines"]
        assert one["ran_at"] is None
        return one["enabled"], one["stopped_by"]

    assert await seen() == (False, None if approved else "approvals_off")
    path = scene.experts(f"/{expert_id}/runs")
    runs = (await api.get(path, headers=scene.headers(scene.lead))).json()["runs"]
    told = [(run["started"], run["reason"]) for run in runs]
    assert told == (
        []
        if approved
        else [
            (
                False,
                "It didn't run: Ada couldn't run routines for whoever was responsible "
                "for it.",
            )
        ]
    )

    # With a new time there is nothing to say any more.
    approvals.of = {}
    later = await _change(api, scene, expert_id, routine.id, {"run_at": at})
    assert later.status_code == 200, later.text
    assert await seen() == (False, None)


async def test_why_it_never_ran_is_written_before_it_is_given_up(
    api: httpx.AsyncClient,
    scene: Scene,
    approvals: Approvals,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When either can't be written, the next check does both, and says it once."""
    routine = await _on(api, scene, {"crons": None, "run_at": "2099-01-01T09:00:00Z"})
    expert_id, lead = str(routine.expertId), scene.lead.user_id
    approvals.of = {lead: "off"}
    passed = datetime.now(UTC) - LATEST - timedelta(minutes=1)
    await db.expertroutine.update(where={"id": routine.id}, data={"runAt": passed})
    path = scene.experts(f"/{expert_id}/runs")

    for broken in ("create_activity_event", "give_up_team_routine", None):
        await _due(routine.id, minutes=1)
        with monkeypatch.context() as patched:
            if broken:
                down = AsyncMock(side_effect=ConnectionError("the database is away"))
                patched.setattr(team_routine_runs, broken, down)
            assert routine.id not in await claim_due_team_routines(ALL)
        row = await db.expertroutine.find_unique_or_raise(where={"id": routine.id})
        assert (row.enabledAt is None, row.responsibleUserId) == (
            (False, lead) if broken else (True, None)
        )
        runs = (await api.get(path, headers=scene.headers(scene.lead))).json()["runs"]
        assert len(runs) == (0 if broken == "create_activity_event" else 1)
        [one] = (await _list(api, scene, expert_id))["routines"]
        assert one["stopped_by"] == "approvals_off"


async def _expert(
    api: httpx.AsyncClient, scene: Scene, expert_id: str, person: Account | None = None
) -> dict[str, Any]:
    headers = scene.headers(person or scene.lead)
    answer = await api.get(scene.experts(f"/{expert_id}"), headers=headers)
    assert answer.status_code == 200, answer.text
    return answer.json()


async def _paused(api: httpx.AsyncClient, scene: Scene) -> list[dict[str, Any]]:
    headers = scene.lead.headers(scene.org_id, scene.squad)
    answer = await api.get(f"{FOLLOWUPS}/paused", headers=headers)
    assert answer.status_code == 200, answer.text
    return answer.json()


async def _pause(person: Account, routine_id: str) -> None:
    """As three runs that fail the same way leave it."""
    await db.scheduledchatstreak.create(
        data={
            "userId": person.user_id,
            "scheduleKey": routine_id,
            "scheduleIds": [team_routine_key(routine_id)],
            "title": "Digest",
            "failureKey": "turn:budget",
            "failureKind": "budget",
            "failures": 3,
            "pausedAt": datetime.now(UTC),
        }
    )
    await db.expertroutine.update(
        where={"id": routine_id}, data={"enabledAt": None, "nextRunAt": None}
    )


async def _resume(
    api: httpx.AsyncClient, scene: Scene, routine_id: str
) -> httpx.Response:
    return await api.post(
        f"{FOLLOWUPS}/{routine_id}/resume",
        headers=scene.lead.headers(scene.org_id, scene.squad),
    )

"""What a person's own place shows of their work in a company, and their chats of a
team expert's routine: through the real routes and Postgres."""

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pytest_mock import MockerFixture

from backend.api.features.billing.subscriptions import routes as subscriptions
from backend.api.features.home import service as home
from backend.api.features.search.content_handlers import ChatSessionHandler
from backend.api.request_path.conftest import Account, Accounts
from backend.api.request_path.team_expert_routines_test import chats_on
from backend.api.request_path.team_experts_test import Scene, organizations_on, scene
from backend.api.request_path.team_routine_runs_test import ALL, _on, _run_chat
from backend.copilot.db import (
    get_sessions_with_pending_question,
    set_session_pending_question,
    user_has_any_session,
)
from backend.copilot.model import (
    ChatMessage,
    append_and_save_message,
    create_chat_session,
    update_session_title,
)
from backend.copilot.scheduled_chats.outcomes import RunFailure, RunOutcome
from backend.copilot.scheduled_chats.service import (
    ScheduledRun,
    record_scheduled_run,
)
from backend.data.activity_event import (
    ActivityEventCategory,
    ActivityEventDraft,
    create_activity_event,
)
from backend.data.db import prisma as db

__all__ = ["chats_on", "organizations_on", "scene"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("organizations_on"),
]


@pytest.mark.usefixtures("chats_on")
async def test_a_routines_run_is_no_recent_chat_of_whoever_is_responsible(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Also one with a title. It stays under the expert's runs, and its link opens."""
    lead = scene.lead.user_id
    headers = scene.lead.headers(scene.org_id, scene.squad)
    routine = await _on(api, scene)
    run = await _run_chat(scene, routine)
    assert not await user_has_any_session(lead)
    chat = await create_chat_session(
        lead, dry_run=False, expert_id=routine.expertId, origin="interactive"
    )
    assert await user_has_any_session(lead)
    for made in (run, chat):
        await append_and_save_message(
            made.session_id, ChatMessage(role="user", content="Sum up the week.")
        )
        await update_session_title(made.session_id, lead, "Zebra weekly digest")
        await set_session_pending_question(
            made.session_id, lead, "Which week?", datetime.now(UTC)
        )

    lists = {
        "recent": "/api/chat/sessions",
        "the expert's": f"/api/chat/sessions?expert_id={routine.expertId}",
        "experts'": "/api/chat/session-groups",
        "search": "/api/search/global?q=Zebra",
    }
    for name, path in lists.items():
        listed = await api.get(path, headers=headers)
        assert listed.status_code == 200, (name, listed.text)
        assert chat.session_id in listed.text, name
        assert run.session_id not in listed.text, name
    counted = (await api.get("/api/chat/sessions", headers=headers)).json()
    assert counted["total"] == 1

    search = ChatSessionHandler()
    to_index = {item.content_id for item in await search.get_missing_items(ALL)}
    for searchable in (to_index, await search.get_valid_content_ids()):
        assert chat.session_id in searchable and run.session_id not in searchable

    asked = await get_sessions_with_pending_question(lead)
    assert [waiting.session_id for waiting in asked] == [chat.session_id]

    opened = await api.get(f"/api/chat/sessions/{run.session_id}", headers=headers)
    assert opened.status_code == 200, opened.text
    for person in (scene.member, scene.outsider, scene.stranger):
        theirs = await api.get(
            f"/api/chat/sessions/{run.session_id}", headers=scene.headers(person)
        )
        assert theirs.status_code in (403, 404), theirs.text


@pytest.mark.usefixtures("chats_on")
@pytest.mark.parametrize("stops", [True, False], ids=["it pauses", "it goes on"])
async def test_a_failing_routine_tells_whoever_is_responsible_in_their_chats(
    api: httpx.AsyncClient, scene: Scene, stops: bool
) -> None:
    """Once, beside the note in the run, which isn't among their chats. It leads to
    the run whose failure was the third, also once there were more."""
    routine = await _on(api, scene)
    lead, headers = scene.lead.user_id, scene.lead.headers(scene.org_id, scene.squad)
    failure = RunFailure(key="tool:fetch", kind="error")
    runs: list[str] = []
    for _ in range(4 if not stops else 3):
        run = await _run_chat(scene, routine)
        runs.append(run.session_id)
        await record_scheduled_run(
            ScheduledRun(
                user_id=lead,
                schedule_key=routine.id,
                routine_id=routine.id,
                session_id=run.session_id,
                title="Digest",
                outcome=RunOutcome(failure=failure, whole_run=stops),
            )
        )

    [chat] = (await api.get("/api/chat/sessions", headers=headers)).json()["sessions"]
    assert chat["title"] == "Digest"
    opened = await api.get(f"/api/chat/sessions/{chat['id']}", headers=headers)
    [note] = opened.json()["messages"]
    assert "“Digest” keeps failing" in note["content"]
    actions = {each["label"]: each for each in note["metadata"]["actions"]}
    assert ("Resume" in actions) is stops
    third = runs[2]
    assert actions["Open the chat"]["href"] == f"/copilot?sessionId={third}"
    the_run = await api.get(f"/api/chat/sessions/{third}", headers=headers)
    [beside] = the_run.json()["messages"]
    assert beside["content"] == note["content"]


async def test_home_in_ones_own_place_lists_only_what_was_made_there(
    api: httpx.AsyncClient, accounts: Accounts, mocker: MockerFixture
) -> None:
    person = await accounts.personal()
    company, team = await accounts.team_org(person)
    _schedules(mocker, home, [])
    categories: tuple[ActivityEventCategory, ...] = ("FILE", "INTEGRATION", "SCHEDULE")
    for category in categories:
        for place, where in ((person.org_id, "own"), (company, "company")):
            await _made(person, category, f"{where} {category}", place)
    old = await _made(person, "SCHEDULE", "old one", person.org_id)
    # From before an entry said where it was made.
    await db.activityevent.update(where={"id": old}, data={"organizationId": None})

    everything = {*(f"own {category}" for category in categories), "old one"}
    for headers in (person.headers(), person.signed_in()):
        assert await _recent_work(api, headers) == everything
    assert await _recent_work(api, person.headers(company, team)) == set()


async def test_only_schedules_on_ones_own_plan_wait_for_it(
    api: httpx.AsyncClient, accounts: Accounts, mocker: MockerFixture
) -> None:
    person = await accounts.personal()
    company, _ = await accounts.team_org(person)
    await db.user.update(
        where={"id": person.user_id}, data={"subscriptionTier": "NO_TIER"}
    )

    async def waiting(*places: str | None) -> int:
        _schedules(mocker, subscriptions, [_workflow(place) for place in places])
        answer = await api.get("/api/credits/subscription", headers=person.headers())
        assert answer.status_code == 200, answer.text
        return answer.json()["paused_workflow_schedules"]

    assert await waiting(company, company) == 0
    assert await waiting(company, person.org_id, person.org_id, None) == 3


def _workflow(place: str | None) -> SimpleNamespace:
    return SimpleNamespace(kind="graph", organization_id=place)


def _schedules(mocker: MockerFixture, module: Any, schedules: list[Any]) -> None:
    """The scheduler, a service these tests don't start."""
    scheduler = MagicMock(get_execution_schedules=AsyncMock(return_value=schedules))
    mocker.patch.object(module, "get_scheduler_client", return_value=scheduler)


async def _made(
    person: Account, category: ActivityEventCategory, title: str, place: str
) -> str:
    draft = ActivityEventDraft(
        category=category,
        event_type=f"{category.lower()}.created",
        title=title,
        organization_id=place,
        # Each by an actor of its own: a card shows a few of each.
        graph_exec_id=str(uuid.uuid4()),
    )
    return (await create_activity_event(person.user_id, draft)).id


async def _recent_work(api: httpx.AsyncClient, headers: dict[str, str]) -> set[str]:
    answer = await api.get("/api/home", headers=headers)
    assert answer.status_code == 200, answer.text
    groups = answer.json()["recent_work"]["groups"]
    return {item["title"] for group in groups for item in group["items"]}

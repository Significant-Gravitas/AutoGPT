"""What a team's expert asked somebody in their chat with it, on their Home: through
the real routes and Postgres."""

from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest
from prisma.enums import OrgMemberStatus

from backend.api.features.home import service as home
from backend.api.request_path.conftest import Account
from backend.api.request_path.team_expert_chats_test import (
    Scene,
    _chat,
    _tool,
    chats_on,
    scene,
)
from backend.copilot.model import clear_pending_question
from backend.data.db import prisma

__all__ = ["chats_on", "scene"]

pytestmark = pytest.mark.asyncio(loop_scope="session")

QUESTION = "Which quarter do you mean?"


@pytest.fixture(autouse=True)
def no_scheduler(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    from backend.util import clients

    monkeypatch.setattr(home, "get_scheduler_client", clients.get_scheduler_client)


def _no_team_picked(scene: Scene, person: Account) -> dict[str, str]:
    return {**person.signed_in(), "X-Org-Id": scene.org_id}


async def _questions(
    api: httpx.AsyncClient, headers: dict[str, str]
) -> list[dict[str, Any]]:
    answer = await api.get("/api/home", headers=headers)
    assert answer.status_code == 200, answer.text
    return [item for item in answer.json()["attention"] if item["kind"] == "question"]


async def test_it_stands_on_the_home_of_whose_chat_it_is(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    member = scene.member
    chat = await _chat(api, scene)
    await _tool(chat, "ask_question", {"questions": [{"question": QUESTION}]})

    [item] = await _questions(api, member.headers(scene.org_id, scene.squad))
    assert item["title"] == "Ada has a question"
    assert item["description"] == QUESTION
    assert (item["expert"]["id"], item["expert"]["name"]) == (scene.expert_id, "Ada")
    assert item["primary_action"]["href"] == (
        f"/copilot?organizationId={scene.org_id}&teamId={scene.squad}"
        f"&sessionId={chat.session_id}"
    )
    # Also on the organization's Home with no team picked; not in another team's, nor
    # in their own place.
    [whole] = await _questions(api, _no_team_picked(scene, member))
    assert whole == item
    assert await _questions(api, member.headers(scene.org_id, scene.general)) == []
    for own in (member.headers(), member.signed_in()):
        assert await _questions(api, own) == []
    for person in (scene.owner, scene.stranger):
        assert await _questions(api, scene.headers(person)) == []

    await clear_pending_question(chat)
    assert await _questions(api, member.headers(scene.org_id, scene.squad)) == []


async def _leaves_the_team(scene: Scene, member: Account) -> None:
    await prisma.teammember.delete_many(
        where={"teamId": scene.squad, "userId": member.user_id}
    )


async def _is_suspended_in_it(scene: Scene, member: Account) -> None:
    await prisma.teammember.update_many(
        where={"teamId": scene.squad, "userId": member.user_id},
        data={"status": OrgMemberStatus.SUSPENDED},
    )


async def _the_expert_is_archived(scene: Scene, member: Account) -> None:
    await prisma.expert.update_many(
        where={"id": scene.expert_id}, data={"isArchived": True}
    )


@pytest.mark.parametrize(
    "ends", [_leaves_the_team, _is_suspended_in_it, _the_expert_is_archived]
)
async def test_it_is_gone_once_they_may_not_chat_with_it(
    api: httpx.AsyncClient,
    scene: Scene,
    ends: Callable[[Scene, Account], Awaitable[None]],
) -> None:
    chat = await _chat(api, scene)
    await _tool(chat, "ask_question", {"questions": [{"question": QUESTION}]})
    headers = _no_team_picked(scene, scene.member)
    assert len(await _questions(api, headers)) == 1

    await ends(scene, scene.member)

    assert await _questions(api, headers) == []


async def test_it_waits_while_an_answer_would_be_refused(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = await _chat(api, scene)
    await _tool(chat, "ask_question", {"questions": [{"question": QUESTION}]})
    headers = scene.member.headers(scene.org_id, scene.squad)

    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    assert await _questions(api, headers) == []
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    assert len(await _questions(api, headers)) == 1

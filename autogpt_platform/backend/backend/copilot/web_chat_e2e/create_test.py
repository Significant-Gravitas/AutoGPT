"""A chat made from the web chat is made as dev's route made it.

The create route now shares its first half (the expert, the connection and
the plan check) and the cloud chat it makes with the chat service's
``start_chat``. Each scenario makes one chat through the real route and
records the answer and the chat as its maker then loads it, against the
records in ``dev_answers/`` made on dev's route.
"""

import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from prisma.enums import SubscriptionTier
from pytest_snapshot.plugin import Snapshot

from .harness import World
from .records import assert_answered_as_dev_did

pytestmark = pytest.mark.real_org_access


async def a_plain_chat(w: World) -> dict[str, Any]:
    you = await w.account("you")
    return await w.observe_create(you, {})


async def a_chat_starting_on_a_picked_mode(w: World) -> dict[str, Any]:
    you = await w.account("you")
    return await w.observe_create(you, {"autopilot_mode": "ask_first"})


async def a_named_chat(w: World) -> dict[str, Any]:
    you = await w.account("you")
    named = w.name(str(uuid.uuid4()), "<named chat>")
    return await w.observe_create(you, {"session_id": named})


async def a_named_chat_made_again(w: World) -> dict[str, Any]:
    you = await w.account("you")
    named = w.name(str(uuid.uuid4()), "<named chat>")
    w.chats.add(named)
    assert (await w.request(you, "POST", "/api/chat/sessions", {"session_id": named}))[
        "status"
    ] == 200
    return await w.observe_create(you, {"session_id": named})


async def a_name_someone_else_took(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you")
    named = w.name(str(uuid.uuid4()), "<named chat>")
    w.chats.add(named)
    taken = await w.request(owner, "POST", "/api/chat/sessions", {"session_id": named})
    assert taken["status"] == 200, taken
    return await w.observe_create(you, {"session_id": named})


async def an_experts_chat(w: World) -> dict[str, Any]:
    you = await w.account("you")
    expert = await w.expert(you)
    return await w.observe_create(you, {"expert_id": expert})


async def an_experts_kickoff_chat_made_again(w: World) -> dict[str, Any]:
    you = await w.account("you")
    expert = await w.expert(you)
    body = {"expert_id": expert, "expert_kickoff": True}
    await w.chat(you, "kickoff chat", **body)
    return await w.observe_create(you, body)


async def an_expert_you_never_hired(w: World) -> dict[str, Any]:
    you = await w.account("you")
    owner = await w.account("owner")
    theirs = await w.expert(owner, "their expert")
    return await w.observe_create(you, {"expert_id": theirs})


async def an_expert_you_never_hired_on_a_connection_you_do_not_have(
    w: World,
) -> dict[str, Any]:
    you = await w.account("you")
    owner = await w.account("owner")
    theirs = await w.expert(owner, "their expert")
    body = {
        "expert_id": theirs,
        "llm_auth_provider": "codex",
        "llm_credential_id": str(uuid.uuid4()),
    }
    return await w.observe_create(you, body)


async def a_chat_without_a_plan(w: World) -> dict[str, Any]:
    you = await w.account("you", tier=SubscriptionTier.NO_TIER)
    return await w.observe_create(you, {})


async def a_chat_on_a_connection_you_do_not_have(w: World) -> dict[str, Any]:
    you = await w.account("you")
    body = {"llm_auth_provider": "codex", "llm_credential_id": str(uuid.uuid4())}
    return await w.observe_create(you, body)


async def a_chat_in_an_organization_whose_plan_ended(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    await w.end_plan(team)
    return await w.observe_create(you, {}, team.team())


async def an_experts_chat_whose_organizations_plan_ended(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    expert = await w.expert(you, workspace=team)
    await w.end_plan(team)
    # Made from their own organization: the expert's decides.
    return await w.observe_create(you, {"expert_id": expert})


SCENARIOS: tuple[Callable[[World], Awaitable[dict[str, Any]]], ...] = (
    a_plain_chat,
    a_chat_starting_on_a_picked_mode,
    a_named_chat,
    a_named_chat_made_again,
    a_name_someone_else_took,
    an_experts_chat,
    an_experts_kickoff_chat_made_again,
    an_expert_you_never_hired,
    an_expert_you_never_hired_on_a_connection_you_do_not_have,
    a_chat_without_a_plan,
    a_chat_on_a_connection_you_do_not_have,
    a_chat_in_an_organization_whose_plan_ended,
    an_experts_chat_whose_organizations_plan_ended,
)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.__name__)
async def test_every_new_chat_is_made_as_dev_made_it(
    world: World,
    snapshot: Snapshot,
    scenario: Callable[[World], Awaitable[dict[str, Any]]],
) -> None:
    observed = await scenario(world)
    assert_answered_as_dev_did(snapshot, f"create_{scenario.__name__}", observed)

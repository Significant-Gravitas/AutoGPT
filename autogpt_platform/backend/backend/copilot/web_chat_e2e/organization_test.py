"""A message sent in a team organization is answered as dev's route answered
it: the workspace a request names, a chat several people talk in, and the
organization's plan and allowance.

Like ``send_test.py``, each scenario makes the state one case needs through
the app's routes and data layer, then sends one message through the real
chat stream route and records the answer, the turns handed to the copilot
executor and the chat as a reader then loads it, against the records in
``dev_answers/`` made on dev's route.
"""

from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from prisma.enums import SubscriptionTier
from pytest_snapshot.plugin import Snapshot

from backend.copilot.active_turns import get_running_turn_limit

from .harness import World
from .records import assert_answered_as_dev_did

pytestmark = pytest.mark.real_org_access

PLAN = {"message": "Plan my week"}


async def a_chat_sent_from_another_organization(w: World) -> dict[str, Any]:
    you = await w.account("you")
    team = await w.organization(you)
    other = await w.organization(you, label="other")
    # The organization's own chat, in none of its teams, so only its
    # organization tells the two apart.
    chat = await w.chat(you, "chat", headers=team.home())
    return await w.observe(
        you, chat, PLAN, reader=you, headers=other.home(), reader_headers=team.home()
    )


async def a_chat_sent_from_another_team(w: World) -> dict[str, Any]:
    you = await w.account("you")
    team = await w.organization(you)
    other = await w.another_team(team, you)
    chat = await w.chat(you, "chat", headers=team.team())
    return await w.observe(
        you, chat, PLAN, reader=you, headers=other.team(), reader_headers=team.team()
    )


async def a_teams_chat_sent_from_its_organizations_home(w: World) -> dict[str, Any]:
    you = await w.account("you")
    team = await w.organization(you)
    chat = await w.chat(you, "chat", headers=team.team())
    return await w.observe(
        you, chat, PLAN, reader=you, headers=team.home(), reader_headers=team.team()
    )


async def a_chat_in_a_team_you_left(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat(you, "chat", headers=team.team())
    await w.leave_team(you, team)
    return await w.observe(you, chat, PLAN, reader=None, headers=team.home())


async def a_message_in_a_chat_you_were_added_to(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat(owner, "their chat", headers=team.team())
    await w.add_to_chat(owner, chat, you)
    return await w.observe(
        you, chat, PLAN, reader=owner, headers=team.team(), reader_headers=team.team()
    )


async def a_message_while_someone_elses_turn_runs(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat(owner, "their chat", headers=team.team())
    await w.add_to_chat(owner, chat, you)
    await w.start(owner, chat, "Plan my week", headers=team.team())
    body = {"message": "Add Friday too"}
    return await w.observe(
        you, chat, body, reader=owner, headers=team.team(), reader_headers=team.team()
    )


async def a_message_at_the_creators_running_cap(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat(owner, "their chat", headers=team.team())
    await w.add_to_chat(owner, chat, you)
    for n in range(get_running_turn_limit()):
        await w.start(owner, await w.chat(owner, f"running chat {n}"), "Plan my week")
    return await w.observe(
        you, chat, PLAN, reader=owner, headers=team.team(), reader_headers=team.team()
    )


async def a_send_in_an_organization_whose_plan_ended(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat(you, "chat", headers=team.team())
    await w.end_plan(team)
    return await w.observe(
        you, chat, PLAN, reader=you, headers=team.team(), reader_headers=team.team()
    )


async def a_send_on_your_own_connection_in_an_organization_whose_plan_ended(
    w: World,
) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat_on_chatgpt(you, "chat", team)
    await w.end_plan(team)
    return await w.observe(
        you, chat, PLAN, reader=you, headers=team.team(), reader_headers=team.team()
    )


async def a_send_with_the_organizations_allowance_spent(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you")
    team = await w.organization(owner, you)
    chat = await w.chat(you, "chat", headers=team.team())
    await w.spend_the_days_allowance_in(you, team)
    return await w.observe(
        you, chat, PLAN, reader=you, headers=team.team(), reader_headers=team.team()
    )


async def the_advanced_model_in_a_team_on_max(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you", tier=SubscriptionTier.NO_TIER)
    team = await w.organization(owner, you, plan="MAX")
    chat = await w.chat(you, "chat", headers=team.team())
    body = {**PLAN, "model": "advanced"}
    return await w.observe(
        you, chat, body, reader=you, headers=team.team(), reader_headers=team.team()
    )


async def the_advanced_model_on_max_in_a_team_on_pro(w: World) -> dict[str, Any]:
    owner = await w.account("owner")
    you = await w.account("you", tier=SubscriptionTier.MAX)
    team = await w.organization(owner, you, plan="PRO")
    chat = await w.chat(you, "chat", headers=team.team())
    body = {**PLAN, "model": "advanced"}
    return await w.observe(
        you, chat, body, reader=you, headers=team.team(), reader_headers=team.team()
    )


SCENARIOS: tuple[Callable[[World], Awaitable[dict[str, Any]]], ...] = (
    a_chat_sent_from_another_organization,
    a_chat_sent_from_another_team,
    a_teams_chat_sent_from_its_organizations_home,
    a_chat_in_a_team_you_left,
    a_message_in_a_chat_you_were_added_to,
    a_message_while_someone_elses_turn_runs,
    a_message_at_the_creators_running_cap,
    a_send_in_an_organization_whose_plan_ended,
    a_send_on_your_own_connection_in_an_organization_whose_plan_ended,
    a_send_with_the_organizations_allowance_spent,
    the_advanced_model_in_a_team_on_max,
    the_advanced_model_on_max_in_a_team_on_pro,
)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.__name__)
async def test_every_send_in_an_organization_is_answered_as_dev_answered_it(
    world: World,
    snapshot: Snapshot,
    scenario: Callable[[World], Awaitable[dict[str, Any]]],
) -> None:
    observed = await scenario(world)
    assert_answered_as_dev_did(snapshot, f"org_{scenario.__name__}", observed)

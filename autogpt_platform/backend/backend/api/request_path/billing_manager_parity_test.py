"""A billing manager keeps everything a member has, plus billing: swept over
every route of the web app, through the real app, its database and services.

Two worlds are built alike (``member_world``), one for each of the two people
compared, so that a change one of them makes never touches what the other is
asked about. In one the person stays a plain member; in the other the owner
then makes them, through the app's own route, the organization's billing
manager or Squad's. Nothing else differs between the two worlds.

Every route is called once by each person, in the same order, as the web app
calls it in Squad, with the ids of their own world (``route_sweep``). A change
is the same request in each world, so it is allowed for both or refused for
both, and the worlds change alike for as long as the two people are treated
alike. Each answer must match the member's: its status, and for a JSON body
its shape with its flags and counts, which of the world's rows it names, and
its error message. The flag that says who manages billing is the one thing
the worlds differ in by design, so it is left unread.

The only differences allowed are billing's (``ORG_BILLING``, ``TEAM_BILLING``),
each in the one way listed: the member refused and the billing manager not,
or the billing manager also seeing everyone's charges, the balance, or that
they may renew the plan. ``route_sweep.NOT_CALLED`` lists the routes these
worlds can't call meaningfully, with why; every other route is called.

Being treated alike is not enough where a member is let in: on the routes
every member uses (``route_sweep.ANCHORS``) both people must get their
answer, and where billing lets the billing manager in, they must get an
answer, never a crash. A route that crashes for either fails the sweep.
"""

import json
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx
import pytest
import pytest_asyncio

from backend.api.request_path.conftest import Accounts
from backend.api.request_path.member_world import (
    World,
    build_world,
    deployed_frontend,
    remove_what_sweeps_made,
    token_read_everywhere,
)
from backend.api.request_path.route_sweep import (
    ANCHORS,
    Answer,
    answer,
    crashed,
    succeeded,
    sweep_order,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")

Role = Literal["org billing manager", "team billing manager"]

# How billing's answer may differ from a member's on one route: the member is
# refused and the billing manager isn't; the billing manager also sees the
# teammate's charge, or the balance; or the billing manager may renew the
# organization's plan.
Billing = Literal[
    "refused to the member", "everyone's charges", "the balance", "renewing"
]

# Every route where billing's answer differs from a member's, and how. Each
# must differ that way; every other route must answer both alike.
ORG_BILLING: dict[str, Billing] = {
    "GET /api/credits": "refused to the member",
    "POST /api/credits": "refused to the member",
    "PATCH /api/credits": "refused to the member",
    "POST /api/credits/{transaction_key}/refund": "refused to the member",
    "GET /api/credits/refunds": "refused to the member",
    "GET /api/credits/invoices": "refused to the member",
    "POST /api/credits/auto-top-up": "refused to the member",
    "GET /api/orgs/{org_id}/invitations": "refused to the member",
    "GET /api/orgs/{org_id}/spend": "everyone's charges",
    "GET /api/home": "the balance",
    "GET /api/orgs/{org_id}/plan": "renewing",
    "GET /api/orgs/{org_id}/plan-status": "renewing",
}
TEAM_BILLING: dict[str, Billing] = {
    "GET /api/orgs/{org_id}/spend": "everyone's charges",
}

# The flag that says who manages billing, wherever an answer shows it.
ROLE_FLAGS = frozenset({"is_billing_manager"})


@pytest.fixture(autouse=True)
def deployed_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Organizations on, the frontend's address a deployment sets (a chat's
    share link is built from it), and the scheduler and every other service
    the ``server`` fixture runs answering for real, rather than this
    folder's stand-in for the scheduler."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    deployed_frontend(monkeypatch)


@pytest_asyncio.fixture(loop_scope="session")
async def worlds(
    api: httpx.AsyncClient, accounts: Accounts
) -> AsyncIterator[list[World]]:
    """The worlds a test builds, with the test token read everywhere while it
    runs, and what its sweep made removed when it ends."""
    made: list[World] = []
    with token_read_everywhere():
        yield made
    await remove_what_sweeps_made(made)


async def test_an_org_billing_manager_gets_what_a_member_gets_on_every_route(
    server, api: httpx.AsyncClient, accounts: Accounts, worlds: list[World]
) -> None:
    member, manager = await _worlds(api, accounts, worlds, "org billing manager")

    differences = await _sweep(api, member, manager, ORG_BILLING)

    assert not differences, "\n".join(differences)


async def test_a_team_billing_manager_gets_what_a_teammate_gets_on_every_route(
    server, api: httpx.AsyncClient, accounts: Accounts, worlds: list[World]
) -> None:
    member, manager = await _worlds(api, accounts, worlds, "team billing manager")

    differences = await _sweep(api, member, manager, TEAM_BILLING)

    assert not differences, "\n".join(differences)


async def _worlds(
    api: httpx.AsyncClient, accounts: Accounts, worlds: list[World], role: Role
) -> tuple[World, World]:
    """A member's world, and another built alike whose person the owner then
    makes *role*, as the members pages do."""
    member = await build_world(accounts)
    manager = await build_world(accounts)
    worlds.extend([member, manager])
    path = (
        f"/api/orgs/{manager.org_id}/members/{manager.me.user_id}"
        if role == "org billing manager"
        else f"/api/orgs/{manager.org_id}/workspaces/{manager.squad}"
        f"/members/{manager.me.user_id}"
    )
    made = await api.patch(
        path,
        json={"is_billing_manager": True},
        headers=manager.owner.headers(manager.org_id, manager.general),
    )
    assert made.status_code == 200, made.text
    assert made.json()["is_billing_manager"] is True
    return member, manager


async def _sweep(
    api: httpx.AsyncClient,
    member: World,
    manager: World,
    billing: dict[str, Billing],
) -> list[str]:
    """Every route called as the member and as the billing manager, each in
    their own world: each route that crashes for either, or answers them
    otherwise than alike, or than *billing* says, and each route every member
    uses that doesn't answer both."""
    differences: list[str] = []
    for route in sweep_order():
        as_member = await answer(api, route, member, ROLE_FLAGS)
        as_manager = await answer(api, route, manager, ROLE_FLAGS)
        expected = billing.get(route.key)
        crash = crashed(route, as_member, as_manager)
        if crash:
            differences.append(crash)
        elif route.key in ANCHORS and not (
            succeeded(as_member) and succeeded(as_manager)
        ):
            differences.append(
                f"{route.key}: every member's answer expected; member "
                f"{_brief(as_member)}, billing manager {_brief(as_manager)}"
            )
        elif not _as_expected(expected, as_member, as_manager):
            differences.append(
                f"{route.key}: {expected or 'alike'} expected; member "
                f"{_brief(as_member)}, billing manager {_brief(as_manager)}"
            )
    return differences


def _as_expected(expected: Billing | None, member: Answer, manager: Answer) -> bool:
    if expected is None:
        return member == manager
    if expected == "refused to the member":
        # The billing manager gets the route's own answer: anything a
        # request can be told but a refusal of who they are, or a crash.
        return (
            member.status == 403
            and 200 <= manager.status < 500
            and manager.status not in (401, 403)
        )
    if member.status != 200 or manager.status != 200:
        return False
    if expected == "everyone's charges":
        # The teammate's charge, with no more said of it than whose it is.
        return (
            set(member.names)
            < set(manager.names)
            <= {
                *member.names,
                "peer",
                "squad",
            }
        )
    if expected == "renewing":
        renew = ("can_renew",)
        return (
            _at(member.shape, renew) is False
            and _at(manager.shape, renew) is True
            and _without(member, renew) == _without(manager, renew)
        )
    # The organization's balance, with the rest of the week's numbers alike.
    week = ("week", "credits_balance")
    balance = _at(manager.shape, week)
    return (
        _at(member.shape, week) is None
        and isinstance(balance, int)
        and not isinstance(balance, bool)
        and _without(member, week) == _without(manager, week)
    )


def _at(shape: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        shape = shape.get(key) if isinstance(shape, dict) else None
    return shape


def _without(got: Answer, path: tuple[str, ...]) -> Answer:
    shape = json.loads(json.dumps(got.shape))
    parent = _at(shape, path[:-1])
    if isinstance(parent, dict):
        parent.pop(path[-1], None)
    return got.model_copy(update={"shape": shape})


def _brief(got: Answer) -> str:
    if got.crash:
        return got.crash
    if got.status >= 400:
        return f"{got.status} {got.detail!r}"
    return f"{got.status} names={got.names} shape={json.dumps(got.shape)[:300]}"

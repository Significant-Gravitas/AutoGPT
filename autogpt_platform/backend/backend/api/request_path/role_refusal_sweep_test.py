"""A refusal says the role when the role refuses, and that access is gone when
it is gone: swept over every route of the web app, through the real app, its
database and services.

Two people are called on every route, as the web app calls it in Squad, each
in a world of their own built alike (``member_world``): a plain member, whose
role refuses them whatever takes an owner, an admin or billing; and a member
the owner then removed from the organization, through the app's own route.
The routes these worlds can't call meaningfully are left out with a reason
(``route_sweep.NOT_CALLED``); every other route is called.

Someone still in the organization who is refused is told it is their role,
never that their access is gone, and gets their answer on the routes every
member uses (``route_sweep.ANCHORS``). Nothing answered to the member removed
names one of the organization's rows, and on each route that reached into the
organization for the plain member, they change nothing, and a refusal tells
them their access is gone, never that it is their role; or, for what was
theirs there, that it isn't found. A route that crashes for anyone fails the
sweep.
"""

import re
from collections.abc import AsyncIterator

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

# Wording that says the caller's access is gone: their membership, or the
# organization or team it was in.
GONE = re.compile(
    r"access.(was|is).(revoked|inactive)|access_revoked|(scope|organization) is"
    r" inactive|not an active member|not a member of this|has been deleted",
    re.IGNORECASE,
)
# Wording that says a role refuses: the caller's, or the one it would take.
ROLE = re.compile(r"\brole\b|permission|\badmin\b", re.IGNORECASE)
# Refusals about how the call was made, not who made it: whoever calls these
# routes without what they ask for is refused the same.
NOT_ABOUT_THE_CALLER = {
    # Each reads a credential of its own: a bearer token, an OAuth client's
    # or a webhook's key.
    "POST /api/auth/sign-in-connection",
    "POST /api/anthropic-relay/v1/messages",
    "POST /api/anthropic-relay/v1/messages/count_tokens",
    "POST /api/oauth/introspect",
    "POST /api/oauth/revoke",
    "POST /api/email/",
    # A feature this deployment doesn't have.
    "PATCH /api/experts/{expert_id}/mode",
}
# A platform admin's routes: refused by a role outside any organization.
PLATFORM_ADMIN = "Admin access required"
# What in a world is the organization's, not the person's own.
OWN = {"me", "my personal org", "my personal team", "text"}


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


async def test_a_member_is_told_their_role_refuses_what_it_does(
    server, api: httpx.AsyncClient, accounts: Accounts, worlds: list[World]
) -> None:
    world = await build_world(accounts)
    worlds.append(world)

    wrong: list[str] = []
    for route in sweep_order():
        if route.key in NOT_ABOUT_THE_CALLER:
            continue
        got = await answer(api, route, world)
        crash = crashed(route, got)
        if crash:
            wrong.append(crash)
        elif route.key in ANCHORS and not succeeded(got):
            wrong.append(f"{route.key}: not let in: {got.status} {got.detail!r}")
        elif _refused(got) and (GONE.search(got.detail) or not ROLE.search(got.detail)):
            wrong.append(f"{route.key}: {got.status} {got.detail!r}")

    assert not wrong, "\n".join(wrong)


async def test_a_member_removed_from_the_organization_is_told_their_access_is_gone(
    server, api: httpx.AsyncClient, accounts: Accounts, worlds: list[World]
) -> None:
    member, removed = await build_world(accounts), await build_world(accounts)
    worlds.extend([member, removed])
    gone = await api.delete(
        f"/api/orgs/{removed.org_id}/members/{removed.me.user_id}",
        headers=removed.owner.headers(removed.org_id, removed.general),
    )
    assert gone.status_code == 204, gone.text

    wrong: list[str] = []
    for route in sweep_order():
        if route.key in NOT_ABOUT_THE_CALLER:
            continue
        as_member = await answer(api, route, member)
        as_removed = await answer(api, route, removed)
        leaked = set(as_removed.names) - OWN
        crash = crashed(route, as_member, as_removed)
        if crash:
            wrong.append(crash)
        elif route.key in ANCHORS and not succeeded(as_member):
            wrong.append(
                f"{route.key}: the member not let in: {as_member.status} "
                f"{as_member.detail!r}"
            )
        elif leaked:
            wrong.append(f"{route.key}: names {sorted(leaked)} to them")
        elif _reaches_the_organization(as_member) and not _told_gone(
            route.method, as_removed
        ):
            wrong.append(f"{route.key}: {as_removed.status} {as_removed.detail!r}")

    assert not wrong, "\n".join(wrong)


def _told_gone(method: str, got: Answer) -> bool:
    """A refusal that says their access is gone, or a thing of theirs not
    found; else, for a read, any answer (what it names is checked apart), and
    for a change, anything but its success."""
    if got.status in (401, 403):
        return bool(GONE.search(got.detail)) and not ROLE.search(got.detail)
    if got.status == 404:
        return True
    return method == "GET" or not 200 <= got.status < 300


def _refused(got: Answer) -> bool:
    return got.status in (401, 403) or bool(GONE.search(got.detail))


def _reaches_the_organization(got: Answer) -> bool:
    """Whether the plain member's answer came from inside the organization:
    it names its rows, or their role there refused them."""
    if set(got.names) - OWN:
        return True
    return got.status == 403 and got.detail != PLATFORM_ADMIN

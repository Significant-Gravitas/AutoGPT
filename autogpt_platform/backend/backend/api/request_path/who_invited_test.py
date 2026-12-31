"""What an invitation's link tells before sign-in, end to end through the real app,
Postgres and Redis: the two names for the address it went to, and one and the same
answer for everything else."""

import logging
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from prisma.models import OrgInvitation
from pydantic import BaseModel

from backend.api.features.orgs.rollout import org_collaboration_enabled
from backend.api.features.orgs.who_invited import NOT_OPENED
from backend.api.request_path.conftest import Account, Accounts
from backend.api.rest_api import app
from backend.api.utils import rate_limit
from backend.api.utils.client_ip import client_ip
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

LINK_TRIES = 5
VISITOR_TRIES = 20
NUMBERED = "x-request-id"


class _MidHour(datetime):
    """So that no test's tries fall into two hours."""

    @classmethod
    def now(cls, tz=None) -> datetime:
        return datetime.now(tz).replace(minute=30)


class Visitor(BaseModel):
    ip: str


class Invited(BaseModel):
    owner: Account
    org_id: str
    address: str

    async def invitation(self, **changed: object) -> OrgInvitation:
        return await prisma.orginvitation.create(
            data={
                "orgId": self.org_id,
                "email": self.address,
                "invitedByUserId": self.owner.user_id,
                "expiresAt": datetime.now(UTC) + timedelta(days=3),
                **changed,
            }
        )


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(rate_limit, "datetime", _MidHour)


@pytest.fixture
def visitor(api: httpx.AsyncClient) -> Iterator[Visitor]:
    """Somebody whose tries nobody else's count adds to. *api* puts the app's
    overrides back."""
    someone = Visitor(ip=f"visitor-{uuid.uuid4().hex}")
    app.dependency_overrides[client_ip] = lambda: someone.ip
    yield someone


@pytest_asyncio.fixture(loop_scope="session")
async def invited(accounts: Accounts) -> AsyncIterator[Invited]:
    """An address with no account yet."""
    owner = await accounts.personal()
    org_id, _ = await accounts.team_org(owner)
    yield Invited(
        owner=owner,
        org_id=org_id,
        address=f"New.Person+{uuid.uuid4().hex[:8]}@example.com",
    )


async def _ask(api: httpx.AsyncClient, token: str, address: str) -> httpx.Response:
    """Nobody is signed in: the request names no account."""
    return await api.post(f"/api/invitations/{token}/who", json={"email": address})


async def _tries(api: httpx.AsyncClient, token: str, address: str, times: int) -> set:
    return {(await _ask(api, token, address)).status_code for _ in range(times)}


@pytest.mark.parametrize("name", ["Sam Sender", None])
@pytest.mark.parametrize(
    "typed", [str, str.upper, str.lower, lambda address: f"  {address} "]
)
async def test_the_invited_address_is_told_both_names(
    api: httpx.AsyncClient,
    visitor: Visitor,
    invited: Invited,
    typed: Callable[[str], str],
    name: str | None,
) -> None:
    await prisma.user.update(where={"id": invited.owner.user_id}, data={"name": name})
    invitation = await invited.invitation()

    answer = await _ask(api, invitation.token, typed(invited.address))

    assert answer.status_code == 200, answer.text
    assert answer.json() == {
        "org_name": "Request path",
        "invited_by": name or f"{invited.owner.user_id}@example.com",
    }


async def test_a_sender_whose_account_is_gone_has_no_name(
    api: httpx.AsyncClient, visitor: Visitor, invited: Invited
) -> None:
    invitation = await invited.invitation(invitedByUserId=str(uuid.uuid4()))

    answer = await _ask(api, invitation.token, invited.address)

    assert answer.json() == {"org_name": "Request path", "invited_by": None}


async def test_everything_else_is_answered_alike(
    api: httpx.AsyncClient,
    accounts: Accounts,
    visitor: Visitor,
    invited: Invited,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    right = invited.address
    opened = (await invited.invitation()).token
    answers = {
        "another address": await _ask(api, opened, "somebody.else@example.com"),
        "the sender's": await _ask(api, opened, f"{invited.owner.user_id}@example.com"),
        "no address": await _ask(api, opened, ""),
        "another alphabet": await _ask(api, opened, "\u0131\u0000@example.com"),
        "unknown link": await _ask(api, str(uuid.uuid4()), right),
        "unknown link, no address": await _ask(api, str(uuid.uuid4()), ""),
    }
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    answers["organizations off"] = await _ask(api, opened, right)
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    for why, changed in {
        "accepted": {"acceptedAt": now},
        "stopped": {"revokedAt": now},
        "expired": {"expiresAt": now - timedelta(seconds=1)},
    }.items():
        # A new link each time, as one has only five tries.
        await prisma.orginvitation.delete_many(where={"orgId": invited.org_id})
        invitation = await invited.invitation()
        assert (await _ask(api, invitation.token, right)).is_success
        await prisma.orginvitation.update(where={"id": invitation.id}, data=changed)
        answers[why] = await _ask(api, invitation.token, right)
    await prisma.orginvitation.delete_many(where={"orgId": invited.org_id})
    last = await invited.invitation()
    assert (await _ask(api, last.token, right)).is_success
    await prisma.organization.update(
        where={"id": invited.org_id}, data={"deletedAt": now}
    )
    answers["organization deleted"] = await _ask(api, last.token, right)

    for why, answer in answers.items():
        assert answer.status_code == 404, why
        assert answer.json()["detail"] == NOT_OPENED, why
    first = _whole(answers["another address"])
    assert {why for why, answer in answers.items() if _whole(answer) != first} == set()


async def test_a_link_with_an_impossible_character_opens_nothing(
    api: httpx.AsyncClient, visitor: Visitor, invited: Invited
) -> None:
    """Not the link without it either, whose tries it wouldn't count."""
    opened = (await invited.invitation()).token

    answer = await _ask(api, f"{opened}%00", invited.address)

    assert (answer.status_code, answer.json()["detail"]) == (404, NOT_OPENED)


def _whole(answer: httpx.Response) -> tuple[int, str, list[tuple[str, str]]]:
    """All of *answer*, but for the link it repeats and the request's own number."""
    link = answer.request.url.path.split("/")[-2]
    headers = [
        (name, value) for name, value in answer.headers.items() if name != NUMBERED
    ]
    return answer.status_code, answer.text.replace(link, "LINK"), sorted(headers)


@pytest.mark.real_org_access
@pytest.mark.parametrize("has_account", [True, False])
@pytest.mark.parametrize("switched_on", [True, False])
async def test_it_opens_where_the_invited_address_has_organizations(
    api: httpx.AsyncClient,
    accounts: Accounts,
    visitor: Visitor,
    invited: Invited,
    monkeypatch: pytest.MonkeyPatch,
    mocker,
    has_account: bool,
    switched_on: bool,
) -> None:
    """No setting decides for everyone here, and the rollout doesn't cover them: the
    organization that invites them passes it on, or nothing does."""
    monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS")
    mocker.patch(
        "backend.api.features.orgs.rollout.evaluate_feature_flag",
        AsyncMock(return_value=(False, True)),
    )
    if has_account:
        account = await accounts.personal()
        invited.address = f"{account.user_id}@example.com".upper()
        # Asked before the invitation, as by their last request: that no is kept.
        assert not await org_collaboration_enabled(account.user_id)
    if switched_on:
        await prisma.organizationaccess.create(
            data={
                "organizationId": invited.org_id,
                "grantedByUserId": invited.owner.user_id,
            }
        )
    invitation = await invited.invitation()

    answer = await _ask(api, invitation.token, invited.address)

    assert answer.status_code == (200 if switched_on else 404), answer.text


@pytest.mark.parametrize("has_account", [True, False])
async def test_the_rollout_opens_it_for_an_account_it_covers(
    api: httpx.AsyncClient,
    accounts: Accounts,
    visitor: Visitor,
    invited: Invited,
    monkeypatch: pytest.MonkeyPatch,
    mocker,
    has_account: bool,
) -> None:
    monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS")
    mocker.patch(
        "backend.api.features.orgs.rollout.evaluate_feature_flag",
        AsyncMock(return_value=(True, True)),
    )
    if has_account:
        invited.address = f"{(await accounts.personal()).user_id}@example.com"
    invitation = await invited.invitation()

    answer = await _ask(api, invitation.token, invited.address)

    assert answer.status_code == (200 if has_account else 404), answer.text


@pytest.mark.parametrize("kind", ["archived", "personal"])
async def test_an_organization_that_passes_nothing_on_opens_for_no_new_address(
    api: httpx.AsyncClient,
    visitor: Visitor,
    invited: Invited,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS")
    if kind == "personal":
        invited.org_id = invited.owner.org_id
    else:
        await prisma.organization.update(
            where={"id": invited.org_id}, data={"archivedAt": datetime.now(UTC)}
        )
    await prisma.organizationaccess.create(
        data={
            "organizationId": invited.org_id,
            "grantedByUserId": invited.owner.user_id,
        }
    )
    invitation = await invited.invitation()

    assert (await _ask(api, invitation.token, invited.address)).status_code == 404


@pytest.mark.parametrize("known", [True, False])
async def test_a_link_has_five_tries_an_hour_from_anywhere(
    api: httpx.AsyncClient, visitor: Visitor, invited: Invited, known: bool
) -> None:
    token = (await invited.invitation()).token if known else str(uuid.uuid4())
    assert await _tries(api, token, "wrong@example.com", LINK_TRIES) == {404}

    visitor.ip = f"visitor-{uuid.uuid4().hex}"
    refused = await _ask(api, token, invited.address)

    assert refused.status_code == 429
    assert 0 < int(refused.headers["Retry-After"]) <= 3600
    await prisma.orginvitation.delete_many(where={"orgId": invited.org_id})
    other = await invited.invitation()
    assert (await _ask(api, other.token, invited.address)).status_code == 200


async def test_a_visitor_has_twenty_tries_an_hour_over_all_links(
    api: httpx.AsyncClient, visitor: Visitor, invited: Invited
) -> None:
    for _ in range(VISITOR_TRIES):
        assert (await _ask(api, str(uuid.uuid4()), "a@example.com")).status_code == 404
    opened = (await invited.invitation()).token

    assert await _tries(api, opened, invited.address, LINK_TRIES + 1) == {429}

    # Refused as a visitor, they used up none of the link's.
    visitor.ip = f"visitor-{uuid.uuid4().hex}"
    assert await _tries(api, opened, invited.address, LINK_TRIES) == {200}


async def test_what_cant_be_counted_is_refused_before_anything_is_read(
    api: httpx.AsyncClient,
    visitor: Visitor,
    invited: Invited,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    opened = (await invited.invitation()).token
    monkeypatch.setattr(
        rate_limit, "get_redis_async", AsyncMock(side_effect=ConnectionError("down"))
    )

    with caplog.at_level(logging.WARNING):
        known = await _ask(api, opened, invited.address)
        unknown = await _ask(api, str(uuid.uuid4()), "wrong@example.com")

    assert known.status_code == 503
    assert int(known.headers["Retry-After"]) > 0
    assert _whole(known) == _whole(unknown)
    assert "failed closed" in caplog.text
    assert visitor.ip not in caplog.text


async def test_neither_the_address_nor_the_link_is_kept(
    api: httpx.AsyncClient,
    visitor: Visitor,
    invited: Invited,
    caplog: pytest.LogCaptureFixture,
    mocker,
) -> None:
    """In no log, and not in a counter's name either."""
    counted = mocker.spy(rate_limit.RateLimiter, "_key")
    opened = (await invited.invitation()).token

    with caplog.at_level(logging.DEBUG, logger="backend"):
        assert (await _ask(api, opened, invited.address)).is_success
        assert (await _ask(api, opened, "wrong@example.com")).status_code == 404
        too_long = await _ask(api, opened, "x" * 400)

    assert too_long.status_code == 422
    names = " ".join(counted.spy_return_list)
    assert "invitation:who:link" in names
    for kept in (caplog.text, names):
        assert opened not in kept
        assert invited.address.lower() not in kept.lower()
        assert "wrong@example.com" not in kept

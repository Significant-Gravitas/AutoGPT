"""Who has organizations on: an admin's grant, a switched-on team organization
the account belongs to or is invited to, or the rollout flag answered for the
account by PostHog. An install-wide override decides before any of them.

These read the real grant functions (``real_org_access``), with the grant
reads and PostHog's answer replaced.
"""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.api.features.orgs import rollout
from backend.util.feature_flag import Flag

pytestmark = [pytest.mark.asyncio, pytest.mark.real_org_access]

# The flag values the hosted journeys run with, read by both their backend and
# their browser (`.github/scripts/hosted_journeys_env.py`).
HOSTED_FLAGS = (
    Path(__file__).resolve().parents[5]
    / "frontend/src/playwright/journeys/hosted-flags.json"
)


@pytest.fixture
def posthog(mocker, monkeypatch):
    """No install override; returns a setter for PostHog's answer to
    SHOW_ORG_SETTINGS. ``None``: PostHog couldn't answer."""
    for name in (
        "FORCE_FLAG_SHOW_ORG_SETTINGS",
        "NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS",
        "FORCE_ALL_FLAGS",
        "NEXT_PUBLIC_FORCE_ALL_FLAGS",
    ):
        monkeypatch.delenv(name, raising=False)
    read = mocker.patch("backend.util.feature_flag._evaluate_flag_value")

    def answer(enabled: bool | None, authoritative: bool = True):
        read.side_effect = lambda key, user_id, default=None, **_: (
            (default, False) if enabled is None else (enabled, authoritative)
        )
        return read

    answer(None)
    return answer


@pytest.fixture
def grants(mocker):
    """The account's own grant and its access through a team organization,
    both off unless a test turns them on."""
    own = mocker.patch.object(
        rollout, "has_own_org_access", AsyncMock(return_value=False)
    )
    any_access = mocker.patch.object(
        rollout, "has_org_access", AsyncMock(return_value=False)
    )
    fresh = mocker.patch.object(
        rollout, "has_org_access_now", AsyncMock(return_value=False)
    )
    return own, any_access, fresh


@pytest.mark.parametrize(
    "answer, authoritative, on",
    [
        (True, True, True),
        (True, False, False),
        (None, True, False),
        (False, True, False),
    ],
    ids=["answered-on", "on-without-the-accounts-details", "unanswered", "off"],
)
async def test_the_flag_counts_only_when_posthog_answered_for_the_account(
    posthog, grants, answer, authoritative, on
):
    posthog(answer, authoritative)

    assert await rollout.org_collaboration_enabled("account") is on
    assert await rollout.org_creation_enabled("account") is on


@pytest.mark.parametrize("forced", ["true", "false"])
async def test_the_install_override_decides_before_any_grant(
    posthog, grants, monkeypatch, forced
):
    """An installation that turns organizations on or off for everyone is not
    overruled by one account's grant, which isn't even read."""
    own, any_access, fresh = grants
    for grant in grants:
        grant.return_value = True
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", forced)

    on = forced == "true"
    assert await rollout.org_collaboration_enabled("account") is on
    assert (
        await rollout.org_collaboration_enabled("account", recheck_refusal=True) is on
    )
    assert await rollout.org_creation_enabled("account") is on
    for grant in grants:
        grant.assert_not_awaited()


async def test_inherited_access_cannot_create(posthog, grants):
    """An invitee whose access comes from someone else's team organization may
    use it, but may not create one of its own."""
    own, any_access, _ = grants
    any_access.return_value = True

    assert await rollout.org_collaboration_enabled("invitee")
    assert not await rollout.org_creation_enabled("invitee")
    with pytest.raises(HTTPException) as refused:
        await rollout.require_org_creation("invitee")
    assert refused.value.status_code == 403


async def test_an_admins_grant_turns_organizations_on_without_the_flag(posthog, grants):
    own, any_access, _ = grants
    own.return_value = any_access.return_value = True
    read = posthog(False)

    assert await rollout.org_collaboration_enabled("owner")
    assert await rollout.org_creation_enabled("owner")
    any_access.assert_awaited_with("owner")
    read.assert_not_called()


@pytest.mark.parametrize("fresh_answer", [True, False])
async def test_an_invitees_cached_refusal_is_asked_again_before_it_stands(
    posthog, grants, fresh_answer
):
    """An invitee may hold a "no" cached before their invitation was sent, so
    a refusal is read again from the database before it stands."""
    _, _, fresh = grants
    fresh.return_value = fresh_answer

    allowed = await rollout.org_collaboration_enabled("invitee", recheck_refusal=True)

    assert allowed is fresh_answer
    fresh.assert_awaited_once_with("invitee")


async def test_other_requests_and_a_cached_yes_are_not_asked_again(posthog, grants):
    _, any_access, fresh = grants
    fresh.return_value = True

    with pytest.raises(HTTPException):
        await rollout.require_org_collaboration("member")
    any_access.return_value = True
    await rollout.require_org_collaboration("member", recheck_refusal=True)

    fresh.assert_not_awaited()


async def test_the_journeys_hosted_flags_leave_organizations_to_grants(
    posthog, grants, monkeypatch
):
    """The hosted journeys turn organizations on for one account with an
    admin's grant. That works only while their flag file forces nothing for
    SHOW_ORG_SETTINGS: a forced value, on or off, decides for every account
    before any grant is read. Their backend has no PostHog, so with the key
    absent a granted account is on and every other account is off."""
    for key, value in json.loads(HOSTED_FLAGS.read_text()).items():
        name = "FORCE_FLAG_" + key.upper().replace("-", "_")
        monkeypatch.setenv(name, "true" if value else "false")
    _, any_access, _ = grants
    any_access.side_effect = lambda user_id: user_id == "granted"

    assert await rollout.org_collaboration_enabled("granted")
    assert not await rollout.org_collaboration_enabled("ungranted")
    assert Flag.SHOW_ORG_SETTINGS.value not in json.loads(HOSTED_FLAGS.read_text())

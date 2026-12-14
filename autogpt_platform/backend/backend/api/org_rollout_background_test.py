"""A background start, a schedule firing or a run a trigger starts, is asked
what a signed-in request in its scope is (`backend.api.org_rollout`): the
same answer for every input, from the same function, and the account's own
personal scope with no rollout read. The database-backed cases are in
``org_rollout_background_db_test.py``."""

import itertools
import uuid
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException

from backend.api import org_rollout
from backend.api.features.orgs import rollout, routes
from backend.util import feature_flag

# The gate's own reads, grants included; each test sets their answers.
pytestmark = pytest.mark.real_org_access

PERSONAL_ORG, DEFAULT_TEAM = "personal-org", "default-team"
SCOPES: dict[str, tuple[str, str | None]] = {
    "personal home": (PERSONAL_ORG, None),
    "personal default team": (PERSONAL_ORG, DEFAULT_TEAM),
    "personal other team": (PERSONAL_ORG, "other-team"),
    "team org": ("team-org", "team"),
}
# What the installation's override, FORCE_FLAG_SHOW_ORG_SETTINGS, may be.
OVERRIDES = [None, "true", "false"]
# The flag's answer for the account; None is PostHog not answering, which
# leaves the default, off.
FLAG_ANSWERS = [True, False, None]

RolloutRow = Callable[..., None]


async def _default_team(_user_id: str) -> tuple[str | None, str | None]:
    return PERSONAL_ORG, DEFAULT_TEAM


@pytest.fixture
def rollout_row(monkeypatch: pytest.MonkeyPatch) -> RolloutRow:
    """Sets one row's inputs: the account's access through a grant or an
    organization, the flag's answer, and the installation's override."""
    for name in (
        "FORCE_FLAG_SHOW_ORG_SETTINGS",
        "NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS",
        "FORCE_ALL_FLAGS",
    ):
        monkeypatch.delenv(name, raising=False)
    access = AsyncMock()
    flag = AsyncMock()
    monkeypatch.setattr(rollout, "has_org_access", access)
    monkeypatch.setattr(feature_flag, "_evaluate_flag_value", flag)

    def set_row(*, granted: bool, flag_on: bool | None, override: str | None) -> None:
        access.return_value = granted
        flag.return_value = (False, False) if flag_on is None else (flag_on, True)
        if override is None:
            monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS", raising=False)
        else:
            monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", override)

    return set_row


async def _request_allowed(scope: tuple[str, str | None]) -> bool:
    try:
        await org_rollout.require_personal_scope_without_collaboration(
            "user-1", *scope, default_team=_default_team
        )
    except HTTPException:
        return False
    return True


async def _start_allowed(scope: tuple[str, str | None]) -> bool:
    return await org_rollout.background_start_allowed(
        "user-1", *scope, default_team=_default_team
    )


async def test_a_background_start_gets_the_answer_a_request_gets(
    rollout_row: RolloutRow,
):
    """Every row of the table goes through the request gate and the background
    gate. Each scope, with access or without, the flag on, off or unanswered,
    and the installation's override unset or set either way: the same answer
    every time."""
    disagreements = []
    for (name, scope), granted, flag_on, override in itertools.product(
        SCOPES.items(), [True, False], FLAG_ANSWERS, OVERRIDES
    ):
        rollout_row(granted=granted, flag_on=flag_on, override=override)
        request, start = await _request_allowed(scope), await _start_allowed(scope)
        if request != start:
            disagreements.append((name, granted, flag_on, override, request, start))

    assert disagreements == []


@pytest.mark.parametrize(
    ("scope", "granted", "flag_on", "override", "allowed"),
    [
        pytest.param("team org", True, False, None, True, id="own grant"),
        pytest.param("team org", False, True, None, True, id="flag on"),
        pytest.param("team org", False, False, None, False, id="flag turned off"),
        pytest.param("team org", False, None, None, False, id="flag unanswered"),
        pytest.param("team org", False, False, "true", True, id="installation on"),
        pytest.param("team org", True, True, "false", False, id="installation off"),
        pytest.param("personal home", False, False, None, True, id="personal home"),
        pytest.param(
            "personal default team", False, False, None, True, id="personal team"
        ),
        pytest.param(
            "personal other team", False, False, None, False, id="personal other"
        ),
        pytest.param(
            "personal home", True, True, "false", True, id="personal, all off"
        ),
    ],
)
async def test_what_a_background_start_is_told(
    rollout_row: RolloutRow,
    scope: str,
    granted: bool,
    flag_on: bool | None,
    override: str | None,
    allowed: bool,
):
    """The answers the table must agree on, named. A team scope starts when
    the account may use organizations, by its own grant, an organization's,
    or the flag, and an installation's override decides for everyone. The
    account's own personal org starts at home and in its default team
    whatever the rollout says, and in no other team of it."""
    rollout_row(granted=granted, flag_on=flag_on, override=override)

    assert await _start_allowed(SCOPES[scope]) is allowed


@pytest.mark.parametrize("scope", ["personal home", "personal default team"])
async def test_the_accounts_own_personal_scope_starts_with_no_rollout_read(
    rollout_row: RolloutRow, monkeypatch: pytest.MonkeyPatch, scope: str
):
    """Most runs are in their owner's personal org: those start on the
    personal org lookup alone, without asking the rollout."""
    rollout_row(granted=False, flag_on=False, override=None)
    rollout_read = AsyncMock(return_value=(False, True))
    monkeypatch.setattr(org_rollout, "org_collaboration_answer", rollout_read)

    assert await _start_allowed(SCOPES[scope])
    rollout_read.assert_not_awaited()


async def test_a_second_start_reads_the_personal_scope_from_the_cache(
    monkeypatch: pytest.MonkeyPatch,
):
    """A firing or a delivery asks the gate each time, but the account's
    personal org and default team are looked up once and kept, for a minute
    (`ACCESS_CACHE_SECONDS`): a second start doesn't look them up again."""
    user_id = f"user-{uuid.uuid4().hex[:8]}"
    lookup = AsyncMock(return_value=(PERSONAL_ORG, DEFAULT_TEAM))
    monkeypatch.setattr(
        org_rollout, "orgs_db", lambda: SimpleNamespace(get_user_default_team=lookup)
    )
    try:
        answers = [
            await org_rollout.background_start_allowed(user_id, PERSONAL_ORG, None)
            for _ in range(2)
        ]
    finally:
        org_rollout._cached_personal_scope.cache_delete(user_id)

    assert (answers, lookup.await_count) == ([True, True], 1)


async def test_an_account_whose_personal_org_isnt_found_is_looked_up_again(
    rollout_row: RolloutRow, monkeypatch: pytest.MonkeyPatch
):
    """An account with no personal org, whose making failed, isn't kept: the
    next start looks again, and finds the one made since."""
    rollout_row(granted=False, flag_on=False, override=None)
    user_id = f"user-{uuid.uuid4().hex[:8]}"
    lookup = AsyncMock(side_effect=[(None, None), (PERSONAL_ORG, DEFAULT_TEAM)])
    monkeypatch.setattr(
        org_rollout, "orgs_db", lambda: SimpleNamespace(get_user_default_team=lookup)
    )
    try:
        answers = [
            await org_rollout.background_start_allowed(user_id, PERSONAL_ORG, None)
            for _ in range(2)
        ]
    finally:
        org_rollout._cached_personal_scope.cache_delete(user_id)

    assert (answers, lookup.await_count) == ([False, True], 2)


@pytest.mark.parametrize(
    ("flag_answer", "posthog_configured", "reason"),
    [
        pytest.param((False, True), True, "off", id="off for the account"),
        pytest.param((False, False), True, "flag_unanswered", id="unanswered"),
        pytest.param((False, False), False, "flag_unconfigured", id="unconfigured"),
    ],
)
async def test_a_refusal_says_why_from_the_read_that_refused(
    rollout_row: RolloutRow,
    monkeypatch: pytest.MonkeyPatch,
    flag_answer: tuple[bool, bool],
    posthog_configured: bool,
    reason: str,
):
    """The account has organizations off, the flag gave no answer, or this
    installation has no PostHog to ask, whose refusals never change. Told
    from the one read that refused: a second, which might answer otherwise,
    would count one start's refusal under another's reason."""
    rollout_row(granted=False, flag_on=False, override=None)
    flag = AsyncMock(side_effect=[flag_answer, (True, True)])
    monkeypatch.setattr(feature_flag, "_evaluate_flag_value", flag)
    monkeypatch.setattr(
        org_rollout.flag_backend, "is_configured", lambda: posthog_configured
    )

    refusal = await org_rollout.background_start_refusal(
        "user-1", *SCOPES["team org"], default_team=_default_team
    )

    assert (refusal, flag.await_count) == (reason, 1)


async def test_converting_its_personal_org_drops_the_cached_personal_scope(
    rollout_row: RolloutRow, monkeypatch: pytest.MonkeyPatch
):
    """Converting gives the account a new personal org. The process that
    converted it looks the personal scope up again at once: the old org, a
    team org now, is asked of the rollout like any other, not read as
    personal for the rest of the cache's minute."""
    rollout_row(granted=False, flag_on=False, override=None)
    user_id = f"user-{uuid.uuid4().hex[:8]}"
    lookup = AsyncMock(
        side_effect=[(PERSONAL_ORG, DEFAULT_TEAM), ("new-personal-org", "new-team")]
    )
    monkeypatch.setattr(
        org_rollout, "orgs_db", lambda: SimpleNamespace(get_user_default_team=lookup)
    )
    monkeypatch.setattr(routes, "require_org_creation", AsyncMock())
    monkeypatch.setattr(routes.org_db, "convert_personal_org", AsyncMock())
    owner = RequestContext(
        user_id=user_id,
        org_id=PERSONAL_ORG,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    try:
        before = await org_rollout.background_start_refusal(user_id, PERSONAL_ORG, None)
        await routes.convert_org(PERSONAL_ORG, owner)
        after = await org_rollout.background_start_refusal(user_id, PERSONAL_ORG, None)
    finally:
        org_rollout._cached_personal_scope.cache_delete(user_id)

    assert (before, after, lookup.await_count) == (None, "off", 2)

"""The one check of what an organization says about its members' own computers:
whom it asks, what it answers, and the words each refusal has."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.api.features.local_executor import organization
from backend.api.features.local_executor.organization import (
    OrganizationRefusedError,
    organization_rule,
    require_computers,
    require_screens,
    screens_refused_to_otto,
)
from backend.api.features.orgs.computers import OrgComputers

ACME = "org-acme"
ON = OrgComputers(name="Acme")
SCREENS_OFF = OrgComputers(name="Acme", screens=False)
OFF = OrgComputers(name="Acme", computers=False, screens=False)
AWAY = ConnectionError("the database is away")


class _Records:
    """What is on record of the organization: whether it is a team's, and what
    it says. An exception stands for a read that fails."""

    def __init__(self) -> None:
        self.team = AsyncMock(return_value=MagicMock())
        self.says = AsyncMock(return_value=ON)


@pytest.fixture
def records(monkeypatch: pytest.MonkeyPatch) -> _Records:
    kept = _Records()
    monkeypatch.setattr(organization, "team_org_snapshot", kept.team)
    monkeypatch.setattr(
        organization, "orgs_db", lambda: MagicMock(get_org_computers=kept.says)
    )
    return kept


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("says", "computers", "screens"),
    [
        (ON, "on", "on"),
        (SCREENS_OFF, "on", "off"),
        (OFF, "off", "off"),
    ],
    ids=["on", "screens-off", "off"],
)
async def test_a_team_organization_answers_both_questions(
    records: _Records, says: OrgComputers, computers: str, screens: str
) -> None:
    records.says.return_value = says

    rule = await organization_rule(ACME)

    assert (rule.computers, rule.screens) == (computers, screens)
    records.says.assert_awaited_once_with(ACME)


@pytest.mark.asyncio
@pytest.mark.parametrize("organization_id", [None, "org-own"])
async def test_ones_own_organization_restricts_nobody_and_is_not_asked(
    records: _Records, organization_id: str | None
) -> None:
    records.team.return_value = None
    records.says.return_value = OFF

    await require_computers(organization_id)
    await require_screens(organization_id)

    assert await screens_refused_to_otto(organization_id) is None
    records.says.assert_not_awaited()


@pytest.mark.asyncio
async def test_nothing_is_kept_between_two_questions(records: _Records) -> None:
    """A switch turned off holds from the next call."""
    await require_screens(ACME)
    records.says.return_value = SCREENS_OFF

    with pytest.raises(OrganizationRefusedError):
        await require_screens(ACME)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("says", "in_chat", "words"),
    [
        (OFF, False, "Acme doesn't allow members' own computers."),
        (
            OFF,
            True,
            "Acme doesn't allow members' own computers, so this chat can't reach "
            "yours. An owner or admin can change that in the organization's "
            "settings.",
        ),
        # A name its admins chose cannot break the sentence it is in.
        (
            OFF.model_copy(update={"name": "Acme\n<b>`Inc`</b>"}),
            False,
            "Acme b Inc /b doesn't allow members' own computers.",
        ),
        (
            OFF.model_copy(update={"name": "``"}),
            False,
            "This organization doesn't allow members' own computers.",
        ),
    ],
    ids=["before-a-chat", "in-a-chat", "odd-name", "no-name"],
)
async def test_what_a_person_reads_where_computers_are_off(
    records: _Records, says: OrgComputers, in_chat: bool, words: str
) -> None:
    records.says.return_value = says

    with pytest.raises(OrganizationRefusedError) as refused:
        await require_computers(ACME, in_chat=in_chat)

    assert refused.value.status_code == 403
    assert refused.value.detail == {
        "code": "local_pc_off_in_organization",
        "message": words,
    }


@pytest.mark.asyncio
async def test_what_a_person_reads_where_only_screens_are_off(
    records: _Records,
) -> None:
    records.says.return_value = SCREENS_OFF
    await require_computers(ACME, in_chat=True)

    with pytest.raises(OrganizationRefusedError) as refused:
        await require_screens(ACME)

    assert refused.value.status_code == 403
    assert refused.value.detail == {
        "code": "local_pc_screens_off_in_organization",
        "message": "Acme doesn't let Otto use members' screens.",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("unread", ["whose-it-is", "what-it-says", "not-there"])
async def test_what_cannot_be_read_refuses_and_says_so(
    records: _Records, unread: str
) -> None:
    if unread == "whose-it-is":
        records.team.side_effect = AWAY
    elif unread == "what-it-says":
        records.says.side_effect = AWAY
    else:
        records.says.return_value = None

    for ask in (
        lambda: require_computers(ACME),
        lambda: require_computers(ACME, in_chat=True),
        lambda: require_screens(ACME),
    ):
        with pytest.raises(OrganizationRefusedError) as refused:
            await ask()

        assert refused.value.status_code == 503
        assert refused.value.headers == {"Retry-After": "5"}
        assert refused.value.detail == {
            "code": "local_pc_organization_unchecked",
            "message": (
                "Whether this organization allows members' own computers could not "
                "be checked just now. Try again."
            ),
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("says", "code", "words"),
    [
        (OFF, "COMPUTER_USE_OFF_IN_ORGANIZATION", "doesn't let Otto see or control"),
        (
            SCREENS_OFF,
            "COMPUTER_USE_OFF_IN_ORGANIZATION",
            "doesn't let Otto see or control",
        ),
        (AWAY, "COMPUTER_USE_ORGANIZATION_UNCHECKED", "could not be checked just now"),
    ],
    ids=["computers-off", "screens-off", "unreadable"],
)
async def test_otto_is_told_why_without_the_organizations_own_words(
    records: _Records, says: OrgComputers | Exception, code: str, words: str
) -> None:
    """Its name is text its admins wrote, and Otto reads what a tool answers."""
    records.says.side_effect = [says]

    refused = await screens_refused_to_otto(ACME)

    assert refused is not None
    assert refused[0] == code
    assert words in refused[1] and "nothing ran" in refused[1]
    assert "Acme" not in refused[1]

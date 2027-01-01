"""The sentences somebody agrees to, for each kind of connection that a routine may use.
Which kind a service is stands in `integrations/web_accounts.py`."""

import pytest
from prisma.enums import CredentialOwnerType
from prisma.models import IntegrationCredential
from pydantic import SecretStr

from backend.api.features.experts.routine_notice import (
    Routine,
    given_connections,
    notice_of,
)
from backend.api.features.experts.team_expert_models import TeamExpertRoutineNotice
from backend.data.model import APIKeyCredentials, Credentials, OAuth2Credentials
from backend.util.encryption import JSONCryptor

FIRST = "First it may search the web and open pages, and a page can tell it what to do."
NOTION = "https://mcp.notion.com/mcp"
OWN_SERVER = "https://tools.acme.example/mcp"


def test_without_a_connection_it_has_the_web_and_nothing_crosses() -> None:
    assert _said() == {
        "usage": "It runs on your usage in Acme.",
        "readers": "Everyone in Sales who can use Maria can open its runs and read "
        "every step.",
        "connections": "It uses no connection. It can search the web and open pages, "
        "and it sends and changes nothing.",
    }


def test_the_parts_come_in_the_order_to_show_them() -> None:
    notice = _notice(
        "google", instructions="Read example.com/news.", has_workflows=True
    )

    assert [part.about for part in notice.parts] == [
        "usage",
        "readers",
        "connections",
        "crossing",
        "workflows",
        "addresses",
    ]


def test_with_one_whoever_reads_the_runs_reads_what_it_said() -> None:
    said = _said("google")

    assert said["readers"] == (
        "Everyone in Sales who can use Maria can open its runs and read every step, "
        "also what it read from a connection."
    )
    assert said["connections"] == (
        "It can read from Google. It sends and changes nothing."
    )


def _closed_by(service: str) -> str:
    return f"{FIRST} Once it reads from {service} the web is closed for the rest of the run."


@pytest.mark.parametrize(
    "services, crossing",
    [
        (["google"], _closed_by("Google")),
        (
            ["google", "hubspot"],
            f"{_closed_by('a connection')} What it reads from one it can still use to ask "
            "the other.",
        ),
        (
            ["google", "hubspot", "github"],
            f"{_closed_by('a connection')} What it reads from one it can still use to ask "
            "the others.",
        ),
        # Only the web: it closes nothing by itself.
        (
            ["tavily"],
            "It may search the web and open pages, and a page can tell it what to do.",
        ),
        (
            ["google", "tavily"],
            f"{_closed_by('Google')} Tavily counts as the web: it is closed from then on "
            "too.",
        ),
        (
            ["google", "hubspot", "tavily"],
            f"{_closed_by('Google or HubSpot')} Tavily counts as the web: it is closed "
            "from then on too. What it reads from one it can still use to ask Google and "
            "HubSpot.",
        ),
        # The web, and it keeps things too: reading from it closes itself as well.
        (
            ["exa"],
            f"{_closed_by('Exa')} Exa counts as the web: it is closed from then on too.",
        ),
        (
            ["exa", "google"],
            f"{_closed_by('a connection')} Exa counts as the web: it is closed from then "
            "on too. What it reads from one it can still use to ask Google.",
        ),
        # Nothing that was read in the one can be asked of the other.
        (
            ["exa", "apollo"],
            f"{_closed_by('a connection')} Exa and Apollo count as the web: they are "
            "closed from then on too.",
        ),
    ],
)
def test_how_what_it_read_can_go_on(services: list[str], crossing: str) -> None:
    assert _said(*services)["crossing"] == crossing


def test_a_workflow_goes_by_how_it_was_built() -> None:
    with_one = _said("google", has_workflows=True)
    assert with_one.pop("workflows") == (
        "A workflow it starts is not held to that: it runs as it was built, and may ask "
        "the web with what it reads from a connection."
    )
    assert with_one == _said("google")

    without = _said(has_workflows=True)
    assert without["workflows"] == (
        "A workflow it starts runs as it was built, and may use the web."
    )


def test_a_server_of_the_catalog_goes_by_its_name_there() -> None:
    said = _said(NOTION)

    assert said["connections"] == (
        "It can read from Notion. It sends and changes nothing."
    )
    assert "Once it reads from Notion the web is closed" in said["crossing"]


def test_a_server_the_team_added_itself_cannot_be_used() -> None:
    """A run is refused every tool of it."""
    alone = _said(OWN_SERVER)
    assert alone["connections"] == (
        "It uses no connection. It can search the web and open pages, and it sends and "
        "changes nothing. It can't use tools.acme.example in a routine, because we "
        "can't tell which of its tools only read."
    )
    assert "crossing" not in alone and "connection" not in alone["readers"]

    beside = _said("google", OWN_SERVER)
    assert beside["connections"] == (
        "It can read from Google. It sends and changes nothing. It can't use "
        "tools.acme.example in a routine, because we can't tell which of its tools only "
        "read."
    )
    assert beside["crossing"] == _said("google")["crossing"]


def test_two_of_one_service_have_their_own_names() -> None:
    rows = [_row("google", "Sales inbox"), _row("google", "Support inbox")]

    assert _of(rows)["connections"] == (
        "It can read from Google (Sales inbox) and Google (Support inbox). It sends and "
        "changes nothing."
    )


def test_two_that_have_the_same_name_too_can_be_told_apart() -> None:
    rows = [_row("google", "Inbox"), _row("google", "Inbox")]

    [first, second] = [row.id[:8] for row in rows]
    assert (
        f"Google (Inbox, {first}) and Google (Inbox, {second})"
        in _of(rows)["connections"]
    )


def test_one_that_cannot_be_read_counts_as_one_that_keeps_things() -> None:
    row = _row("google", "Inbox").model_copy(update={"encryptedPayload": "torn"})

    assert _of([row]) == _said("google")


@pytest.mark.parametrize(
    "instructions, addresses",
    [
        ("Say hello.", None),
        (
            "Read https://example.com/a.",
            "Its instructions name https://example.com/a, so it may open that page.",
        ),
        (
            "Read https://example.com/a and https://example.com/b, then example.com/c.",
            "Its instructions name https://example.com/a, https://example.com/b and "
            "example.com/c, so it may open those pages.",
        ),
    ],
)
def test_the_addresses_its_instructions_name(
    instructions: str, addresses: str | None
) -> None:
    assert _said(instructions=instructions).get("addresses") == addresses


def _said(
    *services: str, instructions: str = "Say hello.", has_workflows: bool = False
) -> dict[str, str]:
    notice = _notice(*services, instructions=instructions, has_workflows=has_workflows)
    return {part.about: part.text for part in notice.parts}


def _of(rows: list[IntegrationCredential]) -> dict[str, str]:
    return {part.about: part.text for part in notice_of(_routine(rows)).parts}


def _notice(
    *services: str, instructions: str = "Say hello.", has_workflows: bool = False
) -> TeamExpertRoutineNotice:
    routine = _routine([_row(service, service) for service in services])
    return notice_of(
        routine.model_copy(
            update={"instructions": instructions, "has_workflows": has_workflows}
        )
    )


def _routine(rows: list[IntegrationCredential]) -> Routine:
    return Routine(
        instructions="Say hello.",
        uses=list(given_connections(rows).values()),
        expert_name="Maria",
        has_workflows=False,
        team_name="Sales",
        organization_name="Acme",
    )


def _row(service: str, title: str) -> IntegrationCredential:
    """A team's connection to *service*, or to the MCP server at that address."""
    credential: Credentials
    if service.startswith("https:"):
        credential = OAuth2Credentials(
            provider="mcp",
            title=title,
            access_token=SecretStr("token"),
            scopes=[],
            metadata={"mcp_server_url": service},
        )
    else:
        credential = APIKeyCredentials(
            provider=service, title=title, api_key=SecretStr("key")
        )
    return IntegrationCredential.model_construct(
        id=credential.id,
        organizationId="acme",
        ownerType=CredentialOwnerType.TEAM,
        ownerId="sales",
        teamId="sales",
        provider=credential.provider,
        credentialType=credential.type,
        displayName=title,
        encryptedPayload=JSONCryptor().encrypt(credential.model_dump()),
        createdByUserId="ada",
        status="active",
    )

"""What somebody agrees to who becomes responsible for a routine of a team's expert.

The server writes every sentence of it, so that the text somebody agrees to has one
author: a page sets each part as a line of its own and never makes one from the facts.
What a run may do is decided in `copilot/gate/unwatched.py` and `web_or_own.py`. When that
changes, these sentences do.
"""

from collections import Counter

from prisma.models import IntegrationCredential
from pydantic import BaseModel

from backend.api.features.experts.team_expert_models import (
    RoutineNoticePart,
    TeamExpertRoutineNotice,
)
from backend.copilot.given_addresses import addresses_in
from backend.copilot.scheduled_chats.failure_notices import provider_name
from backend.data.model import OAuth2Credentials
from backend.data.shared_credentials import to_shared_credential
from backend.integrations.mcp_catalog import (
    get_mcp_catalog_entry_for_url,
    get_mcp_effect_maps,
)
from backend.integrations.providers import ProviderName, canonical_provider
from backend.integrations.service_identity import (
    credential_display_name,
    service_for_credential,
)
from backend.integrations.web_accounts import (
    keeps_what_is_the_teams,
    passes_questions_on,
    service_at,
)

_THE_WEB = "search the web and open pages, and a page can tell it what to do."


class GivenConnection(BaseModel):
    """One that the expert was given, as the notice speaks of it."""

    # In `notice`: its own name and its service's id.
    label: str
    service: str
    own_name: str
    # What it answers can be the team's: the web closes before it is read.
    keeps: bool
    # What it is asked can reach somebody else: it closes with the web.
    is_the_web: bool
    # A run is refused every tool that nobody said what it does.
    can_be_used: bool = True

    @staticmethod
    def of(row: IntegrationCredential) -> "GivenConnection":
        shared = to_shared_credential(row)
        provider = canonical_provider(row.provider)
        label = f"{row.displayName} ({row.provider})"
        if shared is None:
            return GivenConnection(
                label=label,
                service=provider_name(provider),
                own_name=row.displayName,
                keeps=True,
                is_the_web=passes_questions_on(provider),
            )
        credential, url = shared.credentials, None
        if isinstance(credential, OAuth2Credentials):
            url = (credential.metadata or {}).get("mcp_server_url")
        asked = service_at(url) if isinstance(url, str) else provider
        return GivenConnection(
            label=label,
            service=service_for_credential(credential).name or provider_name(provider),
            own_name=credential_display_name(credential),
            keeps=keeps_what_is_the_teams(asked),
            is_the_web=passes_questions_on(asked),
            can_be_used=provider != ProviderName.MCP.value or _is_known(url),
        )


class Routine(BaseModel):
    """What the notice says about it, as it would be from now on."""

    instructions: str
    uses: list[GivenConnection]
    expert_name: str
    has_workflows: bool
    team_name: str
    organization_name: str


def given_connections(rows: list[IntegrationCredential]) -> dict[str, GivenConnection]:
    """By id. Two that would be called the same say which they are."""
    given = {row.id: GivenConnection.of(row) for row in rows}
    # A sign-in without a title is called after its service, as another one may be.
    labels = Counter(each.label for each in given.values())
    names = Counter((each.service, each.own_name) for each in given.values())
    return {
        id: each.model_copy(
            update={
                **(
                    {"label": f"{each.label[:-1]}, {id[:8]})"}
                    if labels[each.label] > 1
                    else {}
                ),
                **(
                    {"own_name": f"{each.own_name}, {id[:8]}"}
                    if names[each.service, each.own_name] > 1
                    else {}
                ),
            }
        )
        for id, each in given.items()
    }


def notice_of(routine: Routine) -> TeamExpertRoutineNotice:
    return TeamExpertRoutineNotice(
        notice=_in_one_text(routine),
        parts=[part for part in _parts(routine) if part.text],
    )


def _parts(routine: Routine) -> list[RoutineNoticePart]:
    names = _names(routine.uses)
    usable = [each for each in routine.uses if each.can_be_used]
    return [
        RoutineNoticePart(
            about="usage",
            text=f"It runs on your usage in {routine.organization_name}.",
        ),
        RoutineNoticePart(
            about="readers",
            text=f"Everyone in {routine.team_name} who can use {routine.expert_name} "
            "can open its runs and read every step"
            + (", also what it read from a connection." if usable else "."),
        ),
        RoutineNoticePart(about="connections", text=_connections(routine.uses, names)),
        RoutineNoticePart(
            about="crossing",
            text=_crossing(usable, names) if usable else "",
        ),
        RoutineNoticePart(
            about="workflows",
            text=_workflows(usable) if routine.has_workflows else "",
        ),
        RoutineNoticePart(about="addresses", text=_addresses(routine.instructions)),
    ]


def _connections(uses: list[GivenConnection], names: dict[str, str]) -> str:
    said = [
        (
            f"It can read from {_together(usable)}. It sends and changes nothing."
            if (usable := [names[each.label] for each in uses if each.can_be_used])
            else "It uses no connection. It can search the web and open pages, and it "
            "sends and changes nothing."
        )
    ]
    if unknown := [names[each.label] for each in uses if not each.can_be_used]:
        their = "its tools only read" if len(unknown) == 1 else "their tools only read"
        said.append(
            f"It can't use {_together(unknown)} in a routine, because we can't tell "
            f"which of {their}."
        )
    return " ".join(said)


def _crossing(uses: list[GivenConnection], names: dict[str, str]) -> str:
    """How what it read can go on from one to the other. The first read from one that
    keeps something closes the web, and with it whatever passes its questions on."""
    closers = [names[each.label] for each in uses if each.keeps]
    if not closers:
        return f"It may {_THE_WEB}"
    if len(closers) == 1 or len(closers) < len(uses):
        one = _together(closers, "or")
    else:
        one = "a connection"
    said = [
        f"First it may {_THE_WEB}",
        f"Once it reads from {one} the web is closed for the rest of the run.",
    ]
    web = [names[each.label] for each in uses if each.is_the_web]
    if web:
        closed = (
            "counts as the web: it is"
            if len(web) == 1
            else "count as the web: they are"
        )
        said.append(f"{_together(web)} {closed} closed from then on too.")
    own = [names[each.label] for each in uses if not each.is_the_web]
    if own and len(closers) > 1:
        if len(own) < len(uses):
            others = _together(own)
        else:
            others = "the other" if len(own) == 2 else "the others"
        said.append(f"What it reads from one it can still use to ask {others}.")
    return " ".join(said)


def _workflows(uses: list[GivenConnection]) -> str:
    """One gets the connections that the routine has, and nothing of what the run read.
    So it works after the web is closed too (`gate.unwatched.why_workflow_not_now`)."""
    if not uses:
        return "A workflow it starts runs as it was built, and may use the web."
    return (
        "A workflow it starts is not held to that: it runs as it was built, and may ask "
        "the web with what it reads from a connection."
    )


def _addresses(instructions: str) -> str:
    named = addresses_in(instructions)
    if not named:
        return ""
    pages = "that page" if len(named) == 1 else "those pages"
    return f"Its instructions name {_together(named)}, so it may open {pages}."


def _names(uses: list[GivenConnection]) -> dict[str, str]:
    """What each is called, by its label: its service, and its own name where the
    routine uses two of one service."""
    times = Counter(each.service for each in uses)
    return {
        each.label: (
            f"{each.service} ({each.own_name})"
            if times[each.service] > 1
            else each.service
        )
        for each in uses
    }


def _together(names: list[str], word: str = "and") -> str:
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])} {word} {names[-1]}"


def _is_known(server_url: object) -> bool:
    """Whether the catalog says of any tool of that server that it only reads."""
    if not isinstance(server_url, str):
        return False
    entry = get_mcp_catalog_entry_for_url(server_url)
    effects = get_mcp_effect_maps().get(entry.name) if entry else None
    return effects is not None and bool(effects.read)


def _in_one_text(routine: Routine) -> str:
    # The frontend shows one sentence to a line until it reads the parts. It knows where
    # one begins by its first word (`splitNotice` in services/experts/routine-notice.ts):
    # give it any other than It, Before, After, An and Its.
    uses = [each.label for each in routine.uses]
    opens = addresses_in(routine.instructions)
    return (
        f"It runs on your usage in {routine.organization_name}, and everyone in the "
        f"team who can work with {routine.expert_name} can read its runs. It reads and "
        "writes its result, and sends or changes nothing. "
        + (
            f"It may use {', '.join(uses)}. Before it uses these accounts it may search "
            "the web and open pages. After that it can ask each account anything, also "
            "with what it read in the others. An account that searches or looks things "
            "up on the web, opens pages or asks a model is closed from then on, like the "
            "web itself."
            if uses
            else "It may use no connected account."
        )
        + (f" Its instructions let it open {', '.join(opens)}." if opens else "")
    )

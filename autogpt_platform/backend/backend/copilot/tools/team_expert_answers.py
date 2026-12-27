"""What a tool answers when a team's expert has no connection to use, and what its
answer lets a run of a routine open next (`note_addresses`).

A setup card asks whoever is chatting to connect an account. That account would
be theirs, and a team's expert uses only what its team gave it, so the card is
replaced by words the expert can pass on.
"""

from backend.copilot.context import get_current_sandbox
from backend.copilot.integration_creds import connections_kept_from_the_shell
from backend.copilot.tools.credential_gaps import CredentialGap
from backend.copilot.tools.models import (
    ErrorResponse,
    SetupRequirementsResponse,
    ToolResponseBase,
    WebFetchResponse,
    WebSearchResponse,
)
from backend.copilot.unwatched_run import unwatched_run
from backend.integrations.credential_scope import acting_team_expert
from backend.util.e2b_network import box_pinned, proxy_address


def note_addresses(result: ToolResponseBase) -> None:
    """The addresses a search or a page gave the run that is going on, if one is."""
    run = unwatched_run()
    if run is None:
        return
    if isinstance(result, WebSearchResponse):
        # Not from the answer, which can repeat the words that were searched for.
        for source in result.results:
            run.addresses.add(source.url)
    elif isinstance(result, WebFetchResponse):
        run.addresses.add(result.url)
        run.addresses.add_from(result.content, page=result.url)


async def answer_for_team_expert(result: ToolResponseBase) -> ToolResponseBase:
    """*result*, unless it is a card about a connection in a team's expert's turn:
    then what is with that connection, and who can change it."""
    if acting_team_expert() is None or not isinstance(
        result, SetupRequirementsResponse
    ):
        return result
    readiness = result.setup_info.user_readiness
    missing = readiness.missing_credentials.values()
    # A card that something else is missing for, an input say, stays as it is. One
    # that says all is there offers to swap the account, and so does one about a
    # login its service refused, which may name no field when a file picker chose it.
    if not missing and not readiness.ready_to_run and not result.rejection:
        return result
    names = _services(result)
    gaps = [
        CredentialGap.model_validate(e["credential_gap"])
        for e in missing
        if e.get("credential_gap")
    ]
    lacking = sorted({scope for gap in gaps for scope in gap.missing_scopes})
    kept = {
        name.lower()
        for name in await connections_kept_from_the_shell(await _behind_proxy())
    }
    who = (
        "Someone who manages the team's experts can give this expert one of the "
        "team's or the organization's connections."
    )
    keepers = (
        "Whoever manages the team's connections can do that, or an owner or "
        "admin of the organization for one of its own."
    )
    if result.rejection or any(gap.kind == "reconnect_required" for gap in gaps):
        why = (
            f"The connection to {_listed(names)} this expert was given no longer "
            "works, so it has to be reconnected or replaced."
        )
        who = keepers
    elif not missing:
        return ErrorResponse(
            message=(
                f"This expert already uses the team's connection to {_listed(names)}. "
                "There is nothing for the user to connect or reconnect, so don't ask "
                f"them to. If it should use another account: {who[0].lower()}{who[1:]}"
            ),
            error="team_connection_in_use",
            session_id=result.session_id,
        )
    elif lacking:
        why = (
            f"The team's connection to {_listed(names)} lacks the permission this "
            f"needs: {_listed(lacking)}. It has to be reconnected with it."
        )
        who = keepers
    elif kept and all(name.lower() in kept for name in names):
        why = shell_note(names)
    else:
        why = (
            f"This expert has no connection to {_listed(names)} that fits. It uses "
            "only connections its team gave it, never anybody's own account."
        )
    return ErrorResponse(
        message=(
            f"{why} Say so plainly, and don't ask the user to connect an account of "
            f"their own. {who}"
        ),
        error="team_connection_missing",
        session_id=result.session_id,
    )


def _services(card: SetupRequirementsResponse) -> list[str]:
    readiness = card.setup_info.user_readiness
    missing = readiness.missing_credentials.values()
    named = {e.get("provider_name") or e.get("provider") for e in missing}
    if names := sorted(str(name) for name in named if name):
        return names
    if readiness.ready_to_run:
        # Only an MCP server's card, which is called after the server. The others
        # are called after the workflow or the block.
        return [card.setup_info.agent_name]
    if card.rejection:
        return [card.rejection.provider.replace("_", " ").title()]
    return ["the service this needs"]


async def _behind_proxy() -> bool:
    """Whether this turn's shell is: its box may not be although others are. The
    installation's setting where the turn has no box."""
    if (sandbox := get_current_sandbox()) is not None:
        return await box_pinned(sandbox.sandbox_id)
    return proxy_address() is not None


def shell_note(names: list[str]) -> str:
    """Why a command found no connection to *names*."""
    return (
        f"The shell can't use this expert's connection to {_listed(names)}, "
        "because it would have to hold the real key. Blocks can still use it."
    )


def _listed(names: list[str]) -> str:
    if len(names) < 2:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"

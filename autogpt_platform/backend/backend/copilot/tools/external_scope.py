"""Keep an External API call's tools inside the organization it acts in.

The tools look rows up by user, which is what a chat in the web app wants. An
External API credential is bound to one organization, and the v2 REST API
answers 404 for a row tagged with another one; the same API's MCP tools hide
such rows too. The MCP server checks the ids a call names before the tool
runs (`api/external/v2/mcp_tenancy.py`); these helpers filter what a tool
lists or finds on its own, such as a search by name.
"""

from prisma.enums import APIKeyPermission

from backend.copilot.model import ChatSession
from backend.copilot.tools.models import ErrorResponse
from backend.data.db_accessors import library_db


def external_tenant(session: ChatSession) -> str | None:
    """The organization an External API call is confined to; None for a chat."""
    return session.organization_id if session.external_caller else None


def external_tenancy(session: ChatSession) -> tuple[str | None, str | None]:
    """The organization and team an External API call writes new rows to.

    (None, None) for a chat, whose writes keep their existing defaults.
    """
    if not session.external_caller:
        return None, None
    return session.organization_id, session.team_id


def external_allows(session: ChatSession, permission: APIKeyPermission) -> bool:
    """Whether the caller may do what ``permission`` grants.

    Always in a chat; for an External API call, only if its credential holds
    it. For a tool whose effects reach past the permissions it is exposed with.
    """
    return not session.external_caller or permission in session.external_permissions


def error_detail(error: BaseException, session: ChatSession) -> str:
    """An unexpected exception's text, for a tool's error response.

    AutoPilot's model reads it to recover; an External API client gets none,
    as the v2 REST API's 500 bodies carry none: it can name internal services,
    queries or a provider's response.
    """
    return "an internal error" if session.external_caller else str(error)


def in_tenant(organization_id: str | None, tenant: str | None) -> bool:
    """Whether a row tagged with ``organization_id`` is visible to ``tenant``.

    Untagged rows predate organization tagging and stay visible to their
    owner, as they do in the REST API.
    """
    return tenant is None or organization_id is None or organization_id == tenant


def in_external_reach(
    session: ChatSession, organization_id: str | None, team_id: str | None
) -> bool:
    """Whether the call reaches a row tagged with this organization and team:
    its organization's (`in_tenant`), and for an External API credential
    restricted to a team, that team's rows alone
    (`api.external.v2.tenancy.reaches`)."""
    if session.external_team_id_restriction is not None:
        return (organization_id or None, team_id) == (
            session.organization_id,
            session.external_team_id_restriction,
        )
    return in_tenant(organization_id, external_tenant(session))


async def graph_in_reach(user_id: str, graph_id: str, session: ChatSession) -> bool:
    """Whether the user's library holds a workflow with this graph id that the
    caller can see. An archived one counts, since archiving keeps its
    schedules and presets; one only in another organization doesn't, nor, for
    a credential restricted to a team, one only outside that team.

    Reads the entry's id alone: the full getter also loads sub-graphs and asks
    the scheduler for schedule info."""
    entry_id = await library_db().get_library_agent_id_in_tenant(
        user_id,
        graph_id,
        organization_id=external_tenant(session),
        team_id_restriction=session.external_team_id_restriction,
    )
    return entry_id is not None


def graph_not_found(graph_id: str, listed: str, session: ChatSession) -> ErrorResponse:
    """The reply to a graph_id filter `graph_in_reach` refused: filtered by a
    workflow that isn't there, the list would read as one with no `listed`.
    A deleted workflow's leftovers still list without the filter."""
    return ErrorResponse(
        message=f"No workflow with graph_id '{graph_id}' in your library. "
        f"Omit graph_id to list every {listed}.",
        error="graph_not_found",
        session_id=session.session_id,
    )

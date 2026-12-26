"""Search the capability registry: integrations, blocks, MCP servers,
platform tools, the session owner's skills and experts behind one query."""

import asyncio
import logging
from typing import Any

from backend.copilot.capabilities.gateways import gateway_covers, gateway_how
from backend.copilot.capabilities.index import SearchHit
from backend.copilot.capabilities.mcp_connections import connected_mcp_entries
from backend.copilot.capabilities.models import CapabilityKindName
from backend.copilot.capabilities.ranking import (
    ConnectionState,
    resolve_needs_expert_grant,
)
from backend.copilot.capabilities.resolve import load_connection_state
from backend.copilot.context import get_current_permissions
from backend.copilot.model import ChatSession
from backend.copilot.permissions import MCP_GATE

from .base import BaseTool
from .capability_gates import gate_denied
from .chat_platform_hint import POST_TOOL, ChatPlatformLinks, chat_platform_links
from .interview_lookups import (
    INTERVIEW_CAPABILITY_MATCHES,
    INTERVIEW_CAPABILITY_QUERY_CHARS,
    is_interview,
    lookup_refused,
    take_interview_lookup,
)
from .models import (
    CapabilityListResponse,
    ErrorResponse,
    NoResultsResponse,
    ToolResponseBase,
)
from .session_registry import layered_index, session_registry

logger = logging.getLogger(__name__)

CONTEXTS = ("direct", "graph")
KINDS = ("tool", "block", "mcp_server", "skill", "expert")
_KIND_ARG: dict[str, CapabilityKindName] = {
    "tool": "tool",
    "block": "block",
    "mcp_server": "mcp_server",
    "skill": "skill",
    "expert": "expert",
}


NEEDS_EXPERT_GRANT = "needs_expert_grant"

# What an interview asks about: the services the platform connects to.
_INTEGRATION_KINDS = ("block", "mcp_server")


class FindCapabilityTool(BaseTool):
    """Ranked capability search with connection state."""

    @property
    def name(self) -> str:
        return "find_capability"

    @property
    def description(self) -> str:
        return (
            "Search everything the platform can do: integrations, blocks, MCP "
            "servers, platform tools, skills and experts to hire, by service, "
            "action or role. "
            "Results are ranked and show whether the user has connected each "
            "one. Call this before saying something is not possible. Then "
            "describe_capability(id) to see inputs, and run_capability(id, "
            "input) to act."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Service, action or name, e.g. 'linear issue', "
                        "'send email', 'http request', 'sentry'."
                    ),
                },
                "context": {
                    "type": "string",
                    "enum": list(CONTEXTS),
                    "description": (
                        "'direct' (default) for things to run now; 'graph' when "
                        "choosing blocks for an agent graph (includes graph-only "
                        "blocks such as inputs and outputs)."
                    ),
                    "default": "direct",
                },
                "kind": {
                    "type": "string",
                    "enum": list(KINDS),
                    "description": "Usually omit; 'tool' hides blocks.",
                },
            },
            "required": ["query"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        query: str = "",
        context: str = "direct",
        kind: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        """Search the session's catalog, skills, and stored custom MCP endpoints."""
        query = (query or "").strip()
        interview = is_interview(session)
        if interview:
            # It asks only whether a service connects, so it searches the
            # whole catalog and keeps the integrations afterwards.
            query = query[:INTERVIEW_CAPABILITY_QUERY_CHARS].strip()
            context, kind = "direct", None
        session_id = session.session_id
        if not query:
            return ErrorResponse(
                message="Please provide a query", session_id=session_id
            )
        if context not in CONTEXTS:
            context = "direct"
        if kind is not None and kind not in KINDS:
            return ErrorResponse(
                message=f"kind must be one of {', '.join(KINDS)}",
                session_id=session_id,
            )
        if not user_id:
            return ErrorResponse(
                message="Authentication required", session_id=session_id
            )
        if interview and not await take_interview_lookup(session, self.name):
            return lookup_refused(session)

        connections, index = await asyncio.gather(
            load_connection_state(user_id, session.expert_id),
            session_registry(user_id, session),
        )
        index = layered_index(index, connected_mcp_entries(index, connections))
        result = index.search(
            query,
            context="graph" if context == "graph" else "direct",
            kind=_KIND_ARG.get(kind or ""),
            connections=connections,
            permissions=get_current_permissions(),
            prefer_mcp=session.expert_id is not None and context != "graph",
        )
        if interview:
            return _interview_answer(query, result.service, result.hits, session_id)
        gateways = (
            []
            if gate_denied(MCP_GATE)
            else [_gateway_listing(hit, connections) for hit in result.gateways]
        )
        if not (result.hits or result.fallback or result.other_kinds or gateways):
            return NoResultsResponse(
                message=f"No capability found for '{query}'",
                suggestions=_no_result_suggestions(kind),
                session_id=session_id,
            )
        linked = (
            await chat_platform_links(user_id)
            if not session.metadata.team_expert
            and any(
                hit.entry.name == POST_TOOL
                for hit in result.hits + result.fallback + result.other_kinds
            )
            else ChatPlatformLinks()
        )
        capabilities = [_listing(hit, connections, linked) for hit in result.hits]
        fallback = [_listing(hit, connections, linked) for hit in result.fallback]
        other_kinds = [_listing(hit, connections, linked) for hit in result.other_kinds]
        message = _message(
            result.service,
            len(result.hits),
            len(result.fallback),
            skills=any(hit.entry.kind == "skill" for hit in result.hits),
            experts=any(hit.entry.kind == "expert" for hit in result.hits),
            needs_grant=any(
                c.get("connected") == NEEDS_EXPERT_GRANT
                for c in capabilities + fallback + other_kinds + gateways
            ),
            gateways=len(gateways),
        )
        if result.other_kinds:
            message += (
                f" kind='{kind}' hid {result.hidden_by_kind} match(es) of other "
                "kinds that cover this as well or better, listed under "
                "other_kinds; search again without kind before concluding "
                "nothing covers this."
            )
        return CapabilityListResponse(
            message=message,
            query=query,
            capabilities=capabilities,
            count=len(result.hits),
            fallback=fallback,
            other_kinds=other_kinds,
            gateways=gateways,
            service=result.service,
            session_id=session_id,
        )


def _interview_answer(
    query: str, service: str | None, hits: list[SearchHit], session_id: str
) -> ToolResponseBase:
    """Whether the platform connects to *query*, as an interview needs it:
    the names and kinds of the closest integrations, and nothing that invites
    running one."""
    hits = [hit for hit in hits if hit.entry.kind in _INTEGRATION_KINDS]
    if not hits:
        return NoResultsResponse(
            message=f"Nothing on the platform connects to '{query}'.",
            suggestions=[],
            session_id=session_id,
        )
    matches = [
        {"name": hit.entry.name, "kind": hit.entry.kind}
        for hit in hits[:INTERVIEW_CAPABILITY_MATCHES]
    ]
    message = (
        f"The platform connects to {service}."
        if service
        else f"Closest matches for '{query}'; none is named for it."
    )
    return CapabilityListResponse(
        message=message,
        query=query,
        capabilities=matches,
        count=len(matches),
        service=service,
        session_id=session_id,
    )


def _no_result_suggestions(kind: str | None) -> list[str]:
    """What to try next.  An off-catalog MCP server is the last resort, so it
    is never suggested while a ``kind`` filter may be what emptied the list:
    integrations such as Gmail and Slack are blocks, and kind='tool' or
    'mcp_server' hides them (SECRT-2820)."""
    if kind is not None:
        return [
            (
                f"Search again without kind: kind='{kind}' hides every other kind "
                "of capability, including the user's connected blocks"
            ),
        ]
    return [
        "Try the service name alone, or a broader action ('email', 'sheet', 'http')",
        (
            "For a service with no result, web_search '<service> MCP server' and "
            "call run_capability with the server URL as the id"
        ),
    ]


def _listing(
    hit: SearchHit, connections: ConnectionState, linked: ChatPlatformLinks
) -> dict[str, Any]:
    listing = hit.entry.listing()
    # Its purpose names the service, not the jobs behind it, so without this
    # Otto doubts a gateway the user asked for by name.
    if hit.entry.gateway and (covers := gateway_covers(_server_url(hit))):
        listing["covers"] = covers
    # The bot posts only where the user linked a platform to it, which no
    # credential records: without this the model cannot tell a tool that
    # will post from one that answers "nothing is linked".  Channels need a
    # linked server; a DM link lets it DM the user only.
    if hit.entry.name == POST_TOOL:
        listing["linked"] = sorted(linked.servers)
        listing["dm_linked"] = sorted(linked.dms)
    if hit.entry.connection.required:
        listing["connected"] = (
            NEEDS_EXPERT_GRANT
            if resolve_needs_expert_grant(hit.entry, connections)
            else hit.connected
        )
    return listing


def _gateway_listing(hit: SearchHit, connections: ConnectionState) -> dict[str, Any]:
    listing = _listing(hit, connections, ChatPlatformLinks())
    return {**listing, "how": gateway_how(_server_url(hit), hit.entry.id)}


def _server_url(hit: SearchHit) -> str:
    return hit.entry.implementations[0].ref


def _message(
    service: str | None,
    hits: int,
    fallback: int,
    *,
    skills: bool = False,
    experts: bool = False,
    needs_grant: bool = False,
    gateways: int = 0,
) -> str:
    parts = [f"Found {hits} capabilit{'y' if hits == 1 else 'ies'}"]
    if service:
        parts.append(f"for {service}")
    text = " ".join(parts) + "."
    if fallback:
        text += f" {fallback} generic fallback(s) listed separately."
    if hits or fallback:
        text += (
            " Call describe_capability(id) before first use, then "
            "run_capability(id, input). connected=false means the user must sign in "
            "first: run_capability returns the sign-in card."
        )
    if needs_grant:
        text += (
            f" connected='{NEEDS_EXPERT_GRANT}' means the account already has "
            "this integration but this expert has not been granted it: do not "
            "ask the user to sign in. run_capability returns the setup card "
            "with a Grant button for the existing credential; surface it and "
            "ask the user to grant access."
        )
    if skills:
        text += (
            " A kind=skill result is a saved procedure: "
            "run_capability(id, input={}) loads its body and package files; "
            "read it before acting."
        )
    if experts:
        text += (
            " A kind=expert result is an AI expert: hired=false is on the "
            "roster and running it proposes the hire on an approval card; "
            "hired=true is on the user's team and running it delegates a task."
        )
    if gateways:
        text += (
            f" {gateways} tool gateway(s) listed under gateways: each reaches "
            "many third-party tools on the user's own account there. Use one "
            "only when nothing in capabilities does the job. connected=true: "
            "follow its `how` now. connected=false: tell the user in one line "
            "that it can do this, and call run_capability(id, "
            "input={'connect': true})."
        )
    return text

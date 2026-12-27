"""Tool gateways: MCP servers that reach many third-party tools their own list
does not name.  They are listed apart from the direct matches, so what they
cover can be found without outranking a capability that does the job itself,
and with how to search, check and run what sits behind them."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from backend.integrations.mcp_catalog import (
    MCPGateway,
    MCPGatewayStep,
    get_mcp_catalog_entry_for_url,
)

if TYPE_CHECKING:
    from .index import SearchHit

GATEWAY_LIMIT = 3


def select_gateways(
    candidates: list[SearchHit],
    best_coverage: float,
    concepts: int,
    *,
    service_named: bool = False,
    limit: int = GATEWAY_LIMIT,
) -> list[SearchHit]:
    """The gateways worth listing beside a search's own hits.

    When the query names no service, a connected one always is: only its own
    search knows all it can do.  One the user has not connected must cover more
    of the query's *concepts* than the best hit, or as many when that is more
    than one stray word of it.

    When the query names a service, the hits are that service's, so a gateway,
    connected or not, is listed only when it covers more of the query than the
    best of them, and at least two concepts.
    """
    tie_floor = max(best_coverage, min(concepts, 2))

    def fits(hit: SearchHit) -> bool:
        if service_named:
            return hit.coverage > best_coverage and hit.coverage >= 2
        if hit.connected:
            return True
        return hit.coverage >= 1 and (
            hit.coverage > best_coverage or hit.coverage >= tie_floor
        )

    kept = [hit for hit in candidates if fits(hit)]
    kept.sort(
        key=lambda hit: (
            not hit.connected,
            -hit.coverage,
            -hit.score,
            hit.entry.name.lower(),
        )
    )
    return kept[:limit]


def gateway_how(server_url: str, capability_id: str) -> str:
    """How Otto finds and runs the tools behind the gateway at *server_url*,
    or "" when it is not one."""
    gateway = _gateway_at(server_url)
    if gateway is None:
        return ""
    opening = "The tools it can reach are not in its own tool list."
    if gateway.steps is None:
        return (
            f"{opening} describe_capability(id='{capability_id}') lists its own "
            "tools: use its search tool to find what it can run, then its run tool."
        )
    steps = gateway.steps
    how = (
        f"{opening} Search them with run_capability(id='{capability_id}', "
        f"input={_step_input(steps.search)}). Read the chosen tool's input schema "
        f"and price with input={_step_input(steps.inspect)}. Run it with "
        f"input={_step_input(steps.run)}. {gateway.notes}"
    )
    return how.strip()


def gateway_note(server_url: str, capability_id: str) -> str:
    """Said after a gateway's own tools are listed or searched, or a call names
    a tool it does not list."""
    how = gateway_how(server_url, capability_id)
    return f" This server is a tool gateway. {how}" if how else ""


def gateway_covers(server_url: str) -> str:
    """The jobs the tools behind the gateway at *server_url* do, as far as
    the catalog knows."""
    gateway = _gateway_at(server_url)
    return gateway.covers if gateway else ""


def _gateway_at(server_url: str) -> MCPGateway | None:
    entry = get_mcp_catalog_entry_for_url(server_url)
    return entry.mcp_server.gateway if entry else None


def _step_input(step: MCPGatewayStep) -> str:
    return json.dumps({"tool": step.tool, "arguments": step.arguments})

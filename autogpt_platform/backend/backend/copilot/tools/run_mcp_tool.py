"""Tool for discovering and executing MCP (Model Context Protocol) server tools."""

import json
import logging
from typing import Any
from urllib.parse import urlparse

from backend.blocks.mcp.block import MCPToolBlock
from backend.blocks.mcp.client import MCPClient, MCPClientError
from backend.blocks.mcp.helpers import (
    auto_lookup_mcp_credential,
    invalidate_mcp_credential,
    mcp_authorization_header,
    normalize_mcp_url,
    parse_mcp_content,
    release_mcp_credential_leases,
    server_host,
)
from backend.copilot.model import ChatSession
from backend.copilot.sdk.file_ref import (
    FILE_REF_PREFIX,
    FileRefExpansionError,
    expand_file_refs_in_args,
)
from backend.copilot.tools.utils import (
    build_missing_credentials_from_field_info,
    sanitize_provider_message,
)
from backend.data.db_accessors import experts_db
from backend.data.model import OAuth2Credentials
from backend.integrations.credential_lease import (
    CredentialLease,
    run_with_credential_lease_guard,
)
from backend.integrations.mcp_catalog import get_mcp_catalog_entry_for_url
from backend.integrations.providers import ProviderName
from backend.util.request import (
    AUTH_STATUS_CODES,
    CREDENTIAL_REJECTED_STATUS_CODES,
    HTTPClientError,
    HTTPServerError,
    validate_url_host,
)

from .base import BaseTool
from .expert_scope import annotate_expert_grants
from .models import (
    CredentialRejection,
    ErrorResponse,
    MCPCatalogSetupInfo,
    MCPToolInfo,
    MCPToolOutputResponse,
    MCPToolsDiscoveredResponse,
    SetupInfo,
    SetupRequirementsResponse,
    ToolResponseBase,
    UserReadiness,
)

logger = logging.getLogger(__name__)

# Discovery-response size caps: keep multi-tool catalogs small enough that a
# 20-tool server doesn't consume a meaningful share of the context window.
# All inputs here are server-controlled, so every dimension is bounded:
# tool count, description length, and per-tool params-summary length.
_TOOL_DESCRIPTION_MAX_CHARS = 300
_ERROR_SCHEMA_MAX_CHARS = 4000
_DISCOVERY_MAX_TOOLS = 100
_PARAMS_SUMMARY_MAX_CHARS = 400


def _service_name(host: str) -> str:
    """Strip the 'mcp.' prefix from an MCP hostname: 'mcp.sentry.dev' → 'sentry.dev'"""
    return host[4:] if host.startswith("mcp.") else host


def _display_name(server_url: str) -> str:
    """The catalog's name for a server ("GitHub"), else its host."""
    entry = get_mcp_catalog_entry_for_url(server_url)
    return entry.display_name if entry else _service_name(server_host(server_url))


def _is_token_only(auth_methods: list[str]) -> bool:
    """True when a server takes a token or password but offers no sign-in."""
    return "oauth" not in auth_methods and bool({"bearer", "basic"} & set(auth_methods))


def _args_contain_file_ref(value: Any) -> bool:
    """True if any nested string in *value* holds an ``@@agptfile:`` token.

    Cheap pre-check so we only pay the ``list_tools`` round-trip (for
    type-aware expansion) when a reference is actually present.
    """
    if isinstance(value, str):
        return FILE_REF_PREFIX in value
    if isinstance(value, dict):
        return any(_args_contain_file_ref(v) for v in value.values())
    if isinstance(value, list):
        return any(_args_contain_file_ref(item) for item in value)
    return False


class RunMCPToolTool(BaseTool):
    """
    Tool for discovering and executing tools on any MCP server.

    Stage 1 — discovery: call with just server_url to get available tools.
    Stage 2 — execution: call with server_url + tool_name + tool_arguments.
    If the server requires OAuth credentials that the user hasn't connected yet,
    a SetupRequirementsResponse is returned so the frontend can render the
    same OAuth login UI as the graph builder.
    """

    @property
    def name(self) -> str:
        return "run_mcp_tool"

    @property
    def description(self) -> str:
        return (
            "Discover and execute MCP server tools. "
            "Call with server_url only to list tools, then with tool_name + tool_arguments to execute. "
            "Reached through run_capability on an MCP server entry."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "server_url": {
                    "type": "string",
                    "description": "MCP server URL (Streamable HTTP endpoint).",
                },
                "tool_name": {
                    "type": "string",
                    "description": "Tool to execute. Omit to discover available tools.",
                },
                "tool_arguments": {
                    "type": "object",
                    "description": "Arguments matching the tool's input schema.",
                },
                "surface_connect_card": {
                    "type": "boolean",
                    "description": (
                        "When true, return only the sign-in card for this "
                        "server (no MCPClient call). Use for 'connect to "
                        "<service>' intent without an action — the card "
                        "indicates connected/not-connected state and offers "
                        "Reconnect."
                    ),
                },
            },
            "required": ["server_url"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        server_url: str = "",
        tool_name: str = "",
        tool_arguments: dict[str, Any] | None = None,
        surface_connect_card: bool = False,
        **kwargs,
    ) -> ToolResponseBase:
        server_url = server_url.strip()
        tool_name = tool_name.strip()
        session_id = session.session_id

        # Session-level dry_run prevents real MCP tool execution.
        # Discovery (no tool_name) is still allowed so the agent can inspect
        # available tools, but actual execution is blocked.
        if session.dry_run and tool_name:
            return MCPToolOutputResponse(
                message=(
                    f"[dry-run] MCP tool '{tool_name}' on "
                    f"{server_host(server_url)} was not executed "
                    "because the session is in dry-run mode."
                ),
                server_url=server_url,
                tool_name=tool_name,
                result=None,
                success=True,
                session_id=session_id,
            ).from_outside()

        if tool_arguments is not None and not isinstance(tool_arguments, dict):
            return ErrorResponse(
                message="tool_arguments must be a JSON object.",
                session_id=session_id,
            ).from_outside()
        resolved_tool_arguments: dict[str, Any] = (
            tool_arguments if isinstance(tool_arguments, dict) else {}
        )

        if not server_url:
            return ErrorResponse(
                message="Please provide a server_url for the MCP server.",
                session_id=session_id,
            ).from_outside()

        _parsed = urlparse(server_url)
        if _parsed.username or _parsed.password:
            return ErrorResponse(
                message=(
                    "Do not include credentials in server_url. "
                    "Use the MCP credential setup flow instead."
                ),
                session_id=session_id,
            ).from_outside()
        if _parsed.query or _parsed.fragment:
            return ErrorResponse(
                message=(
                    "Do not include query parameters or fragments in server_url. "
                    "Use the MCP credential setup flow instead."
                ),
                session_id=session_id,
            ).from_outside()

        if not user_id:
            return ErrorResponse(
                message="Authentication required.",
                session_id=session_id,
            ).from_outside()

        # Validate URL to prevent SSRF — blocks loopback and private IP ranges
        try:
            await validate_url_host(server_url)
        except ValueError as e:
            msg = str(e)
            if "Unable to resolve" in msg or "No IP addresses" in msg:
                user_msg = (
                    f"Hostname not found: {server_host(server_url)}. "
                    "Please check the URL — the domain may not exist."
                )
            else:
                user_msg = f"Blocked server URL: {msg}"
            return ErrorResponse(message=user_msg, session_id=session_id).from_outside()

        # Fast DB lookup — no network call.
        # Normalize for matching because stored credentials use normalized URLs.
        mcp_leases: list[CredentialLease] = []
        normalized_url = normalize_mcp_url(server_url)
        # Narrow before ranking, not after: an ungranted manual token outranks a
        # granted OAuth row, so checking the single best match would refuse an
        # expert that does have usable access to this server.
        allowed_ids: set[str] | None = None
        if session.expert_id is not None:
            allowed_ids = set(
                await experts_db().expert_allowed_credential_ids(
                    user_id, session.expert_id
                )
            )
        creds = await auto_lookup_mcp_credential(
            user_id, normalized_url, mcp_leases, allowed_ids=allowed_ids
        )
        if creds is None and allowed_ids is not None:
            ungranted = await auto_lookup_mcp_credential(user_id, normalized_url)
            if ungranted is not None:
                # The card rather than a bare error: the expert can ask for the
                # credential from it, which is what this PR adds.
                return await self._build_setup_requirements(
                    server_url,
                    session_id,
                    user_id=user_id,
                    expert_id=session.expert_id,
                    message=(
                        f"The account's credential for {server_host(server_url)} "
                        f"(credential_id={ungranted.id}) is not granted to this "
                        "expert. Ask the user to grant it from the card, on the "
                        "expert's Integrations page, or from personal AutoPilot with "
                        "tool:grant_expert_credential."
                    ),
                )
        client = (
            MCPClient(server_url, authorization=mcp_authorization_header(creds))
            if creds is not None
            else None
        )

        # "Just connect" intent: return only the setup card so the user
        # gets a visible Connect/Reconnect affordance even when there's
        # nothing else to render (previously: discovery succeeded
        # silently and nothing rendered, so the model's "click Connect"
        # promise mismatched the empty UI).
        #
        # When stored creds exist we still need to know whether they're
        # *valid* before promising the user "Connected" — a stale row
        # left over from a server-side revocation would mislead the UI
        # into showing the Reconnect pill, then 401 on the next real
        # tool call (see the John bug this PR also fixes).  Cheapest
        # verification is ``MCPClient.initialize`` (one round-trip, no
        # tool listing); on 401 we treat the cred as stale, drop the
        # dead row, and surface the not-connected card so the user
        # re-auths in one step.  A 403 leaves the sign-in valid (see the
        # tool-call path below), so the card stays connected and says
        # the server refused access.  Other HTTP errors (timeouts, 5xx) are
        # treated as "unknown, optimistically connected" — the next
        # real tool call will self-correct via the same invalidate path.
        if surface_connect_card:
            connected = creds is not None
            rejection: CredentialRejection | None = None
            refused_message: str | None = None
            refused_detail: str | None = None
            if client is not None and creds is not None:
                probe_client = client
                try:
                    try:
                        await run_with_credential_lease_guard(
                            probe_client.initialize(),
                            mcp_leases,
                        )
                    except HTTPClientError as probe_err:
                        if probe_err.status_code in CREDENTIAL_REJECTED_STATUS_CODES:
                            connected = False
                            rejection = _rejection(creds, probe_err)
                            await release_mcp_credential_leases(mcp_leases)
                            await invalidate_mcp_credential(user_id, creds.id)
                        elif probe_err.status_code in AUTH_STATUS_CODES:
                            refused_detail = sanitize_provider_message(
                                str(probe_err), max_chars=400
                            )
                            refused_message = _refused_access_message(
                                server_url, probe_err.status_code, refused_detail
                            )
                        # Other HTTP statuses (5xx, redirects, etc.) →
                        # leave the cred in place and report
                        # "optimistically connected" — the user can
                        # still try; the real tool call will surface
                        # the actual error if it persists.
                    except Exception:
                        # Any non-HTTP failure (asyncio.TimeoutError,
                        # network errors, MCPClientError, etc.) — also
                        # treat as "unknown, optimistically connected".
                        # Important: we MUST NOT let a transient server
                        # outage delete the user's still-valid cred.
                        # Catching ``Exception`` broadly here keeps the
                        # surface_connect_card fast-path resilient
                        # instead of propagating an uncaught exception
                        # out of ``_execute``.
                        logger.debug(
                            "MCP probe for surface_connect_card failed for %s — "
                            "reporting optimistically connected",
                            server_host(server_url),
                            exc_info=True,
                        )
                finally:
                    # Terminate the probe session on the MCP server.
                    # Without DELETE, every surface_connect_card call
                    # leaks a session row server-side; under load this
                    # accumulates (sentry MEDIUM bug-prediction).
                    # ``close`` is best-effort and swallows its own
                    # errors.
                    await probe_client.close()
                    await release_mcp_credential_leases(mcp_leases)
            response = await self._build_setup_requirements(
                server_url,
                session_id,
                connected=connected,
                rejection=rejection,
                user_id=user_id,
                expert_id=session.expert_id,
                message=refused_message,
            )
            # The quoted refusal is the server's text, so the read screen
            # judges it like any other outside content.
            return response.from_outside(refused_detail) if refused_detail else response

        if client is None:
            client = MCPClient(server_url)

        async def initialize_and_run_tool():
            await client.initialize()
            if not tool_name:
                # Stage 1: Discover available tools
                return await self._discover_tools(client, server_url, session_id)

            # Stage 2: Execute the selected tool
            return await self._execute_tool(
                client,
                server_url,
                tool_name,
                resolved_tool_arguments,
                session_id,
                user_id,
                session,
            )

        try:
            return await run_with_credential_lease_guard(
                initialize_and_run_tool(),
                mcp_leases,
            )

        except (HTTPClientError, HTTPServerError) as e:
            # 5xx is reported by status with the server's sanitized text; auth
            # statuses are 4xx only, so a 5xx falls through to that report.
            detail = sanitize_provider_message(str(e), max_chars=300)
            if isinstance(e, HTTPClientError) and e.status_code in AUTH_STATUS_CODES:
                credential_rejected = e.status_code in CREDENTIAL_REJECTED_STATUS_CODES
                # Fire the setup card whether or not a credential row exists.
                rejected = (
                    _rejection(creds, e)
                    if creds is not None and credential_rejected
                    else None
                )
                if creds is not None and credential_rejected:
                    await release_mcp_credential_leases(mcp_leases)
                    await invalidate_mcp_credential(user_id, creds.id)
                # A 403 over a credential we deliberately kept means "this
                # token is fine, it just may not call *this* tool". Rendering
                # a bare Connect button there invites the user to re-paste the
                # same working token: ``/token``'s probe 403s too, which is
                # not a rejection, so it stores, returns 2xx and greens the
                # pill — and the next call 403s again. Reporting it as
                # connected breaks that loop.
                kept_credential = creds is not None and not credential_rejected
                if kept_credential and tool_name:
                    # ...but on a *named tool call* the connected card reads as
                    # success and says nothing about the refusal, so the caller
                    # retries the same tool forever. Report the refusal.
                    return ErrorResponse(
                        message=(
                            f"{_display_name(server_url)} refused '{tool_name}' with HTTP "
                            f"{e.status_code}. The sign-in is still valid, so this is "
                            "a permission or scope limit on that tool, not a missing "
                            "credential. Call run_capability without a tool to list "
                            "what this server actually exposes, or tell the user which "
                            "permission the account is missing."
                        ),
                        session_id=session_id,
                        error=f"HTTP {e.status_code}: {detail}",
                    ).from_outside(detail)
                return await self._build_setup_requirements(
                    server_url,
                    session_id,
                    connected=kept_credential,
                    rejection=rejected,
                    user_id=user_id,
                    expert_id=session.expert_id,
                )
            host = server_host(server_url)
            logger.warning("MCP HTTP error for %s: status=%s", host, e.status_code)
            return ErrorResponse(
                message=(f"MCP request to {host} failed with HTTP {e.status_code}."),
                session_id=session_id,
                error=f"HTTP {e.status_code}: {detail}",
            ).from_outside(detail)

        except MCPClientError as e:
            detail = sanitize_provider_message(str(e), max_chars=300)
            logger.warning(
                "MCP client error for %s: %s", server_host(server_url), detail
            )
            return ErrorResponse(
                message=detail,
                session_id=session_id,
            ).from_outside(detail)

        except Exception:
            logger.error(
                "Unexpected error calling MCP server %s",
                server_host(server_url),
                exc_info=True,
            )
            return ErrorResponse(
                message="An unexpected error occurred connecting to the MCP server. Please try again.",
                session_id=session_id,
            ).from_outside()
        finally:
            # Release any legacy session; a no-op on stateless servers.
            await client.close()
            await release_mcp_credential_leases(mcp_leases)

    async def _discover_tools(
        self,
        client: MCPClient,
        server_url: str,
        session_id: str,
    ) -> MCPToolsDiscoveredResponse:
        """List available tools from an already-initialized MCPClient.

        Called when run_capability targets an MCP server with no tool (no
        tool_name). Returns MCPToolsDiscoveredResponse so the agent can
        inspect tool schemas and choose one to execute in a follow-up call.
        """
        tools = await client.list_tools()
        # Full input schemas are deliberately omitted: a server like Notion
        # exposes 20 tools whose schemas total ~67KB (~17K tokens) — enough
        # to trigger context compaction on its own. The compact per-tool
        # param summary covers tool selection; the full schema of a single
        # tool is delivered on demand via the execution error path.
        # Tool count and params-summary length are bounded too — both are
        # server-controlled and would otherwise be unbounded context cost.
        dropped_tools = max(0, len(tools) - _DISCOVERY_MAX_TOOLS)
        tool_infos = [
            MCPToolInfo(
                name=t.name,
                description=(t.description or "")[:_TOOL_DESCRIPTION_MAX_CHARS],
                params=_summarize_params(t.input_schema),
            )
            for t in tools[:_DISCOVERY_MAX_TOOLS]
        ]
        host = server_host(server_url)
        truncation_note = (
            f" NOTE: {dropped_tools} additional tool(s) were omitted from "
            "this listing to bound context size."
            if dropped_tools
            else ""
        )
        return MCPToolsDiscoveredResponse(
            message=(
                f"Discovered {len(tool_infos)} tool(s) on {host}."
                f"{truncation_note} Full input "
                "schemas are omitted to save context — `params` lists each "
                "tool's argument names with required ones marked `*`. Call "
                "run_capability again with input {tool, arguments} to "
                "execute one; if the arguments are wrong, the error response "
                "includes a schema hint for that tool. Do NOT re-run "
                "discovery after an argument error."
            ),
            server_url=server_url,
            tools=tool_infos,
            session_id=session_id,
        ).from_outside(tool_infos)

    async def _execute_tool(
        self,
        client: MCPClient,
        server_url: str,
        tool_name: str,
        tool_arguments: dict[str, Any],
        session_id: str,
        user_id: str | None,
        session: ChatSession,
    ) -> MCPToolOutputResponse | ErrorResponse:
        """Execute a specific tool on an already-initialized MCPClient.

        Before dispatch, any ``@@agptfile:`` references in *tool_arguments* are
        expanded inline so the external server receives the real file contents
        rather than the literal token. The opaque ``tool_arguments`` object is
        skipped by the SDK-level wrapper expansion (it has no declared
        properties), so it must be expanded here using the tool's own schema —
        mirroring how RunBlockTool expands block inputs.

        Parses the result into a plain Python value with ``parse_mcp_content``:
        text items (as JSON when possible), image and resource items, and the
        structured result when the tool sends no text.
        """
        input_schema: dict[str, Any] | None = None
        if _args_contain_file_ref(tool_arguments):
            input_schema = await self._lookup_tool_schema(client, tool_name)
            try:
                tool_arguments = await expand_file_refs_in_args(
                    tool_arguments, user_id, session, input_schema=input_schema
                )
            except FileRefExpansionError as exc:
                return ErrorResponse(
                    message=(
                        f"Failed to resolve file reference: {exc}. "
                        "Ensure the file exists before referencing it."
                    ),
                    session_id=session_id,
                ).from_outside()

        result = await client.call_tool(
            tool_name, tool_arguments, input_schema=input_schema
        )

        if result.is_error:
            error_text = " ".join(
                item.get("text", "")
                for item in result.content
                if item.get("type") == "text"
            )
            hint, listed = await self._build_error_hint(client, tool_name)
            return ErrorResponse(
                message=(
                    f"MCP tool '{tool_name}' returned an error: "
                    f"{error_text or 'Unknown error'}{hint}"
                ),
                session_id=session_id,
            ).from_outside(error_text, listed)

        result_value = parse_mcp_content(result.content, result.structured_content)

        return MCPToolOutputResponse(
            message=f"MCP tool '{tool_name}' executed successfully.",
            server_url=server_url,
            tool_name=tool_name,
            result=result_value,
            success=True,
            session_id=session_id,
        ).from_outside(result_value)

    async def _build_error_hint(
        self, client: MCPClient, tool_name: str
    ) -> tuple[str, str]:
        """Self-correction hint appended to tool-error responses, and the part
        of it the server wrote.

        Discovery omits full input schemas (context cost), so this is where
        the model gets the one schema it actually needs: the failed tool's.
        For a misspelled tool name, list the available names instead. Both
        beat the model's fallback of re-running discovery, which re-injects
        the entire multi-tool catalog into context.
        """
        try:
            tools = await client.list_tools()
            match = next((t for t in tools if t.name == tool_name), None)
            if match is not None:
                schema_json = _bounded_schema_hint(match.input_schema)
                return f" Input schema for '{tool_name}': {schema_json}", schema_json
            names = ", ".join(t.name for t in tools[:40])
            return (
                f" No tool named '{tool_name}' exists on this server. "
                f"Available tools: {names}"
            ), names
        except Exception:
            # Best-effort — a failed hint lookup must not mask the original
            # tool error.
            return "", ""

    async def _lookup_tool_schema(
        self,
        client: MCPClient,
        tool_name: str,
    ) -> dict[str, Any] | None:
        """Return the named tool's input schema for type-aware ref expansion.

        Returns ``None`` if the tool can't be found or listing fails —
        expansion still proceeds, just without schema-driven type coercion
        (e.g. keeping a string field as raw text instead of parsing JSON).
        """
        try:
            tools = await client.list_tools()
        except Exception as exc:
            # Schema lookup is best-effort — any failure (HTTP 4xx/5xx,
            # timeouts, connection errors, protocol errors) degrades to
            # schema-less expansion rather than failing the tool call.
            logger.debug(
                "Could not list tools on %s for schema lookup: %s",
                server_host(client.server_url),
                exc,
            )
            return None
        return next(
            (t.input_schema for t in tools if t.name == tool_name),
            None,
        )

    async def _build_setup_requirements(
        self,
        server_url: str,
        session_id: str,
        connected: bool = False,
        rejection: CredentialRejection | None = None,
        *,
        user_id: str | None = None,
        expert_id: str | None = None,
        message: str | None = None,
    ) -> SetupRequirementsResponse | ErrorResponse:
        """Build a SetupRequirementsResponse for an MCP server credential.

        ``connected=True`` flips the response into the "already signed in"
        shape — frontend renders "Connected to <service> — Reconnect"
        instead of the bare Connect button.  Used by the
        ``surface_connect_card`` path so the user always gets visible
        feedback even when stored creds are still valid.

        In an expert session the missing credential carries ``expert_grant``
        so the card can grant an existing account credential to the expert or
        grant a freshly connected one, the same as every other connect card.
        """
        mcp_block = MCPToolBlock()
        credentials_fields_info = mcp_block.input_schema.get_credentials_fields_info()

        # Apply the server_url discriminator value so the frontend's CredentialsGroupedView
        # can match the credential to the correct OAuth provider/server.
        for field_info in credentials_fields_info.values():
            if field_info.discriminator == "server_url":
                field_info.discriminator_values.add(normalize_mcp_url(server_url))

        missing_creds_dict = build_missing_credentials_from_field_info(
            credentials_fields_info, matched_keys=set()
        )

        if not missing_creds_dict:
            logger.error(
                "No credential requirements found for MCP server %s — "
                "MCPToolBlock may not have credentials configured",
                server_host(server_url),
            )
            return ErrorResponse(
                message=(
                    f"Unable to connect to {_display_name(server_url)} "
                    "— no credentials configured."
                ),
                session_id=session_id,
            ).from_outside()

        if user_id is not None and not connected:
            missing_creds_dict = await annotate_expert_grants(
                user_id, expert_id, missing_creds_dict
            )
        missing_creds_list = list(missing_creds_dict.values())

        catalog_entry = get_mcp_catalog_entry_for_url(server_url)
        catalog = (
            MCPCatalogSetupInfo(
                auth_methods=list(catalog_entry.mcp_server.auth_methods),
                icon_id=catalog_entry.mcp_server.icon_id,
                setup_instructions=catalog_entry.mcp_server.setup_instructions,
            )
            if catalog_entry
            else None
        )
        service = _display_name(server_url)
        # A server that takes only a token has no sign-in page to send the
        # user to. One that needs no credential at all is not one of them.
        token_only = catalog is not None and _is_token_only(catalog.auth_methods)
        if message is None:
            if rejection:
                status = (
                    f" (HTTP {rejection.status_code})" if rejection.status_code else ""
                )
                # The provider usually says why, and it is often something no
                # amount of signing in again will fix — Brevo answers "API Key
                # is not enabled" for a key created without the MCP option, and
                # names its IP allow-list for a call from an unrecognised
                # address. Dropping that left the card telling the user to retry
                # the one thing that cannot work.
                reason = (rejection.detail or "").strip()
                message = (
                    f"{service} rejected the saved credential{status}."
                    + (f" {reason[:400]}" if reason else "")
                    + (
                        " Add a new token if this one is simply stale; "
                        if token_only
                        else " Sign in again if the credential is simply stale; "
                    )
                    + "otherwise fix what the service reported first."
                )
            elif connected:
                message = (
                    f"You're connected to {service}. Use Reconnect to swap accounts."
                )
            elif token_only:
                message = f"To continue, add your {service} access token."
            else:
                message = f"To continue, sign in to {service} and approve access."
        return SetupRequirementsResponse(
            message=message,
            session_id=session_id,
            setup_info=SetupInfo(
                agent_id=server_url,
                agent_name=service,
                user_readiness=UserReadiness(
                    has_all_credentials=connected,
                    missing_credentials={} if connected else missing_creds_dict,
                    ready_to_run=connected,
                ),
                requirements={
                    # Keep `requirements.credentials` in sync with
                    # `user_readiness.missing_credentials` — when connected,
                    # neither field should advertise a credential need.
                    "credentials": [] if connected else missing_creds_list,
                    "inputs": [],
                    "execution_modes": ["immediate"],
                },
            ),
            graph_id=None,
            graph_version=None,
            rejection=rejection,
            mcp_catalog=catalog,
        ).from_outside(rejection.detail if rejection else None)


def _rejection(creds: OAuth2Credentials, error: HTTPClientError) -> CredentialRejection:
    return CredentialRejection(
        provider=ProviderName.MCP.value,
        # Providers put the fix at the end of the sentence — Brevo's 401 names
        # its IP allow-list page, and the default 200-character cap truncated
        # that link away, leaving the user the complaint without the remedy.
        detail=sanitize_provider_message(str(error), max_chars=400),
        status_code=error.status_code,
        credential_id=creds.id,
        credential_title=creds.title,
    )


def _refused_access_message(server_url: str, status_code: int, detail: str) -> str:
    """Connect-card message for a 403 over a credential that was kept.

    The status alone does not say why: an account permission and a server or
    WAF blocking the request look the same, so only the server's own words
    (*detail*, already sanitized) name a cause.
    """
    return (
        f"You're signed in to {_display_name(server_url)}, but it "
        f'refused access (HTTP {status_code}). It said: "{detail}". '
        "The status alone doesn't say why (the account's permissions or the "
        "server blocking the request), so don't name a cause the response "
        "doesn't state. Signing in again with the same credential gets the "
        "same answer."
    )


def _summarize_params(schema: dict | None) -> str | None:
    """Compact one-line argument summary for a tool's input schema.

    Returns ``"query*, limit, filter"`` style output — top-level property
    names with required ones marked ``*`` — or ``None`` when the schema has
    no usable properties. Nested structure is intentionally dropped; the
    full schema is available via the execution error path.
    """
    if not isinstance(schema, dict):
        return None
    properties = schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        return None
    required = schema.get("required")
    required_names = set(required) if isinstance(required, list) else set()
    summary = ", ".join(
        f"{name}*" if name in required_names else name for name in properties
    )
    if len(summary) > _PARAMS_SUMMARY_MAX_CHARS:
        summary = summary[:_PARAMS_SUMMARY_MAX_CHARS] + "…"
    return summary


def _bounded_schema_hint(schema: dict | None) -> str:
    """Serialize *schema* for an error hint, bounded to a parseable size.

    Small schemas pass through verbatim. Oversized ones are reduced
    structurally — top-level properties keep only their ``type`` and a
    shortened ``description``, plus the ``required`` list and a
    ``$truncated`` marker — so the hint stays valid JSON instead of a
    sliced string.
    """
    full = json.dumps(schema)
    if len(full) <= _ERROR_SCHEMA_MAX_CHARS:
        return full
    if not isinstance(schema, dict):
        return full[:_ERROR_SCHEMA_MAX_CHARS]

    properties = schema.get("properties")
    reduced_props: dict[str, Any] = {}
    if isinstance(properties, dict):
        for name, prop in properties.items():
            entry: dict[str, Any] = {}
            if isinstance(prop, dict):
                if "type" in prop:
                    entry["type"] = prop["type"]
                if isinstance(prop.get("description"), str):
                    entry["description"] = prop["description"][:120]
            reduced_props[name] = entry
    reduced = {
        "type": schema.get("type", "object"),
        "properties": reduced_props,
        "required": schema.get("required", []),
        "$truncated": "nested structure omitted to bound context size",
    }
    return json.dumps(reduced)

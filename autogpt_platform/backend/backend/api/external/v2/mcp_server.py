"""
V2 External API - MCP Server Endpoint

Exposes the platform's Copilot tools as an MCP (Model Context Protocol) server,
allowing external MCP clients (Claude Desktop, Cursor, etc.) to interact with
agents, runs, library, and other platform features programmatically.

Uses Streamable HTTP transport with stateless sessions, authenticated via the
same API key / OAuth bearer token mechanism as the rest of the external API.

Tool visibility is scope-aware: ``tools/list`` only returns tools whose
required permissions are satisfied by the caller's API key / OAuth token.
"""

import logging
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from typing import Any, AsyncIterator, Awaitable, Callable, Optional, Sequence

import anyio
import pydantic
from autogpt_libs.auth.closed_accounts import AccountState, get_account_state
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools.base import Tool as MCPTool
from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase, FuncMetadata
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.auth import ProtectedResourceMetadata
from mcp.types import CallToolResult, TextContent
from prisma.enums import APIKeyPermission
from pydantic import AnyHttpUrl
from starlette import status
from starlette.applications import Starlette
from starlette.types import Receive, Scope, Send

from backend.api.external.middleware import (
    VerifiedCredential,
    owner_is_banned,
    verified_credential,
)
from backend.api.external.v2.body_limit import MAX_BODY_BYTES
from backend.api.external.v2.errors import error_response
from backend.api.external.v2.mcp_analytics import instrument as instrument_analytics
from backend.api.external.v2.mcp_calls import (
    RETRY_KEY,
    check_arguments,
    check_plan,
    check_spend_allowance,
    check_tool_limits,
    input_schema,
    missing_scopes,
    take_server_arguments,
)
from backend.api.external.v2.mcp_idempotency import ToolReply, run_with_retry_key
from backend.api.external.v2.mcp_output_schemas import (
    expected_response_types,
    output_schema,
    parse_structured_content,
)
from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.external.v2.mcp_tenancy import (
    NotInTenant,
    check_ids_in_tenant,
    strip_tenanted_ids,
)
from backend.api.external.v2.mcp_tool_hints import tool_hints
from backend.api.external.v2.tenancy import resolve_credential_tenancy
from backend.api.features.oauth_metadata import oauth_issuer
from backend.copilot.context import set_execution_context, set_turn_unattended
from backend.copilot.model import ChatSession
from backend.copilot.sdk.tool_adapter import _execute_tool_sync
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools.base import BaseTool
from backend.copilot.tools.models import ErrorResponse, answering_external_caller
from backend.data.auth.api_key import validate_api_key
from backend.data.auth.base import APIAuthorizationInfo
from backend.data.auth.oauth import (
    InvalidClientError,
    InvalidTokenError,
    is_access_token,
    validate_access_token,
)
from backend.util.exceptions import NotAuthorizedError
from backend.util.settings import Settings

logger = logging.getLogger(__name__)

META_KEY_REQUIRED_SCOPES = "required_scopes"

# Registry tools deliberately NOT exposed over MCP, with the reason. Every tool
# must either opt in via `BaseTool.allow_external_use` or be listed here;
# mcp_server_test.py fails on anything unclassified so new tools can't slip
# out of the external surface unnoticed.
EXTERNAL_USE_EXCLUSIONS: dict[str, str] = {
    # Copilot-UI or chat-session-only behaviour
    "TodoWrite": "drives the copilot task checklist UI",
    "add_understanding": "copilot's own memory of the user",
    "ask_question": "needs an interactive chat turn to answer",
    "end_interview": "closes the onboarding interview a chat session holds",
    "decompose_goal": "renders a plan card in the copilot UI",
    "enter_agent_building_mode": "switches the chat session's mode",
    "schedule_followup": "schedules a copilot chat follow-up, not an agent",
    "run_sub_session": "copilot sub-agents live inside a chat session",
    "get_sub_session_result": "copilot sub-agents live inside a chat session",
    "browser_navigate": "browser state is bound to the chat session",
    "browser_act": "browser state is bound to the chat session",
    "browser_screenshot": "browser state is bound to the chat session",
    "expert_onboarding": "renders the expert intake card in a chat session",
    "render_ui": "renders visual cards in the copilot UI",
    "request_work_check": "renders a feedback card in a chat session",
    "flag_mistake": "Otto's report on its own mistake in a chat session",
    "consult_teammate": "teammate checks run inside a chat session",
    "find_session": "lists the caller's live chat sessions",
    "message_session": "messages another live chat session",
    # Expert team flows: preview in one turn, confirm in the next; MCP calls
    # get a fresh session each time, and no expert API-key permission exists
    "hire_expert": "two-step confirm needs chat-session state",
    "raise_expert": "two-step confirm needs chat-session state",
    "update_expert": "two-step confirm needs chat-session state",
    "confirm_expert_change": "two-step confirm needs chat-session state",
    "update_expert_soul": "two-step confirm needs chat-session state",
    "confirm_expert_soul_update": "two-step confirm needs chat-session state",
    "handoff_to_expert": "hands off between experts within a chat session",
    "delegate_to_expert": "no API-key permission for expert teams yet",
    "list_team": "no API-key permission for expert teams yet",
    "list_expert_chats": "no API-key permission for expert teams yet",
    "read_expert_chat": "no API-key permission for expert teams yet",
    "install_expert_workflow": "no API-key permission for expert teams yet",
    "remove_expert_workflow": "no API-key permission for expert teams yet",
    "list_expert_workflows": "no API-key permission for expert teams yet",
    "list_expert_credentials": "no API-key permission for expert teams yet",
    "grant_expert_credential": "no API-key permission for expert teams yet",
    "revoke_expert_credential": "no API-key permission for expert teams yet",
    "request_credential_grant": "no API-key permission for expert teams yet",
    "list_routines": "no API-key permission for expert teams yet",
    "schedule_routine": "no API-key permission for expert teams yet",
    "read_last_result": "only in a run of a team expert's routine",
    # Copilot-internal knowledge stores (feature-flagged / prompt-facing)
    "memory_store": "copilot Graphiti memory",
    "memory_search": "copilot Graphiti memory",
    "memory_forget_search": "copilot Graphiti memory",
    "memory_forget_confirm": "copilot Graphiti memory",
    "store_skill": "copilot skill registry feeds copilot prompts",
    "read_skill": "copilot skill registry feeds copilot prompts",
    "list_skills": "copilot skill registry feeds copilot prompts",
    "delete_skill": "copilot skill registry feeds copilot prompts",
    # Capabilities the v2 REST API also leaves out, by decision
    "find_capability": "discovery for run_capability, which is not exposed",
    "describe_capability": "discovery for run_capability, which is not exposed",
    "run_capability": "runs blocks, MCP servers and any deferred tool by id, "
    "past each tool's own permission",
    "resume_capability": "resumes a run_capability review",
    "connect_integration": "OAuth flows are web-UI only in v2",
    "post_to_chat_platform": "posts as the platform bot; no permission model yet",
    "edit_chat_platform_message": "posts as the platform bot; no permission model yet",
    "list_chat_platform_channels": "posts as the platform bot; no permission model yet",
    "create_feature_request": "writes to the platform's own Linear workspace, on "
    "the platform's key",
    # Not needed by an outside client, or unsafe to serve one
    "search_feature_requests": "lists the titles of feature requests other "
    "users filed",
    "web_search": "a client has its own; ours bills the platform's OpenRouter "
    "account and the caller's usage allowance",
    "web_fetch": "a client has its own; ours fetches any URL from platform "
    "infrastructure",
    "fix_agent_graph": "create_agent, edit_agent and customize_agent run the "
    "same fixer before they save",
    # Security
    "bash_exec": "sandboxed shell on platform infrastructure",
    "start_desktop": "sandboxed desktop on platform infrastructure",
    "desktop_browser": "drives the sandboxed desktop's browser",
}

# Tools exposed without any permission, with the reason. A tool that spends
# platform money or acts through a platform-owned account must name a permission
# in its `allow_external_use` instead; mcp_server_test.py fails on any other tool
# that opts in with an empty permission list.
UNSCOPED_EXTERNAL_TOOLS: dict[str, str] = {
    "get_doc_page": "serves a published documentation page",
    "search_docs": "searches published documentation",
    "get_agent_building_guide": "returns static guidance text",
    "validate_agent_graph": "pure check over JSON the caller supplied",
    "find_agent": "public marketplace listings, as v2's own /marketplace serves",
}


# ---------------------------------------------------------------------------
# Server factory
# ---------------------------------------------------------------------------


# Where the v2 app mounts the MCP app, and the path that ends up on, counting
# from the origin: v2 is mounted at /api/v2.
MCP_PATH = "/mcp"
MCP_RESOURCE_PATH = f"/api/v2{MCP_PATH}"

# RFC 9728 §3.1: the well-known segment is inserted between host and resource
# path, so this is the URL a client derives — and it is on the origin root.
WELL_KNOWN_PROTECTED_RESOURCE_PATH = (
    f"/.well-known/oauth-protected-resource{MCP_RESOURCE_PATH}"
)

# What a client adds to its model's context on connecting, in every chat, so it
# stays short and points to the building guide rather than holding it.
# mcp_server_test.py fails on a tool named here that the server doesn't expose.
SERVER_INSTRUCTIONS = (
    "AutoGPT runs the user's workflows: graphs of blocks that call models, "
    "services and each other. Find the user's own workflows with "
    "find_library_agent, and public ones with find_agent. To build one, read "
    "get_agent_building_guide first, check the JSON with validate_agent_graph, "
    "save it with create_agent (edit_agent saves a new version), start it with "
    "run_agent, and read its results with view_agent_output, calling again "
    "while the run is still going. Every tool needs the user to have an active "
    "AutoGPT plan. Runs can cost the user's AutoGPT credits, "
    "and on a zero balance run_agent refuses to start one now; scheduling one "
    "still works. Files saved with write_workspace_file go to the user's "
    "AutoGPT workspace. Some tools need permissions your sign-in or key may "
    "not grant, so you may not see every tool named here."
)


def create_mcp_server() -> MCPServer:
    """Create the MCP server with all eligible Copilot tools registered.

    It answers both protocol eras: a 2026-07-28 client's `server/discover`
    and an older client's `initialize` handshake.
    """
    tools = []
    for tool in TOOL_REGISTRY.values():
        allowed, required_perms = tool.allow_external_use
        if not allowed or required_perms is None:
            reason = EXTERNAL_USE_EXCLUSIONS.get(tool.name, "unclassified")
            logger.debug(f"Skipping MCP tool {tool.name}: {reason}")
            continue
        tools.append(_mcp_tool(tool, required_perms))

    logger.info(
        f"MCP server created with {len(tools)} tools: {[t.name for t in tools]}"
    )
    return _ScopeAwareMCP(
        name="autogpt-platform",
        instructions=SERVER_INSTRUCTIONS,
        token_verifier=ExternalAPITokenVerifier(),
        auth=AuthSettings(
            issuer_url=oauth_issuer(),
            # On the MCP server's own host the 401 names that host's URL
            # instead; see `mcp_host.py`.
            resource_server_url=AnyHttpUrl(mcp_resource_url()),
            # The platform's own authorization server issues tokens for the
            # whole platform, with no RFC 8707 resource in them, and API keys
            # have none either; `ExternalAPITokenVerifier` checks every token
            # against the platform's own records instead.
            validate_token_resource=False,
        ),
        tools=tools,
        # Nothing here publishes list or resource changes, and the default bus
        # is one process's: a `subscriptions/listen` stream on one pod would
        # never hear another's. Off, so no client holds a stream open for it.
        subscriptions=False,
    )


def streamable_http_app(server: MCPServer) -> Starlette:
    """The server's Streamable HTTP app, mounted at `MCP_PATH`.

    Stateless: each request is served on its own, so any pod can answer it.
    """
    return server.streamable_http_app(
        stateless_http=True,
        streamable_http_path="/",
        # The v2 app already holds an MCP call to this; the SDK's own default,
        # 4 MiB, is lower and would refuse calls the v2 limit allows.
        max_request_body_size=MAX_BODY_BYTES,
        # The SDK's default only admits localhost Host headers: DNS-rebinding
        # protection for an unauthenticated server on a developer's machine.
        # This one answers on the platform's public hosts and needs a bearer
        # credential on every request, which a rebinding page cannot supply.
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        ),
    )


def create_mcp_app(stack: AsyncExitStack) -> Starlette:
    """Create the Starlette ASGI app for the MCP server, sending its usage to
    PostHog when analytics is on; the analytics client closes with `stack`.

    Instrumented before the app is built: the SDK wraps the app factory to
    follow a client across stateless requests. Analytics that fail to start
    leave a server without them, rather than an endpoint answering 503.
    """
    server = create_mcp_server()
    try:
        analytics = instrument_analytics(server, current_user=_request_user_id)
    except Exception:
        logger.exception("MCP analytics failed to start; serving without them")
        server, analytics = create_mcp_server(), None
    if analytics:
        stack.push_async_callback(analytics.close)
    return streamable_http_app(server)


def protected_resource_metadata(
    resource: str | None = None,
) -> ProtectedResourceMetadata:
    """RFC 9728 metadata for the MCP server at `resource`, by default its URL
    on the platform's host, to be served at the ORIGIN root.

    The SDK registers this document inside the `/mcp` sub-app, so it lands at
    `/api/v2/mcp/.well-known/oauth-protected-resource/api/v2/mcp`
    while a client — following the `resource_metadata` the SDK itself puts in
    `WWW-Authenticate` — asks the origin root for it and gets a 404. The root
    app serves this instead; see `WELL_KNOWN_PROTECTED_RESOURCE_PATH`.
    """
    return ProtectedResourceMetadata(
        resource=AnyHttpUrl(resource or mcp_resource_url()),
        authorization_servers=[oauth_issuer()],
        # MCP clients request these; without them a client asks for no scope.
        scopes_supported=mcp_scopes(),
        resource_name="AutoGPT Platform MCP Server",
    )


def mcp_resource_url() -> str:
    """The MCP server's URL on the platform's own host."""
    return f"{_platform_base_url()}{MCP_RESOURCE_PATH}"


def _platform_base_url() -> str:
    return Settings().config.platform_base_url or "https://platform.agpt.co"


class MCPMount:
    """The `/mcp` mount: serves the MCP app the host app's lifespan runs.

    Starlette never runs a mounted app's lifespan, and the MCP app's is what
    starts the session manager every request goes through; mounted directly, every
    request was a 500 ("Task group is not initialized"). The host app enters
    `running()` from its own lifespan instead. Each entry builds a new server,
    because a session manager can only be run once.
    """

    def __init__(self) -> None:
        self._app: Starlette | None = None

    @asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        """Serve the MCP app while the host runs; a failed start serves 503.

        The REST API must not go down with its MCP endpoint, so a server that
        fails to build or start is logged and the mount keeps answering 503.
        """
        async with AsyncExitStack() as stack:
            try:
                app = create_mcp_app(stack)
                await stack.enter_async_context(app.router.lifespan_context(app))
            except Exception:
                logger.exception("The MCP server failed to start; /mcp answers 503")
                yield
                return
            self._app = app
            try:
                yield
            finally:
                self._app = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self._app is None:
            response = error_response(
                status.HTTP_503_SERVICE_UNAVAILABLE, "The MCP server is not running"
            )
            await response(scope, receive, send)
            return
        if _ambiguous_credentials(scope):
            response = error_response(
                status.HTTP_400_BAD_REQUEST,
                "Send one credential, as a single `Authorization: Bearer` header",
            )
            await response(scope, receive, send)
            return
        # The v2 rate limiter in front of this mount has verified the
        # credential already; the MCP SDK verifies it again by token alone.
        verified = _request_credential.set(verified_credential(scope))
        try:
            await self._app(scope, receive, send)
        finally:
            _request_credential.reset(verified)


def _ambiguous_credentials(scope: Scope) -> bool:
    """Whether the request names more than one credential.

    The MCP SDK authenticates the first Authorization header, while the v2 rate
    limiter reads X-API-Key first; with both, or two Authorization headers,
    the limit would be charged to one credential and the call made as another.
    """
    names = [name.lower() for name, _ in scope.get("headers", [])]
    authorizations = names.count(b"authorization")
    return authorizations > 1 or (authorizations == 1 and b"x-api-key" in names)


mcp_mount = MCPMount()

# What the v2 middleware verified this request's credential as, so the MCP
# token verifier doesn't verify (and for an API key, hash) the same token again.
_request_credential: ContextVar[Optional[VerifiedCredential]] = ContextVar(
    "mcp_request_credential", default=None
)


def _request_user_id() -> str | None:
    """The platform user whose credential the running request carries."""
    verified = _request_credential.get()
    return verified.auth.user_id if verified is not None and verified.auth else None


# ---------------------------------------------------------------------------
# Scope-aware MCPServer subclass
# ---------------------------------------------------------------------------


class _ScopeAwareMCP(MCPServer):
    """MCPServer subclass that filters ``tools/list`` by the caller's scopes."""

    async def list_tools(self) -> list:
        all_tools = await super().list_tools()
        access_token = get_access_token()
        if not access_token:
            return []
        caller_scopes = set(access_token.scopes)
        return [
            t
            for t in all_tools
            if caller_scopes.issuperset(
                (t.meta or {}).get(META_KEY_REQUIRED_SCOPES, [])
            )
        ]


# ---------------------------------------------------------------------------
# Token verification — reuses existing external API auth infrastructure
# ---------------------------------------------------------------------------


class TenantedAccessToken(AccessToken):
    """An MCP access token carrying the tenant its credentials act in.

    MCP has no per-request dependency chain, so the tenant is resolved here,
    once per token verification, instead of by `v2.tenancy`.
    """

    organization_id: str
    team_id: str | None = None
    # The team the credential is held to (`v2.tenancy.reaches`): None but
    # for a key restricted to a team of a company organization.
    team_id_restriction: str | None = None


class ExternalAPITokenVerifier(TokenVerifier):
    """Validates API keys and OAuth tokens via external API auth."""

    async def verify_token(self, token: str) -> AccessToken | None:
        verified = _request_credential.get()
        if verified is not None and verified.credential == token:
            return await self._tenanted(token, verified.auth) if verified.auth else None

        # Try API key first, unless it is in the OAuth token format
        if not is_access_token(token) and (
            api_key_info := await validate_api_key(token)
        ):
            return await self._tenanted(token, api_key_info)

        # Try OAuth bearer token
        try:
            token_info, _ = await validate_access_token(token)
            return await self._tenanted(token, token_info)
        except (InvalidClientError, InvalidTokenError):
            return None

    async def _tenanted(
        self, token: str, auth: APIAuthorizationInfo
    ) -> TenantedAccessToken | None:
        if await get_account_state(auth.user_id) is AccountState.CLOSED:
            logger.warning(f"Rejecting MCP token for closed account {auth.user_id}")
            return None
        if await owner_is_banned(auth):
            logger.warning(f"Rejecting MCP token for banned user {auth.user_id}")
            return None
        try:
            tenancy = await resolve_credential_tenancy(auth)
        except NotAuthorizedError as e:
            logger.warning(f"Rejecting MCP token for {auth.user_id}: {e}")
            return None
        return TenantedAccessToken(
            token=token,
            client_id=auth.user_id,
            scopes=[s.value for s in auth.scopes],
            organization_id=tenancy.organization_id,
            team_id=tenancy.team_id,
            team_id_restriction=tenancy.team_id_restriction,
        )


# ---------------------------------------------------------------------------
# Tool registration
# ---------------------------------------------------------------------------


def _create_tool_handler(
    tool: BaseTool,
    required_scopes: Sequence[str],
):
    """Create an async MCP tool handler that wraps a BaseTool subclass.

    Before the tool runs, the call is held to the caller's credential: its
    arguments to the advertised schema, its scopes to ``required_scopes`` plus
    whatever the arguments add, the ids it names to the credential's
    organization, its retry key, the caller to an active plan, and a tool that
    spends platform money to the caller's allowance.
    """

    async def handler(ctx: Context, **kwargs: Any) -> CallToolResult:
        # Raised, not returned: a rejection returned as content is reported to
        # the client as a successful call whose text happens to say "denied".
        access_token = get_access_token()
        if not isinstance(access_token, TenantedAccessToken):
            raise ToolError("Authentication required")

        # Held to what the client sent: the analytics SDK drops a `context`
        # argument on its way to any tool that doesn't advertise one, and an
        # argument a tool doesn't advertise is refused, not dropped.
        kwargs = {**_sent_arguments(ctx), **kwargs}
        check_arguments(tool, kwargs)
        # Checked by run_with_retry_key, after the caller's permissions.
        sent_key = take_server_arguments(tool, kwargs).get(RETRY_KEY)
        if missing := missing_scopes(
            tool, required_scopes, kwargs, access_token.scopes
        ):
            raise ToolError(f"Missing required permission(s): {', '.join(missing)}")
        strip_tenanted_ids(tool.name, kwargs)
        try:
            await check_ids_in_tenant(
                tool.name,
                kwargs,
                access_token.client_id,
                access_token.organization_id,
                access_token.team_id_restriction,
            )
        except NotInTenant as e:
            with answering_external_caller(True):
                text = e.reply.model_dump_json(exclude_none=True)
            return CallToolResult(
                content=[TextContent(type="text", text=text)], is_error=True
            )

        reply = await run_with_retry_key(
            tool.name,
            kwargs,
            sent_key,
            access_token,
            lambda: _run_tool(tool, kwargs, access_token),
        )
        # A refusal or failure must reach the client as one, not as a result.
        # Returned, not raised: the SDK prefixes a raised error's text, and the
        # docs promise the tool's own JSON object.
        if reply.is_error:
            return CallToolResult(
                content=[TextContent(type="text", text=reply.text)], is_error=True
            )
        return _success_result(
            reply,
            tool_name=tool.name,
            expected_types=expected_response_types(tool.name),
        )

    return handler


def _success_result(
    reply: ToolReply,
    *,
    tool_name: str,
    expected_types: frozenset[str] | None,
) -> CallToolResult:
    """Build a non-error CallToolResult carrying both text JSON and structuredContent."""
    if (structured := parse_structured_content(reply.text)) is not None:
        if expected_types is not None and structured.get("type") not in expected_types:
            logger.warning(
                "MCP tool %s returned response type %r outside declared outputSchema %s",
                tool_name,
                structured.get("type"),
                sorted(expected_types),
            )
        return CallToolResult(
            content=[TextContent(type="text", text=reply.text)],
            structured_content=structured,
        )
    if expected_types is not None:
        logger.warning(
            "MCP tool %s returned non-JSON output despite outputSchema", tool_name
        )
        error_text = ErrorResponse(
            message=f"{tool_name} returned an oversized or unreadable response."
        ).model_dump_json(exclude_none=True)
        return CallToolResult(
            content=[TextContent(type="text", text=error_text)], is_error=True
        )
    return CallToolResult(content=[TextContent(type="text", text=reply.text)])


def _sent_arguments(ctx: Context) -> dict[str, Any]:
    """The call's arguments as the client sent them, before any wrapper
    between the request and the tool dropped one; none outside a request,
    as when the tool is called directly."""
    # Every request has negotiated its protocol version; outside one, the
    # context has none.
    if ctx.protocol_version is None:
        return {}
    params = ctx.request_context.params
    return dict((params or {}).get("arguments") or {})


async def _run_tool(
    tool: BaseTool, kwargs: dict[str, Any], access_token: TenantedAccessToken
) -> ToolReply:
    """The caller's limits and plan, then the tool, in a session of its own."""
    user_id = access_token.client_id
    await check_tool_limits(tool, kwargs, user_id, access_token.organization_id)
    await check_plan(user_id, access_token.organization_id)
    if tool.spends_platform_money:
        await check_spend_allowance(user_id, access_token.organization_id)

    # An automation session: nobody is watching to answer an approval
    # card, so the credential's scopes are the authorization, as in REST.
    session = ChatSession.new(
        user_id,
        dry_run=False,
        origin="automation",
        organization_id=access_token.organization_id,
        team_id=access_token.team_id,
    )
    session.external_caller = True
    session.external_team_id_restriction = access_token.team_id_restriction
    session.external_permissions = frozenset(
        APIKeyPermission(scope) for scope in access_token.scopes
    )
    # Tools read the turn, not the origin: without this a missing credential
    # comes back as a setup card, and an ambiguous one as a question.
    set_turn_unattended(session, scheduled=False)
    # Workspace tools take their file scope from the executing session; with
    # none they confine the call to this new session's empty folder.
    set_execution_context(user_id, session)

    try:
        result = await _execute_tool_sync(tool, user_id, session, kwargs)
    except Exception:
        # As in chat: the caller gets no internal exception text.
        logger.exception(f"MCP tool {tool.name} failed")
        raise ToolError(f"{tool.name} failed unexpectedly; retry shortly")

    text = "\n".join(
        block["text"]
        for block in result.get("content", [])
        if block.get("type") == "text"
    )
    return ToolReply(text=text, is_error=bool(result.get("isError")))


def _mcp_tool(tool: BaseTool, required_perms: Sequence[APIKeyPermission]) -> MCPTool:
    """Build an MCP tool from a Copilot tool.

    Constructed directly rather than through `MCPServer.add_tool`, which derives
    the schema from the handler's signature; ours is `**kwargs` and the real
    schema comes from the Copilot tool. The title and behaviour hints come
    from `mcp_tool_hints`, and the output schema from `mcp_output_schemas`.
    """
    required_scopes = [p.value for p in required_perms]
    hints = tool_hints(tool.name)
    return MCPTool(
        fn=_to_the_end(_create_tool_handler(tool, required_scopes)),
        name=tool.name,
        title=hints.title,
        description=tool.external_description,
        parameters=input_schema(tool),
        fn_metadata=FuncMetadata(
            arg_model=_PassthroughArgs,
            output_schema=output_schema(tool.name),
            output_model=None,
            wrap_output=False,
        ),
        is_async=True,
        context_kwarg="ctx",
        annotations=hints,
        meta={META_KEY_REQUIRED_SCOPES: required_scopes},
    )


ToolHandler = Callable[..., Awaitable[CallToolResult]]


def _to_the_end(handler: ToolHandler) -> ToolHandler:
    """`handler`, run to its end even if the client disconnects.

    The SDK answers a disconnect by cancelling the call. Cut off halfway, a
    call could queue a run it never counts or records against its retry key,
    register a webhook it never saves, or leave a schedule unmade, and the
    client, gone, hears nothing. So every call finishes, and only its answer
    is lost.
    """

    async def to_the_end(ctx: Context, **kwargs: Any) -> CallToolResult:
        with anyio.fail_after(None, shield=True):  # the shield, with no deadline
            return await handler(ctx, **kwargs)

    return to_the_end


# ---------------------------------------------------------------------------
# Passthrough arg model — lets us specify JSON Schema directly instead of
# having the SDK introspect the handler function's signature.
# ---------------------------------------------------------------------------


class _PassthroughArgs(ArgModelBase):
    """Accepts any fields and passes them through as kwargs."""

    model_config = pydantic.ConfigDict(extra="allow")

    def model_dump_one_level(self, **_kwargs: Any) -> dict[str, Any]:
        return dict(self.__pydantic_extra__ or {})

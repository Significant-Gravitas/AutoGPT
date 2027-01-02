import asyncio
import logging
import secrets
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    AsyncIterator,
    List,
    Literal,
    LiteralString,
    TypeGuard,
    cast,
    get_args,
)
from uuid import uuid4

from autogpt_libs.auth import RequestContext, get_optional_user_id, get_request_context
from autogpt_libs.auth.permissions import OrgAction, TeamAction
from fastapi import (
    APIRouter,
    Body,
    Depends,
    HTTPException,
    Path,
    Query,
    Request,
    Security,
    status,
)
from prisma.models import AgentGraph as PrismaAgentGraph
from prisma.models import AgentNode as PrismaAgentNode
from prisma.models import AgentPreset as PrismaAgentPreset
from prisma.models import LibraryAgent as PrismaLibraryAgent
from pydantic import BaseModel, Field, model_validator
from starlette.status import HTTP_500_INTERNAL_SERVER_ERROR, HTTP_502_BAD_GATEWAY

from backend.api.credential_scope import credential_user_id, oauth_credential_scope
from backend.api.features.library.db import set_preset_webhook, update_preset
from backend.api.features.library.model import LibraryAgentPreset, split_trigger_inputs
from backend.api.middleware.body_limit import MiB, request_body_limit
from backend.api.org_rollout import (
    background_start_refusal,
    count_refused_background_start,
)
from backend.blocks.mcp.helpers import is_manual_mcp_credential
from backend.copilot.scheduled_chats.reconnect import (
    resume_after_reconnect_in_background,
)
from backend.data.credential_scope import scope_error
from backend.data.db import get_database_schema, transaction
from backend.data.db_accessors import experts_db
from backend.data.entitlement import (
    enforce_entitlement,
    enforce_payment_paywall,
    is_user_paywalled,
)
from backend.data.execution import ExecutionTrigger
from backend.data.graph import NodeModel, get_graph
from backend.data.includes import AGENT_PRESET_INCLUDE
from backend.data.integrations import (
    Webhook,
    WebhookEvent,
    WebhookWithRelations,
    get_all_webhooks_by_creds,
    get_webhook,
    get_webhook_triggered_nodes,
    iter_webhook_triggered_presets,
    publish_webhook_event,
    unlink_webhook_from_graph,
    unlink_webhook_triggers,
    wait_for_webhook_event,
    webhooks_have_triggers,
)
from backend.data.model import (
    Credentials,
    CredentialsType,
    HostScopedCredentials,
    OAuth2Credentials,
    OAuthState,
    UserPasswordCredentials,
    is_refused_sdk_default,
    is_sdk_default,
)
from backend.data.onboarding import OnboardingStep, complete_onboarding_step
from backend.data.tenancy import (
    agent_graph_attachment_barrier,
    agent_graph_attachment_mutation_barrier,
    has_live_resource_access,
    live_resource_permission_barrier,
)
from backend.data.user import is_user_refused, token_in_use
from backend.executor.utils import add_graph_execution
from backend.integrations.codex.access import (
    enforce_codex_access_http,
    has_codex_access_for_discovery,
)
from backend.integrations.codex.login import (
    CodexLoginFailedError,
    CodexLoginPendingError,
)
from backend.integrations.credential_input import normalize_user_supplied_credentials
from backend.integrations.credential_lease import run_with_credential_lease_guard
from backend.integrations.credentials_store import (
    is_system_credential,
    provider_matches,
)
from backend.integrations.creds_manager import (
    IntegrationCredentialsManager,
    create_mcp_oauth_handler,
)
from backend.integrations.inbox_discovery.service import (
    trigger_inbox_discovery_in_background,
)
from backend.integrations.managed_credentials import ensure_managed_credentials
from backend.integrations.managed_providers.ayrshare import (
    AyrshareNotConfiguredError,
    AyrshareProvisioningError,
)
from backend.integrations.managed_providers.ayrshare import (
    get_sso_link as get_ayrshare_sso_link,
)
from backend.integrations.mcp_catalog import get_mcp_catalog
from backend.integrations.microsoft_access import (
    MicrosoftAccessCheck,
    check_microsoft_access,
)
from backend.integrations.oauth import (
    CREDENTIALS_BY_PROVIDER,
    DEVICE_HANDLERS_BY_NAME,
    HANDLERS_BY_NAME,
)
from backend.integrations.oauth.base import (
    SIGN_IN_NO_LONGER_VALID,
    SIGN_IN_NOT_FINISHED,
    SignInAdvice,
)
from backend.integrations.oauth.device_base import BaseDeviceAuthHandler
from backend.integrations.oauth.microsoft_identity import (
    MICROSOFT_PROVIDERS,
    MicrosoftIdentity,
    microsoft_identity,
    same_microsoft_account,
)
from backend.integrations.oauth.microsoft_recovery import MicrosoftAuthError
from backend.integrations.oauth.microsoft_tokens import browser_sign_in_available
from backend.integrations.oauth.refresh_failure import without_reconnect_required
from backend.integrations.oauth.server_scoped import (
    SERVER_METADATA_KEY,
    ServerScopedOAuthHandler,
    bind_server,
    stored_server,
)
from backend.integrations.providers import (
    ProviderName,
    canonical_provider,
    provider_key,
)
from backend.integrations.service_identity import (
    service_for_catalog_entry,
    service_for_credential,
    service_for_provider,
)
from backend.integrations.webhooks import get_webhook_manager, supports_webhooks
from backend.integrations.webhooks.cleanup import (
    WebhookCleanup,
    local_record_removed,
)
from backend.integrations.webhooks.dedupe import EventStillStarting, one_run_per_event
from backend.integrations.webhooks.utils import (
    loggable_event_type,
)
from backend.util import product_analytics
from backend.util.background import spawn_background_task
from backend.util.exceptions import (
    ExpertRunPausedError,
    GraphNotAccessibleError,
    GraphNotInLibraryError,
    InvalidInputError,
    NeedConfirmation,
    NotFoundError,
)
from backend.util.settings import Settings
from backend.util.url_redaction import mask_credential

from .airtable import router as airtable_router
from .codex import (
    CODEX_LOGIN_STATE_KEY,
    build_device_login_cancel_url,
    build_device_login_url,
    codex_login_coordinator,
    revoke_codex_credentials,
)
from .codex import router as codex_router
from .failure_events import CredentialFailure, report_credential_failure
from .models import (
    ProviderConstants,
    ProviderMetadata,
    ProviderNamesResponse,
    get_all_provider_names,
    get_provider_description,
    get_supported_auth_types,
)

if TYPE_CHECKING:
    from backend.integrations.oauth import BaseOAuthHandler

logger = logging.getLogger(__name__)

# Long enough to stop a loop, short enough that a user who cancels and retries
# is not left waiting.
# Documented in docs/platform/rate-limits.md: update it with any change here.
_INITIATE_COOLDOWN_SECONDS = 3
# The throttle protects an upstream client id; it must never be the reason a
# request hangs.
_THROTTLE_TIMEOUT_SECONDS = 1.0
settings = Settings()
router = APIRouter()
router.include_router(codex_router, prefix="/codex")
router.include_router(airtable_router, prefix="/airtable")

creds_manager = IntegrationCredentialsManager()


@asynccontextmanager
async def _live_preset_webhook_trigger(
    preset: LibraryAgentPreset,
    webhook: Webhook,
) -> AsyncIterator[LibraryAgentPreset | None]:
    schema = get_database_schema()
    schema_prefix = f'"{schema}".' if schema != "public" else ""
    query = cast(
        LiteralString,
        f'SELECT "id" FROM {schema_prefix}"AgentPreset" '
        'WHERE "id" = $1 AND "userId" = $2 '
        'AND "agentGraphId" = $3 AND "agentGraphVersion" = $4 '
        'AND "webhookId" = $5 AND "organizationId" IS NOT DISTINCT FROM $6 '
        'AND "teamId" IS NOT DISTINCT FROM $7 AND "isActive" = true '
        'AND "isDeleted" = false FOR SHARE',
    )
    async with agent_graph_attachment_barrier(preset.graph_id):
        async with transaction() as tx:
            locked = await tx.query_raw(
                query,
                preset.id,
                webhook.user_id,
                preset.graph_id,
                preset.graph_version,
                webhook.id,
                preset.organization_id,
                preset.team_id,
            )
            if not locked:
                yield None
                return
            current = await PrismaAgentPreset.prisma(tx).find_unique(
                where={"id": preset.id},
                include=AGENT_PRESET_INCLUDE,
            )
            yield LibraryAgentPreset.from_db(current) if current else None


@asynccontextmanager
async def _live_node_webhook_trigger(
    node: NodeModel,
    webhook: Webhook,
) -> AsyncIterator[bool]:
    schema = get_database_schema()
    schema_prefix = f'"{schema}".' if schema != "public" else ""
    query = cast(
        LiteralString,
        f'SELECT "id" FROM {schema_prefix}"AgentNode" '
        'WHERE "id" = $1 AND "agentGraphId" = $2 '
        'AND "agentGraphVersion" = $3 AND "webhookId" = $4 FOR SHARE',
    )
    async with agent_graph_attachment_barrier(node.graph_id):
        async with transaction() as tx:
            locked = await tx.query_raw(
                query,
                node.id,
                node.graph_id,
                node.graph_version,
                webhook.id,
            )
            if not locked:
                yield False
                return
            current = await PrismaAgentNode.prisma(tx).find_unique(
                where={"id": node.id}
            )
            yield current is not None and current.webhookId == webhook.id


class LoginResponse(BaseModel):
    login_url: str
    state_token: str
    cancel_url: str | None = None


@router.post(
    "/microsoft/check",
    dependencies=[Depends(enforce_payment_paywall)],
    summary="Verify Microsoft connection capabilities",
)
async def verify_microsoft_connection(
    credential_id: Annotated[str, Body(embed=True)],
    user_id: Annotated[str, Security(credential_user_id)],
) -> MicrosoftAccessCheck:
    try:
        credential = await creds_manager.get(user_id, credential_id)
    except MicrosoftAuthError as e:
        # Getting the connection renews an expired token, which Microsoft may
        # refuse (a revoked grant, a password change).
        raise HTTPException(400, detail=e.recovery.model_dump()) from None
    except ValueError as e:
        raise HTTPException(400, detail=str(e)) from None
    if (
        not isinstance(credential, OAuth2Credentials)
        or credential.provider not in MICROSOFT_PROVIDERS
    ):
        raise HTTPException(404, "Microsoft connection not found.")
    return await check_microsoft_access(credential)


@router.get(
    "/{provider}/login",
    summary="Initiate OAuth flow",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def login(
    provider: Annotated[
        ProviderName, Path(title="The provider to initiate an OAuth flow for")
    ],
    user_id: Annotated[str, Security(credential_user_id)],
    request: Request,
    scopes: Annotated[
        str, Query(title="Comma-separated list of authorization scopes")
    ] = "",
    credential_id: Annotated[
        str | None,
        Query(title="ID of existing credential to upgrade scopes for"),
    ] = None,
    client: Annotated[
        Literal["native"] | None,
        Query(title="Set to native when the mobile app starts the sign-in"),
    ] = None,
    server: Annotated[
        str | None,
        Query(
            title="The account's server, for a provider whose sign-in lives on it",
            description="Required by a provider with one server per account, "
            "such as Zendesk (yourcompany.zendesk.com, or just yourcompany), "
            "and refused by every other. An upgrade (credential_id) signs in "
            "to its credential's own server.",
        ),
    ] = None,
) -> LoginResponse:
    if provider == ProviderName.CODEX:
        await enforce_codex_access_http(user_id)
        return await _start_codex_login(user_id, scopes, credential_id)

    handler = _get_provider_oauth_handler(provider)

    requested_scopes = scopes.split(",") if scopes else []

    if credential_id:
        requested_scopes = await _prepare_scope_upgrade(
            user_id, provider, credential_id, requested_scopes
        )
        server = await _upgrade_server(user_id, credential_id, handler, server)
    handler, bound_server = _bind_oauth_server(handler, provider, server)

    # Generate and store a secure random state token along with the scopes
    state_token, code_challenge = await creds_manager.store.store_state_token(
        user_id,
        provider,
        requested_scopes,
        credential_id=credential_id,
        native=client == "native",
        server=bound_server,
    )
    login_url = handler.get_login_url(
        requested_scopes, state_token, code_challenge=code_challenge
    )
    product_analytics.track_credential_oauth_started(
        user_id=user_id, provider=provider.value
    )

    return LoginResponse(login_url=login_url, state_token=state_token)


async def _start_codex_login(
    user_id: str,
    scopes: str,
    credential_id: str | None,
) -> LoginResponse:
    if scopes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Codex sign-in does not accept OAuth scopes",
        )
    if credential_id:
        await _prepare_scope_upgrade(user_id, ProviderName.CODEX, credential_id, [])
    frontend_base_url = settings.config.frontend_base_url
    if not frontend_base_url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Frontend base URL is not configured",
        )
    try:
        login_attempt = await codex_login_coordinator.start(user_id)
    except CodexLoginPendingError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A ChatGPT sign-in is already active",
        ) from None
    except CodexLoginFailedError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChatGPT sign-in is temporarily unavailable",
        ) from None
    except Exception as error:
        logger.warning("Could not start Codex device login: %s", type(error).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChatGPT sign-in is temporarily unavailable",
        ) from None

    try:
        state_token, _ = await creds_manager.store.store_state_token(
            user_id,
            ProviderName.CODEX.value,
            [],
            expires_in_seconds=settings.config.codex_login_timeout_seconds + 60,
            credential_id=credential_id,
            state_metadata={CODEX_LOGIN_STATE_KEY: login_attempt.login_id},
        )
    except Exception:
        with suppress(Exception):
            await codex_login_coordinator.cancel(user_id, login_attempt.login_id)
        raise

    return LoginResponse(
        login_url=build_device_login_url(frontend_base_url, login_attempt, state_token),
        state_token=state_token,
        cancel_url=build_device_login_cancel_url(login_attempt),
    )


MCPAuthScheme = Literal["basic", "bearer"]


class CredentialsMetaResponse(BaseModel):
    id: str
    provider: str
    type: CredentialsType
    title: str | None
    scopes: list[str] | None
    username: str | None
    host: str | None = Field(
        default=None,
        description="Host pattern for host-scoped or MCP server URL for MCP credentials",
    )
    scope: str | None = Field(
        default=None,
        description="What a user/password login may be used for, e.g. "
        "smtp://host[:port]; null for a login saved before scopes existed",
    )
    mcp_auth_scheme: MCPAuthScheme | None = Field(
        default=None,
        description="Manual authorization scheme for MCP credentials",
    )
    is_managed: bool = False
    is_system: bool = Field(
        default=False,
        description="One of the platform's own keys, billed in credits, "
        "rather than a credential the user connected",
    )
    service: str = ""
    service_name: str | None = None
    service_icon: str | None = None
    mcp_catalog_entry: str | None = Field(
        default=None,
        description="The MCP catalog entry (e.g. mcp_linear) whose server this "
        "sign-in connects; null for other credentials and uncatalogued servers",
    )
    microsoft_identity: MicrosoftIdentity | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_provider(cls, data: Any) -> Any:
        """Fix ``ProviderName.X`` format from Python 3.13 ``str(Enum)`` bug."""
        if isinstance(data, dict):
            prov = data.get("provider", "")
            if isinstance(prov, str) and prov.startswith("ProviderName."):
                data = {**data, "provider": canonical_provider(prov)}
        return data

    @staticmethod
    def get_host(cred: Credentials) -> str | None:
        """Extract host from credential: HostScoped host or MCP server URL."""
        if isinstance(cred, HostScopedCredentials):
            return cred.host
        if _is_mcp_credential(cred):
            return (cred.metadata or {}).get("mcp_server_url")
        return None


class ConnectedResponse(CredentialsMetaResponse):
    """Returned when connecting an account is done."""

    made_new: bool = Field(
        default=False,
        description="True only when this created a new connection, rather than renewing "
        "or replacing one the person had. False when that isn't known; left out, it "
        "means false.",
    )


def _is_mcp_credential(cred: Credentials) -> TypeGuard[OAuth2Credentials]:
    """Whether this is an MCP credential, across the provider spellings in use."""
    return isinstance(cred, OAuth2Credentials) and cred.provider in (
        ProviderName.MCP,
        ProviderName.MCP.value,
        "ProviderName.MCP",
    )


def to_meta_response(cred: Credentials) -> CredentialsMetaResponse:
    mcp_auth_scheme = None
    if _is_mcp_credential(cred):
        stored_scheme = (cred.metadata or {}).get("mcp_auth_scheme")
        if stored_scheme in get_args(MCPAuthScheme):
            mcp_auth_scheme = stored_scheme
        elif is_manual_mcp_credential(cred):
            # Pasted before its scheme was recorded: always sent as Bearer
            # (`mcp_authorization_header`).
            mcp_auth_scheme = "bearer"

    identity = service_for_credential(cred)
    return CredentialsMetaResponse(
        id=cred.id,
        provider=cred.provider,
        type=cred.type,
        title=cred.title,
        scopes=cred.scopes if isinstance(cred, OAuth2Credentials) else None,
        username=cred.username if isinstance(cred, OAuth2Credentials) else None,
        host=CredentialsMetaResponse.get_host(cred),
        scope=cred.scope if isinstance(cred, UserPasswordCredentials) else None,
        mcp_auth_scheme=mcp_auth_scheme,
        is_managed=cred.is_managed,
        is_system=is_system_credential(cred.id),
        service=identity.service,
        service_name=identity.name,
        service_icon=identity.icon,
        mcp_catalog_entry=identity.catalog_entry,
        microsoft_identity=(
            microsoft_identity(cred)
            if isinstance(cred, OAuth2Credentials)
            and cred.provider in MICROSOFT_PROVIDERS
            else None
        ),
    )


def to_connected_response(cred: Credentials, *, made_new: bool) -> ConnectedResponse:
    return ConnectedResponse(**to_meta_response(cred).model_dump(), made_new=made_new)


async def _complete_codex_login(
    user_id: str,
    login_id: str,
    oauth_state: OAuthState,
) -> ConnectedResponse:
    expected_login_id = oauth_state.state_metadata.get(CODEX_LOGIN_STATE_KEY)
    if not isinstance(expected_login_id, str) or not secrets.compare_digest(
        login_id.encode(), expected_login_id.encode()
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid Codex login completion",
        )
    try:
        credentials = await codex_login_coordinator.complete(user_id, login_id)
    except CodexLoginPendingError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="ChatGPT sign-in is still pending",
        ) from None
    except CodexLoginFailedError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="ChatGPT sign-in failed. Try again.",
        ) from None

    # It was saved as the sign-in ended, which doesn't say what it replaced.
    return to_connected_response(credentials, made_new=False)


@router.post(
    "/{provider}/callback",
    summary="Exchange OAuth code for tokens",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def callback(
    provider: Annotated[
        ProviderName, Path(title="The target provider for this OAuth exchange")
    ],
    code: Annotated[str, Body(title="Authorization code acquired by user login")],
    state_token: Annotated[str, Body(title="Anti-CSRF nonce")],
    user_id: Annotated[str, Security(credential_user_id)],
    request: Request,
) -> ConnectedResponse:
    logger.debug(f"Received OAuth callback for provider: {provider}")

    # Codex completes a ChatGPT device login here rather than a code exchange,
    # and its login is not reported as an OAuth start either.
    if provider == ProviderName.CODEX:
        await enforce_codex_access_http(user_id)
        valid_state = await _verify_callback_state(user_id, state_token, provider)
        async with oauth_credential_scope(user_id, valid_state):
            connected = await _complete_codex_login(user_id, code, valid_state)
        # As every other connect: the fix for a chat paused on it.
        resume_after_reconnect_in_background(user_id, provider.value)
        return connected

    failure_class: product_analytics.OAuthExchangeFailureClass = "invalid_state"
    # Everything secret we send the provider, in case its error echoes it back.
    redact = [code, state_token]
    try:
        valid_state = await _verify_callback_state(user_id, state_token, provider)
        if valid_state.code_verifier:
            redact.append(valid_state.code_verifier)

        failure_class = "provider_unavailable"
        handler = _get_provider_oauth_handler(provider)
        client_secret = getattr(handler, "client_secret", None)
        if isinstance(client_secret, str) and client_secret:
            redact.append(client_secret)
        handler, bound_server = _bind_oauth_server(
            handler, provider, valid_state.server
        )

        failure_class = "token_exchange"
        credentials = await _exchange_code_for_credentials(
            handler, provider, code, valid_state
        )
        if bound_server:
            # Refresh and revoke find the account's server here.
            credentials.metadata = {
                **(credentials.metadata or {}),
                SERVER_METADATA_KEY: bound_server,
            }

        failure_class = "credential_merge"
        signed_in_id = credentials.id
        # TODO: Allow specifying `title` to set on `credentials`
        async with oauth_credential_scope(user_id, valid_state):
            credentials = await _merge_or_create_credential(
                user_id, provider, credentials, valid_state.credential_id
            )
    except Exception as e:
        _track_oauth_exchange_failed(
            user_id, provider, failure_class, e, redact=tuple(redact)
        )
        raise

    logger.debug(
        f"Successfully processed OAuth callback for user {user_id} "
        f"and provider {provider.value}"
    )
    product_analytics.track_integration_connected(
        user_id=user_id,
        provider=provider.value,
        credential_type=credentials.type,
        method="oauth",
    )
    # Reconnecting is the fix for a scheduled chat paused on this provider.
    resume_after_reconnect_in_background(user_id, provider.value)
    trigger_inbox_discovery_in_background(
        user_id,
        provider.value,
        scopes=credentials.scopes,
        trigger="connect",
    )

    return to_connected_response(credentials, made_new=credentials.id == signed_in_id)


def _bind_oauth_server(
    handler: "BaseOAuthHandler", provider: ProviderName, server: str | None
) -> tuple["BaseOAuthHandler", str | None]:
    """``bind_server`` (backend.integrations.oauth.server_scoped), with its
    refusal answered as a 400 the person signing in can act on."""
    try:
        return bind_server(handler, provider.value, server)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)
        ) from e


async def _upgrade_server(
    user_id: str,
    credential_id: str,
    handler: "BaseOAuthHandler",
    server: str | None,
) -> str | None:
    """An upgrade signs in to the server its credential was granted on; a
    server the caller names must be that one."""
    if not isinstance(handler, ServerScopedOAuthHandler):
        return server
    existing = await creds_manager.store.get_creds_by_id(user_id, credential_id)
    granted = stored_server(existing.metadata if existing else None)
    if not granted:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This connection doesn't record its server. Connect it again.",
        )
    if server is not None:
        try:
            asked = handler.parse_server(server)
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)
            ) from e
        if asked != granted:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"This connection is for {granted}. Add a new connection "
                f"to sign in to {asked}.",
            )
    return granted


# In the log and in analytics, where queries look for these words.
INVALID_STATE = "Invalid or expired state token"


async def _verify_callback_state(
    user_id: str, state_token: str, provider: ProviderName
) -> OAuthState:
    valid_state = await creds_manager.store.verify_state_token(
        user_id, state_token, provider
    )
    if not valid_state:
        report_credential_failure(
            logger,
            CredentialFailure.PROVIDER_REGISTRATION_WRONG,
            "invalid_state_token",
            INVALID_STATE,
            provider=provider.value,
            user_id=user_id,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=SIGN_IN_NO_LONGER_VALID,
        )
    return valid_state


async def _exchange_code_for_credentials(
    handler: "BaseOAuthHandler",
    provider: ProviderName,
    code: str,
    valid_state: OAuthState,
) -> OAuth2Credentials:
    try:
        scopes = valid_state.scopes
        logger.debug(f"Retrieved scopes from state token: {scopes}")

        scopes = handler.handle_default_scopes(scopes)

        credentials = await handler.exchange_code_for_tokens(
            code, scopes, valid_state.code_verifier
        )

        logger.debug(f"Received credentials with final scopes: {credentials.scopes}")

        # Linear returns scopes as a single string with spaces, so we need to split them
        # TODO: make a bypass of this part of the OAuth handler
        if len(credentials.scopes) == 1 and " " in credentials.scopes[0]:
            credentials.scopes = credentials.scopes[0].split(" ")

        # Microsoft consents to Work IQ (api://) together with Graph, but the
        # token it returns is Graph's and lists only Graph's permissions.
        expected = (
            [scope for scope in scopes if not scope.startswith("api://")]
            if provider in MICROSOFT_PROVIDERS
            else scopes
        )
        # Check if the granted scopes are sufficient for the requested scopes
        if not set(expected).issubset(set(credentials.scopes)):
            # Stored and accepted anyway; the frontend then refuses to select it,
            # so this is the only record that the credential is short.
            report_credential_failure(
                logger,
                CredentialFailure.SCOPES_TOO_NARROW,
                "granted_scopes_narrower",
                f"Granted scopes {credentials.scopes} for provider {provider.value} "
                f"do not include all requested scopes {scopes}",
                provider=provider.value,
            )

    except MicrosoftAuthError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.recovery.model_dump(),
        ) from None
    except SignInAdvice as e:
        logger.warning(f"Sign-in to {provider.value} not finished: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)
        ) from e
    except Exception as e:
        logger.error(
            f"OAuth2 Code->Token exchange failed for provider {provider.value}: {e}"
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=SIGN_IN_NOT_FINISHED,
        ) from e

    return credentials


def _track_oauth_exchange_failed(
    user_id: str,
    provider: ProviderName,
    failure_class: product_analytics.OAuthExchangeFailureClass,
    error: Exception,
    redact: tuple[str, ...],
) -> None:
    """Report a failed callback to PostHog, which the browser cannot do reliably
    because its events wait for analytics consent."""
    try:
        status_code: int | None
        if not isinstance(error, HTTPException):
            # An unexpected error's message can carry anything; keep its class.
            # The step it happened in stays the failure_class. Its status is set
            # later by rest_api's exception handlers (ValueError -> 400, ...),
            # so leave it out rather than guess.
            status_code = None
            detail = type(error).__name__
        else:
            status_code = error.status_code
            # Prefer the provider's own error over our wrapper around it.
            cause = error.__cause__
            if cause is not None:
                detail = f"{type(cause).__name__}: {cause}"
            elif failure_class == "invalid_state":
                detail = INVALID_STATE
            elif isinstance(error.detail, dict):
                detail = str(error.detail.get("message", ""))
            else:
                detail = str(error.detail)
        product_analytics.track_credential_oauth_exchange_failed(
            user_id=user_id,
            provider=provider.value,
            failure_class=failure_class,
            status_code=status_code,
            detail=detail,
            redact=redact,
        )
    except Exception:
        logger.warning("Failed to track OAuth exchange failure", exc_info=True)


# ================================================================== #
# Device Code Grant endpoints (RFC 8628)
# ================================================================== #


class DeviceAuthInitiateResponse(BaseModel):
    # Deliberately no `device_code`: it is the secret used to poll for tokens.
    # The browser never needs it — /device-auth/poll takes only `state_token`
    # and reads the device code back out of server-side state.
    state_token: str
    user_code: str
    verification_url: str
    verification_url_complete: str | None = None
    expires_in: int
    interval: int


class DeviceAuthPollRequest(BaseModel):
    state_token: str


class DeviceAuthPollResponse(BaseModel):
    # Literal, not `str`: this is what reaches the generated OpenAPI schema and
    # the frontend types, and the poll loop branches on exactly these values.
    status: Literal["pending", "slow_down", "approved", "denied", "expired"]
    credentials: ConnectedResponse | None = None


async def _throttle_upstream(
    user_id: str, provider: ProviderName, seconds: int, scope: str, flow: str = ""
) -> bool:
    """Rate-limit outbound device-auth calls per user and provider.

    Every initiate/poll drives a request to the provider under one hardcoded
    public client ID shared by the whole platform, so a single account looping
    an endpoint can get that client throttled for everyone. RFC 8628 already
    defines the minimum gap between polls; this holds callers to it
    server-side instead of trusting the client to.

    Returns True when the caller is going too fast. Fails open, and fails open
    *fast*: an unreachable Redis must not turn a throttle check into a hung
    request, so the whole check is bounded.
    """

    async def _claim() -> bool:
        from backend.data.redis_client import get_redis_async

        redis = await get_redis_async()
        # Namespaced per endpoint, and for polls per flow. Sharing one key
        # across endpoints deadlocked the pair: a live poll loop re-claims its
        # key every `interval` seconds with the same TTL, so it never expires
        # and `initiate` could never claim it. Keying polls per user rather
        # than per flow had the same shape one level down — a second
        # concurrent flow lost every window and spun "waiting for approval"
        # past the point the user approved. RFC 8628's interval is an
        # obligation per device code, so that is what a poll is held to.
        # `initiate` has no flow yet and stays per user, which is the point:
        # it is what stops a loop minting device codes.
        key = f"device-auth-throttle:{scope}:{user_id}:{provider_key(provider)}"
        if flow:
            key = f"{key}:{flow}"
        # SET NX EX: the first caller in the window claims the key.
        claimed = await redis.set(key, "1", ex=max(seconds, 1), nx=True)
        return not claimed

    try:
        return await asyncio.wait_for(_claim(), timeout=_THROTTLE_TIMEOUT_SECONDS)
    except Exception as e:
        logger.warning(f"Device auth throttle unavailable, allowing through: {e}")
        return False


async def _credential_for_grant(
    user_id: str, provider: ProviderName, credential_id: str | None
) -> Any | None:
    """The credential this grant produced, or None if it is not stored yet.

    Used by the poll that loses the consume race. It must be *this* grant's
    credential, not merely the provider's newest: `get_creds_by_provider`
    filters by provider with no ordering contract, and a merged re-auth keeps
    its original position — so a user with two Link wallets could have the
    losing poll report the wrong one, which the connect modal then auto-wires
    into the node. An agent authorized against an account the user did not
    pick is a worse outcome than reporting nothing.

    Only a re-auth carries a credential id. A first-time grant has none, so
    there is nothing to match on and the caller is told to keep polling.
    """
    if not credential_id:
        return None
    try:
        return await creds_manager.store.get_creds_by_id(user_id, credential_id)
    except Exception as e:
        report_credential_failure(
            logger,
            CredentialFailure.DEVICE_CODE_RACE,
            "credential_unreadable",
            f"Could not read stored credential for {provider}: {e}",
            provider=provider_key(provider),
        )
        return None


def _get_device_auth_handler(provider: ProviderName) -> BaseDeviceAuthHandler:
    key = provider_key(provider)
    if key not in DEVICE_HANDLERS_BY_NAME:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No device-auth handler for provider '{key}'",
        )
    handler_class = DEVICE_HANDLERS_BY_NAME[key]
    return handler_class()


@router.post(
    "/{provider}/device-auth/initiate",
    dependencies=[Depends(enforce_payment_paywall)],
    summary="Initiate device code OAuth flow",
)
async def device_auth_initiate(
    provider: Annotated[
        ProviderName,
        Path(title="The provider to initiate device auth for"),
    ],
    user_id: Annotated[str, Security(credential_user_id)],
    scopes: Annotated[
        str, Query(title="Comma-separated list of authorization scopes")
    ] = "",
    credential_id: Annotated[
        str | None,
        Query(title="ID of existing credential to upgrade scopes for"),
    ] = None,
) -> DeviceAuthInitiateResponse:
    handler = _get_device_auth_handler(provider)

    # Cheapest endpoint to abuse: it takes no state token, and each call mints
    # a device code upstream.
    if await _throttle_upstream(
        user_id, provider, _INITIATE_COOLDOWN_SECONDS, scope="initiate"
    ):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="A device authorization was just started. Please wait a moment.",
        )

    requested_scopes = scopes.split(",") if scopes else []
    if credential_id:
        requested_scopes = await _prepare_scope_upgrade(
            user_id, provider, credential_id, requested_scopes
        )
    requested_scopes = handler.handle_default_scopes(requested_scopes)

    try:
        initiation = await handler.initiate_device_auth(requested_scopes)
    except MicrosoftAuthError as e:
        raise HTTPException(400, detail=e.recovery.model_dump()) from None
    except Exception as e:
        # The message carries the upstream response body verbatim; keep it in
        # the logs rather than handing it to the caller.
        logger.error(f"Device auth initiation failed for {provider}: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to initiate device auth with the provider.",
        )

    # Outlive the provider's device code by a minute. If the state token
    # expired first the poll loop would die as no longer valid (400)
    # while the user could still legitimately approve; the extra grace
    # also lets the final poll consume the token and report `expired` properly.
    try:
        state_token, _ = await creds_manager.store.store_state_token(
            user_id=user_id,
            provider=provider_key(provider),
            scopes=requested_scopes,
            expires_in_seconds=initiation.expires_in + 60,
            state_metadata={
                "flow_type": "device_code",
                "device_code": initiation.device_code,
                "interval": initiation.interval,
                "user_code": initiation.user_code,
            },
            # The poll then upgrades this connection, and refuses to put
            # another account in its place.
            credential_id=credential_id,
        )
    except Exception as e:
        # The upstream device code is already issued at this point; it simply
        # goes unused and expires on its own. Surfacing the storage error --
        # a raw Prisma failure when the user row is missing -- would leak
        # internals for something the caller can only retry.
        logger.error(f"Failed to persist device auth state for {provider}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start device authorization. Please try again.",
        )

    return DeviceAuthInitiateResponse(
        state_token=state_token,
        user_code=initiation.user_code,
        verification_url=initiation.verification_url,
        verification_url_complete=initiation.verification_url_complete,
        expires_in=initiation.expires_in,
        interval=initiation.interval,
    )


@router.post(
    "/{provider}/device-auth/poll",
    dependencies=[Depends(enforce_payment_paywall)],
    summary="Poll device code OAuth flow for completion",
)
async def device_auth_poll(
    provider: Annotated[
        ProviderName,
        Path(title="The provider to poll device auth for"),
    ],
    body: DeviceAuthPollRequest,
    user_id: Annotated[str, Security(credential_user_id)],
) -> DeviceAuthPollResponse:
    handler = _get_device_auth_handler(provider)

    # Non-consuming read — state survives across many polls
    try:
        valid_state = await creds_manager.store.peek_state_token(
            user_id, body.state_token, provider
        )
    except Exception as e:
        # A caller with no backend User row raises a Prisma RecordNotFound
        # here. That is the same "invalid token" outcome as far as the poll
        # loop is concerned, and returning it as a 400 keeps the raw DB text
        # out of the response — matching what `initiate` already does.
        logger.error(f"Device auth poll state lookup failed for {provider}: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=SIGN_IN_NO_LONGER_VALID,
        )
    if not valid_state:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=SIGN_IN_NO_LONGER_VALID,
        )

    # Documented in docs/platform/rate-limits.md: update it with any change here.
    interval = int(valid_state.state_metadata.get("interval") or 5)
    if await _throttle_upstream(
        user_id, provider, interval, scope="poll", flow=body.state_token
    ):
        # Polling faster than the provider asked for. Say so in its own
        # vocabulary rather than spending an upstream call to be told.
        return DeviceAuthPollResponse(status="slow_down")

    device_code = valid_state.state_metadata.get("device_code")
    if not device_code:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="State token is not for a device code flow",
        )

    try:
        result = await handler.poll_for_tokens(device_code)
    except MicrosoftAuthError as e:
        raise HTTPException(400, detail=e.recovery.model_dump()) from None
    except Exception as e:
        # As above: `poll_for_tokens` embeds the raw upstream body in its
        # error, so log it and return something generic.
        logger.error(f"Device auth poll failed for {provider}: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Device auth poll failed against the provider.",
        )

    if result.status in ("pending", "slow_down"):
        return DeviceAuthPollResponse(status=result.status)

    # Terminal state — consume the token so it can't be reused. The consume is
    # the serialization point: `peek` is deliberately non-consuming, so two
    # concurrent polls can both reach here after an approval. Only the caller
    # that actually consumes the token may store credentials; the loser would
    # otherwise create a duplicate for the same authorization.
    consumed = await creds_manager.store.consume_state_token(
        user_id, body.state_token, provider
    )
    if consumed is None:
        logger.debug(
            "Device auth poll for user %s lost the race to consume the state "
            "token; another poll already handled this terminal state",
            user_id,
        )
        if result.status != "approved":
            return DeviceAuthPollResponse(status=result.status)

        # The winner stored a credential for this grant; report *that* rather
        # than "approved" with nothing attached. A client branching on the
        # status alone would otherwise show success, wire up nothing, and be
        # unable to retry — the state token is gone by now.
        async with oauth_credential_scope(user_id, valid_state):
            stored = await _credential_for_grant(
                user_id, provider, valid_state.credential_id
            )
        if stored is None:
            # Either the winner has not finished storing, or this is a
            # first-time grant with no id to match on. Report the approval
            # without a credential and let the client pick it up from the
            # refreshed credential list — `pending` would send it back to a
            # state token the winner has already consumed, and the next poll
            # would 400.
            return DeviceAuthPollResponse(status="approved")
        return DeviceAuthPollResponse(
            status="approved",
            # Found by the id of the one that was to be renewed, so never a new one. If
            # the first request was allowed less, it saved a new one beside this.
            credentials=to_connected_response(stored, made_new=False),
        )

    if result.status == "approved" and result.credentials:
        credentials = result.credentials
        signed_in_id = credentials.id

        if len(credentials.scopes) == 1 and " " in credentials.scopes[0]:
            credentials.scopes = credentials.scopes[0].split(" ")

        try:
            async with oauth_credential_scope(user_id, valid_state):
                credentials = await _merge_or_create_credential(
                    user_id, provider, credentials, valid_state.credential_id
                )
        except Exception:
            # The grant is live at the provider and we could not store it, so
            # there is no local credential to revoke it with and nothing to
            # tell the user it exists. Restoring the state token does not help:
            # RFC 8628 device codes are single-use, so the next poll would only
            # ever get `expired_token`. Hand the authorization back instead.
            try:
                await handler.revoke_tokens(result.credentials)
                logger.warning(
                    "Revoked an unstorable device-auth grant for user %s and "
                    "provider %s rather than leaving it live at the provider",
                    user_id,
                    provider,
                )
            except Exception as revoke_error:
                logger.error(
                    "Could not revoke an unstorable device-auth grant for user "
                    "%s and provider %s; it remains live upstream: %s",
                    user_id,
                    provider,
                    revoke_error,
                )
            raise

        logger.debug(
            f"Device auth approved for user {user_id} and provider {provider.value}"
        )
        product_analytics.track_integration_connected(
            user_id=user_id,
            provider=provider.value,
            credential_type=credentials.type,
            method="device_code",
        )
        resume_after_reconnect_in_background(user_id, provider.value)
        trigger_inbox_discovery_in_background(
            user_id,
            provider.value,
            scopes=credentials.scopes,
            trigger="connect",
        )
        return DeviceAuthPollResponse(
            status="approved",
            credentials=to_connected_response(
                credentials, made_new=credentials.id == signed_in_id
            ),
        )

    # denied / expired
    return DeviceAuthPollResponse(status=result.status)


# Bound the first-time sweep so a slow upstream (e.g. Ayrshare) can't hang
# the credential-list endpoint.  On timeout we still kick off a fire-and-
# forget sweep so provisioning eventually completes; the user just won't
# see the managed cred until the next refresh.
_MANAGED_PROVISION_TIMEOUT_S = 10.0


async def _ensure_managed_credentials_bounded(user_id: str) -> None:
    try:
        await asyncio.wait_for(
            ensure_managed_credentials(user_id, creds_manager.store),
            timeout=_MANAGED_PROVISION_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        report_credential_failure(
            logger,
            CredentialFailure.MANAGED_PROVISIONING_LATE,
            "sweep_timeout",
            f"Managed credential sweep exceeded {_MANAGED_PROVISION_TIMEOUT_S:.1f}s; "
            "continuing without it — provisioning will complete in background",
            user_id=user_id,
        )
        asyncio.create_task(ensure_managed_credentials(user_id, creds_manager.store))


@router.get("/credentials", summary="List Credentials")
async def list_credentials(
    user_id: Annotated[str, Security(credential_user_id)],
) -> list[CredentialsMetaResponse]:
    # Block on provisioning so managed credentials appear on the first load
    # instead of after a refresh, but with a timeout so a slow upstream
    # can't hang the endpoint.  `_provisioned_users` short-circuits on
    # repeat calls.
    await _ensure_managed_credentials_bounded(user_id)
    credentials = await creds_manager.store.get_all_creds(user_id)

    return [
        to_meta_response(cred)
        for cred in credentials
        if not is_refused_sdk_default(cred.id)
    ]


@router.get("/{provider}/credentials")
async def list_credentials_by_provider(
    provider: Annotated[
        ProviderName, Path(title="The provider to list credentials for")
    ],
    user_id: Annotated[str, Security(credential_user_id)],
) -> list[CredentialsMetaResponse]:
    await _ensure_managed_credentials_bounded(user_id)
    credentials = await creds_manager.store.get_creds_by_provider(user_id, provider)

    return [
        to_meta_response(cred)
        for cred in credentials
        if not is_refused_sdk_default(cred.id)
    ]


@router.get(
    "/{provider}/credentials/{cred_id}", summary="Get Specific Credential By ID"
)
async def get_credential(
    provider: Annotated[
        ProviderName, Path(title="The provider to retrieve credentials for")
    ],
    cred_id: Annotated[str, Path(title="The ID of the credentials to retrieve")],
    user_id: Annotated[str, Security(credential_user_id)],
) -> CredentialsMetaResponse:
    if is_refused_sdk_default(cred_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Credentials not found"
        )
    credential = await creds_manager.get(user_id, cred_id)
    if not credential:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Credentials not found"
        )
    if not provider_matches(credential.provider, provider):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Credentials not found"
        )
    return to_meta_response(credential)


class PickerTokenResponse(BaseModel):
    """Short-lived OAuth access token shipped to the browser for rendering a
    provider-hosted picker UI (e.g. Google Drive Picker). Deliberately narrow:
    only the fields the client needs to initialize the picker widget. Issued
    from the user's own stored credential so ownership and scope gating are
    enforced by the credential lookup."""

    access_token: str = Field(
        description="OAuth access token suitable for the picker SDK call."
    )
    access_token_expires_at: int | None = Field(
        default=None,
        description="Unix timestamp at which the access token expires, if known.",
    )


# Allowlist of (provider, scopes) tuples that may mint picker tokens. Only
# Drive-picker-capable scopes qualify so a caller can't use this endpoint to
# extract a GitHub / other-provider OAuth token for unrelated purposes. If a
# future provider integrates a hosted picker that needs a raw access token,
# add its specific picker-relevant scopes here.
_PICKER_TOKEN_ALLOWED_SCOPES: dict[ProviderName, frozenset[str]] = {
    ProviderName.GOOGLE: frozenset(
        [
            "https://www.googleapis.com/auth/drive.file",
            "https://www.googleapis.com/auth/drive.readonly",
            "https://www.googleapis.com/auth/drive",
        ]
    ),
}


@router.post(
    "/{provider}/credentials/{cred_id}/picker-token",
    summary="Issue a short-lived access token for a provider-hosted picker",
    operation_id="postV1GetPickerToken",
)
async def get_picker_token(
    provider: Annotated[
        ProviderName, Path(title="The provider that owns the credentials")
    ],
    cred_id: Annotated[
        str, Path(title="The ID of the OAuth2 credentials to mint a token from")
    ],
    user_id: Annotated[str, Security(credential_user_id)],
) -> PickerTokenResponse:
    """Return the raw access token for an OAuth2 credential so the frontend
    can initialize a provider-hosted picker (e.g. Google Drive Picker).

    `GET /{provider}/credentials/{cred_id}` deliberately strips secrets (see
    `CredentialsMetaResponse` + `TestGetCredentialReturnsMetaOnly` in
    `router_test.py`). That hardening broke the Drive picker, which needs the
    raw access token to call `google.picker.Builder.setOAuthToken(...)`. This
    endpoint carves a narrow, explicit hole: the caller must own the
    credential, it must be OAuth2, and the endpoint returns only the access
    token + its expiry — nothing else about the credential. SDK-default
    credentials are excluded for the same reason as `get_credential`.
    """
    if is_sdk_default(cred_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Credentials not found"
        )

    credential = await creds_manager.get(user_id, cred_id)
    if not credential:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Credentials not found"
        )
    if not provider_matches(credential.provider, provider):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Credentials not found"
        )
    if not isinstance(credential, OAuth2Credentials):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Picker tokens are only available for OAuth2 credentials",
        )
    if not credential.access_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Credential has no access token; reconnect the account",
        )

    # Gate on provider+scope: only credentials that actually grant access to
    # a provider-hosted picker flow may mint a token through this endpoint.
    # Prevents using this path to extract bearer tokens for unrelated OAuth
    # integrations (e.g. GitHub) that happen to be stored under the same user.
    allowed_scopes = _PICKER_TOKEN_ALLOWED_SCOPES.get(provider)
    if not allowed_scopes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(f"Picker tokens are not available for provider '{provider.value}'"),
        )
    cred_scopes = set(credential.scopes or [])
    if cred_scopes.isdisjoint(allowed_scopes):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Credential does not grant any scope eligible for the picker. "
                "Reconnect with the appropriate scope."
            ),
        )

    return PickerTokenResponse(
        access_token=credential.access_token.get_secret_value(),
        access_token_expires_at=credential.access_token_expires_at,
    )


@router.post(
    "/{provider}/credentials",
    status_code=201,
    summary="Create Credentials",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def create_credentials(
    user_id: Annotated[str, Security(credential_user_id)],
    provider: Annotated[
        ProviderName, Path(title="The provider to create credentials for")
    ],
    credentials: Credentials,
) -> ConnectedResponse:
    check_new_credentials(provider, credentials)
    # The server makes the id, as for a team's connection.
    credentials = credentials.model_copy(update={"id": str(uuid4())})
    try:
        await creds_manager.create(user_id, credentials)
    except InvalidInputError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception:
        logger.exception("Failed to store credentials")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store credentials",
        )
    product_analytics.track_integration_connected(
        user_id=user_id,
        provider=provider.value,
        credential_type=credentials.type,
        method="manual",
    )
    resume_after_reconnect_in_background(user_id, provider.value)
    return to_connected_response(credentials, made_new=True)


def check_new_credentials(provider: ProviderName, credentials: Credentials) -> None:
    """Refuse credentials a person may not create directly, then normalize
    what they typed and bind them to *provider*.

    Raises:
        HTTPException: a reserved id, a Codex or provider-runtime sign-in, or
            a login whose server scope is missing or invalid.
    """
    if is_sdk_default(credentials.id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot create credentials with a reserved ID",
        )
    if is_system_credential(credentials.id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot create credentials with a system credential ID",
        )
    if provider == ProviderName.CODEX:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Codex credentials must be created through ChatGPT sign-in",
        )
    if (
        isinstance(credentials, OAuth2Credentials)
        and credentials.refresh_strategy == "provider_runtime"
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provider-runtime credentials cannot be created directly",
        )
    if isinstance(credentials, UserPasswordCredentials) and (
        error := scope_error(provider.value, credentials.scope)
    ):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=error)
    normalize_user_supplied_credentials(credentials)
    credentials.provider = provider


async def revoke_provider_tokens(
    provider: ProviderName, credentials: Credentials
) -> bool | None:
    """Ask *provider* to revoke a sign-in's tokens. Returns whether it did,
    or None when there is nothing to revoke (an API key, a login, or a
    manually configured MCP server)."""
    if not isinstance(credentials, OAuth2Credentials) or (
        provider_matches(provider.value, ProviderName.MCP.value)
        and is_manual_mcp_credential(credentials)
    ):
        return None
    if provider_matches(provider.value, ProviderName.MCP.value):
        # MCP uses dynamic per-server OAuth: build the handler from the
        # credentials' metadata.
        handler = create_mcp_oauth_handler(credentials)
    elif (
        device_handler := DEVICE_HANDLERS_BY_NAME.get(provider_key(provider))
    ) is not None:
        # A device-code grant stores OAuth2Credentials too, but its handler
        # lives in the other registry.
        handler = device_handler()
    else:
        handler = _get_provider_oauth_handler(provider)
    return await handler.revoke_tokens(credentials)


class CredentialsDeletionResponse(BaseModel):
    deleted: Literal[True] = True
    revoked: bool | None = Field(
        description="Indicates whether the credentials were also revoked by their "
        "provider. `None`/`null` if not applicable, e.g. when deleting "
        "non-revocable credentials such as API keys."
    )
    webhooks_left: bool = Field(
        default=False,
        description="Whether a webhook these credentials registered could not be "
        "removed at the provider. It starts nothing any more.",
    )


# What the provider gets to remove a login's webhooks, as most of its calls have no
# limit of their own.
WEBHOOK_REMOVAL_SECONDS = 15.0
# When the token a new sign-in replaced is ended at the provider. A workflow's step
# and a chat's command are done with it by then: they lease the login, which the
# sign-in waits for. Caches keep it for a minute, and a process that a command left
# running for as long as it runs.
REVOKE_REPLACED_AFTER_SECONDS = 3600.0
REVOKE_REPLACED_SECONDS = 10.0


class Disconnected(BaseModel):
    """What the provider did as credentials were deleted."""

    # None when there is nothing to revoke, e.g. an API key.
    revoked: bool | None
    # A webhook could not be removed there, so it may go on listing it.
    webhooks_left: bool = False


class CredentialsDeletionNeedsConfirmationResponse(BaseModel):
    deleted: Literal[False] = False
    need_confirmation: Literal[True] = True
    message: str


class AyrshareSSOResponse(BaseModel):
    sso_url: str = Field(..., description="The SSO URL for Ayrshare integration")
    expires_at: datetime = Field(..., description="ISO timestamp when the URL expires")


def _triggered_graph_ids(webhooks: list[WebhookWithRelations]) -> set[str]:
    """The workflows whose triggers *webhooks* are."""
    return {
        trigger.graph_id
        for webhook in webhooks
        for trigger in (*webhook.triggered_presets, *webhook.triggered_nodes)
    }


def _triggers_outside(team_id: str, webhooks: list[WebhookWithRelations]) -> bool:
    """Whether any trigger of *webhooks* is in another place than *team_id*."""
    return any(
        place != team_id
        for webhook in webhooks
        if webhook.triggered_presets or webhook.triggered_nodes
        for place in (
            webhook.team_id,
            *(preset.team_id for preset in webhook.triggered_presets),
        )
    )


@router.delete("/{provider}/credentials/{cred_id}")
async def delete_credentials(
    provider: Annotated[
        ProviderName, Path(title="The provider to delete credentials for")
    ],
    cred_id: Annotated[str, Path(title="The ID of the credentials to delete")],
    user_id: Annotated[str, Security(credential_user_id)],
    force: Annotated[
        bool, Query(title="Whether to proceed if any linked webhooks are still in use")
    ] = False,
) -> CredentialsDeletionResponse | CredentialsDeletionNeedsConfirmationResponse:
    if is_system_credential(cred_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="System-managed credentials cannot be deleted",
        )
    if is_sdk_default(cred_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Credentials not found"
        )
    creds_snapshot = await creds_manager.store.get_creds_by_id(user_id, cred_id)
    if creds_snapshot is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Credentials not found"
        )
    if not provider_matches(creds_snapshot.provider, provider):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Credentials not found",
        )
    if creds_snapshot.is_managed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="AutoGPT-managed credentials cannot be deleted",
        )

    try:
        done = await delete_and_revoke_credentials(
            user_id, creds_snapshot, provider, force=force
        )
    except NeedConfirmation as e:
        return CredentialsDeletionNeedsConfirmationResponse(message=str(e))

    # CredentialsDeletionResponse always reports deleted=true, so only return it
    # once the stored row is actually gone.
    return CredentialsDeletionResponse(
        revoked=done.revoked, webhooks_left=done.webhooks_left
    )


async def delete_and_revoke_credentials(
    user_id: str,
    creds: Credentials,
    provider: ProviderName,
    *,
    force: bool,
    only_team: str | None = None,
    webhook_seconds: float = WEBHOOK_REMOVAL_SECONDS,
) -> Disconnected:
    """Delete the user's credentials, then revoke their tokens at the provider.

    Shared by the DELETE route, the External API's credential delete and
    account deletion, so none of them can leave a live webhook or token
    behind. The caller has already checked that the credentials exist, belong
    to `user_id` and are neither SDK-default, system nor AutoGPT-managed.

    A webhook that can't be removed at the provider doesn't keep the login
    connected.

    They are the user's own, so no role is asked for, in no team or organization
    a webhook of theirs reaches, and none can keep the login connected. The
    triggers those webhooks fired are the user's too: they stop. Access limited to
    *only_team* reaches no further here either: it is refused while a trigger
    elsewhere uses the login. Access to the whole organization, given by the user
    with the right to delete logins, reaches what they do. Removing the webhooks takes *webhook_seconds* at
    most, so a caller with a limit of its own keeps time for the revocation.

    Holds the workflows' attachment locks and a lease on the credentials, so a
    webhook attached meanwhile refuses the deletion instead.

    Raises:
        NeedConfirmation: webhooks linked to the credentials are still in use
            and `force` is `False`. Nothing is deleted in that case.
    """
    cred_id = creds.id
    initial_webhooks = await get_all_webhooks_by_creds(
        user_id,
        cred_id,
        include_relations=True,
    )
    initial_graph_ids = _triggered_graph_ids(initial_webhooks)
    async with AsyncExitStack() as stack:
        for graph_id in sorted(initial_graph_ids):
            await stack.enter_async_context(
                agent_graph_attachment_mutation_barrier(graph_id)
            )

        try:
            lease = await creds_manager.acquire_lease(user_id, cred_id, refresh=False)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Credentials not found",
            )
        try:
            current = lease.credentials
            if not provider_matches(current.provider, provider):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Credentials not found",
                )
            if current.is_managed:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="AutoGPT-managed credentials cannot be deleted",
                )
            current_webhooks = await get_all_webhooks_by_creds(
                user_id,
                cred_id,
                include_relations=True,
            )
            if not _triggered_graph_ids(current_webhooks) <= initial_graph_ids:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Webhook attachments changed; retry the deletion",
                )
            if only_team is not None and _triggers_outside(only_team, current_webhooks):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="A trigger outside the team this access is limited to "
                    "uses this login. Disconnect it in the app's settings instead",
                )

            async def cleanup_revoke_and_delete() -> Disconnected:
                webhooks_left = await remove_all_webhooks_for_credentials(
                    user_id, current, force, webhook_seconds
                )
                if provider == ProviderName.CODEX:
                    try:
                        revoked = await revoke_codex_credentials(
                            creds_manager,
                            user_id,
                            cred_id,
                            lease=lease,
                        )
                        return Disconnected(
                            revoked=revoked, webhooks_left=webhooks_left
                        )
                    except ValueError:
                        raise HTTPException(
                            404, detail="Credentials not found"
                        ) from None
                    except Exception as error:
                        logger.warning(
                            "Codex credential deletion failed with %s",
                            type(error).__name__,
                        )
                        raise HTTPException(
                            500, detail="Failed to delete credentials"
                        ) from None

                tokens_revoked = await revoke_provider_tokens(provider, current)
                await lease.delete()
                return Disconnected(revoked=tokens_revoked, webhooks_left=webhooks_left)

            return await run_with_credential_lease_guard(
                cleanup_revoke_and_delete(),
                [lease],
            )
        finally:
            await lease.release()


# ------------------------- WEBHOOK STUFF -------------------------- #

# GitHub caps its payloads at 25 MB, the largest of the providers.
WEBHOOK_PAYLOAD_LIMIT = 25 * MiB
# A delivery loads and starts its webhook's triggered presets this many at a time.
WEBHOOK_TRIGGER_PAGE_SIZE = 10
# A webhook's other fields hold secrets: `id` and `url` are its ingress
# credential, `secret` and `config` hold signing secrets, and its triggers'
# inputs can hold the user's own.
_LOGGED_WEBHOOK_FIELDS = {
    "user_id",
    "provider",
    "credentials_id",
    "webhook_type",
    "resource",
    "events",
    "organization_id",
    "team_id",
}


# ⚠️ Note
# No user auth check because this endpoint is for webhook ingress and relies on
# validation by the provider-specific `WebhooksManager`.
@router.post("/{provider}/webhooks/{webhook_id}/ingress")
@request_body_limit(WEBHOOK_PAYLOAD_LIMIT)
async def webhook_ingress_generic(
    request: Request,
    provider: Annotated[
        ProviderName, Path(title="Provider where the webhook was registered")
    ],
    webhook_id: Annotated[str, Path(title="Our ID for the webhook")],
):
    logger.debug(
        f"Received {provider.value} webhook ingress for ID {mask_credential(webhook_id)}"
    )
    if not supports_webhooks(provider):
        # Worded like the unknown-webhook 404 below, so the two can't be told apart.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Webhook #{mask_credential(webhook_id)} not found",
        )
    webhook_manager = get_webhook_manager(provider)
    try:
        webhook = await get_webhook(webhook_id)
        # Sanity check: `provider` from URL and fetched webhook must match.
        # Otherwise the URL provider's verifier runs instead of the webhook's
        # own (a no-op for unsigned providers like Compass), bypassing it.
        if webhook.provider.value.lower() != provider.value.lower():
            logger.warning(
                f"Webhook #{mask_credential(webhook_id)} provider mismatch: "
                f"registered as {webhook.provider.value}, ingress via {provider.value}"
            )
            # Same as the actual "webhook not found" response to conceal existence
            raise NotFoundError(f"Webhook #{mask_credential(webhook_id)} not found")
        if webhook_manager.signature_needs_triggers(webhook):
            webhook = await get_webhook(webhook_id, include_relations=True)
    except NotFoundError as e:
        logger.warning(
            f"Webhook payload received for unknown webhook #{mask_credential(webhook_id)}"
        )
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    # Guarded so the dump doesn't run on every delivery when DEBUG is off.
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            f"Webhook #{mask_credential(webhook_id)}: "
            f"{webhook.model_dump(include=_LOGGED_WEBHOOK_FIELDS)}"
        )

    user_id = webhook.user_id

    # Run provider signature verification (no-op for providers whose protocol
    # has no signing scheme). 403 on failure; not 404 — that would leak
    # webhook existence.
    try:
        await webhook_manager.verify_signature(webhook, request)
    except HTTPException:
        raise
    except Exception:
        logger.exception(
            f"Signature verification failed for webhook #{mask_credential(webhook_id)} ({provider.value})"
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid webhook signature",
        )

    # Acknowledged so the provider doesn't retry; nothing runs for a banned or
    # closed owner.
    if await is_user_refused(user_id):
        logger.info(
            f"Dropping webhook #{mask_credential(webhook_id)} delivery: owner is banned or closed"
        )
        return

    # Only after the signature: loading can refresh the owner's OAuth token.
    # Looked up in the organization the webhook belongs to.
    try:
        credentials = (
            await creds_manager.scoped(webhook.organization_id).get(
                user_id, webhook.credentials_id, allow_sdk_default=True
            )
            if webhook.credentials_id
            else None
        )
    except NotFoundError as e:
        logger.warning(
            f"Webhook payload received for unknown webhook #{mask_credential(webhook_id)}"
        )
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

    has_triggers = await webhooks_have_triggers([webhook_id])
    # One its provider wouldn't remove when the login was disconnected. It may
    # go on sending for months: acknowledged, and nothing is said about it.
    if webhook.credentials_id and credentials is None and not has_triggers:
        return

    payload, event_type = await webhook_manager.validate_payload(
        webhook, request, credentials
    )
    # The payload is the provider's event data, so only its type is logged.
    logger.debug(
        "Validated %s %s %s event",
        provider.value,
        webhook.webhook_type,
        loggable_event_type(event_type, webhook_id),
    )

    webhook_event = WebhookEvent(
        provider=provider,
        webhook_id=webhook_id,
        event_type=event_type,
        payload=payload,
    )
    # Each run would refuse a paywalled owner anyway. Stop before publishing and
    # the reward, so a retried delivery after a failed lookup repeats neither.
    if has_triggers and await is_user_paywalled(user_id, webhook.organization_id):
        return
    logger.debug(
        "Publishing %s event for webhook #%s",
        loggable_event_type(event_type, webhook_id),
        mask_credential(webhook_id),
    )
    await publish_webhook_event(webhook_event)

    if not has_triggers:
        return

    await complete_onboarding_step(user_id, OnboardingStep.TRIGGER_WEBHOOK)

    event_id = webhook_manager.event_id(payload)
    outcomes = await asyncio.gather(
        *(
            _execute_webhook_node_trigger(
                node, webhook, webhook_id, event_type, payload, event_id=event_id
            )
            for node in await get_webhook_triggered_nodes(webhook_id)
        ),
        return_exceptions=True,
    )
    async for presets in iter_webhook_triggered_presets(
        webhook_id, WEBHOOK_TRIGGER_PAGE_SIZE
    ):
        outcomes += await asyncio.gather(
            *(
                _execute_webhook_preset_trigger(
                    preset, webhook, webhook_id, event_type, payload, event_id=event_id
                )
                for preset in presets
            ),
            return_exceptions=True,
        )
    if any(isinstance(outcome, EventStillStarting) for outcome in outcomes):
        # Not acknowledged: the delivery that is starting the run may still fail, and
        # after a 200 the provider never sends the event again.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another delivery of this event is still being handled",
        )


@router.post("/webhooks/{webhook_id}/ping")
async def webhook_ping(
    webhook_id: Annotated[str, Path(title="Our ID for the webhook")],
    user_id: Annotated[str, Security(credential_user_id)],  # require auth
    ctx: Annotated[RequestContext, Security(get_request_context)],
):
    """Ping the webhook. The plan of the organization it was made in decides,
    whichever one the request names."""
    webhook = await get_webhook(webhook_id)
    if webhook.user_id != user_id:
        # Treat a webhook the caller doesn't own as if it doesn't exist, so this
        # endpoint can't be used to enumerate webhook IDs or ping others' webhooks.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Webhook not found"
        )
    await enforce_entitlement(
        user_id, webhook.organization_id, name_the_owner=True, on_screen=ctx.org_id
    )
    async with live_resource_permission_barrier(
        user_id,
        webhook.organization_id,
        webhook.team_id,
        OrgAction.EXECUTE_RESOURCES,
        TeamAction.EXECUTE_AGENTS,
    ) as allowed:
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Resource scope is inactive",
            )
        webhook_manager = get_webhook_manager(webhook.provider)

        try:
            if webhook.credentials_id:
                try:
                    # A webhook registered earlier on a platform key still pings.
                    lease = await creds_manager.scoped(
                        webhook.organization_id
                    ).acquire_lease(
                        user_id,
                        webhook.credentials_id,
                        allow_sdk_default=True,
                    )
                except ValueError:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Webhook credentials not found",
                    )
                try:
                    provider_value = getattr(
                        webhook.provider, "value", webhook.provider
                    )
                    if lease.credentials.provider != provider_value:
                        raise HTTPException(
                            status_code=status.HTTP_404_NOT_FOUND,
                            detail="Webhook credentials not found",
                        )
                    await run_with_credential_lease_guard(
                        webhook_manager.trigger_ping(webhook, lease.credentials),
                        [lease],
                    )
                finally:
                    await lease.release()
            else:
                await webhook_manager.trigger_ping(webhook, None)
        except NotImplementedError:
            return False

        if not await wait_for_webhook_event(webhook_id, event_type="ping", timeout=10):
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Webhook ping timed out",
            )

    return True


async def _owner_may_start_a_run(
    webhook: Webhook, webhook_id: str, org_id: str, team_id: str | None
) -> bool:
    """Whether the webhook's owner may start background work in the scope,
    as a signed-in request there would be let in (`background_start_refusal`).
    A delivery can't wait for a later tick, so a refused one is dropped, as
    one in a scope its owner has left is: logged at warning and counted, with
    the reason the gate's own read gave."""
    reason = await background_start_refusal(webhook.user_id, org_id, team_id)
    if reason is None:
        return True
    count_refused_background_start("webhook", reason)
    logger.warning(
        "Dropped a delivery of webhook %s: organizations aren't on for its "
        "owner in its org (%s)",
        mask_credential(webhook_id),
        reason,
    )
    return False


async def _execute_webhook_node_trigger(
    node: NodeModel,
    webhook: Webhook,
    webhook_id: str,
    event_type: str,
    payload: dict,
    event_id: str | None = None,
) -> None:
    """Execute a webhook-triggered node."""
    logger.debug("Webhook-attached node: #%s", node.id)
    if not node.is_triggered_by_event_type(event_type):
        logger.debug(
            f"Node #{node.id} doesn't trigger on event "
            f"{loggable_event_type(event_type, webhook_id)}"
        )
        return
    logger.debug(f"Executing graph #{node.graph_id} node #{node.id}")
    try:
        graph_row = await PrismaAgentGraph.prisma().find_unique(
            where={
                "graphVersionId": {
                    "id": node.graph_id,
                    "version": node.graph_version,
                }
            }
        )
        if (
            graph_row is None
            or graph_row.userId != webhook.user_id
            or graph_row.organizationId is None
        ):
            logger.warning(
                "Skipping legacy webhook %s because its node tenant is not "
                "uniquely attributable",
                mask_credential(webhook_id),
            )
            return
        org_id, ws_id = graph_row.organizationId, graph_row.teamId
        if webhook.organization_id is not None and (
            webhook.organization_id,
            webhook.team_id,
        ) != (org_id, ws_id):
            logger.warning(
                "Skipping webhook %s because its tenant no longer matches "
                "the attached graph",
                mask_credential(webhook_id),
            )
            return
        if not await has_live_resource_access(
            webhook.user_id,
            org_id,
            ws_id,
            "execute",
        ):
            logger.warning(
                "Skipping webhook %s because its org/team access is inactive",
                mask_credential(webhook_id),
            )
            return
        if not await _owner_may_start_a_run(webhook, webhook_id, org_id, ws_id):
            return
        async with (
            one_run_per_event(webhook_id, node.id, event_id) as may_start,
            _live_node_webhook_trigger(node, webhook) as active,
        ):
            if not may_start:
                return
            if not active:
                logger.info(
                    "Skipping detached webhook node %s for webhook %s",
                    node.id,
                    mask_credential(webhook_id),
                )
                return
            graph_exec = await add_graph_execution(
                user_id=webhook.user_id,
                graph_id=node.graph_id,
                graph_version=node.graph_version,
                nodes_input_masks={node.id: {"payload": payload}},
                organization_id=org_id,
                team_id=ws_id,
                webhook_id=webhook_id,
                trigger=ExecutionTrigger.WEBHOOK,
                trigger_ref=webhook_id,
            )
        product_analytics.track_trigger_fired(
            user_id=webhook.user_id,
            webhook_id=webhook_id,
            graph_id=node.graph_id,
            graph_exec_id=graph_exec.id,
        )
    except EventStillStarting:
        raise  # The route answers for it.
    except GraphNotInLibraryError as e:
        logger.warning(
            f"Webhook #{mask_credential(webhook_id)} execution blocked for "
            f"deleted/archived graph #{node.graph_id} (node #{node.id}): {e}"
        )
        # Clean up orphaned webhook trigger for this graph
        await _cleanup_orphaned_webhook_for_graph(
            node.graph_id, webhook.user_id, webhook_id
        )
    except Exception:
        logger.exception(
            f"Failed to execute graph #{node.graph_id} via webhook #{mask_credential(webhook_id)}"
        )
        # Continue processing - webhook should be resilient to individual failures


async def _execute_webhook_preset_trigger(
    preset: LibraryAgentPreset,
    webhook: Webhook,
    webhook_id: str,
    event_type: str,
    payload: dict,
    event_id: str | None = None,
) -> None:
    """Execute a webhook-triggered preset."""
    logger.debug("Webhook-attached preset: #%s", preset.id)
    if not preset.is_active:
        logger.debug(f"Preset #{preset.id} is inactive")
        return

    # A webhook only ever runs triggers owned by the webhook owner
    if preset.user_id != webhook.user_id:
        logger.warning(
            f"Refusing to trigger preset #{preset.id} (owner #{preset.user_id}) "
            f"from webhook #{mask_credential(webhook.id)} owned by user #{webhook.user_id}"
        )
        return

    expert_tenancy: tuple[str, str | None] | None = None
    if preset.expert_id is not None:
        try:
            expert_tenancy = await experts_db().resolve_private_expert_tenancy(
                webhook.user_id, preset.expert_id
            )
        except Exception:
            logger.warning(
                "Refusing private expert webhook preset because its tenancy "
                "could not be validated",
                exc_info=True,
            )
            return

    # Read-authorization must not decide this: `None` would then also mean
    # "not allowed to read", and the write below would silently kill a live
    # trigger. add_graph_execution() is the authorization gate for this path.
    graph = await get_graph(
        preset.graph_id,
        preset.graph_version,
        user_id=webhook.user_id,
        skip_access_check=True,
    )
    if not graph:
        logger.error(
            f"User #{webhook.user_id} has preset #{preset.id} for graph "
            f"#{preset.graph_id} v{preset.graph_version}, "
            "but the graph version does not exist."
        )
        logger.info(f"Automatically deactivating broken preset #{preset.id}")
        await update_preset(preset.user_id, preset.id, is_active=False)
        return
    if not (trigger_node := graph.webhook_input_node):
        # NOTE: this should NEVER happen, but we log and handle it gracefully
        logger.error(
            f"Preset #{preset.id} is triggered by webhook #{mask_credential(webhook.id)}, but graph "
            f"#{preset.graph_id} v{preset.graph_version} has no webhook input node"
        )
        await set_preset_webhook(preset.user_id, preset.id, None)
        return
    # The event filter lives in the trigger config, so check it against the
    # unwrapped mask rather than the full preset inputs.
    _, mask = split_trigger_inputs(preset.inputs, trigger_node.id)
    if not trigger_node.block.is_triggered_by_event_type(mask, event_type):
        logger.debug(
            f"Preset #{preset.id} doesn't trigger on event {loggable_event_type(event_type, webhook_id)}"
        )
        return
    logger.debug(
        f"Executing preset #{preset.id} for webhook #{mask_credential(webhook.id)}"
    )

    try:
        # Expert resources survive personal-org conversion: active ownership
        # above is authoritative and the run follows the owner's current
        # private owner scope even when legacy preset/webhook tags are stale.
        # Non-expert resources continue to follow their stored parent scope.
        if expert_tenancy is not None:
            org_id, ws_id = expert_tenancy
        elif preset.organization_id is not None:
            org_id, ws_id = preset.organization_id, preset.team_id
        elif webhook.organization_id is not None:
            org_id, ws_id = webhook.organization_id, webhook.team_id
        else:
            candidates = await PrismaLibraryAgent.prisma().find_many(
                where={
                    "userId": webhook.user_id,
                    "agentGraphId": preset.graph_id,
                    "agentGraphVersion": preset.graph_version,
                    "isDeleted": False,
                    "isArchived": False,
                },
                take=3,
            )
            scopes = {
                (candidate.organizationId, candidate.teamId)
                for candidate in candidates
                if candidate.organizationId is not None
            }
            if len(scopes) != 1:
                logger.warning(
                    "Skipping legacy webhook preset %s because its consumer "
                    "tenant is not uniquely attributable",
                    preset.id,
                )
                return
            org_id, ws_id = scopes.pop()
        if not await has_live_resource_access(
            webhook.user_id,
            org_id,
            ws_id,
            "execute",
        ):
            logger.warning(
                "Skipping webhook %s because its org/team access is inactive",
                mask_credential(webhook_id),
            )
            return
        if not await _owner_may_start_a_run(webhook, webhook_id, org_id, ws_id):
            return
        async with (
            one_run_per_event(webhook_id, preset.id, event_id) as may_start,
            _live_preset_webhook_trigger(preset, webhook) as live_preset,
        ):
            if not may_start:
                return
            if live_preset is None:
                logger.info(
                    "Skipping inactive or detached preset %s for webhook %s",
                    preset.id,
                    mask_credential(webhook_id),
                )
                return
            # The preset as it is now: its event filter and trigger config, with
            # the payload on a copy (`mask` may be the dict its inputs hold).
            graph_inputs, mask = split_trigger_inputs(
                live_preset.inputs, trigger_node.id
            )
            if not trigger_node.block.is_triggered_by_event_type(mask, event_type):
                return
            graph_exec = await add_graph_execution(
                user_id=webhook.user_id,
                graph_id=live_preset.graph_id,
                preset_id=live_preset.id,
                inputs=graph_inputs,
                graph_version=live_preset.graph_version,
                graph_credentials_inputs=live_preset.credentials,
                nodes_input_masks={trigger_node.id: {**mask, "payload": payload}},
                organization_id=org_id,
                team_id=ws_id,
                expert_id=live_preset.expert_id,
                webhook_id=webhook.id,
                trigger=ExecutionTrigger.WEBHOOK,
                trigger_ref=webhook_id,
            )
        product_analytics.track_trigger_fired(
            user_id=webhook.user_id,
            webhook_id=webhook_id,
            graph_id=preset.graph_id,
            graph_exec_id=graph_exec.id,
            expert_id=preset.expert_id,
            preset_id=preset.id,
        )
    except EventStillStarting:
        raise  # The route answers for it.
    except ExpertRunPausedError as e:
        # Expected steady-state while the expert is paused/over budget —
        # not an error worth a stack trace on every webhook delivery.
        logger.info(f"Skipping triggered run for preset #{preset.id}: {e}")
    except GraphNotInLibraryError as e:
        logger.warning(
            f"Webhook #{mask_credential(webhook_id)} execution blocked for "
            f"deleted graph #{preset.graph_id} (preset #{preset.id}): {e}"
        )
        # Clean up orphaned webhook trigger for this graph
        await _cleanup_orphaned_webhook_for_graph(
            preset.graph_id, webhook.user_id, webhook_id
        )
    except GraphNotAccessibleError as e:
        # Permanent, unlike the transient failures below: every future
        # delivery fails the same way while the preset still reads as Active.
        logger.error(
            f"Webhook #{mask_credential(webhook_id)} preset #{preset.id} is permanently blocked: "
            f"user #{webhook.user_id} may not execute graph "
            f"#{preset.graph_id} v{preset.graph_version}: {e}"
        )
    except Exception:
        logger.exception(
            f"Failed to execute preset #{preset.id} via webhook #{mask_credential(webhook_id)}"
        )
        # Continue processing - webhook should be resilient to individual failures


# -------------------- INCREMENTAL AUTH HELPERS -------------------- #


async def _prepare_scope_upgrade(
    user_id: str,
    provider: ProviderName,
    credential_id: str,
    requested_scopes: list[str],
) -> list[str]:
    """Validate an existing credential for scope upgrade and compute scopes.

    For providers without native incremental auth (e.g. GitHub), returns the
    union of existing + requested scopes.  For providers that handle merging
    server-side (e.g. Google with ``include_granted_scopes``), returns the
    requested scopes unchanged.

    Raises HTTPException on validation failure.
    """
    # Platform-owned system credentials must never be upgraded — scope
    # changes here would leak across every user that shares them.
    if is_system_credential(credential_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="System credentials cannot be upgraded",
        )

    existing = await creds_manager.store.get_creds_by_id(user_id, credential_id)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Credential to upgrade not found",
        )
    if not isinstance(existing, OAuth2Credentials):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only OAuth2 credentials can be upgraded",
        )
    if not provider_matches(existing.provider, provider.value):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Credential provider does not match the requested provider",
        )
    if existing.is_managed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Managed credentials cannot be upgraded",
        )

    # Google handles scope merging via include_granted_scopes; others need
    # the union of existing + new scopes in the login URL.
    if provider != ProviderName.GOOGLE:
        requested_scopes = list(set(requested_scopes) | set(existing.scopes))

    return requested_scopes


async def _merge_or_create_credential(
    user_id: str,
    provider: ProviderName,
    credentials: OAuth2Credentials,
    credential_id: str | None,
) -> OAuth2Credentials:
    """Either upgrade an existing credential or create a new one.

    When *credential_id* is set (explicit upgrade), merges scopes and updates
    the existing credential.  Otherwise, checks for an implicit merge (same
    provider + username) before falling back to creating a new credential.

    Both paths enforce a scope-coverage guard: a "merge" only happens when
    the freshly-minted token covers every scope the existing record already
    advertises.  Without that guard a narrowed re-auth would overwrite the
    stored ``access_token`` with a token whose grant is smaller than the
    ``scopes`` list — the record would claim authorizations the token does
    not grant, the credential matcher would happily route Otto tools
    to that "more capable" credential, and the tool would fail with opaque
    401/403s on the missing scopes ("Otto keeps picking the old
    creds" symptom).  On a narrowing re-auth we keep the existing
    credential intact and persist the new one alongside it instead.

    The id says which it was, and callers rely on it: that of *credentials* for a new
    one, and the existing one's for an upgrade.
    """
    if credential_id:
        existing = await creds_manager.store.get_creds_by_id(user_id, credential_id)
        # Gate the scope-coverage guard on the same defense-in-depth invariants
        # that `_upgrade_existing_credential` enforces — provider drift, missing
        # records, and non-OAuth2 targets must still raise via the upgrade path
        # instead of being silently bypassed by the new-credential fallback.
        if (
            existing
            and isinstance(existing, OAuth2Credentials)
            and not existing.is_managed
            and not is_system_credential(existing.id)
            and provider_matches(existing.provider, credentials.provider)
            and not set(credentials.scopes).issuperset(set(existing.scopes))
        ):
            # Another Microsoft account is never a re-auth of this one, even
            # when it was granted less.
            _refuse_another_microsoft_account(existing, credentials)
            # Narrowing re-auth: keep existing intact, persist new alongside.
            # The frontend `executeOAuthFlow` has already pre-screened that
            # the new credential covers the scopes the card asked for; the
            # mismatch here is with the *existing* record's wider scope set,
            # which the explicit-upgrade path tried to preserve via union.
            try:
                await creds_manager.create(user_id, credentials)
            except InvalidInputError as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)
                )
            return credentials
        return await _upgrade_existing_credential(user_id, credential_id, credentials)

    # Implicit merge: check for an existing credential for the same account
    # (see `_same_account`). Skip managed/system credentials, and require a
    # non-None username on both sides where the username is what matches, so
    # we never accidentally merge unrelated credentials.
    if credentials.username is None and credentials.provider not in MICROSOFT_PROVIDERS:
        try:
            await creds_manager.create(user_id, credentials)
        except InvalidInputError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
        return credentials

    existing_creds = await creds_manager.store.get_creds_by_provider(user_id, provider)
    matching = next(
        (
            c
            for c in existing_creds
            if isinstance(c, OAuth2Credentials)
            and not c.is_managed
            and not is_system_credential(c.id)
            and _same_account(c, credentials)
        ),
        None,
    )
    if matching:
        # Only merge into the existing credential when the new token
        # already covers every scope we're about to advertise on it.
        # Without this guard we'd overwrite ``matching.access_token`` with
        # a narrower token while storing a wider ``scopes`` list — the
        # record would claim authorizations the token does not grant, and
        # blocks using the lost scopes would fail with opaque 401/403s
        # until the user hits re-auth.  On a narrowing login, keep the
        # two credentials separate instead.
        if set(credentials.scopes).issuperset(set(matching.scopes)):
            return await _upgrade_existing_credential(user_id, matching.id, credentials)

    try:
        await creds_manager.create(user_id, credentials)
    except InvalidInputError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    return credentials


async def _upgrade_existing_credential(
    user_id: str,
    existing_cred_id: str,
    new_credentials: OAuth2Credentials,
) -> OAuth2Credentials:
    """Merge scopes from *new_credentials* into an existing credential."""
    # Defense-in-depth: re-check system and provider invariants right before
    # the write.  The login-time check in `_prepare_scope_upgrade` can go stale
    # by the time the callback runs, and the implicit-merge path bypasses
    # login-time validation entirely, so every write-path must enforce these
    # on its own.
    if is_system_credential(existing_cred_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="System credentials cannot be upgraded",
        )
    existing = await creds_manager.store.get_creds_by_id(user_id, existing_cred_id)
    if not existing or not isinstance(existing, OAuth2Credentials):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Credential to upgrade not found",
        )
    if existing.is_managed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Managed credentials cannot be upgraded",
        )
    if not provider_matches(existing.provider, new_credentials.provider):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Credential provider does not match the requested provider",
        )

    _refuse_another_microsoft_account(existing, new_credentials)

    if (
        new_credentials.provider not in MICROSOFT_PROVIDERS
        and existing.username
        and new_credentials.username
        and existing.username != new_credentials.username
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username mismatch: authenticated as a different user",
        )

    # Operate on a copy so the caller's ``new_credentials`` object is not
    # mutated out from under them.  Every caller today immediately discards
    # or replaces its reference, but the implicit-merge path in
    # ``_merge_or_create_credential`` reads ``credentials.scopes`` before
    # calling into us — a future reader after the call would otherwise
    # silently see the overwritten values.
    merged = new_credentials.model_copy(deep=True)
    merged.id = existing.id
    merged.title = existing.title
    merged.scopes = list(set(existing.scopes) | set(new_credentials.scopes))
    # A fresh grant supersedes a refresh the provider refused for good.
    merged.metadata = without_reconnect_required(
        {**(existing.metadata or {}), **(new_credentials.metadata or {})}
    )
    # Preserve the existing refresh_token and username if the incremental
    # response doesn't carry them.  Providers like Google only return a
    # refresh_token on first authorization — dropping it here would orphan
    # the credential on the next access-token expiry, forcing the user to
    # re-auth from scratch. Username is similarly sticky: if we've already
    # resolved it for this credential, keep it rather than silently
    # blanking it on an incremental upgrade.
    if not merged.refresh_token and existing.refresh_token:
        merged.refresh_token = existing.refresh_token
        merged.refresh_token_expires_at = existing.refresh_token_expires_at
    if not merged.username and existing.username:
        merged.username = existing.username
    # Not ``existing``: another sign-in may have replaced that one meanwhile.
    replaced = await creds_manager.update(user_id, merged)
    if isinstance(replaced, OAuth2Credentials):
        _revoke_replaced_later(user_id, replaced, merged)
    return merged


def _revoke_replaced_later(
    user_id: str, replaced: OAuth2Credentials, current: OAuth2Credentials
) -> None:
    """Have the provider end the access token a new sign-in replaced, where that
    leaves the new one alone."""
    if replaced.access_token == current.access_token:
        return
    provider = canonical_provider(replaced.provider)
    handler = HANDLERS_BY_NAME.get(provider)
    if handler is None or not handler.REVOKES_ONE_TOKEN:
        return
    spawn_background_task(
        _revoke_replaced_token(user_id, ProviderName(provider), replaced),
        name=f"revoke-replaced-{current.id}",
    )


async def _revoke_replaced_token(
    user_id: str, provider: ProviderName, replaced: OAuth2Credentials
) -> None:
    """An attempt: it isn't tried again, nor made up for after a restart."""
    try:
        await asyncio.sleep(REVOKE_REPLACED_AFTER_SECONDS)
        async with asyncio.timeout(REVOKE_REPLACED_SECONDS):
            token = replaced.access_token.get_secret_value()
            if not await token_in_use(user_id, provider.value, token):
                await revoke_provider_tokens(provider, replaced)
    except (Exception, asyncio.CancelledError) as error:
        logger.warning(
            f"Did not revoke the {provider.value} token that a new sign-in replaced "
            f"for credential #{replaced.id}: {type(error).__name__}"
        )
        if isinstance(error, asyncio.CancelledError):
            raise


def _same_account(existing: OAuth2Credentials, new: OAuth2Credentials) -> bool:
    """Microsoft names an account by tenant and object id: its username can
    change, and a personal and a work account can share one. Other providers
    are matched by username."""
    if new.provider in MICROSOFT_PROVIDERS:
        return same_microsoft_account(existing, new)
    return existing.username is not None and existing.username == new.username


def _refuse_another_microsoft_account(
    existing: OAuth2Credentials, new_credentials: OAuth2Credentials
) -> None:
    """Upgrading names a connection; whoever signs in must be its account.

    Microsoft accounts can share an email address (a personal and a work
    account), so the username can't tell them apart.
    """
    if new_credentials.provider in MICROSOFT_PROVIDERS and not same_microsoft_account(
        existing, new_credentials
    ):
        raise HTTPException(
            status_code=400,
            detail="This is a different Microsoft account. Add it as a separate connection.",
        )


# --------------------------- UTILITIES ---------------------------- #


async def remove_all_webhooks_for_credentials(
    user_id: str,
    credentials: Credentials,
    force: bool = False,
    seconds: float = WEBHOOK_REMOVAL_SECONDS,
) -> bool:
    """
    Remove and deregister all webhooks that were registered using the given credentials.

    Params:
        user_id: The ID of the user who owns the credentials and webhooks.
        credentials: The credentials for which to remove the associated webhooks.
        force: Whether to proceed if any of the webhooks are still in use.
        seconds: How long the provider gets for all of them together. Their
            triggers are detached all the same.

    Returns:
        bool: Whether any could not be deregistered, refused or not reached. A provider
            may hide a hook from these credentials, in which case it may still exist
            there, so the caller is warned whether or not its local record stays.

    Raises:
        NeedConfirmation: If any of the webhooks are still in use and `force` is `False`
    """
    webhooks = await get_all_webhooks_by_creds(user_id, credentials.id)
    if not force and await webhooks_have_triggers(w.id for w in webhooks):
        raise NeedConfirmation(
            "Some webhooks linked to these credentials are still in use by a workflow"
        )
    any_left = False
    deadline = asyncio.get_running_loop().time() + seconds
    for webhook in webhooks:
        await unlink_webhook_triggers(webhook.id, user_id)

        # Prune the webhook
        webhook_manager = get_webhook_manager(ProviderName(credentials.provider))

        try:
            async with asyncio.timeout_at(deadline):
                success = await webhook_manager.prune_webhook_if_dangling(
                    user_id, webhook.id, credentials
                )
        except Exception as e:
            # Whether the provider refuses (repo gone, admin lost, token revoked),
            # is down or hangs, it must not keep the credentials alive. Not tried
            # again: Telegram's call clears whatever webhook the bot has by then.
            # The error type only: its message can echo the request.
            logger.warning(
                f"Webhook #{mask_credential(webhook.id)} failed to prune: {type(e).__name__}"
            )
            any_left = True
            continue
        if isinstance(success, WebhookCleanup):
            # The provider may still have the hook, whether or not the record stays.
            any_left = True
        if not local_record_removed(success):
            # Attached to a trigger again meanwhile, so it isn't a leftover.
            logger.warning(f"Webhook #{mask_credential(webhook.id)} failed to prune")
    return any_left


async def _cleanup_orphaned_webhook_for_graph(
    graph_id: str, user_id: str, webhook_id: str
) -> None:
    """
    Clean up orphaned webhook connections for a specific graph when execution fails with GraphNotAccessibleError.
    This happens when an agent is pulled from the Marketplace or deleted
    but webhook triggers still exist.
    """
    try:
        await unlink_webhook_from_graph(webhook_id, graph_id, user_id)
    except Exception:
        logger.exception(
            f"Failed to cleanup orphaned webhook #{mask_credential(webhook_id)} for graph #{graph_id}"
        )


def _get_provider_oauth_handler(provider_name: ProviderName) -> "BaseOAuthHandler":
    # Ensure blocks are loaded so SDK providers are available
    try:
        from backend.blocks import load_all_blocks

        load_all_blocks()  # This is cached, so it only runs once
    except Exception as e:
        logger.warning(f"Failed to load blocks: {e}")

    # Convert provider_name to string for lookup
    key = provider_key(provider_name)

    if key not in HANDLERS_BY_NAME:
        if key in DEVICE_HANDLERS_BY_NAME:
            # A device-code provider is a public client with no client secret,
            # so there is no authorization-code flow to start. Point the caller
            # at the device-auth endpoint rather than reporting "does not
            # support OAuth". The detail is shown to end users verbatim.
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Provider '{key}' connects with a device code, not an "
                    "OAuth redirect. Connect it through the device-code flow "
                    f"instead (API: POST /api/integrations/{key}"
                    "/device-auth/initiate)."
                ),
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Provider '{key}' does not support OAuth",
        )

    if key in MICROSOFT_PROVIDERS and not browser_sign_in_available():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Microsoft connects with a sign-in code here, not a browser "
                "sign-in. Use the Connect Microsoft button instead."
            ),
        )

    # Check if this provider has custom OAuth credentials
    oauth_credentials = CREDENTIALS_BY_PROVIDER.get(key)

    if oauth_credentials and not oauth_credentials.use_secrets:
        # SDK provider with custom env vars
        import os

        client_id = (
            os.getenv(oauth_credentials.client_id_env_var)
            if oauth_credentials.client_id_env_var
            else None
        )
        client_secret = (
            os.getenv(oauth_credentials.client_secret_env_var)
            if oauth_credentials.client_secret_env_var
            else None
        )
    else:
        # Original provider using settings.secrets
        client_id = getattr(settings.secrets, f"{provider_name.value}_client_id", None)
        client_secret = getattr(
            settings.secrets, f"{provider_name.value}_client_secret", None
        )

    if not (client_id and client_secret):
        logger.error(
            f"Attempt to use unconfigured {provider_name.value} OAuth integration"
        )
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail={
                "message": f"Integration with provider '{provider_name.value}' is not configured.",
                "hint": "Set client ID and secret in the application's deployment environment",
            },
        )

    handler_class = HANDLERS_BY_NAME[key]
    frontend_base_url = settings.config.frontend_base_url

    if not frontend_base_url:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Frontend base URL is not configured",
        )

    return handler_class(
        client_id=client_id,
        client_secret=client_secret,
        redirect_uri=f"{frontend_base_url}/auth/integrations/oauth_callback",
    )


@router.get("/ayrshare/sso_url", dependencies=[Depends(enforce_payment_paywall)])
async def get_ayrshare_sso_url(
    user_id: Annotated[str, Security(credential_user_id)],
) -> AyrshareSSOResponse:
    """Generate a JWT SSO URL so the user can link their social accounts.

    The per-user Ayrshare profile key is provisioned and persisted as a
    standard ``is_managed=True`` credential by
    :class:`~backend.integrations.managed_providers.ayrshare.AyrshareManagedProvider`.
    This endpoint only signs a short-lived JWT pointing at the Ayrshare-
    hosted social-linking page; all profile lifecycle logic lives with the
    managed provider.
    """
    try:
        link = await get_ayrshare_sso_link(user_id, creds_manager.store)
    except AyrshareNotConfiguredError as exc:
        raise HTTPException(status_code=HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
    except AyrshareProvisioningError as exc:
        raise HTTPException(status_code=HTTP_502_BAD_GATEWAY, detail=str(exc))
    return AyrshareSSOResponse(sso_url=link.url, expires_at=link.expires_at)


# === PROVIDER DISCOVERY ENDPOINTS ===
@router.get("/providers", response_model=List[ProviderMetadata])
async def list_providers(
    user_id: Annotated[str | None, Security(get_optional_user_id)],
) -> List[ProviderMetadata]:
    """
    Get metadata for every available provider.

    Returns both statically defined providers (from ``ProviderName`` enum) and
    dynamically registered providers (from SDK decorators). Each entry includes
    a ``description`` declared via ``ProviderBuilder.with_description(...)`` in
    the provider's ``_config.py``.

    Official MCP catalog entries are appended as display metadata and use the
    generic MCP connection flow. They are not registered credential providers,
    so PROVIDER_NAMES continues to contain only credential-provider names.
    """
    # Ensure all block modules (and therefore every provider's _config.py) are
    # imported before we read from AutoRegistry. Cached on first call.
    try:
        from backend.blocks import load_all_blocks

        load_all_blocks()
    except Exception as e:
        # The list still returns, one provider short — every card for a missing
        # provider then renders as a permanent loading state, not an error.
        logger.warning(f"Failed to load blocks for provider metadata: {e}")

    all_providers = get_all_provider_names()
    if user_id is None or not await has_codex_access_for_discovery(user_id):
        all_providers = [name for name in all_providers if name != ProviderName.CODEX]

    def _native(name: str) -> ProviderMetadata:
        identity = service_for_provider(name)
        auth_types: list[CredentialsType] = get_supported_auth_types(name)
        if name in MICROSOFT_PROVIDERS and not browser_sign_in_available():
            auth_types = [kind for kind in auth_types if kind != "oauth2"]
        return ProviderMetadata(
            name=name,
            description=get_provider_description(name),
            supported_auth_types=auth_types,
            service=identity.service,
            service_name=identity.name,
            service_icon=identity.icon,
        )

    def _catalog(entry) -> ProviderMetadata:
        identity = service_for_catalog_entry(entry)
        return ProviderMetadata(
            name=entry.name,
            display_name=entry.display_name,
            description=entry.description,
            mcp_server=entry.mcp_server,
            service=identity.service,
            service_name=identity.name,
            service_icon=identity.icon,
        )

    return [_native(name) for name in all_providers] + [
        _catalog(entry) for entry in get_mcp_catalog()
    ]


@router.get("/providers/system", response_model=List[str])
async def list_system_providers() -> List[str]:
    """
    Get a list of providers that have platform credits (system credentials) available.

    These providers can be used without the user providing their own API keys.
    """
    from backend.integrations.credentials_store import system_providers

    return sorted(system_providers())


@router.get("/providers/names", response_model=ProviderNamesResponse)
async def get_provider_names() -> ProviderNamesResponse:
    """
    Get all provider names in a structured format.

    This endpoint is specifically designed to expose the provider names
    in the OpenAPI schema so that code generators like Orval can create
    appropriate TypeScript constants.
    """
    return ProviderNamesResponse()


@router.get("/providers/constants", response_model=ProviderConstants)
async def get_provider_constants() -> ProviderConstants:
    """
    Get provider names as constants.

    This endpoint returns a model with provider names as constants,
    specifically designed for OpenAPI code generation tools to create
    TypeScript constants.
    """
    return ProviderConstants()


class ProviderEnumResponse(BaseModel):
    """Response containing a provider from the enum."""

    provider: str = Field(
        description="A provider name from the complete list of providers"
    )


@router.get("/providers/enum-example", response_model=ProviderEnumResponse)
async def get_provider_enum_example() -> ProviderEnumResponse:
    """
    Example endpoint that uses the CompleteProviderNames enum.

    This endpoint exists to ensure that the CompleteProviderNames enum is included
    in the OpenAPI schema, which will cause Orval to generate it as a
    TypeScript enum/constant.
    """
    # Return the first provider as an example
    all_providers = get_all_provider_names()
    return ProviderEnumResponse(
        provider=all_providers[0] if all_providers else "openai"
    )

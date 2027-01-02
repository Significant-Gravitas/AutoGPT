import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from enum import Enum
from typing import Any

import fastapi
import starlette.middleware.cors
import uvicorn
from autogpt_libs.auth import add_auth_responses_to_openapi
from autogpt_libs.auth import verify_settings as verify_auth_settings
from autogpt_libs.auth.dependencies import default_team_membership
from autogpt_libs.auth.models import RequestContext
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from mcp.shared.auth import ProtectedResourceMetadata

import backend.api.features.account_deletion.routes as account_deletion_routes
import backend.api.features.admin.access_block_admin_routes
import backend.api.features.admin.block_cost_admin_routes
import backend.api.features.admin.bot_analytics_routes
import backend.api.features.admin.credit_admin_routes
import backend.api.features.admin.customer_history_admin_routes
import backend.api.features.admin.diagnostics_admin_routes
import backend.api.features.admin.execution_analytics_routes
import backend.api.features.admin.impersonation_admin_routes
import backend.api.features.admin.memory_admin_routes
import backend.api.features.admin.oauth_admin_routes
import backend.api.features.admin.org_access_admin_routes
import backend.api.features.admin.org_customer_setup_admin_routes
import backend.api.features.admin.org_plan_admin_routes
import backend.api.features.admin.platform_cost_routes
import backend.api.features.admin.rate_limit_admin_routes
import backend.api.features.admin.store_admin_routes
import backend.api.features.admin.test_data_routes
import backend.api.features.admin.user_admin_routes
import backend.api.features.anthropic_relay.routes as anthropic_relay_routes
import backend.api.features.api_keys.routes as api_keys_routes
import backend.api.features.auth_email.routes as auth_email_routes
import backend.api.features.billing.credits.routes as credits_routes
import backend.api.features.billing.subscriptions.routes as subscriptions_routes
import backend.api.features.blocks.routes as blocks_routes
import backend.api.features.briefings.routes
import backend.api.features.builder
import backend.api.features.builder.routes
import backend.api.features.chat.at_reset as chat_at_reset
import backend.api.features.chat.continuation as chat_continuation
import backend.api.features.chat.feedback as chat_feedback
import backend.api.features.chat.routes as chat_routes
import backend.api.features.chat.share as chat_share
import backend.api.features.chat.speech as chat_speech
import backend.api.features.desktop_preview
import backend.api.features.experiments
import backend.api.features.experts.routes as experts_routes
import backend.api.features.experts.routine_routes as routine_routes
import backend.api.features.experts.team_expert_routes as team_expert_routes
import backend.api.features.feature_flags.routes as feature_flags_routes
import backend.api.features.feedback_prompts.routes as feedback_prompt_routes
import backend.api.features.graph_executions.review.routes
import backend.api.features.graph_executions.routes as graph_executions_routes
import backend.api.features.graphs.routes as graphs_routes
import backend.api.features.home.routes as home_routes
import backend.api.features.library.db
import backend.api.features.library.model
import backend.api.features.library.routes
import backend.api.features.local_executor.routes as local_executor_routes
import backend.api.features.mailerlite.routes as mailerlite_routes
import backend.api.features.mcp.routes as mcp_routes
import backend.api.features.memory.routes as memory_routes
import backend.api.features.oauth
import backend.api.features.onboarding.routes as onboarding_routes
import backend.api.features.onboarding_dump.routes as onboarding_dump_routes
import backend.api.features.onboarding_dump.voice_handoff as voice_handoff
import backend.api.features.orgs.grant_routes
import backend.api.features.orgs.invitation_routes
import backend.api.features.orgs.invitee_routes
import backend.api.features.orgs.plan_status_routes
import backend.api.features.orgs.routes as org_routes
import backend.api.features.orgs.team_routes
import backend.api.features.orgs.team_use_routes
import backend.api.features.otto.routes
import backend.api.features.platform_config.routes as platform_config_routes
import backend.api.features.platform_linking.routes
import backend.api.features.postmark.postmark
import backend.api.features.push.routes as push_routes
import backend.api.features.schedules.routes as schedules_routes
import backend.api.features.search.routes as search_routes
import backend.api.features.skill_learning.routes as skill_learning_routes
import backend.api.features.skills.routes as skills_routes
import backend.api.features.store.model
import backend.api.features.store.routes
import backend.api.features.store.skill_routes
import backend.api.features.subscription_activation_routes as subscription_activation_routes
import backend.api.features.subscription_trial_routes as subscription_trial_routes
import backend.api.features.user.routes as user_routes
import backend.api.features.workspace.folder_routes as workspace_folder_routes
import backend.api.features.workspace.routes as team_routes
import backend.data.autopilot_migrate
import backend.data.block
import backend.data.db
import backend.data.graph
import backend.data.llm_registry
import backend.data.org_migration
import backend.data.redis_client
import backend.data.user
import backend.integrations.webhooks.utils
import backend.util.service
import backend.util.settings
from backend.api.features.library.triggers import pruning_detached_webhooks
from backend.api.org_rollout import install_org_rollout_boundary
from backend.api.session_auth import require_active_auth_session
from backend.api.utils.exceptions import add_exception_handlers
from backend.api.utils.uvicorn_options import rest_api_uvicorn_options
from backend.copilot.bot.adapters.base import WebhookAdapter
from backend.copilot.bot.bot_backend import BotBackend
from backend.copilot.bot.webhook_routes import (
    register_webhook_adapters,
    run_webhook_adapter_startup,
)
from backend.data.llm_registry.llm_models import DEFAULT_LLM_MODEL
from backend.data.model import Credentials
from backend.executor.direct_block_execution import start_run_parent, stop_run_parent
from backend.integrations.providers import ProviderName
from backend.monitoring.instrumentation import instrument_fastapi, start_metrics_server
from backend.util.cloud_storage import shutdown_cloud_storage_handler
from backend.util.process import freeze_startup_heap
from backend.util.request_credentials import remember_request_credentials
from backend.util.service import UnhealthyServiceError
from backend.util.workspace_storage import shutdown_workspace_storage

from .external.fastapi_app import external_api
from .external.v1.app import v1_app
from .external.v2.app import v2_app
from .external.v2.mcp_host import MCPHostMiddleware, resource_url
from .external.v2.mcp_server import (
    WELL_KNOWN_PROTECTED_RESOURCE_PATH,
    mcp_mount,
    protected_resource_metadata,
)
from .features.analytics import router as analytics_router
from .features.integrations.router import router as integrations_router
from .features.integrations.shared_credentials_routes import (
    router as shared_credentials_router,
)
from .features.integrations.sign_in_connection import sign_in_connection_router
from .features.oauth_metadata import (
    WELL_KNOWN_AUTHORIZATION_SERVER_PATH,
    AuthorizationServerMetadata,
    authorization_server_metadata,
)
from .features.oauth_registration import register_client
from .middleware.analytics import AnalyticsContextMiddleware
from .middleware.body_limit import RequestBodyLimitMiddleware
from .middleware.compression import BoundedGZipMiddleware
from .middleware.request_scopes import RequestScopesMiddleware
from .middleware.security import SecurityHeadersMiddleware
from .utils.auth_before_body import check_token_before_body
from .utils.cors import build_cors_params
from .utils.openapi import sort_openapi

settings = backend.util.settings.Settings()
logger = logging.getLogger(__name__)

logging.getLogger("autogpt_libs").setLevel(logging.INFO)

# Backing client for webhook chat adapters (Slack Events API, etc.) whose routes
# mount on this API. Owned at module level so `lifespan_context` can close it on
# shutdown; the routes themselves are mounted further down once `app` exists.
_webhook_bot_backend = BotBackend()
# Filled once the routes are mounted below; the lifespan runs their startup hooks.
_webhook_adapters: list[WebhookAdapter] = []


@contextlib.asynccontextmanager
async def lifespan_context(app: fastapi.FastAPI):
    verify_auth_settings()

    await backend.data.db.connect()
    # Eager connect to fail-fast if Redis is unreachable.
    await backend.data.redis_client.get_redis_async()

    # Configure thread pool for FastAPI sync operation performance
    # CRITICAL: FastAPI automatically runs ALL sync functions in this thread pool:
    # - Any endpoint defined with 'def' (not async def)
    # - Any dependency function defined with 'def' (not async def)
    # - Manual run_in_threadpool() calls (like JWT decoding)
    # Default pool size is only 40 threads, causing bottlenecks under high concurrency
    config = backend.util.settings.Config()
    try:
        import anyio.to_thread

        anyio.to_thread.current_default_thread_limiter().total_tokens = (
            config.fastapi_thread_pool_size
        )
        logger.info(
            f"Thread pool size set to {config.fastapi_thread_pool_size} for sync endpoint/dependency performance"
        )
    except (ImportError, AttributeError) as e:
        logger.warning(f"Could not configure thread pool size: {e}")
        # Continue without thread pool configuration

    # Ensure SDK auto-registration is patched before initializing blocks
    from backend.sdk.registry import AutoRegistry

    AutoRegistry.patch_integrations()

    # Register managed credential providers (e.g. AgentMail)
    from backend.integrations.managed_providers import register_all

    register_all()

    await backend.data.block.initialize_blocks()

    await _run_data_migrations()

    # Fail-hard: the catalog is load-bearing — a broken load stops the boot.
    backend.data.llm_registry.load_catalog()

    freeze_startup_heap()

    # Off the boot path: a chat platform that is slow or down must not delay
    # or stop the API from serving.
    webhook_startup = asyncio.create_task(
        run_webhook_adapter_startup(_webhook_adapters)
    )

    try:
        # Voice calls' hand-offs nobody is polling, where this deployment has
        # a relay; stopped before Redis and the database close.
        async with mcp_mount.running(), voice_handoff.sweeping():
            yield
    finally:
        webhook_startup.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await webhook_startup

    try:
        from backend.api.features.integrations.codex import codex_login_coordinator

        await codex_login_coordinator.shutdown()
    except Exception:
        logger.warning("Codex login coordinator shutdown failed", exc_info=True)

    try:
        await shutdown_cloud_storage_handler()
    except Exception as e:
        logger.warning(f"Error shutting down cloud storage handler: {e}")

    try:
        await shutdown_workspace_storage()
    except Exception as e:
        logger.warning(f"Error shutting down workspace storage: {e}")

    # Each cleanup is wrapped so one failure doesn't block the rest. The
    # Redis close in particular silences asyncio's "Unclosed ClusterNode"
    # GC warning at interpreter shutdown.
    try:
        await _webhook_bot_backend.close()
    except Exception:
        logger.warning("webhook BotBackend.close() failed", exc_info=True)

    try:
        await backend.data.redis_client.disconnect_async()
    except Exception:
        logger.warning("redis_client.disconnect_async failed", exc_info=True)

    try:
        await backend.data.db.disconnect()
    except Exception:
        logger.warning("db.disconnect failed", exc_info=True)


async def _run_data_migrations() -> None:
    """Run the start-up data migrations, logging any that fails and going on.

    Each is idempotent and runs again on the next start, so none stops the boot.
    """
    migrations: list[tuple[str, Callable[[], Awaitable[object]]]] = [
        ("user integrations", backend.data.user.migrate_and_encrypt_user_integrations),
        (
            "LLM models",
            lambda: backend.data.graph.migrate_llm_models(DEFAULT_LLM_MODEL),
        ),
        (
            "legacy triggered graphs",
            backend.integrations.webhooks.utils.migrate_legacy_triggered_graphs,
        ),
        ("org bootstrap", backend.data.org_migration.run_migration),
        (
            # Bounded because this one loops: the first boot after the data
            # migration walks whatever it could not reach, a graph load and a
            # transaction each. Presets commit individually, so a timeout
            # defers the rest to the next boot.
            "triggered-preset inputs",
            lambda: asyncio.wait_for(
                backend.integrations.webhooks.utils.migrate_flat_triggered_preset_inputs(),
                timeout=30,
            ),
        ),
        (
            "Otto transport",
            lambda: asyncio.wait_for(
                backend.data.autopilot_migrate.migrate_autopilot_transport(apply=True),
                timeout=30,
            ),
        ),
    ]
    for name, migrate in migrations:
        try:
            await migrate()
        except asyncio.TimeoutError:
            # A bounded migration resumes on the next start; not worth an alert.
            logger.warning(f"Start-up data migration '{name}' timed out")
        except Exception:
            logger.error(f"Start-up data migration '{name}' failed", exc_info=True)


def custom_generate_unique_id(route: APIRoute):
    """Generate clean operation IDs for OpenAPI spec following the format:
    {method}{tag}{summary}
    """
    if not route.tags or not route.methods:
        return f"{route.name}"

    method = list(route.methods)[0].lower()
    first_tag = route.tags[0]
    if isinstance(first_tag, Enum):
        tag_str = first_tag.name
    else:
        tag_str = str(first_tag)

    tag = "".join(word.capitalize() for word in tag_str.split("_"))  # v1/v2

    summary = (
        route.summary if route.summary else route.name
    )  # need to be unique, a different version could have the same summary
    summary = "".join(word.capitalize() for word in str(summary).split("_"))

    if tag:
        return f"{method}{tag}{summary}"
    else:
        return f"{method}{summary}"


docs_url = (
    "/docs"
    if settings.config.app_env == backend.util.settings.AppEnvironment.LOCAL
    else None
)

app = fastapi.FastAPI(
    title="AutoGPT Agent Server",
    description=(
        "This server is used to execute agents that are created by the AutoGPT system."
    ),
    summary="AutoGPT Agent Server",
    version="0.1",
    lifespan=lifespan_context,
    docs_url=docs_url,
    generate_unique_id_function=custom_generate_unique_id,
)
install_org_rollout_boundary(app)

for authenticated_app in (app, external_api, v1_app, v2_app):
    authenticated_app.state.jwt_payload_validator = require_active_auth_session

# Innermost, so its 404 carries the others' headers and the body limit holds
# the scope whose path it changes. Serves the MCP server's own host.
app.add_middleware(MCPHostMiddleware)
# Next, so it sits inside the others and its 413 carries their headers. It
# covers the mounted apps too.
app.add_middleware(RequestBodyLimitMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
# Marks the PostHog events of an admin acting as a user, and joins a request's
# events to the browser's PostHog session.
app.add_middleware(AnalyticsContextMiddleware)
# Gives each request its own record of the scopes its context verified.
app.add_middleware(RequestScopesMiddleware)

# Add GZip compression middleware for large responses (like /api/blocks)
app.add_middleware(BoundedGZipMiddleware)
# Keeps each request's credentials for the error reports raised handling it.
remember_request_credentials(app)

# Add 401 responses to authenticated endpoints in OpenAPI spec
add_auth_responses_to_openapi(app)

# Sort OpenAPI schema to eliminate diff on refactors
sort_openapi(app, drops_expected=True)

# Add Prometheus instrumentation. The metrics are served by AgentServer.run on
# their own port, never on this public app.
instrument_fastapi(app, service_name="rest-api", expose_endpoint=False)


add_exception_handlers(
    app, server_error_detail=False, expose_missing_config_detail=True
)

app.include_router(
    backend.api.features.desktop_preview.router, tags=["v1"], prefix="/api"
)
app.include_router(subscription_trial_routes.router, prefix="/api")
app.include_router(account_deletion_routes.router, prefix="/api")
app.include_router(account_deletion_routes.status_router, prefix="/api")
app.include_router(subscription_activation_routes.router, prefix="/api")
app.include_router(
    api_keys_routes.router,
    tags=["v1", "api-keys"],
    prefix="/api/api-keys",
)
app.include_router(
    skills_routes.router,
    tags=["v1", "skills"],
    prefix="/api/skills",
)
app.include_router(
    schedules_routes.router,
    tags=["v1", "schedules"],
    prefix="/api",
)
app.include_router(
    graph_executions_routes.router,
    tags=["v1"],
    prefix="/api",
)
app.include_router(
    graphs_routes.router,
    tags=["v1", "graphs"],
    prefix="/api",
)
app.include_router(
    credits_routes.router,
    tags=["v1", "credits"],
    prefix="/api",
)
app.include_router(
    subscriptions_routes.router,
    tags=["v1", "credits"],
    prefix="/api",
)
app.include_router(
    blocks_routes.router,
    tags=["v1"],
    prefix="/api",
)
app.include_router(
    onboarding_routes.router,
    tags=["v1"],
    prefix="/api",
)
app.include_router(
    user_routes.router,
    tags=["v1"],
    prefix="/api",
)
app.include_router(
    auth_email_routes.auth_email_router,
    prefix="/api/auth/email",
    tags=["auth-email"],
)
app.include_router(
    sign_in_connection_router,
    prefix="/api/auth",
    tags=["integrations"],
)
# Before the integrations router, whose `/{provider}/...` routes would
# otherwise match these paths first.
app.include_router(
    shared_credentials_router,
    prefix="/api/integrations",
    tags=["v1", "integrations"],
)
app.include_router(
    integrations_router,
    prefix="/api/integrations",
    tags=["v1", "integrations"],
)
app.include_router(
    analytics_router,
    prefix="/api/analytics",
    tags=["analytics"],
)
app.include_router(
    backend.api.features.experiments.router,
    prefix="/api/experiments",
    tags=["experiments"],
)
app.include_router(
    backend.api.features.store.routes.router, tags=["v2"], prefix="/api/store"
)
app.include_router(
    backend.api.features.store.skill_routes.router,
    tags=["v2"],
    prefix="/api/store/skills",
)
app.include_router(
    backend.api.features.builder.routes.router, tags=["v2"], prefix="/api/builder"
)
app.include_router(
    backend.api.features.admin.store_admin_routes.router,
    tags=["v2", "admin"],
    prefix="/api/store",
)
app.include_router(
    backend.api.features.admin.credit_admin_routes.router,
    tags=["v2", "admin"],
    prefix="/api/credits",
)
app.include_router(
    backend.api.features.admin.diagnostics_admin_routes.router,
    tags=["v2", "admin"],
    prefix="/api",
)
app.include_router(
    backend.api.features.admin.execution_analytics_routes.router,
    tags=["v2", "admin"],
    prefix="/api/executions",
)
app.include_router(
    backend.api.features.admin.impersonation_admin_routes.router,
    tags=["v2", "admin"],
    prefix="/api",
)
app.include_router(
    backend.api.features.admin.rate_limit_admin_routes.router,
    tags=["v2", "admin"],
    prefix="/api/copilot",
)
app.include_router(
    backend.api.features.admin.platform_cost_routes.router,
    tags=["v2", "admin"],
    prefix="/api/admin",
)
app.include_router(
    backend.api.features.admin.bot_analytics_routes.router,
    tags=["v2", "admin"],
    prefix="/api/admin",
)
app.include_router(
    backend.api.features.admin.block_cost_admin_routes.router,
    tags=["v2", "admin"],
    prefix="/api",
)
app.include_router(
    backend.api.features.admin.memory_admin_routes.router,
    tags=["v2", "admin"],
    prefix="/api",
)
app.include_router(
    backend.api.features.admin.oauth_admin_routes.router,
    tags=["v2", "admin"],
    prefix="/api/oauth",
)
app.include_router(
    backend.api.features.admin.user_admin_routes.router,
    tags=["admin"],
    prefix="/api",
)
app.include_router(
    backend.api.features.admin.org_access_admin_routes.router,
    tags=["admin"],
    prefix="/api",
)
app.include_router(
    backend.api.features.admin.org_customer_setup_admin_routes.router,
    tags=["admin"],
    prefix="/api",
)
app.include_router(
    backend.api.features.admin.customer_history_admin_routes.router,
    tags=["admin"],
    prefix="/api",
)
app.include_router(
    backend.api.features.admin.org_plan_admin_routes.router,
    tags=["admin"],
    prefix="/api",
)
app.include_router(
    backend.api.features.admin.access_block_admin_routes.router,
    tags=["admin"],
    prefix="/api",
)
# Dev-only surface: the test-data seeder is never mounted outside a local
# app_env, matching how docs_url is gated above. The runtime
# `_guard_local_only` check stays as defense-in-depth for LOCAL+CLOUD drift.
if settings.config.app_env == backend.util.settings.AppEnvironment.LOCAL:
    app.include_router(
        backend.api.features.admin.test_data_routes.router,
        tags=["v2", "admin"],
        prefix="/api",
    )
app.include_router(
    backend.api.features.graph_executions.review.routes.router,
    tags=["v2", "executions", "review"],
    prefix="/api/review",
)
app.include_router(
    backend.api.features.briefings.routes.router,
    prefix="/api",
)
app.include_router(
    backend.api.features.library.routes.router, tags=["v2"], prefix="/api/library"
)
app.include_router(experts_routes.public_router, tags=["v2", "experts"], prefix="/api")
app.include_router(experts_routes.router, tags=["v2", "experts"], prefix="/api")
app.include_router(
    routine_routes.account_router, tags=["v2", "routines"], prefix="/api"
)
app.include_router(memory_routes.router, tags=["v2", "memory"], prefix="/api")
app.include_router(
    skill_learning_routes.router, tags=["v2", "skill-learning"], prefix="/api"
)
app.include_router(home_routes.router, prefix="/api")
app.include_router(feature_flags_routes.router, prefix="/api")
app.include_router(platform_config_routes.router, prefix="/api")
app.include_router(anthropic_relay_routes.router, prefix="/api")
app.include_router(
    backend.api.features.otto.routes.router, tags=["v2", "otto"], prefix="/api/otto"
)

app.include_router(
    onboarding_dump_routes.router,
    tags=["v1", "onboarding"],
    prefix="/api",
)
app.include_router(
    backend.api.features.postmark.postmark.router,
    tags=["v1", "email"],
    prefix="/api/email",
)
app.include_router(
    mailerlite_routes.router,
    tags=["v1", "email"],
    prefix="/api/email",
)
app.include_router(
    chat_routes.router,
    tags=["v2", "chat"],
    prefix="/api/chat",
)
app.include_router(
    chat_feedback.router,
    tags=["v2", "chat"],
    prefix="/api/chat",
)
app.include_router(
    chat_at_reset.router,
    tags=["v2", "chat"],
    prefix="/api/chat",
)
app.include_router(
    chat_continuation.router,
    tags=["v2", "chat"],
    prefix="/api/chat",
)
app.include_router(
    chat_speech.router,
    tags=["chat"],
    prefix="/api/chat",
)
app.include_router(
    chat_share.owner_router,
    tags=["v2", "chat", "share"],
    prefix="/api/chat",
)
app.include_router(
    chat_share.public_router,
    tags=["v2", "chat", "share", "public"],
    prefix="/api/public/shared/chats",
)
app.include_router(
    team_routes.router,
    tags=["workspace"],
    prefix="/api/workspace",
)
app.include_router(
    workspace_folder_routes.router,
    tags=["workspace"],
    prefix="/api/workspace",
)
app.include_router(
    mcp_routes.router,
    tags=["v2", "mcp"],
    prefix="/api/mcp",
)
app.include_router(
    backend.api.features.oauth.router,
    tags=["oauth"],
    prefix="/api/oauth",
)
app.include_router(
    org_routes.router,
    tags=["v2", "orgs"],
    prefix="/api/orgs",
)
app.include_router(
    backend.api.features.orgs.plan_status_routes.router,
    tags=["v2", "orgs"],
    prefix="/api/orgs",
)
app.include_router(
    backend.api.features.orgs.team_routes.router,
    tags=["v2", "orgs", "workspaces"],
    prefix="/api/orgs/{org_id}/workspaces",
)
app.include_router(
    backend.api.features.orgs.team_use_routes.router,
    tags=["v2", "orgs", "workspaces"],
    prefix="/api/orgs/{org_id}/workspaces",
)
app.include_router(
    team_expert_routes.router,
    tags=["v2", "orgs", "experts"],
    prefix="/api/orgs/{org_id}/workspaces",
)
app.include_router(
    backend.api.features.orgs.invitation_routes.org_router,
    tags=["v2", "orgs", "invitations"],
    prefix="/api/orgs/{org_id}/invitations",
)
app.include_router(
    backend.api.features.orgs.invitation_routes.router,
    tags=["v2", "invitations"],
    prefix="/api/invitations",
)
app.include_router(
    backend.api.features.orgs.invitee_routes.router,
    tags=["v2", "invitations"],
    prefix="/api/invitations",
)
app.include_router(
    backend.api.features.orgs.grant_routes.router,
    tags=["v2", "orgs", "grants"],
    prefix="/api/orgs/{org_id}",
)
app.include_router(
    feedback_prompt_routes.router,
    tags=["v2", "feedback-prompts"],
    prefix="/api/feedback-prompts",
)
app.include_router(
    push_routes.router,
    tags=["push"],
    prefix="/api/push",
)
app.include_router(
    search_routes.router,
    tags=["search"],
    prefix="/api/search",
)
app.include_router(
    backend.api.features.platform_linking.routes.router,
    tags=["platform-linking"],
    prefix="/api/platform-linking",
)

app.include_router(
    local_executor_routes.router,
    tags=["experimental", "local-executor"],
)

# Mount inbound routes for webhook-driven chat adapters (Slack Events API, …).
# No-op when no webhook platform is configured; errors surface at startup.
_webhook_adapters = register_webhook_adapters(app, _webhook_bot_backend)
app.mount("/external-api", external_api)
# No route of this app may start with /api/v<n>; rest_api_test.py checks it.
app.mount("/api/v2", v2_app)


@app.get(
    path=WELL_KNOWN_PROTECTED_RESOURCE_PATH,
    tags=["mcp"],
    dependencies=[],
    include_in_schema=False,
    # Absent members are left out: Claude Code rejects a null URL.
    response_model_exclude_none=True,
)
async def mcp_protected_resource_metadata(
    request: fastapi.Request,
) -> ProtectedResourceMetadata:
    """RFC 9728 discovery for the MCP server, which must answer at the origin
    root — FastMCP serves its copy inside the `/mcp` mount, where no client
    looks. On the server's own host it names that host's URL."""
    return protected_resource_metadata(resource_url(request.scope))


@app.get(
    path=WELL_KNOWN_AUTHORIZATION_SERVER_PATH,
    tags=["oauth"],
    dependencies=[],
    include_in_schema=False,
    # Absent members are left out: Claude Code rejects a null URL.
    response_model_exclude_none=True,
)
async def oauth_authorization_server_metadata() -> AuthorizationServerMetadata:
    """RFC 8414 discovery for the OAuth provider, at the issuer the MCP
    server's resource metadata names."""
    return authorization_server_metadata(
        token_path=app.url_path_for(backend.api.features.oauth.token.__name__),
        registration_path=app.url_path_for(register_client.__name__),
    )


# The process alone. Liveness probes and the load balancer call this, so a
# database outage must not fail it; /health/ready checks the database.
@app.get(path="/health", tags=["health"], dependencies=[])
async def health():
    if not backend.data.db.is_connected():
        raise UnhealthyServiceError("Database is not connected")
    return {"status": "healthy"}


HEALTH_READY_DB_TIMEOUT_SECONDS = 2.0


@app.get(
    path="/health/ready",
    tags=["health"],
    dependencies=[],
    include_in_schema=False,
)
async def health_ready():
    """Whether this process can query the database now, for a readiness probe
    that should take the pod out of service while it can't."""
    if backend.data.db.is_connected() and await _database_answers():
        return {"status": "healthy"}
    # The cause is logged, not returned: it can name the database host and port.
    return JSONResponse(
        {"status": "unhealthy", "detail": "database unavailable"}, status_code=503
    )


async def _database_answers() -> bool:
    try:
        rows = await asyncio.wait_for(
            backend.data.db.query_raw_with_schema("SELECT 1 as health_check"),
            timeout=HEALTH_READY_DB_TIMEOUT_SECONDS,
        )
    except Exception as e:
        logger.warning(f"Readiness check: the database probe failed: {e!r}")
        return False
    if rows and rows[0].get("health_check") == 1:
        return True
    logger.warning(f"Readiness check: the database probe returned {rows!r}")
    return False


# After the last route: a route added below this wouldn't check its token first.
check_token_before_body(app)


async def _test_request_context(
    user_id: str, *, allow_missing: bool = False
) -> RequestContext:
    membership = await backend.data.db.prisma.orgmember.find_first(
        where={
            "userId": user_id,
            "isOwner": True,
            "status": "ACTIVE",
            "Org": {"isPersonal": True, "deletedAt": None},
        },
        order={"createdAt": "asc"},
    )
    if membership is None:
        if allow_missing:
            # An account with no organization left, as a test's clean-up
            # meets one: no scope a request could resolve, so none of the
            # personal-scope facts, and in_own_personal_scope() is False.
            return RequestContext(
                user_id=user_id,
                org_id=f"missing-test-org-{user_id}",
                team_id=None,
                is_org_owner=False,
                is_org_admin=False,
                is_org_billing_manager=False,
                is_team_admin=False,
                is_team_billing_manager=False,
                seat_status="NONE",
            )
        raise RuntimeError(f"Test user {user_id} has no active organization")
    # In the personal org's default team, as get_request_context resolves it
    # for a signed-in request with no headers, with the facts that make it the
    # caller's own personal scope (RequestContext.in_own_personal_scope).
    default_member = await default_team_membership(user_id, membership.orgId)
    return RequestContext(
        user_id=user_id,
        org_id=membership.orgId,
        team_id=default_member.teamId if default_member else None,
        is_org_owner=membership.isOwner,
        is_org_admin=membership.isAdmin,
        is_org_billing_manager=membership.isBillingManager,
        is_team_admin=bool(default_member and default_member.isAdmin),
        is_team_billing_manager=bool(
            default_member and default_member.isBillingManager
        ),
        seat_status="ACTIVE",
        org_is_personal=True,
        team_is_default=default_member is not None,
    )


class AgentServer(backend.util.service.AppProcess):
    def before_threads(self):
        start_run_parent()

    def cleanup(self):
        stop_run_parent()

    def run(self):
        cors_params = build_cors_params(
            settings.config.backend_cors_allow_origins,
            settings.config.app_env,
        )

        server_app = starlette.middleware.cors.CORSMiddleware(
            app=app,
            **cors_params,
            allow_credentials=True,
            allow_methods=["*"],  # Allows all methods
            allow_headers=["*"],  # Allows all headers
            expose_headers=["X-Error-Code"],
        )

        # Only add debug in local environment (not supported in all uvicorn versions)
        if settings.config.app_env == backend.util.settings.AppEnvironment.LOCAL:
            import os

            # Enable asyncio debug mode via environment variable
            os.environ["PYTHONASYNCIODEBUG"] = "1"

        # This process's metrics, the mounted external API's included.
        start_metrics_server(settings.config.agent_api_metrics_port)

        # Configure uvicorn with performance optimizations from Kludex FastAPI tips
        uvicorn.run(app=server_app, **rest_api_uvicorn_options(settings.config))

    @staticmethod
    async def test_execute_graph(
        graph_id: str,
        user_id: str,
        graph_version: int | None = None,
        node_input: dict[str, Any] | None = None,
    ):
        ctx = await _test_request_context(user_id)
        return await graphs_routes.execute_graph(
            user_id=user_id,
            ctx=ctx,
            graph_id=graph_id,
            graph_version=graph_version,
            inputs=node_input or {},
            credentials_inputs={},
        )

    @staticmethod
    async def test_get_graph(
        graph_id: str,
        graph_version: int,
        user_id: str,
        for_export: bool = False,
    ):
        ctx = await _test_request_context(user_id, allow_missing=True)
        return await graphs_routes.get_graph(
            graph_id, user_id, ctx, graph_version, for_export
        )

    @staticmethod
    async def test_create_graph(
        create_graph: graphs_routes.CreateGraph,
        user_id: str,
    ):
        ctx = await _test_request_context(user_id)
        return await graphs_routes.create_new_graph(create_graph, user_id, ctx)

    @staticmethod
    async def test_get_graph_run_status(graph_exec_id: str, user_id: str):
        from backend.data.execution import get_graph_execution_meta

        execution = await get_graph_execution_meta(
            user_id=user_id, execution_id=graph_exec_id
        )
        if not execution:
            raise ValueError(f"Execution {graph_exec_id} not found")
        return execution.status

    @staticmethod
    async def test_delete_graph(graph_id: str, user_id: str):
        """Used for clean-up after a test run"""
        # The user may be gone already, with their organization and graphs;
        # then there is nothing left of theirs to delete.
        ctx = await _test_request_context(user_id, allow_missing=True)
        return await graphs_routes.delete_graph(
            graph_id, user_id, ctx, target_team_id=None
        )

    @staticmethod
    async def test_get_presets(user_id: str, page: int = 1, page_size: int = 10):
        ctx = await _test_request_context(user_id)
        return await backend.api.features.library.routes.presets.list_presets(
            user_id=user_id, ctx=ctx, page=page, page_size=page_size
        )

    @staticmethod
    async def test_get_preset(preset_id: str, user_id: str):
        ctx = await _test_request_context(user_id)
        return await backend.api.features.library.routes.presets.get_preset(
            preset_id=preset_id, user_id=user_id, ctx=ctx
        )

    @staticmethod
    async def test_create_preset(
        preset: backend.api.features.library.model.LibraryAgentPresetCreatable,
        user_id: str,
    ):
        ctx = await _test_request_context(user_id)
        return await backend.api.features.library.routes.presets.create_preset(
            preset=preset, user_id=user_id, ctx=ctx
        )

    @staticmethod
    async def test_update_preset(
        preset_id: str,
        preset: backend.api.features.library.model.LibraryAgentPresetUpdatable,
        user_id: str,
    ):
        ctx = await _test_request_context(user_id)
        return await backend.api.features.library.routes.presets.update_preset(
            preset_id=preset_id, preset=preset, user_id=user_id, ctx=ctx
        )

    @staticmethod
    async def test_delete_preset(preset_id: str, user_id: str):
        ctx = await _test_request_context(user_id)
        # What the route leaves for after its answer (deregistering the
        # webhook) runs before this returns.
        async with pruning_detached_webhooks(user_id) as detached:
            return await backend.api.features.library.routes.presets.delete_preset(
                preset_id=preset_id, detached=detached, user_id=user_id, ctx=ctx
            )

    @staticmethod
    async def test_execute_preset(
        preset_id: str,
        user_id: str,
        inputs: dict[str, Any] | None = None,
    ):
        ctx = await _test_request_context(user_id)
        return await backend.api.features.library.routes.presets.execute_preset(
            preset_id=preset_id,
            user_id=user_id,
            ctx=ctx,
            inputs=inputs or {},
            credential_inputs={},
        )

    @staticmethod
    async def test_create_store_listing(
        request: backend.api.features.store.model.StoreSubmissionRequest, user_id: str
    ):
        ctx = await _test_request_context(user_id)
        return await backend.api.features.store.routes.create_submission(
            request, user_id, ctx
        )

    ### ADMIN ###

    @staticmethod
    async def test_review_store_listing(
        request: backend.api.features.store.model.ReviewSubmissionRequest,
        user_id: str,
    ):
        return await backend.api.features.admin.store_admin_routes.review_submission(
            request.store_listing_version_id, request, user_id
        )

    @staticmethod
    async def test_create_credentials(
        user_id: str,
        provider: ProviderName,
        credentials: Credentials,
    ):
        from backend.api.features.integrations.router import (
            create_credentials,
            get_credential,
        )

        try:
            return await create_credentials(
                user_id=user_id, provider=provider, credentials=credentials
            )
        except Exception as e:
            logger.error(f"Error creating credentials: {e}")
            return await get_credential(
                provider=provider,
                user_id=user_id,
                cred_id=credentials.id,
            )

    def set_test_dependency_overrides(self, overrides: dict):
        app.dependency_overrides.update(overrides)

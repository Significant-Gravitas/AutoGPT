import logging
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, asynccontextmanager
from typing import TYPE_CHECKING, Concatenate, ParamSpec, TypeVar, cast

from prisma.enums import ContentType

from backend.api.features.experts import credentials as expert_credentials
from backend.api.features.experts import experts_db
from backend.api.features.experts import kickoff as experts_kickoff
from backend.api.features.experts import routine_jobs as experts_routine_jobs
from backend.api.features.experts import scheduling as experts_scheduling
from backend.api.features.experts import spend_approval as experts_spend_approval
from backend.api.features.experts import (
    team_expert_chats,
    team_expert_routines,
    team_routine_runs,
)
from backend.api.features.graph_executions.review.service import resume_answered_runs
from backend.api.features.graph_executions.sharing import (
    share_execution,
    unshare_execution,
)
from backend.api.features.library.db import (
    add_store_agent_to_library,
    bulk_move_agents_to_folder,
    create_folder,
    create_graph_in_library,
    create_library_agent,
    create_preset,
    delete_folder,
    get_folder,
    get_folder_agents_map,
    get_folder_scope,
    get_folder_tree,
    get_library_agent,
    get_library_agent_by_graph_id,
    get_library_agent_id_by_graph_id,
    get_library_agent_id_in_tenant,
    get_library_agent_refs_by_graph_ids,
    get_library_agent_scopes_by_any_id,
    get_preset,
    get_root_agent_summaries,
    list_folders,
    list_library_agents,
    list_presets,
    list_trigger_agents,
    move_folder,
    resolve_unique_library_agent_scope,
    update_folder,
    update_graph_in_library,
    update_library_agent,
)
from backend.api.features.library.triggers import (
    delete_preset_with_webhook_cleanup,
    setup_triggered_preset,
    update_triggered_preset,
)
from backend.api.features.onboarding_dump import db as onboarding_dump_db
from backend.api.features.orgs.db import (
    get_org_computers,
    get_shared_memory_hold_buffer,
    get_shared_memory_org_access,
    get_user_default_team,
    is_active_member,
    list_shared_memory_team_access,
    resolve_default_tenancy,
    resolve_member_tenancy,
)
from backend.api.features.search.embeddings import (
    cleanup_orphaned_embeddings,
    delete_content_embedding,
    get_content_embedding,
    get_embedding_stats,
    store_content_embedding,
)
from backend.api.features.search.hybrid_search import unified_hybrid_search
from backend.api.features.store import skill_db as marketplace_skill_db
from backend.api.features.store.db import (
    get_agent,
    get_available_graph,
    get_store_agent_by_version_id,
    get_store_agent_details,
    get_store_agents,
    get_verdict_notification_source_graph_id,
    is_verdict_notification_source_live,
)
from backend.api.features.store.embeddings import backfill_missing_embeddings
from backend.blocks import get_blocks
from backend.copilot import background_task_db
from backend.copilot import db as chat_db
from backend.copilot import participants_db as chat_participants_db
from backend.copilot.executor.utils import schedule_turn_if_live
from backend.copilot.scheduled_chats.forget import forget_scheduled_chat
from backend.copilot.scheduled_chats.service import record_scheduled_run
from backend.copilot.sharing.db import link_new_execution_to_chat_share
from backend.data import bot_analytics as bot_analytics_db
from backend.data import bot_installs as bot_installs_db
from backend.data import db
from backend.data import dream_pass as dream_pass_db
from backend.data import experiments as experiments_data
from backend.data import expert_tasks as expert_tasks_data
from backend.data import memory_schedule as memory_schedule_db
from backend.data import memory_scope as memory_scope_db
from backend.data import org_access as org_access_db
from backend.data import org_plan as org_plan_db
from backend.data import shared_credential_access
from backend.data import shared_credentials as shared_credentials_db
from backend.data import skill_deletion as skill_deletion_data
from backend.data import skill_learning as skill_learning_data
from backend.data import skill_publication as skill_publication_data
from backend.data import skill_reviews as skill_reviews_data
from backend.data import skill_use as skill_use_data
from backend.data import skill_versions as skill_versions_data
from backend.data import team_expert_connections
from backend.data.account_deletion import is_account_closed
from backend.data.account_erasure.request import stalled_user_ids
from backend.data.account_erasure.sweep import start_account_erasure_sweep
from backend.data.acting_for import ActingForMiddleware, acting_for_headers
from backend.data.activity_event import create_activity_event
from backend.data.alerts import (
    alert_condition_sources_are_live,
    count_alerts_sent_since,
    finalize_alert_delivery,
    finalize_briefing_delivery,
    get_alert_condition,
    get_alert_condition_source_graph_ids,
    get_briefing_alert_condition_scopes,
    get_briefing_alert_conditions,
    get_pending_alert_condition_scopes,
    get_pending_alert_conditions,
    get_stale_alert_condition_ids,
    get_users_with_matured_alerts,
    mark_alert_conditions_deferred,
    raise_alert_condition,
    resolve_alert_condition,
    resolve_alert_conditions_by_ids,
    resolve_alert_conditions_for_scopes,
)
from backend.data.analytics import (
    get_accuracy_trends_and_alerts,
    get_marketplace_graphs_for_monitoring,
)
from backend.data.auth.oauth import cleanup_expired_oauth_tokens
from backend.data.auth.session import is_auth_session_active
from backend.data.auth_ip_events import (
    delete_expired_ip_events,
    find_accounts_sharing_an_ip,
)
from backend.data.block import (
    get_blocks_needing_optimization,
    update_block_optimized_description,
)
from backend.data.briefing import (
    create_briefing,
    get_briefing_for_date,
    get_latest_briefings,
    mark_briefing_delivered,
    update_briefing_content,
)
from backend.data.briefing_data import (
    count_active_agents,
    count_scheduled_agents,
    get_agent_period_stats,
    get_briefing_credit_balance,
    get_briefing_resource_scopes,
    get_top_scored_runs,
)
from backend.data.company_profile import get_company_profile
from backend.data.cookie_consent import get_cookie_marketing_consent
from backend.data.credit import (
    UsageTransactionMetadata,
    get_recent_daily_spend,
    get_user_credit_model,
    reconcile_stripe_tier_for_user,
    sync_subscription_from_stripe,
)
from backend.data.db_errors import tracking_writes
from backend.data.execution import (
    create_graph_execution,
    get_block_error_stats,
    get_child_graph_executions,
    get_execution_kv_data,
    get_execution_outputs_by_node_exec_id,
    get_frequently_executed_graphs,
    get_graph_execution,
    get_graph_execution_meta,
    get_graph_execution_status,
    get_graph_executions,
    get_graph_executions_count,
    get_latest_node_execution,
    get_node_execution,
    get_node_executions,
    get_schedules_run_since,
    get_started_safe_mode,
    get_unfinished_child_graph_execution_ids,
    has_exact_graph_execution_scope,
    mark_node_executions_moderated,
    set_execution_kv_data,
    update_graph_execution_start_time,
    update_graph_execution_stats,
    update_graph_execution_status,
    update_node_execution_status,
    update_node_execution_status_batch,
    upsert_execution_input,
    upsert_execution_output,
)
from backend.data.expert_notifications import (
    is_chat_muted,
    is_expert_muted,
    is_graph_execution_muted,
)
from backend.data.feedback_prompts import claim_feedback_prompt, count_feedback_prompts
from backend.data.graph import (
    get_connected_output_nodes,
    get_copied_graph_ids,
    get_graph,
    get_graph_metadata,
    get_graph_settings,
    get_node,
    get_owned_graph_scopes,
    get_store_listed_graphs,
    get_team_expert_graph_settings,
    is_graph_version_owner,
    reads_as_owner,
    validate_graph_execution_permissions,
)
from backend.data.human_review import (
    cancel_pending_reviews_for_execution,
    check_approval,
    claim_approved_review,
    delete_review_as_read,
    delete_review_by_node_exec_id,
    get_or_create_human_review,
    get_pending_reviews_for_chat_session,
    get_pending_reviews_for_execution,
    get_pending_reviews_for_user,
    get_reviews_by_node_exec_ids,
    get_waiting_card_chat,
    get_waiting_review_ids_for_execution,
    has_pending_reviews_for_graph_exec,
    process_all_reviews_for_execution,
    release_review_claim,
    reopen_review,
    update_review_processed_status,
)
from backend.data.mobile_live_activity import (
    delete_gone_live_activities,
    delete_live_activities,
    get_live_activities,
)
from backend.data.mobile_push_device import (
    delete_mobile_push_device,
    delete_mobile_push_devices_by_token,
    get_deliverable_mobile_push_devices,
    register_mobile_push_device,
)
from backend.data.onboarding import increment_onboarding_runs
from backend.data.org_credit import get_org_credits as _get_org_credits_raw
from backend.data.org_credit import get_personal_org_owner
from backend.data.org_credit import spend_org_credits as _spend_org_credits_raw
from backend.data.platform_cost import log_platform_cost
from backend.data.posthog_lifecycle_sync import (
    request_posthog_lifecycle_sync,
    start_posthog_lifecycle_sweep,
)
from backend.data.pro_activation import get_usage_activation_state
from backend.data.product_mail_audience import get_product_mail_standing
from backend.data.push_subscription import (
    cleanup_failed_subscriptions,
    delete_push_subscription,
    get_user_push_subscriptions,
    increment_fail_count,
)
from backend.data.scoped_writes import (
    ScopedWriteRefused,
    checked_in_call,
    checks_where_it_writes,
)
from backend.data.stripe_reconciliation import reconcile_all_stripe_tiers
from backend.data.subscription_trial import (
    get_subscription_trial,
    list_trials_ending_unrenewed,
    record_subscription_trial_cost,
)
from backend.data.tenancy import has_live_resource_access, has_live_tenancy
from backend.data.top_up_reconciliation import run_top_up_reconciliation
from backend.data.understanding import (
    get_business_understanding,
    upsert_business_understanding,
)
from backend.data.user import (
    claim_welcome_email,
    get_account_created_at,
    get_active_user_ids_in_timerange,
    get_auth_user_flag_fields,
    get_billing_email_recipient,
    get_briefing_candidate,
    get_briefing_candidates,
    get_near_expiry_oauth_credentials,
    get_user_by_id,
    get_user_credentials,
    get_user_default_chat_route,
    get_user_email_by_id,
    get_user_email_verification,
    get_user_integrations,
    get_user_notification_preference,
    get_user_personal_organization_id,
    get_user_subscription_tier,
    heal_orphaned_auth_identities,
    is_auth_user_banned,
    is_marketing_opted_out,
    release_welcome_email,
    set_user_credentials,
    update_user_integrations,
)
from backend.data.workspace import (
    count_workspace_files,
    create_workspace_file,
    get_or_create_workspace,
    get_workspace_file,
    get_workspace_file_by_path,
    get_workspace_total_size,
    list_workspace_files,
    resolve_expert_workspace_scope,
    soft_delete_workspace_file,
)
from backend.data.workspace_folder import list_workspace_folders
from backend.data.workspace_skill import (
    publish_workspace_skill_file,
    skill_root_has_room,
)
from backend.notifications import review_alerts
from backend.notifications.trial import send_trial_last_calls
from backend.platform_linking import db as platform_linking_db
from backend.util.service import (
    AppService,
    AppServiceClient,
    UnhealthyServiceError,
    endpoint_to_sync,
    expose,
)
from backend.util.settings import Config

if TYPE_CHECKING:
    from fastapi import FastAPI

config = Config()
logger = logging.getLogger(__name__)
P = ParamSpec("P")
R = TypeVar("R")


SCOPED_WRITES: frozenset[str] = frozenset(
    {
        # A run's work: a node's output, its charge, the posts when it ends.
        "upsert_execution_output",
        "spend_credits",
        "spend_org_credits",
        # A run's public link, turned on and off by Otto's share_run and
        # unshare_run.
        "share_execution",
        "unshare_execution",
        "create_activity_event",
        "append_expert_run_message",
        # Otto's turns: their messages, and the chat's fields saved apart from
        # them (no new messages, or a scope change), the repairs to messages
        # already saved, a chat's title, a queued follow-up.
        "add_chat_message",
        "add_chat_messages_batch",
        "update_chat_session",
        "update_chat_message_stamps",
        "update_chat_message_tool_calls",
        "update_chat_session_title",
        "enqueue_background_followup",
        # Workspace files.
        "create_workspace_file",
        "publish_workspace_skill_file",
        "soft_delete_workspace_file",
        # The library and graph writes Otto's tools make (`copilot/tools`).
        "create_graph_in_library",
        "update_graph_in_library",
        "create_library_agent",
        "create_preset",
        "setup_triggered_preset",
        "update_triggered_preset",
        "delete_preset_with_webhook_cleanup",
        "create_folder",
        "update_folder",
        "move_folder",
        "delete_folder",
        "bulk_move_agents_to_folder",
        # Expert writes Otto's tools make: a routine set up, switched on or
        # off, an expert's soul rewritten, its skills named. Not every expert
        # write is on this list: hiring an expert or installing a workflow,
        # for two, isn't.
        "create_routine",
        "enable_routine",
        "disable_routine",
        "update_soul_if_current",
        "update_soul_fields_if_current",
        "add_expert_skill_name",
        "add_expert_skill_names",
        "remove_expert_skill_name",
    }
)
"""The writes made for someone that the database manager checks in the call
that makes them, when the call names the scope it writes for
(`backend.data.acting_for`): it takes the scope's locks, reads the caller's
access, writes and lets go, all in that call (`backend.data.scoped_writes`).
Every other call, and one of these that names no scope, runs as it is: a
close-out write such as a run's final status, stats or refund is made without
a scope on purpose, so it lands whatever the caller's access is by then."""

WRITES_CHECKED_WHERE_THEY_WRITE: frozenset[str] = frozenset(
    {
        "create_graph_in_library",
        "update_graph_in_library",
        "setup_triggered_preset",
        "update_triggered_preset",
        "delete_preset_with_webhook_cleanup",
        "enable_routine",
        "disable_routine",
    }
)
"""Writes on `SCOPED_WRITES` that do slow work outside the database: they
check credentials, refresh a token, register a webhook with its provider or a
routine's jobs with the scheduler before their database writes, and
deregister or delete them after. Their call's check is
the barrier each takes around its database writes alone
(`backend.data.scoped_writes.checked_writes`), not one around the whole call,
so that work runs under none of the scope's locks."""


async def _spend_credits(
    user_id: str,
    cost: int,
    metadata: UsageTransactionMetadata,
    fail_insufficient_credits: bool = True,
    transaction_key: str | None = None,
) -> int:
    user_credit_model = await get_user_credit_model(user_id)
    return await user_credit_model.spend_credits(
        user_id,
        cost,
        metadata,
        fail_insufficient_credits=fail_insufficient_credits,
        transaction_key=transaction_key,
    )


async def _get_credits(user_id: str) -> int:
    user_credit_model = await get_user_credit_model(user_id)
    return await user_credit_model.get_credits(user_id)


# Public aliases used by db_accessors.credit_db() when Prisma is connected
get_credits = _get_credits
spend_credits = _spend_credits


async def _store_content_embedding(
    content_type: ContentType,
    content_id: str,
    embedding: list[float],
    searchable_text: str,
    metadata: dict | None = None,
    user_id: str | None = None,
) -> bool:
    # Without the ``tx`` parameter, which can't cross the RPC boundary.
    return await store_content_embedding(
        content_type=content_type,
        content_id=content_id,
        embedding=embedding,
        searchable_text=searchable_text,
        metadata=metadata,
        user_id=user_id,
    )


async def _spend_org_credits(
    org_id: str,
    user_id: str,
    cost: int,
    metadata: UsageTransactionMetadata,
    team_id: str | None = None,
    fail_insufficient_credits: bool = True,
    transaction_key: str | None = None,
) -> int:
    return await _spend_org_credits_raw(
        org_id=org_id,
        user_id=user_id,
        amount=cost,
        team_id=team_id,
        metadata=metadata.model_dump(),
        fail_insufficient_credits=fail_insufficient_credits,
        transaction_key=transaction_key,
    )


async def _get_org_credits(org_id: str) -> int:
    return await _get_org_credits_raw(org_id)


# Public aliases used by db_accessors.credit_db() when Prisma is connected
get_org_credits = _get_org_credits
spend_org_credits = _spend_org_credits


class DatabaseManager(AppService):
    """Database connection pooling service.

    This service connects to the Prisma engine and exposes database
    operations via RPC endpoints. It acts as a centralized connection pool
    for all services that need database access.
    """

    @asynccontextmanager
    async def lifespan(self, app: "FastAPI"):
        async with super().lifespan(app):
            logger.info(f"[{self.service_name}] ⏳ Connecting to Database...")
            db.bound_pool_wait(db.DATABASE_MANAGER_POOL_WAIT_SECONDS)
            await db.connect()
            try:
                # Load the block registry before serving. The first RPC that needs a
                # block loads it otherwise, on this event loop, and every RPC waits.
                load_started = time.monotonic()
                block_count = len(get_blocks())
                logger.info(
                    f"[{self.service_name}] Loaded {block_count} blocks in "
                    f"{time.monotonic() - load_started:.1f}s"
                )

                logger.info(f"[{self.service_name}] ✅ Ready")
                yield
            finally:
                logger.info(f"[{self.service_name}] ⏳ Disconnecting Database...")
                await db.disconnect()

    async def health_check(self) -> str:
        if not db.is_connected():
            raise UnhealthyServiceError("Database is not connected")

        try:
            # Test actual database connectivity by executing a simple query
            # This will fail if Prisma query engine is not responding
            result = await db.query_raw_with_schema("SELECT 1 as health_check")
            if not result or result[0].get("health_check") != 1:
                raise UnhealthyServiceError("Database query test failed")
        except Exception as e:
            raise UnhealthyServiceError(f"Database health check failed: {e}")

        return await super().health_check()

    def answering_a_call(self) -> AbstractContextManager[None]:
        """Each call is answered tracking its writes: once one has landed, a
        busy pool is the call's error rather than "ask again", since sent
        again the call would write it twice (`db_errors.tracking_writes`)."""
        return tracking_writes()

    @classmethod
    def get_port(cls) -> int:
        return config.database_api_port

    call_middleware = (ActingForMiddleware,)

    @classmethod
    def _register_exception_handlers(cls, app: "FastAPI") -> None:
        super()._register_exception_handlers(app)
        # An answer, logged where it is made (`checked_in_call`).
        app.add_exception_handler(
            ScopedWriteRefused, cls._handle_internal_http_error(403, log_error=False)
        )

    @staticmethod
    def _(
        f: Callable[P, R], name: str | None = None
    ) -> Callable[Concatenate[object, P], R]:
        """
        Exposes a function as an RPC endpoint, and adds a virtual `self` param
        to the function's type so it can be bound as a method. One on
        `SCOPED_WRITES` is checked against the scope its call names, in the
        call (`checked_in_call`). The list holds RPC names: a function exposed
        under another *name* is listed under that one.
        """
        if name is not None:
            f.__name__ = name
        if f.__name__ in WRITES_CHECKED_WHERE_THEY_WRITE:
            f = checks_where_it_writes(f)
        elif f.__name__ in SCOPED_WRITES:
            f = checked_in_call(f)
        return cast(Callable[Concatenate[object, P], R], expose(f))

    is_auth_session_active = _(is_auth_session_active)

    # ============ Graph Executions ============ #
    get_child_graph_executions = _(get_child_graph_executions)
    get_unfinished_child_graph_execution_ids = _(
        get_unfinished_child_graph_execution_ids
    )
    get_graph_executions = _(get_graph_executions)
    get_graph_executions_count = _(get_graph_executions_count)
    get_schedules_run_since = _(get_schedules_run_since)
    get_graph_execution = _(get_graph_execution)
    has_exact_graph_execution_scope = _(has_exact_graph_execution_scope)
    get_graph_execution_meta = _(get_graph_execution_meta)
    get_graph_execution_status = _(get_graph_execution_status)
    create_graph_execution = _(create_graph_execution)
    # Otto's share_run and unshare_run tools, which run without Prisma.
    share_execution = _(share_execution)
    unshare_execution = _(unshare_execution)
    get_node_execution = _(get_node_execution)
    get_node_executions = _(get_node_executions)
    get_latest_node_execution = _(get_latest_node_execution)
    update_node_execution_status = _(update_node_execution_status)
    update_node_execution_status_batch = _(update_node_execution_status_batch)
    mark_node_executions_moderated = _(mark_node_executions_moderated)
    update_graph_execution_start_time = _(update_graph_execution_start_time)
    get_started_safe_mode = _(get_started_safe_mode)
    update_graph_execution_stats = _(update_graph_execution_stats)
    update_graph_execution_status = _(update_graph_execution_status)
    upsert_execution_input = _(upsert_execution_input)
    upsert_execution_output = _(upsert_execution_output)
    get_execution_outputs_by_node_exec_id = _(get_execution_outputs_by_node_exec_id)
    get_execution_kv_data = _(get_execution_kv_data)
    set_execution_kv_data = _(set_execution_kv_data)
    get_block_error_stats = _(get_block_error_stats)
    get_accuracy_trends_and_alerts = _(get_accuracy_trends_and_alerts)
    get_frequently_executed_graphs = _(get_frequently_executed_graphs)
    get_marketplace_graphs_for_monitoring = _(get_marketplace_graphs_for_monitoring)

    # ============ Graphs ============ #
    get_node = _(get_node)
    get_graph = _(get_graph)
    get_connected_output_nodes = _(get_connected_output_nodes)
    get_copied_graph_ids = _(get_copied_graph_ids)
    get_graph_metadata = _(get_graph_metadata)
    get_graph_settings = _(get_graph_settings)
    get_team_expert_graph_settings = _(get_team_expert_graph_settings)
    get_owned_graph_scopes = _(get_owned_graph_scopes)
    get_store_listed_graphs = _(get_store_listed_graphs)
    is_graph_version_owner = _(is_graph_version_owner)
    reads_as_owner = _(reads_as_owner)

    # ============ Credits ============ #
    spend_credits = _(_spend_credits, name="spend_credits")
    get_credits = _(_get_credits, name="get_credits")
    spend_org_credits = _(_spend_org_credits, name="spend_org_credits")
    get_org_credits = _(_get_org_credits, name="get_org_credits")
    get_personal_org_owner = _(get_personal_org_owner)

    # ============ User + Integrations ============ #
    get_user_by_id = _(get_user_by_id)
    # The scheduler routes unattended chats by the user's saved default.
    get_user_default_chat_route = _(get_user_default_chat_route)
    get_user_subscription_tier = _(get_user_subscription_tier)
    get_usage_activation_state = _(get_usage_activation_state)
    get_subscription_trial = _(get_subscription_trial)
    list_trials_ending_unrenewed = _(list_trials_ending_unrenewed)
    sync_subscription_from_stripe = _(sync_subscription_from_stripe)
    record_subscription_trial_cost = _(record_subscription_trial_cost)
    # The trial notices re-assert it on the events Meta is sent.
    get_cookie_marketing_consent = _(get_cookie_marketing_consent)
    # Exposed so Prisma-less workers (scheduler, copilot-executor) can build a
    # full flag context — see backend/util/feature_flag/__init__.py.
    get_auth_user_flag_fields = _(get_auth_user_flag_fields)
    # Background work skips a banned owner in Prisma-less workers too.
    is_auth_user_banned = _(is_auth_user_banned)
    # The websocket server has no Prisma of its own.
    is_account_closed = _(is_account_closed)
    # Exposed for the scheduler's auth-identity invariant monitor.
    heal_orphaned_auth_identities = _(heal_orphaned_auth_identities)
    # Exposed for the scheduler's report of activity by accounts without a plan.
    get_account_created_at = _(get_account_created_at)
    get_user_integrations = _(get_user_integrations)
    update_user_integrations = _(update_user_integrations)
    get_near_expiry_oauth_credentials = _(get_near_expiry_oauth_credentials)
    get_user_credentials = _(get_user_credentials)
    get_user_personal_organization_id = _(get_user_personal_organization_id)
    set_user_credentials = _(set_user_credentials)
    # A team's or an organization's connections, for SharedCredentialsStore.
    get_owner_credentials = _(shared_credentials_db.get_owner_credentials)
    get_owner_credential = _(shared_credentials_db.get_owner_credential)
    update_owner_credential = _(shared_credentials_db.update_owner_credential)
    get_near_expiry_shared_oauth_credentials = _(
        shared_credentials_db.get_near_expiry_shared_oauth_credentials
    )
    # A run's lookup of a team's or the organization's connection its starter
    # may use (backend.executor.run_credentials).
    get_usable_shared_credential = _(
        shared_credential_access.get_usable_shared_credential
    )
    # A turn's or run's connections as a team's expert
    # (backend.integrations.expert_connections).
    is_team_expert = _(team_expert_connections.is_team_expert)
    team_expert_actor = _(team_expert_connections.team_expert_actor)
    team_expert_of_chat = _(team_expert_connections.team_expert_of_chat)
    team_expert_connection_ids = _(team_expert_connections.team_expert_connection_ids)
    # A member's chat with a team's expert
    # (backend.api.features.experts.team_expert_chats).
    check_team_expert = _(team_expert_chats.check_team_expert)
    team_expert_autopilot_mode = _(team_expert_chats.team_expert_autopilot_mode)
    team_expert_with_workflows = _(team_expert_chats.team_expert_with_workflows)
    versions_given_to_team_expert = _(team_expert_chats.versions_given_to_team_expert)
    # What it does on its own, set up in a chat
    # (backend.api.features.experts.team_expert_routines).
    list_team_routines = _(team_expert_routines.list_team_routines)
    add_team_routine = _(team_expert_routines.add_team_routine)
    add_team_routine_switched_on = _(team_expert_routines.add_team_routine_switched_on)
    change_team_routine = _(team_expert_routines.change_team_routine)
    switch_team_routine_on = _(team_expert_routines.switch_team_routine_on)
    switch_team_routine_off = _(team_expert_routines.switch_team_routine_off)
    # Its runs (backend.api.features.experts.team_routine_runs).
    claim_due_team_routines = _(team_routine_runs.claim_due_team_routines)
    team_routine_to_run = _(team_routine_runs.team_routine_to_run)
    start_team_routine_once = _(team_routine_runs.start_team_routine_once)
    team_routine_not_started = _(team_routine_runs.team_routine_not_started)
    team_routine_result = _(team_routine_runs.team_routine_result)
    list_team_expert_connections = _(
        team_expert_connections.list_team_expert_connections
    )
    get_team_expert_connection = _(team_expert_connections.get_team_expert_connection)

    # ============ User Comms ============ #
    get_active_user_ids_in_timerange = _(get_active_user_ids_in_timerange)
    get_user_email_by_id = _(get_user_email_by_id)
    get_user_email_verification = _(get_user_email_verification)
    get_product_mail_standing = _(get_product_mail_standing)
    get_user_notification_preference = _(get_user_notification_preference)

    # ============ Human In The Loop ============ #
    cancel_pending_reviews_for_execution = _(cancel_pending_reviews_for_execution)
    check_approval = _(check_approval)
    claim_approved_review = _(claim_approved_review)
    delete_review_as_read = _(delete_review_as_read)
    delete_review_by_node_exec_id = _(delete_review_by_node_exec_id)
    get_or_create_human_review = _(get_or_create_human_review)
    get_pending_reviews_for_execution = _(get_pending_reviews_for_execution)
    get_pending_reviews_for_chat_session = _(get_pending_reviews_for_chat_session)
    get_pending_reviews_for_user = _(get_pending_reviews_for_user)
    get_reviews_by_node_exec_ids = _(get_reviews_by_node_exec_ids)
    get_waiting_card_chat = _(get_waiting_card_chat)
    get_waiting_review_ids_for_execution = _(get_waiting_review_ids_for_execution)
    has_pending_reviews_for_graph_exec = _(has_pending_reviews_for_graph_exec)
    resume_answered_runs = _(resume_answered_runs)
    process_all_reviews_for_execution = _(process_all_reviews_for_execution)
    release_review_claim = _(release_review_claim)
    reopen_review = _(reopen_review)
    update_review_processed_status = _(update_review_processed_status)

    # ============ Library ============ #
    list_library_agents = _(list_library_agents)
    add_store_agent_to_library = _(add_store_agent_to_library)
    get_library_agent_id_by_graph_id = _(get_library_agent_id_by_graph_id)
    get_library_agent_refs_by_graph_ids = _(get_library_agent_refs_by_graph_ids)
    resolve_unique_library_agent_scope = _(resolve_unique_library_agent_scope)
    create_graph_in_library = _(create_graph_in_library)
    create_library_agent = _(create_library_agent)
    get_library_agent = _(get_library_agent)
    get_library_agent_by_graph_id = _(get_library_agent_by_graph_id)
    get_library_agent_scopes_by_any_id = _(get_library_agent_scopes_by_any_id)
    get_library_agent_id_in_tenant = _(get_library_agent_id_in_tenant)
    update_library_agent = _(update_library_agent)
    update_graph_in_library = _(update_graph_in_library)
    validate_graph_execution_permissions = _(validate_graph_execution_permissions)
    setup_triggered_preset = _(setup_triggered_preset)
    update_triggered_preset = _(update_triggered_preset)
    delete_preset_with_webhook_cleanup = _(delete_preset_with_webhook_cleanup)
    get_preset = _(get_preset)
    create_preset = _(create_preset)
    list_presets = _(list_presets)
    list_trigger_agents = _(list_trigger_agents)

    create_folder = _(create_folder)
    list_folders = _(list_folders)
    get_folder = _(get_folder)
    get_folder_scope = _(get_folder_scope)
    get_folder_tree = _(get_folder_tree)
    update_folder = _(update_folder)
    move_folder = _(move_folder)
    delete_folder = _(delete_folder)
    bulk_move_agents_to_folder = _(bulk_move_agents_to_folder)
    get_folder_agents_map = _(get_folder_agents_map)
    get_root_agent_summaries = _(get_root_agent_summaries)

    # ============ Onboarding ============ #
    increment_onboarding_runs = _(increment_onboarding_runs)
    clear_brain_dump_audio_paths = _(
        onboarding_dump_db.clear_audio_paths, name="clear_brain_dump_audio_paths"
    )

    # ============ OAuth ============ #
    cleanup_expired_oauth_tokens = _(cleanup_expired_oauth_tokens)

    # ============ Sign-in IP log ============ #
    delete_expired_ip_events = _(delete_expired_ip_events)
    find_accounts_sharing_an_ip = _(find_accounts_sharing_an_ip)

    # ============ Store ============ #
    get_store_agents = _(get_store_agents)
    get_store_agent_details = _(get_store_agent_details)
    get_store_agent_by_version_id = _(get_store_agent_by_version_id)
    get_agent = _(get_agent)
    get_available_graph = _(get_available_graph)
    get_verdict_notification_source_graph_id = _(
        get_verdict_notification_source_graph_id
    )
    is_verdict_notification_source_live = _(is_verdict_notification_source_live)

    # ============ Search ============ #
    get_embedding_stats = _(get_embedding_stats)
    backfill_missing_embeddings = _(backfill_missing_embeddings)
    cleanup_orphaned_embeddings = _(cleanup_orphaned_embeddings)
    unified_hybrid_search = _(unified_hybrid_search)
    # The copilot executor indexes chat titles and workspace files.
    get_content_embedding = _(get_content_embedding)
    store_content_embedding = _(
        _store_content_embedding, name="store_content_embedding"
    )
    delete_content_embedding = _(delete_content_embedding)

    # ============ Alerts ============ #
    get_alert_condition = _(get_alert_condition)
    raise_alert_condition = _(raise_alert_condition)
    resolve_alert_condition = _(resolve_alert_condition)
    # The notification service drives the Alert and Briefing passes from here;
    # it owns no Prisma connection of its own.
    get_users_with_matured_alerts = _(get_users_with_matured_alerts)
    get_pending_alert_conditions = _(get_pending_alert_conditions)
    get_pending_alert_condition_scopes = _(get_pending_alert_condition_scopes)
    get_briefing_alert_condition_scopes = _(get_briefing_alert_condition_scopes)
    resolve_alert_conditions_for_scopes = _(resolve_alert_conditions_for_scopes)
    count_alerts_sent_since = _(count_alerts_sent_since)
    finalize_alert_delivery = _(finalize_alert_delivery)
    finalize_briefing_delivery = _(finalize_briefing_delivery)
    get_alert_condition_source_graph_ids = _(get_alert_condition_source_graph_ids)
    alert_condition_sources_are_live = _(alert_condition_sources_are_live)
    get_stale_alert_condition_ids = _(get_stale_alert_condition_ids)
    resolve_alert_conditions_by_ids = _(resolve_alert_conditions_by_ids)
    mark_alert_conditions_deferred = _(mark_alert_conditions_deferred)
    get_briefing_alert_conditions = _(get_briefing_alert_conditions)
    count_scheduled_agents = _(count_scheduled_agents)
    get_recent_daily_spend = _(get_recent_daily_spend)

    # ============ Chat Sharing ============ #
    # Exposed so the run_agent tool (running in the CoPilotExecutor
    # worker, which doesn't keep its own connected Prisma client) can
    # auto-link new executions into an already-shared chat without
    # crashing when its local Prisma engine is unconnected.
    link_new_execution_to_chat_share = _(link_new_execution_to_chat_share)

    # ============ Workspace ============ #
    count_workspace_files = _(count_workspace_files)
    create_workspace_file = _(create_workspace_file)
    publish_workspace_skill_file = _(publish_workspace_skill_file)
    skill_root_has_room = _(skill_root_has_room)
    get_or_create_workspace = _(get_or_create_workspace)
    get_workspace_file = _(get_workspace_file)
    get_workspace_file_by_path = _(get_workspace_file_by_path)
    get_workspace_total_size = _(get_workspace_total_size)
    list_workspace_files = _(list_workspace_files)
    list_workspace_folders = _(list_workspace_folders)
    soft_delete_workspace_file = _(soft_delete_workspace_file)
    resolve_expert_workspace_scope = _(resolve_expert_workspace_scope)

    # ============ Understanding ============ #
    get_business_understanding = _(get_business_understanding)
    upsert_business_understanding = _(upsert_business_understanding)

    # ============ Block Descriptions ============ #
    get_blocks_needing_optimization = _(get_blocks_needing_optimization)
    update_block_optimized_description = _(update_block_optimized_description)

    # ============ Platform Cost Tracking ============ #
    log_platform_cost = _(log_platform_cost)

    # ============ Activity Events ============ #
    create_activity_event = _(create_activity_event)

    # ============ Experiments ============ #
    # The copilot executor reads a user's stored tasks test arm here, and
    # enrols them on the first read (``copilot.tasks.gating``); it keeps no
    # Prisma connection.
    get_experiment_assignment = _(experiments_data.get_experiment_assignment)
    assign = _(experiments_data.assign)
    # A test account's arm for a flag, on a stack with no PostHog
    # (``util/feature_flag/account_arms.py``).
    get_stored_arm = _(experiments_data.get_stored_arm)

    # ============ Expert Tasks ============ #
    # The task keeper runs in the copilot executor, which keeps no Prisma
    # connection; it reads and writes tasks here via db_accessors.expert_tasks_db().
    create_expert_task = _(expert_tasks_data.create_expert_task)
    get_expert_task = _(expert_tasks_data.get_expert_task)
    list_expert_tasks = _(expert_tasks_data.list_expert_tasks)
    list_chat_tasks = _(expert_tasks_data.list_chat_tasks)
    list_pointer_tasks = _(expert_tasks_data.list_pointer_tasks)
    chat_task_watermark = _(expert_tasks_data.chat_task_watermark)
    update_expert_task = _(expert_tasks_data.update_expert_task)
    list_task_events = _(expert_tasks_data.list_task_events)
    cancel_chat_tasks = _(expert_tasks_data.cancel_chat_tasks)
    link_task = _(expert_tasks_data.link_task)
    update_task_link_state = _(expert_tasks_data.update_task_link_state)
    list_task_links = _(expert_tasks_data.list_task_links)
    find_task_by_link = _(expert_tasks_data.find_task_by_link)
    find_tasks_by_approvals = _(expert_tasks_data.find_tasks_by_approvals)
    read_task_asks = _(expert_tasks_data.read_task_asks)
    # Otto's task email: the notification service keeps no Prisma connection.
    list_task_email_users = _(expert_tasks_data.list_task_email_users)
    list_due_task_emails = _(expert_tasks_data.list_due_task_emails)
    record_task_emails_sent = _(expert_tasks_data.record_task_emails_sent)
    sent_chat_message_since = _(expert_tasks_data.sent_chat_message_since)
    # Before an alert email: a chat review alert leaves out task-held approvals,
    # and says when to hold it back for the keeper.
    sync_chat_review_alert = _(review_alerts.sync_chat_review_alert)

    # ============ Feedback Prompts ============ #
    claim_feedback_prompt = _(claim_feedback_prompt)
    count_feedback_prompts = _(count_feedback_prompts)

    # ============ Push Notifications ============ #
    get_user_push_subscriptions = _(get_user_push_subscriptions)
    delete_push_subscription = _(delete_push_subscription)
    increment_push_fail_count = _(
        increment_fail_count, name="increment_push_fail_count"
    )
    cleanup_failed_push_subscriptions = _(
        cleanup_failed_subscriptions, name="cleanup_failed_push_subscriptions"
    )
    register_mobile_push_device = _(register_mobile_push_device)
    get_deliverable_mobile_push_devices = _(get_deliverable_mobile_push_devices)
    delete_mobile_push_device = _(delete_mobile_push_device)
    delete_mobile_push_devices_by_token = _(delete_mobile_push_devices_by_token)
    get_live_activities = _(get_live_activities)
    delete_live_activities = _(delete_live_activities)
    delete_gone_live_activities = _(delete_gone_live_activities)
    is_expert_muted = _(is_expert_muted)
    is_chat_muted = _(is_chat_muted)
    is_graph_execution_muted = _(is_graph_execution_muted)

    # ============ Subscription Reconciliation ============ #
    reconcile_all_stripe_tiers = _(reconcile_all_stripe_tiers)
    run_top_up_reconciliation = _(run_top_up_reconciliation)
    # Per-user lazy reconcile, exposed so Prisma-less processes
    # (scheduler-server, copilot-executor) can self-heal a stale NO_TIER
    # row via db_accessors.credit_db() instead of crashing on direct Prisma.
    reconcile_stripe_tier_for_user = _(reconcile_stripe_tier_for_user)
    start_posthog_lifecycle_sweep = _(start_posthog_lifecycle_sweep)
    start_account_erasure_sweep = _(start_account_erasure_sweep)
    stalled_account_erasures = _(stalled_user_ids, name="stalled_account_erasures")
    request_posthog_lifecycle_sync = _(request_posthog_lifecycle_sync)
    send_trial_last_calls = _(send_trial_last_calls)

    # ============ Platform Linking ============ #
    # ============ Orgs ============ #
    get_user_default_team = _(get_user_default_team)
    get_personal_memory_organization = _(
        memory_scope_db.get_personal_memory_organization
    )
    register_memory_scope = _(memory_scope_db.register_memory_scope)
    query_org_access = _(org_access_db.query_org_access)
    query_own_org_access = _(org_access_db.query_own_org_access)
    query_org_plan_snapshot = _(org_plan_db.query_org_plan_snapshot)
    query_active_membership = _(org_plan_db.query_active_membership)
    query_renewal_role = _(org_plan_db.query_renewal_role)
    query_owner_display_name = _(org_plan_db.query_owner_display_name)
    query_org_name = _(org_plan_db.query_org_name)
    query_member_org_ids = _(org_plan_db.query_member_org_ids)
    list_memory_scopes = _(memory_scope_db.list_memory_scopes)
    is_active_member = _(is_active_member)
    resolve_default_tenancy = _(resolve_default_tenancy)
    has_live_tenancy = _(has_live_tenancy)
    has_live_resource_access = _(has_live_resource_access)
    get_shared_memory_org_access = _(get_shared_memory_org_access)
    list_shared_memory_team_access = _(list_shared_memory_team_access)
    get_shared_memory_hold_buffer = _(get_shared_memory_hold_buffer)
    get_org_computers = _(get_org_computers)
    get_company_profile = _(get_company_profile)
    resolve_member_tenancy = _(resolve_member_tenancy)

    find_server_link_owner = _(platform_linking_db.find_server_link_owner)
    find_user_link_owner = _(platform_linking_db.find_user_link_owner)
    resolve_server_link = _(platform_linking_db.resolve_server_link)
    resolve_user_link = _(platform_linking_db.resolve_user_link)
    create_server_link_token = _(platform_linking_db.create_server_link_token)
    create_user_link_token = _(platform_linking_db.create_user_link_token)
    get_link_token_status = _(platform_linking_db.get_link_token_status)
    get_link_token_info = _(platform_linking_db.get_link_token_info)
    confirm_server_link = _(platform_linking_db.confirm_server_link)
    confirm_user_link = _(platform_linking_db.confirm_user_link)
    list_server_links = _(platform_linking_db.list_server_links)
    list_user_links = _(platform_linking_db.list_user_links)
    refresh_server_link_name = _(platform_linking_db.refresh_server_link_name)
    delete_server_link = _(platform_linking_db.delete_server_link)
    delete_user_link = _(platform_linking_db.delete_user_link)
    cleanup_expired_platform_link_tokens = _(
        platform_linking_db.cleanup_expired_platform_link_tokens
    )
    fetch_workspace_artifact = _(platform_linking_db.fetch_workspace_artifact)

    # ============ Bot Installs ============ #
    # Exposed so the Prisma-less copilot-bot bridge pod can resolve per-workspace
    # install tokens via db_accessors.bot_installs_db().
    get_bot_install = _(bot_installs_db.get_bot_install)
    is_install_revoked = _(bot_installs_db.is_install_revoked)
    upsert_bot_install = _(bot_installs_db.upsert_bot_install)
    revoke_bot_install = _(bot_installs_db.revoke_bot_install)

    # ============ Memory Scope Schedules ============ #
    # Exposed so the Prisma-less scheduler (cron bodies) and copilot-executor
    # (lazy registration on the first memory write) reach the registry via
    # db_accessors.memory_schedule_db().
    get_scope_schedule = _(memory_schedule_db.get_scope_schedule)
    claim_scope_schedule = _(memory_schedule_db.claim_scope_schedule)
    record_scope_jobs = _(memory_schedule_db.record_scope_jobs)
    set_scope_state = _(memory_schedule_db.set_scope_state)
    forget_scope_job = _(memory_schedule_db.forget_scope_job)
    record_scope_run = _(memory_schedule_db.record_scope_run)
    list_due_community_scopes = _(memory_schedule_db.list_due_community_scopes)
    list_user_scope_schedules = _(memory_schedule_db.list_user_scope_schedules)
    list_scope_schedules = _(memory_schedule_db.list_scope_schedules)
    existing_user_ids = _(memory_schedule_db.existing_user_ids)

    # ============ Bot Analytics ============ #
    record_bot_event = _(bot_analytics_db.record_bot_event)
    record_guild_joined = _(bot_analytics_db.record_guild_joined)
    mark_guild_left = _(bot_analytics_db.mark_guild_left)
    sync_guild_presence = _(bot_analytics_db.sync_guild_presence)

    # ============ Experts ============ #
    # Exposed so the Prisma-less copilot executor can resolve expert
    # identity/team context via db_accessors.experts_db().
    get_expert = _(experts_db.get_expert)
    expert_row_exists = _(experts_db.expert_row_exists)
    resolve_attributable_expert = _(experts_db.resolve_attributable_expert)
    list_experts = _(experts_db.list_experts)
    expert_team_names = _(experts_db.expert_team_names)
    resolve_private_expert_tenancy = _(experts_db.resolve_private_expert_tenancy)
    check_private_expert = _(experts_db.check_private_expert)
    get_autopilot_mode = _(experts_db.get_autopilot_mode)
    list_expert_identities = _(experts_db.list_expert_identities)
    owns_active_expert = _(experts_db.owns_active_expert)
    # The scheduler's fire path reads the routine behind a copilot-turn job to
    # find its durable thread and whether the owner granted it anything.
    create_routine = _(experts_db.create_routine)
    list_routines = _(experts_db.list_routines)
    enable_routine = _(experts_db.enable_routine)
    disable_routine = _(experts_db.disable_routine)
    delete_routine = _(experts_db.delete_routine)
    get_routine = _(experts_db.get_routine)
    record_routine_thread = _(experts_routine_jobs.record_routine_thread)
    record_routine_fired = _(experts_routine_jobs.record_routine_fired)
    mark_routine_unscheduled = _(experts_routine_jobs.mark_routine_unscheduled)
    enforce_expert_run_budget = _(experts_scheduling.enforce_expert_run_budget)
    spend_approval_required = _(experts_spend_approval.spend_approval_required)
    park_execution_for_spend_approval = _(
        experts_spend_approval.park_execution_for_spend_approval
    )
    parked_spend_decision = _(experts_spend_approval.parked_spend_decision)
    open_chat_spend_review = _(experts_spend_approval.open_chat_spend_review)
    expert_allowed_credential_ids = _(expert_credentials.expert_allowed_credential_ids)
    seeded_expert_credential_ids = _(expert_credentials.seeded_expert_credential_ids)
    settle_credential_seed = _(expert_credentials.settle_credential_seed)
    update_soul = _(experts_db.update_soul)
    update_soul_if_current = _(experts_db.update_soul_if_current)
    update_soul_fields = _(experts_db.update_soul_fields)
    update_soul_fields_if_current = _(experts_db.update_soul_fields_if_current)
    add_expert_skill_name = _(experts_db.add_expert_skill_name)
    add_expert_skill_names = _(experts_db.add_expert_skill_names)
    remove_expert_skill_name = _(experts_db.remove_expert_skill_name)
    set_expert_learning_paused = _(experts_db.set_expert_learning_paused)

    # ============ Skill learning ============ #
    # Exposed so the Prisma-less copilot executor + scheduler can capture
    # sources, keep the review ledger, and read/write skill versions via
    # db_accessors.skill_learning_db() / skill_versions_db().
    resolve_skill_registry_scope = _(skill_learning_data.resolve_skill_registry_scope)
    upsert_source_revision = _(skill_learning_data.upsert_source_revision)
    get_source = _(skill_learning_data.get_source)
    get_source_by_ref = _(skill_learning_data.get_source_by_ref)
    list_pending_sources = _(skill_learning_data.list_pending_sources)
    list_pending_owner_keys = _(skill_learning_data.list_pending_owner_keys)
    get_review_for_revision = _(skill_reviews_data.get_review_for_revision)
    reserve_model_review = _(skill_reviews_data.reserve_model_review)
    checkpoint_review_usage = _(skill_reviews_data.checkpoint_review_usage)
    set_review_replay = _(skill_reviews_data.set_review_replay)
    require_owned_source = _(skill_learning_data.require_owned_source)
    set_source_eligibility = _(skill_learning_data.set_source_eligibility)
    set_source_approval = _(skill_learning_data.set_source_approval)
    mark_source_attempted = _(skill_learning_data.mark_source_attempted)
    advance_source_cursor = _(skill_learning_data.advance_source_cursor)
    upsert_review = _(skill_reviews_data.upsert_review)
    get_review = _(skill_reviews_data.get_review)
    list_reviews = _(skill_reviews_data.list_reviews)
    summarize_learning = _(skill_reviews_data.summarize_learning)
    get_head = _(skill_versions_data.get_head)
    ensure_head = _(skill_versions_data.ensure_head)
    list_heads = _(skill_versions_data.list_heads)
    list_use_paused_skill_names = _(skill_versions_data.list_use_paused_skill_names)
    update_head_policy = _(skill_versions_data.update_head_policy)
    pause_use_if_current = _(skill_versions_data.pause_use_if_current)
    publish_version_if_current = _(skill_versions_data.publish_version_if_current)
    commit_version_safe = _(skill_publication_data.commit_version_safe)
    complete_publication = _(skill_publication_data.complete_publication)
    abandon_publication = _(skill_publication_data.abandon_publication)
    list_pending_publications = _(skill_publication_data.list_pending_publications)
    get_pending_publication_for_skill = _(
        skill_publication_data.get_pending_publication_for_skill
    )
    create_version = _(skill_versions_data.create_version)
    set_version_state = _(skill_versions_data.set_version_state)
    get_version = _(skill_versions_data.get_version)
    list_versions = _(skill_versions_data.list_versions)
    list_recent_versions = _(skill_versions_data.list_recent_versions)
    list_open_decisions = _(skill_versions_data.list_open_decisions)
    list_versions_in_states = _(skill_versions_data.list_versions_in_states)
    invalidate_source_versions = _(skill_versions_data.invalidate_source_versions)
    latest_independent_version_id = _(skill_versions_data.latest_independent_version_id)
    record_skill_deletion = _(skill_deletion_data.record_skill_deletion)
    add_suppression = _(skill_use_data.add_suppression)
    find_suppression = _(skill_use_data.find_suppression)
    list_suppressions = _(skill_use_data.list_suppressions)
    record_use_event = _(skill_use_data.record_use_event)
    list_use_events = _(skill_use_data.list_use_events)

    install_workflow = _(experts_db.install_workflow)
    remove_workflow = _(experts_db.remove_workflow)
    get_workflow_label = _(experts_db.get_workflow_label)
    grant_expert_credentials = _(expert_credentials.grant_expert_credentials)
    revoke_expert_credential = _(expert_credentials.revoke_expert_credential)
    list_expert_credentials = _(expert_credentials.list_expert_credentials)
    # Hire / raise from the copilot chat tools, plus the counts their
    # preview step uses to refuse a change that could never land.
    list_templates = _(experts_db.list_templates)
    get_template = _(experts_db.get_template)
    get_held_template = _(experts_db.get_held_template)
    with_bundled_skills = _(experts_db.with_bundled_skills)
    hire_expert = _(experts_db.hire_expert)
    # A hire made in Otto's chat has no page to send its kickoff.
    start_expert_kickoff = _(experts_kickoff.start_expert_kickoff)
    expert_setup_status = _(experts_db.expert_setup_status)
    create_raised_expert = _(experts_db.create_raised_expert)
    count_active_experts = _(experts_db.count_active_experts)
    active_expert_ids = _(experts_db.active_expert_ids)
    count_raised_experts = _(experts_db.count_raised_experts)

    # ============ Marketplace skills ============ #
    # The copy reconcile in copilot.tools.skills runs in Prisma-less
    # processes; it compares copies against these and fetches packages to
    # fast-forward or merge them.
    get_active_versions = _(marketplace_skill_db.get_active_versions)
    get_version_packages = _(marketplace_skill_db.get_version_packages)
    find_version_by_hash = _(marketplace_skill_db.find_version_by_hash)

    # ============ CoPilot Chat Sessions ============ #
    get_background_task = _(background_task_db.get_background_task)
    get_session_background_state = _(background_task_db.get_session_background_state)
    create_background_task = _(background_task_db.create_background_task)
    claim_background_turn = _(background_task_db.claim_background_turn)
    finish_background_turn = _(background_task_db.finish_background_turn)
    complete_background_task = _(background_task_db.complete_background_task)
    list_background_tasks = _(background_task_db.list_background_tasks)
    enqueue_background_followup = _(background_task_db.enqueue_background_followup)
    suppress_background_followup = _(background_task_db.suppress_background_followup)
    defer_background_followup = _(background_task_db.defer_background_followup)
    release_deleted_background_turn = _(
        background_task_db.release_deleted_background_turn
    )
    release_abandoned_background_turn = _(
        background_task_db.release_abandoned_background_turn
    )
    background_child_result = _(background_task_db.background_child_result)
    has_open_handoffs = _(background_task_db.has_open_handoffs)
    cancel_background_tasks = _(background_task_db.cancel_background_tasks)
    cancel_queued_background_followup = _(
        background_task_db.cancel_queued_background_followup
    )
    cancel_orphaned_background_tasks = _(
        background_task_db.cancel_orphaned_background_tasks
    )
    # NOTE: no eager-load `get_chat_session` here — callers go through
    # `get_chat_messages_paginated` (with `limit=MAX_LOADED_CHAT_MESSAGES`) so
    # tool-pair boundary expansion + visibility guarantees apply uniformly
    # across the LLM-context and UI scroll paths.
    get_chat_session_metadata = _(chat_db.get_chat_session_metadata)
    existing_chat_ids = _(chat_db.existing_chat_ids)
    is_chat_participant = _(chat_participants_db.is_chat_participant)
    list_chat_participants = _(chat_participants_db.list_chat_participants)
    get_chat_messages_paginated = _(chat_db.get_chat_messages_paginated)
    create_chat_session = _(chat_db.create_chat_session)
    claim_chat_session = _(chat_db.claim_chat_session)
    schedule_turn_if_live = _(schedule_turn_if_live)
    update_chat_session = _(chat_db.update_chat_session)
    add_chat_message = _(chat_db.add_chat_message)
    add_chat_messages_batch = _(chat_db.add_chat_messages_batch)
    get_chat_messages_by_ids = _(chat_db.get_chat_messages_by_ids)
    append_expert_run_message = _(chat_db.append_expert_run_message)
    get_user_chat_sessions = _(chat_db.get_user_chat_sessions)
    get_builder_session_id = _(chat_db.get_builder_session_id)
    list_recent_chat_sessions = _(chat_db.list_recent_chat_sessions)
    has_message_from_session = _(chat_db.has_message_from_session)
    get_user_chat_session_groups = _(chat_db.get_user_chat_session_groups)
    set_session_pending_question = _(chat_db.set_session_pending_question)
    mark_team_routine_read = _(chat_db.mark_team_routine_read)
    clear_session_pending_question = _(chat_db.clear_session_pending_question)
    get_sessions_with_pending_question = _(chat_db.get_sessions_with_pending_question)
    get_user_session_count = _(chat_db.get_user_session_count)
    delete_chat_session = _(chat_db.delete_chat_session)
    get_next_sequence = _(chat_db.get_next_sequence)
    update_tool_message_content = _(chat_db.update_tool_message_content)
    update_message_content_by_sequence = _(chat_db.update_message_content_by_sequence)
    add_dream_narrative = _(chat_db.add_dream_narrative)
    blank_dream_narratives = _(chat_db.blank_dream_narratives)
    update_chat_message_stamps = _(chat_db.update_chat_message_stamps)
    update_chat_message_tool_calls = _(chat_db.update_chat_message_tool_calls)
    update_chat_session_title = _(chat_db.update_chat_session_title)
    update_chat_session_llm_route = _(chat_db.update_chat_session_llm_route)
    update_chat_session_autopilot_mode = _(chat_db.update_chat_session_autopilot_mode)
    update_chat_session_local_folders = _(chat_db.update_chat_session_local_folders)
    update_chat_session_folder_notice_roots = _(
        chat_db.update_chat_session_folder_notice_roots
    )
    update_chat_session_interview_stage = _(chat_db.update_chat_session_interview_stage)
    update_chat_session_interview_ending = _(
        chat_db.update_chat_session_interview_ending
    )
    update_chat_session_pinned = _(chat_db.update_chat_session_pinned)
    set_turn_duration = _(chat_db.set_turn_duration)
    # ChatSession lifecycle primitives.  Three functions cover the
    # cap-count + cross-session queue (count/list/transition).
    count_chat_sessions_by_status = _(chat_db.count_chat_sessions_by_status)
    list_chat_sessions_by_status = _(chat_db.list_chat_sessions_by_status)
    list_chat_session_users_by_status = _(chat_db.list_chat_session_users_by_status)
    update_chat_session_status = _(chat_db.update_chat_session_status)
    admit_chat_session_turn = _(chat_db.admit_chat_session_turn)
    close_queued_chat_turn = _(chat_db.close_queued_chat_turn)
    get_queued_chat_message = _(chat_db.get_queued_chat_message)
    record_chat_session_turn = _(chat_db.record_chat_session_turn)
    get_chat_session_status = _(chat_db.get_chat_session_status)
    get_latest_user_message_in_session = _(chat_db.get_latest_user_message_in_session)

    # ============ Dream Passes ============ #
    # The scheduler (sync passes, the reaper, retention) and the batch
    # executor (batch callbacks) keep no Prisma connection; the dream store
    # reaches each pass's record through these via db_accessors.dream_db().
    create_dream_pass = _(dream_pass_db.create_dream_pass)
    update_dream_pass = _(dream_pass_db.update_dream_pass)
    get_dream_pass = _(dream_pass_db.get_dream_pass)
    get_dream_pass_for_user = _(dream_pass_db.get_dream_pass_for_user)
    list_open_dream_passes = _(dream_pass_db.list_open_dream_passes)
    list_dream_passes = _(dream_pass_db.list_dream_passes)
    list_expired_dream_passes = _(dream_pass_db.list_expired_dream_passes)
    list_dream_pass_cleanups = _(dream_pass_db.list_dream_pass_cleanups)
    delete_old_dream_passes = _(dream_pass_db.delete_old_dream_passes)
    erase_dream_passes = _(dream_pass_db.erase_dream_passes)

    # ============ Morning Briefing ============ #
    # Exposed so the Prisma-less scheduler process can compose, store and
    # post a briefing via db_accessors / the DatabaseManager RPC.
    append_plain_session_message = _(chat_db.append_plain_session_message)
    # And to tell a scheduled chat why its run was skipped, in that chat.
    append_session_message = _(chat_db.append_session_message)
    # The copilot executor counts each scheduled run toward a failure streak,
    # and drops a follow-up's streak when Otto deletes its schedule.
    record_scheduled_run = _(record_scheduled_run)
    forget_scheduled_chat = _(forget_scheduled_chat)
    create_briefing = _(create_briefing)
    get_briefing_for_date = _(get_briefing_for_date)
    get_latest_briefings = _(get_latest_briefings)
    mark_briefing_delivered = _(mark_briefing_delivered)

    # ============ Briefing / Alert engine (notification service) ============ #
    # These run in the NotificationManager process, which owns no Prisma
    # connection, so every read goes through this RPC surface.
    get_agent_period_stats = _(get_agent_period_stats)
    get_briefing_resource_scopes = _(get_briefing_resource_scopes)
    get_top_scored_runs = _(get_top_scored_runs)
    count_active_agents = _(count_active_agents)
    get_briefing_credit_balance = _(get_briefing_credit_balance)
    get_briefing_candidates = _(get_briefing_candidates)
    get_briefing_candidate = _(get_briefing_candidate)

    # ============ Billing emails ============ #
    # The lifecycle handlers run in the REST API on a Stripe webhook *and* in
    # the notification service when the welcome comes off the work queue. That
    # second process has no Prisma connection, so these cross the RPC.
    get_billing_email_recipient = _(get_billing_email_recipient)
    claim_welcome_email = _(claim_welcome_email)
    # Read by the audience consumer right before each MailerLite write.
    is_marketing_opted_out = _(is_marketing_opted_out)
    release_welcome_email = _(release_welcome_email)
    update_briefing_content = _(update_briefing_content)


class DatabaseManagerClient(AppServiceClient):
    d = DatabaseManager
    _ = endpoint_to_sync

    @classmethod
    def get_service_type(cls):
        return DatabaseManager

    @classmethod
    def call_headers(cls) -> dict[str, str]:
        return acting_for_headers()

    # Executions
    get_graph_executions = _(d.get_graph_executions)
    get_graph_executions_count = _(d.get_graph_executions_count)
    get_graph_execution = _(d.get_graph_execution)
    get_graph_execution_meta = _(d.get_graph_execution_meta)
    has_exact_graph_execution_scope = _(d.has_exact_graph_execution_scope)
    get_node_executions = _(d.get_node_executions)
    update_node_execution_status = _(d.update_node_execution_status)
    update_graph_execution_start_time = _(d.update_graph_execution_start_time)
    update_graph_execution_stats = _(d.update_graph_execution_stats)
    upsert_execution_output = _(d.upsert_execution_output)

    # Chats
    existing_chat_ids = _(d.existing_chat_ids)

    # Graphs
    get_graph_metadata = _(d.get_graph_metadata)
    get_node = _(d.get_node)

    # Credits
    spend_credits = _(d.spend_credits)
    get_credits = _(d.get_credits)
    spend_org_credits = _(d.spend_org_credits)
    get_org_credits = _(d.get_org_credits)
    get_personal_org_owner = _(d.get_personal_org_owner)

    # Orgs
    has_live_resource_access = _(d.has_live_resource_access)
    get_shared_memory_org_access = _(d.get_shared_memory_org_access)
    list_shared_memory_team_access = _(d.list_shared_memory_team_access)
    get_shared_memory_hold_buffer = _(d.get_shared_memory_hold_buffer)
    resolve_member_tenancy = _(d.resolve_member_tenancy)

    # Block error monitoring
    get_block_error_stats = _(d.get_block_error_stats)
    # Execution accuracy monitoring
    get_accuracy_trends_and_alerts = _(d.get_accuracy_trends_and_alerts)
    # Auth identity invariant monitoring
    heal_orphaned_auth_identities = _(d.heal_orphaned_auth_identities)
    # Account erasures that started and did not finish
    stalled_account_erasures = _(d.stalled_account_erasures)
    get_frequently_executed_graphs = _(d.get_frequently_executed_graphs)
    get_marketplace_graphs_for_monitoring = _(d.get_marketplace_graphs_for_monitoring)

    # Human In The Loop
    has_pending_reviews_for_graph_exec = _(d.has_pending_reviews_for_graph_exec)

    # User Emails
    get_user_email_by_id = _(d.get_user_email_by_id)

    # Alerts
    get_alert_condition = _(d.get_alert_condition)
    raise_alert_condition = _(d.raise_alert_condition)
    resolve_alert_condition = _(d.resolve_alert_condition)
    count_scheduled_agents = _(d.count_scheduled_agents)
    get_recent_daily_spend = _(d.get_recent_daily_spend)

    # Store notifications
    get_verdict_notification_source_graph_id = _(
        d.get_verdict_notification_source_graph_id
    )
    is_verdict_notification_source_live = _(d.is_verdict_notification_source_live)

    # Library
    list_library_agents = _(d.list_library_agents)
    add_store_agent_to_library = _(d.add_store_agent_to_library)
    validate_graph_execution_permissions = _(d.validate_graph_execution_permissions)

    # Expert run posts (executor completion hook)
    append_expert_run_message = _(d.append_expert_run_message)
    get_library_agent_id_by_graph_id = _(d.get_library_agent_id_by_graph_id)

    # Activity events (executor completion hook)
    create_activity_event = _(d.create_activity_event)

    # Morning briefing (scheduler cron; runs Prisma-less)
    append_plain_session_message = _(d.append_plain_session_message)
    create_briefing = _(d.create_briefing)
    get_briefing_for_date = _(d.get_briefing_for_date)
    get_latest_briefings = _(d.get_latest_briefings)
    mark_briefing_delivered = _(d.mark_briefing_delivered)
    update_briefing_content = _(d.update_briefing_content)
    get_library_agent_refs_by_graph_ids = _(d.get_library_agent_refs_by_graph_ids)
    resolve_unique_library_agent_scope = _(d.resolve_unique_library_agent_scope)

    # Store
    get_store_agents = _(d.get_store_agents)
    get_store_agent_details = _(d.get_store_agent_details)

    # Store Embeddings
    get_embedding_stats = _(d.get_embedding_stats)
    backfill_missing_embeddings = _(d.backfill_missing_embeddings)
    cleanup_orphaned_embeddings = _(d.cleanup_orphaned_embeddings)

    # Block Descriptions
    get_blocks_needing_optimization = _(d.get_blocks_needing_optimization)
    update_block_optimized_description = _(d.update_block_optimized_description)


class DatabaseManagerAsyncClient(AppServiceClient):
    d = DatabaseManager
    is_auth_session_active = d.is_auth_session_active

    @classmethod
    def get_service_type(cls):
        return DatabaseManager

    @classmethod
    def call_headers(cls) -> dict[str, str]:
        return acting_for_headers()

    # ============ Graph Executions ============ #
    create_graph_execution = d.create_graph_execution
    get_child_graph_executions = d.get_child_graph_executions
    get_unfinished_child_graph_execution_ids = (
        d.get_unfinished_child_graph_execution_ids
    )
    get_connected_output_nodes = d.get_connected_output_nodes
    get_latest_node_execution = d.get_latest_node_execution
    get_graph_execution = d.get_graph_execution
    has_exact_graph_execution_scope = d.has_exact_graph_execution_scope
    get_graph_execution_meta = d.get_graph_execution_meta
    get_graph_execution_status = d.get_graph_execution_status
    get_graph_executions = d.get_graph_executions
    get_schedules_run_since = d.get_schedules_run_since
    share_execution = d.share_execution
    unshare_execution = d.unshare_execution
    get_node_execution = d.get_node_execution
    get_node_executions = d.get_node_executions
    get_started_safe_mode = d.get_started_safe_mode
    update_graph_execution_stats = d.update_graph_execution_stats
    update_graph_execution_status = d.update_graph_execution_status
    update_node_execution_status = d.update_node_execution_status
    update_node_execution_status_batch = d.update_node_execution_status_batch
    mark_node_executions_moderated = d.mark_node_executions_moderated
    upsert_execution_input = d.upsert_execution_input
    upsert_execution_output = d.upsert_execution_output
    get_execution_outputs_by_node_exec_id = d.get_execution_outputs_by_node_exec_id
    get_execution_kv_data = d.get_execution_kv_data
    set_execution_kv_data = d.set_execution_kv_data

    # ============ Graphs ============ #
    get_graph = d.get_graph
    get_copied_graph_ids = d.get_copied_graph_ids
    get_graph_metadata = d.get_graph_metadata
    get_graph_settings = d.get_graph_settings
    get_team_expert_graph_settings = d.get_team_expert_graph_settings
    get_owned_graph_scopes = d.get_owned_graph_scopes
    is_graph_version_owner = d.is_graph_version_owner
    reads_as_owner = d.reads_as_owner
    get_node = d.get_node
    get_store_listed_graphs = d.get_store_listed_graphs

    # ============ User + Integrations ============ #
    get_user_by_id = d.get_user_by_id
    get_user_default_chat_route = d.get_user_default_chat_route
    get_user_subscription_tier = d.get_user_subscription_tier
    get_usage_activation_state = d.get_usage_activation_state
    get_subscription_trial = d.get_subscription_trial
    list_trials_ending_unrenewed = d.list_trials_ending_unrenewed
    sync_subscription_from_stripe = d.sync_subscription_from_stripe
    record_subscription_trial_cost = d.record_subscription_trial_cost
    get_cookie_marketing_consent = d.get_cookie_marketing_consent
    get_auth_user_flag_fields = d.get_auth_user_flag_fields
    is_auth_user_banned = d.is_auth_user_banned
    is_account_closed = d.is_account_closed
    heal_orphaned_auth_identities = d.heal_orphaned_auth_identities
    get_account_created_at = d.get_account_created_at
    get_user_integrations = d.get_user_integrations
    update_user_integrations = d.update_user_integrations
    get_near_expiry_oauth_credentials = d.get_near_expiry_oauth_credentials
    get_user_credentials = d.get_user_credentials
    get_user_personal_organization_id = d.get_user_personal_organization_id
    set_user_credentials = d.set_user_credentials
    get_owner_credentials = d.get_owner_credentials
    get_owner_credential = d.get_owner_credential
    update_owner_credential = d.update_owner_credential
    get_near_expiry_shared_oauth_credentials = (
        d.get_near_expiry_shared_oauth_credentials
    )
    get_usable_shared_credential = d.get_usable_shared_credential
    is_team_expert = d.is_team_expert
    team_expert_actor = d.team_expert_actor
    team_expert_of_chat = d.team_expert_of_chat
    team_expert_connection_ids = d.team_expert_connection_ids
    check_team_expert = d.check_team_expert
    team_expert_autopilot_mode = d.team_expert_autopilot_mode
    team_expert_with_workflows = d.team_expert_with_workflows
    versions_given_to_team_expert = d.versions_given_to_team_expert
    list_team_routines = d.list_team_routines
    add_team_routine = d.add_team_routine
    add_team_routine_switched_on = d.add_team_routine_switched_on
    change_team_routine = d.change_team_routine
    switch_team_routine_on = d.switch_team_routine_on
    switch_team_routine_off = d.switch_team_routine_off
    claim_due_team_routines = d.claim_due_team_routines
    team_routine_to_run = d.team_routine_to_run
    start_team_routine_once = d.start_team_routine_once
    team_routine_not_started = d.team_routine_not_started
    team_routine_result = d.team_routine_result
    list_team_expert_connections = d.list_team_expert_connections
    get_team_expert_connection = d.get_team_expert_connection

    # ============ Human In The Loop ============ #
    cancel_pending_reviews_for_execution = d.cancel_pending_reviews_for_execution
    check_approval = d.check_approval
    claim_approved_review = d.claim_approved_review
    delete_review_as_read = d.delete_review_as_read
    delete_review_by_node_exec_id = d.delete_review_by_node_exec_id
    resume_answered_runs = d.resume_answered_runs
    get_or_create_human_review = d.get_or_create_human_review
    get_pending_reviews_for_execution = d.get_pending_reviews_for_execution
    get_pending_reviews_for_chat_session = d.get_pending_reviews_for_chat_session
    get_pending_reviews_for_user = d.get_pending_reviews_for_user
    get_reviews_by_node_exec_ids = d.get_reviews_by_node_exec_ids
    get_waiting_card_chat = d.get_waiting_card_chat
    get_waiting_review_ids_for_execution = d.get_waiting_review_ids_for_execution
    process_all_reviews_for_execution = d.process_all_reviews_for_execution
    release_review_claim = d.release_review_claim
    reopen_review = d.reopen_review
    update_review_processed_status = d.update_review_processed_status

    # ============ User Comms ============ #
    get_active_user_ids_in_timerange = d.get_active_user_ids_in_timerange
    get_user_email_by_id = d.get_user_email_by_id
    get_user_email_verification = d.get_user_email_verification
    get_product_mail_standing = d.get_product_mail_standing
    get_user_notification_preference = d.get_user_notification_preference

    # ============ Store notifications ============ #
    get_verdict_notification_source_graph_id = (
        d.get_verdict_notification_source_graph_id
    )
    is_verdict_notification_source_live = d.is_verdict_notification_source_live

    # ============ Alerts ============ #
    get_alert_condition = d.get_alert_condition
    raise_alert_condition = d.raise_alert_condition
    resolve_alert_condition = d.resolve_alert_condition
    count_scheduled_agents = d.count_scheduled_agents
    get_recent_daily_spend = d.get_recent_daily_spend

    # ============ Briefing / Alert engine (notification service) ============ #
    # The NotificationManager owns no Prisma connection, so its scheduled
    # passes read and write exclusively through these.
    get_users_with_matured_alerts = d.get_users_with_matured_alerts
    get_pending_alert_conditions = d.get_pending_alert_conditions
    get_pending_alert_condition_scopes = d.get_pending_alert_condition_scopes
    get_briefing_alert_condition_scopes = d.get_briefing_alert_condition_scopes
    resolve_alert_conditions_for_scopes = d.resolve_alert_conditions_for_scopes
    count_alerts_sent_since = d.count_alerts_sent_since
    finalize_alert_delivery = d.finalize_alert_delivery
    finalize_briefing_delivery = d.finalize_briefing_delivery
    get_alert_condition_source_graph_ids = d.get_alert_condition_source_graph_ids
    alert_condition_sources_are_live = d.alert_condition_sources_are_live
    get_stale_alert_condition_ids = d.get_stale_alert_condition_ids
    resolve_alert_conditions_by_ids = d.resolve_alert_conditions_by_ids
    mark_alert_conditions_deferred = d.mark_alert_conditions_deferred
    get_briefing_alert_conditions = d.get_briefing_alert_conditions
    get_agent_period_stats = d.get_agent_period_stats
    get_briefing_resource_scopes = d.get_briefing_resource_scopes
    get_top_scored_runs = d.get_top_scored_runs
    count_active_agents = d.count_active_agents
    get_briefing_credit_balance = d.get_briefing_credit_balance
    get_briefing_candidates = d.get_briefing_candidates
    get_briefing_candidate = d.get_briefing_candidate
    get_billing_email_recipient = d.get_billing_email_recipient
    claim_welcome_email = d.claim_welcome_email
    is_marketing_opted_out = d.is_marketing_opted_out
    release_welcome_email = d.release_welcome_email

    # ============ Morning Briefing ============ #
    append_plain_session_message = d.append_plain_session_message
    append_session_message = d.append_session_message
    record_scheduled_run = d.record_scheduled_run
    forget_scheduled_chat = d.forget_scheduled_chat
    create_briefing = d.create_briefing
    get_briefing_for_date = d.get_briefing_for_date
    get_latest_briefings = d.get_latest_briefings
    mark_briefing_delivered = d.mark_briefing_delivered
    update_briefing_content = d.update_briefing_content

    # ============ Library ============ #
    list_library_agents = d.list_library_agents
    get_library_agent_refs_by_graph_ids = d.get_library_agent_refs_by_graph_ids
    resolve_unique_library_agent_scope = d.resolve_unique_library_agent_scope
    add_store_agent_to_library = d.add_store_agent_to_library
    create_graph_in_library = d.create_graph_in_library
    create_library_agent = d.create_library_agent
    get_library_agent = d.get_library_agent
    get_library_agent_by_graph_id = d.get_library_agent_by_graph_id
    get_library_agent_scopes_by_any_id = d.get_library_agent_scopes_by_any_id
    get_library_agent_id_in_tenant = d.get_library_agent_id_in_tenant
    update_library_agent = d.update_library_agent
    update_graph_in_library = d.update_graph_in_library
    validate_graph_execution_permissions = d.validate_graph_execution_permissions
    setup_triggered_preset = d.setup_triggered_preset
    update_triggered_preset = d.update_triggered_preset
    delete_preset_with_webhook_cleanup = d.delete_preset_with_webhook_cleanup
    get_preset = d.get_preset
    create_preset = d.create_preset
    list_presets = d.list_presets
    list_trigger_agents = d.list_trigger_agents

    # ============ Library Folders ============ #
    create_folder = d.create_folder
    list_folders = d.list_folders
    get_folder = d.get_folder
    get_folder_scope = d.get_folder_scope
    get_folder_tree = d.get_folder_tree
    update_folder = d.update_folder
    move_folder = d.move_folder
    delete_folder = d.delete_folder
    bulk_move_agents_to_folder = d.bulk_move_agents_to_folder
    get_folder_agents_map = d.get_folder_agents_map
    get_root_agent_summaries = d.get_root_agent_summaries

    # ============ Onboarding ============ #
    increment_onboarding_runs = d.increment_onboarding_runs
    clear_brain_dump_audio_paths = d.clear_brain_dump_audio_paths

    # ============ OAuth ============ #
    cleanup_expired_oauth_tokens = d.cleanup_expired_oauth_tokens

    # ============ Sign-in IP log ============ #
    delete_expired_ip_events = d.delete_expired_ip_events
    find_accounts_sharing_an_ip = d.find_accounts_sharing_an_ip

    # ============ Store ============ #
    get_store_agents = d.get_store_agents
    get_store_agent_details = d.get_store_agent_details
    get_store_agent_by_version_id = d.get_store_agent_by_version_id
    get_agent = d.get_agent
    get_available_graph = d.get_available_graph

    # ============ Search ============ #
    unified_hybrid_search = d.unified_hybrid_search
    get_content_embedding = d.get_content_embedding
    store_content_embedding = d.store_content_embedding
    delete_content_embedding = d.delete_content_embedding

    # ============ Marketplace skills ============ #
    get_active_versions = d.get_active_versions
    get_version_packages = d.get_version_packages
    find_version_by_hash = d.find_version_by_hash

    # ============ Chat Sharing ============ #
    link_new_execution_to_chat_share = d.link_new_execution_to_chat_share

    # ============ Workspace ============ #
    count_workspace_files = d.count_workspace_files
    create_workspace_file = d.create_workspace_file
    publish_workspace_skill_file = d.publish_workspace_skill_file
    skill_root_has_room = d.skill_root_has_room
    get_or_create_workspace = d.get_or_create_workspace
    get_workspace_file = d.get_workspace_file
    get_workspace_file_by_path = d.get_workspace_file_by_path
    get_workspace_total_size = d.get_workspace_total_size
    list_workspace_files = d.list_workspace_files
    list_workspace_folders = d.list_workspace_folders
    soft_delete_workspace_file = d.soft_delete_workspace_file
    resolve_expert_workspace_scope = d.resolve_expert_workspace_scope

    # ============ Credits ============ #
    spend_credits = d.spend_credits
    get_credits = d.get_credits
    spend_org_credits = d.spend_org_credits
    get_org_credits = d.get_org_credits
    get_personal_org_owner = d.get_personal_org_owner

    # ============ Understanding ============ #
    get_business_understanding = d.get_business_understanding
    upsert_business_understanding = d.upsert_business_understanding

    # ============ Block Descriptions ============ #
    get_blocks_needing_optimization = d.get_blocks_needing_optimization

    # ============ Platform Cost Tracking ============ #
    log_platform_cost = d.log_platform_cost

    # ============ Activity Events ============ #
    create_activity_event = d.create_activity_event

    # ============ Experiments ============ #
    get_experiment_assignment = d.get_experiment_assignment
    assign = d.assign
    get_stored_arm = d.get_stored_arm

    # ============ Expert Tasks ============ #
    create_expert_task = d.create_expert_task
    get_expert_task = d.get_expert_task
    list_expert_tasks = d.list_expert_tasks
    list_chat_tasks = d.list_chat_tasks
    list_pointer_tasks = d.list_pointer_tasks
    chat_task_watermark = d.chat_task_watermark
    update_expert_task = d.update_expert_task
    list_task_events = d.list_task_events
    cancel_chat_tasks = d.cancel_chat_tasks
    link_task = d.link_task
    update_task_link_state = d.update_task_link_state
    list_task_links = d.list_task_links
    find_task_by_link = d.find_task_by_link
    find_tasks_by_approvals = d.find_tasks_by_approvals
    read_task_asks = d.read_task_asks
    list_task_email_users = d.list_task_email_users
    list_due_task_emails = d.list_due_task_emails
    record_task_emails_sent = d.record_task_emails_sent
    sent_chat_message_since = d.sent_chat_message_since
    sync_chat_review_alert = d.sync_chat_review_alert

    # ============ Feedback Prompts ============ #
    claim_feedback_prompt = d.claim_feedback_prompt
    count_feedback_prompts = d.count_feedback_prompts

    # ============ Push Notifications ============ #
    get_user_push_subscriptions = d.get_user_push_subscriptions
    delete_push_subscription = d.delete_push_subscription
    increment_push_fail_count = d.increment_push_fail_count
    cleanup_failed_push_subscriptions = d.cleanup_failed_push_subscriptions
    register_mobile_push_device = d.register_mobile_push_device
    get_deliverable_mobile_push_devices = d.get_deliverable_mobile_push_devices
    delete_mobile_push_device = d.delete_mobile_push_device
    delete_mobile_push_devices_by_token = d.delete_mobile_push_devices_by_token
    get_live_activities = d.get_live_activities
    delete_live_activities = d.delete_live_activities
    delete_gone_live_activities = d.delete_gone_live_activities
    is_expert_muted = d.is_expert_muted
    is_chat_muted = d.is_chat_muted
    is_graph_execution_muted = d.is_graph_execution_muted

    # ============ Subscription Reconciliation ============ #
    reconcile_all_stripe_tiers = d.reconcile_all_stripe_tiers
    run_top_up_reconciliation = d.run_top_up_reconciliation
    reconcile_stripe_tier_for_user = d.reconcile_stripe_tier_for_user
    start_posthog_lifecycle_sweep = d.start_posthog_lifecycle_sweep
    start_account_erasure_sweep = d.start_account_erasure_sweep
    request_posthog_lifecycle_sync = d.request_posthog_lifecycle_sync
    send_trial_last_calls = d.send_trial_last_calls

    # ============ Platform Linking ============ #
    find_server_link_owner = d.find_server_link_owner
    get_user_default_team = d.get_user_default_team
    get_personal_memory_organization = d.get_personal_memory_organization
    register_memory_scope = d.register_memory_scope
    query_org_access = d.query_org_access
    query_own_org_access = d.query_own_org_access
    query_org_plan_snapshot = d.query_org_plan_snapshot
    query_active_membership = d.query_active_membership
    query_renewal_role = d.query_renewal_role
    query_owner_display_name = d.query_owner_display_name
    query_org_name = d.query_org_name
    query_member_org_ids = d.query_member_org_ids
    list_memory_scopes = d.list_memory_scopes
    is_active_member = d.is_active_member
    resolve_default_tenancy = d.resolve_default_tenancy
    has_live_tenancy = d.has_live_tenancy
    has_live_resource_access = d.has_live_resource_access
    get_shared_memory_org_access = d.get_shared_memory_org_access
    list_shared_memory_team_access = d.list_shared_memory_team_access
    get_shared_memory_hold_buffer = d.get_shared_memory_hold_buffer
    get_org_computers = d.get_org_computers
    get_company_profile = d.get_company_profile
    resolve_member_tenancy = d.resolve_member_tenancy
    find_user_link_owner = d.find_user_link_owner
    resolve_server_link = d.resolve_server_link
    resolve_user_link = d.resolve_user_link
    create_server_link_token = d.create_server_link_token
    create_user_link_token = d.create_user_link_token
    get_link_token_status = d.get_link_token_status
    get_link_token_info = d.get_link_token_info
    confirm_server_link = d.confirm_server_link
    confirm_user_link = d.confirm_user_link
    list_server_links = d.list_server_links
    list_user_links = d.list_user_links
    refresh_server_link_name = d.refresh_server_link_name
    delete_server_link = d.delete_server_link
    delete_user_link = d.delete_user_link
    cleanup_expired_platform_link_tokens = d.cleanup_expired_platform_link_tokens
    fetch_workspace_artifact = d.fetch_workspace_artifact

    # ============ Bot Installs ============ #
    get_bot_install = d.get_bot_install
    is_install_revoked = d.is_install_revoked
    upsert_bot_install = d.upsert_bot_install
    revoke_bot_install = d.revoke_bot_install

    # ============ Memory Scope Schedules ============ #
    get_scope_schedule = d.get_scope_schedule
    claim_scope_schedule = d.claim_scope_schedule
    record_scope_jobs = d.record_scope_jobs
    set_scope_state = d.set_scope_state
    forget_scope_job = d.forget_scope_job
    record_scope_run = d.record_scope_run
    list_due_community_scopes = d.list_due_community_scopes
    list_user_scope_schedules = d.list_user_scope_schedules
    list_scope_schedules = d.list_scope_schedules
    existing_user_ids = d.existing_user_ids

    # ============ Bot Analytics ============ #
    record_bot_event = d.record_bot_event
    record_guild_joined = d.record_guild_joined
    mark_guild_left = d.mark_guild_left
    sync_guild_presence = d.sync_guild_presence

    # ============ Experts ============ #
    get_expert = d.get_expert
    expert_row_exists = d.expert_row_exists
    resolve_attributable_expert = d.resolve_attributable_expert
    list_experts = d.list_experts
    expert_team_names = d.expert_team_names
    resolve_private_expert_tenancy = d.resolve_private_expert_tenancy
    check_private_expert = d.check_private_expert
    get_autopilot_mode = d.get_autopilot_mode
    list_expert_identities = d.list_expert_identities
    owns_active_expert = d.owns_active_expert
    get_routine = d.get_routine
    record_routine_thread = d.record_routine_thread
    record_routine_fired = d.record_routine_fired
    mark_routine_unscheduled = d.mark_routine_unscheduled
    create_routine = d.create_routine
    list_routines = d.list_routines
    enable_routine = d.enable_routine
    disable_routine = d.disable_routine
    delete_routine = d.delete_routine
    enforce_expert_run_budget = d.enforce_expert_run_budget
    spend_approval_required = d.spend_approval_required
    park_execution_for_spend_approval = d.park_execution_for_spend_approval
    parked_spend_decision = d.parked_spend_decision
    open_chat_spend_review = d.open_chat_spend_review
    expert_allowed_credential_ids = d.expert_allowed_credential_ids
    seeded_expert_credential_ids = d.seeded_expert_credential_ids
    settle_credential_seed = d.settle_credential_seed
    update_soul = d.update_soul
    update_soul_if_current = d.update_soul_if_current
    update_soul_fields = d.update_soul_fields
    update_soul_fields_if_current = d.update_soul_fields_if_current
    add_expert_skill_name = d.add_expert_skill_name
    add_expert_skill_names = d.add_expert_skill_names
    remove_expert_skill_name = d.remove_expert_skill_name
    set_expert_learning_paused = d.set_expert_learning_paused

    # ============ Skill learning ============ #
    resolve_skill_registry_scope = d.resolve_skill_registry_scope
    upsert_source_revision = d.upsert_source_revision
    get_source = d.get_source
    get_source_by_ref = d.get_source_by_ref
    list_pending_sources = d.list_pending_sources
    list_pending_owner_keys = d.list_pending_owner_keys
    get_review_for_revision = d.get_review_for_revision
    reserve_model_review = d.reserve_model_review
    checkpoint_review_usage = d.checkpoint_review_usage
    set_review_replay = d.set_review_replay
    require_owned_source = d.require_owned_source
    set_source_eligibility = d.set_source_eligibility
    set_source_approval = d.set_source_approval
    mark_source_attempted = d.mark_source_attempted
    advance_source_cursor = d.advance_source_cursor
    upsert_review = d.upsert_review
    get_review = d.get_review
    list_reviews = d.list_reviews
    summarize_learning = d.summarize_learning
    get_head = d.get_head
    ensure_head = d.ensure_head
    list_heads = d.list_heads
    list_use_paused_skill_names = d.list_use_paused_skill_names
    update_head_policy = d.update_head_policy
    pause_use_if_current = d.pause_use_if_current
    publish_version_if_current = d.publish_version_if_current
    commit_version_safe = d.commit_version_safe
    complete_publication = d.complete_publication
    abandon_publication = d.abandon_publication
    list_pending_publications = d.list_pending_publications
    get_pending_publication_for_skill = d.get_pending_publication_for_skill
    create_version = d.create_version
    set_version_state = d.set_version_state
    get_version = d.get_version
    list_versions = d.list_versions
    list_recent_versions = d.list_recent_versions
    list_open_decisions = d.list_open_decisions
    list_versions_in_states = d.list_versions_in_states
    invalidate_source_versions = d.invalidate_source_versions
    latest_independent_version_id = d.latest_independent_version_id
    record_skill_deletion = d.record_skill_deletion
    add_suppression = d.add_suppression
    find_suppression = d.find_suppression
    list_suppressions = d.list_suppressions
    record_use_event = d.record_use_event
    list_use_events = d.list_use_events

    install_workflow = d.install_workflow
    remove_workflow = d.remove_workflow
    get_workflow_label = d.get_workflow_label
    grant_expert_credentials = d.grant_expert_credentials
    revoke_expert_credential = d.revoke_expert_credential
    list_expert_credentials = d.list_expert_credentials
    list_templates = d.list_templates
    get_template = d.get_template
    get_held_template = d.get_held_template
    with_bundled_skills = d.with_bundled_skills
    hire_expert = d.hire_expert
    start_expert_kickoff = d.start_expert_kickoff
    expert_setup_status = d.expert_setup_status
    create_raised_expert = d.create_raised_expert
    count_active_experts = d.count_active_experts
    active_expert_ids = d.active_expert_ids
    count_raised_experts = d.count_raised_experts

    # ============ CoPilot Chat Sessions ============ #
    get_chat_session_metadata = d.get_chat_session_metadata
    existing_chat_ids = d.existing_chat_ids
    is_chat_participant = d.is_chat_participant
    list_chat_participants = d.list_chat_participants
    get_background_task = d.get_background_task
    get_session_background_state = d.get_session_background_state
    create_background_task = d.create_background_task
    claim_background_turn = d.claim_background_turn
    finish_background_turn = d.finish_background_turn
    complete_background_task = d.complete_background_task
    list_background_tasks = d.list_background_tasks
    enqueue_background_followup = d.enqueue_background_followup
    suppress_background_followup = d.suppress_background_followup
    defer_background_followup = d.defer_background_followup
    release_deleted_background_turn = d.release_deleted_background_turn
    release_abandoned_background_turn = d.release_abandoned_background_turn
    background_child_result = d.background_child_result
    has_open_handoffs = d.has_open_handoffs
    cancel_background_tasks = d.cancel_background_tasks
    cancel_queued_background_followup = d.cancel_queued_background_followup
    cancel_orphaned_background_tasks = d.cancel_orphaned_background_tasks
    get_chat_messages_paginated = d.get_chat_messages_paginated
    create_chat_session = d.create_chat_session
    claim_chat_session = d.claim_chat_session
    schedule_turn_if_live = d.schedule_turn_if_live
    update_chat_session = d.update_chat_session
    add_chat_message = d.add_chat_message
    add_chat_messages_batch = d.add_chat_messages_batch
    get_chat_messages_by_ids = d.get_chat_messages_by_ids
    append_expert_run_message = d.append_expert_run_message
    get_library_agent_id_by_graph_id = d.get_library_agent_id_by_graph_id
    get_user_chat_sessions = d.get_user_chat_sessions
    get_builder_session_id = d.get_builder_session_id
    list_recent_chat_sessions = d.list_recent_chat_sessions
    has_message_from_session = d.has_message_from_session
    get_user_chat_session_groups = d.get_user_chat_session_groups
    set_session_pending_question = d.set_session_pending_question
    mark_team_routine_read = d.mark_team_routine_read
    clear_session_pending_question = d.clear_session_pending_question
    get_sessions_with_pending_question = d.get_sessions_with_pending_question
    get_user_session_count = d.get_user_session_count
    delete_chat_session = d.delete_chat_session
    get_next_sequence = d.get_next_sequence
    update_tool_message_content = d.update_tool_message_content
    update_message_content_by_sequence = d.update_message_content_by_sequence
    add_dream_narrative = d.add_dream_narrative
    blank_dream_narratives = d.blank_dream_narratives
    update_chat_message_stamps = d.update_chat_message_stamps
    update_chat_message_tool_calls = d.update_chat_message_tool_calls
    update_chat_session_title = d.update_chat_session_title
    update_chat_session_llm_route = d.update_chat_session_llm_route
    update_chat_session_autopilot_mode = d.update_chat_session_autopilot_mode
    update_chat_session_local_folders = d.update_chat_session_local_folders
    update_chat_session_folder_notice_roots = d.update_chat_session_folder_notice_roots
    update_chat_session_interview_stage = d.update_chat_session_interview_stage
    update_chat_session_interview_ending = d.update_chat_session_interview_ending
    update_chat_session_pinned = d.update_chat_session_pinned
    set_turn_duration = d.set_turn_duration
    count_chat_sessions_by_status = d.count_chat_sessions_by_status
    list_chat_sessions_by_status = d.list_chat_sessions_by_status
    list_chat_session_users_by_status = d.list_chat_session_users_by_status
    update_chat_session_status = d.update_chat_session_status
    admit_chat_session_turn = d.admit_chat_session_turn
    close_queued_chat_turn = d.close_queued_chat_turn
    get_queued_chat_message = d.get_queued_chat_message
    record_chat_session_turn = d.record_chat_session_turn
    get_chat_session_status = d.get_chat_session_status
    get_latest_user_message_in_session = d.get_latest_user_message_in_session
    add_chat_message = d.add_chat_message

    # ============ Dream Passes ============ #
    create_dream_pass = d.create_dream_pass
    update_dream_pass = d.update_dream_pass
    get_dream_pass = d.get_dream_pass
    get_dream_pass_for_user = d.get_dream_pass_for_user
    list_open_dream_passes = d.list_open_dream_passes
    list_dream_passes = d.list_dream_passes
    list_expired_dream_passes = d.list_expired_dream_passes
    list_dream_pass_cleanups = d.list_dream_pass_cleanups
    delete_old_dream_passes = d.delete_old_dream_passes
    erase_dream_passes = d.erase_dream_passes

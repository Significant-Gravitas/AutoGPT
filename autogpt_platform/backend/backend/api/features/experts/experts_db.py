import asyncio
import logging
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Literal, cast
from zoneinfo import ZoneInfo

import httpx
import prisma.enums
import prisma.errors
import prisma.models
import prisma.types
from prisma.enums import ResourceVisibility
from pydantic import BaseModel, JsonValue

from backend.api.features.experts import (
    raise_attachments,
    raise_profile,
    scheduling,
    starter_skills,
)
from backend.api.features.experts.avatar_generation import GenerationCategory

# Re-exported so `db_accessors.experts_db()` resolves the same attribute name
# on both branches: the module here, and the RPC client stub in db_manager.
from backend.api.features.experts.credential_counts import expert_credential_providers
from backend.api.features.experts.credentials import (
    expert_allowed_credential_ids as expert_allowed_credential_ids,
)
from backend.api.features.experts.credentials import (
    grant_expert_credentials as grant_expert_credentials,
)
from backend.api.features.experts.credentials import (
    list_expert_credentials as list_expert_credentials,
)
from backend.api.features.experts.credentials import (
    revoke_expert_credential as revoke_expert_credential,
)
from backend.api.features.experts.credentials import (
    seeded_expert_credential_ids as seeded_expert_credential_ids,
)
from backend.api.features.experts.credentials import (
    settle_credential_seed as settle_credential_seed,
)
from backend.api.features.experts.errors import (
    ACTIVE_EXPERT_LIMIT,
    LIFETIME_RAISED_EXPERT_LIMIT,
    BudgetResetFailedError,
    ExpertHireUnavailableError,
    ExpertLimitExceededError,
    ExpertPodLimitReachedError,
    ExpertPodNameTakenError,
    ExpertPodNotFoundError,
    ExpertScheduleCleanupError,
    ExpertTemplateNotFoundError,
    RaisedExpertLifetimeLimitExceededError,
)
from backend.api.features.experts.models import (
    PROTECTED_SOUL_RULES,
    CheckedExpert,
    Expert,
    ExpertActivity,
    ExpertActivityDay,
    ExpertBundledSkill,
    ExpertIdentity,
    ExpertPod,
    ExpertRun,
    ExpertRunSource,
    ExpertRunStatus,
    ExpertSetupStatus,
    ExpertSoulFieldsPatch,
    ExpertSoulUpdate,
    ExpertTemplate,
    ExpertWorkflowLabel,
    ExpertWorkflowRef,
    HireResult,
    HireSurface,
    HireVia,
    RaiseAttachment,
    RaiseResult,
    decode_day_one,
    decode_voice_preferences,
)
from backend.api.features.experts.presentation import template_presentation
from backend.api.features.experts.routine_jobs import (
    mark_routine_unscheduled as mark_routine_unscheduled,
)
from backend.api.features.experts.routine_jobs import (
    record_routine_fired as record_routine_fired,
)
from backend.api.features.experts.routine_jobs import (
    record_routine_thread as record_routine_thread,
)
from backend.api.features.experts.routines import create_routine as create_routine
from backend.api.features.experts.routines import delete_routine as delete_routine
from backend.api.features.experts.routines import disable_routine as disable_routine
from backend.api.features.experts.routines import enable_routine as enable_routine
from backend.api.features.experts.routines import get_routine as get_routine
from backend.api.features.experts.routines import install_routines
from backend.api.features.experts.routines import list_routines as list_routines
from backend.api.features.experts.tenancy import (
    ExpertLookupScope,
    resolve_expert_creation_scope,
)
from backend.api.features.experts.visibility import (
    TEMPLATE_ROWS,
    template_visible,
    visible_templates,
)
from backend.api.features.experts.workflow_chain import (
    build_workflow_chain,
    integration_providers,
)
from backend.api.features.library import db as library_db
from backend.api.features.library import model as library_model
from backend.api.features.orgs.db import get_user_default_team
from backend.api.features.store import skill_db
from backend.api.features.store.categories import category_match_values
from backend.blocks import get_output_block_ids
from backend.copilot.autopilot_mode import AUTOPILOT_MODES, AutopilotMode
from backend.copilot.briefing.outcome import DEFAULT_AGENT_NAME, run_link
from backend.copilot.dream.registry import ensure_expert_scheduled, sync_expert_scope
from backend.copilot.tools.skills import (
    BuiltInSkillError,
    SkillNotFoundError,
    copy_skill_to_expert,
    delete_user_skill,
    find_user_skill_slugs,
    get_default_skill_with_body,
    invalidate_skills_index_cache,
    skill_name_key,
)
from backend.data.db import execute_raw_with_schema
from backend.data.db import prisma as db_client
from backend.data.db import query_raw_with_schema, transaction
from backend.data.expert_access import (
    OWNED_ROWS_SQL,
    ExpertAccess,
    expert_access,
    owned_rows_where,
    owner_access_where,
)
from backend.data.expert_attribution import (
    resolve_attributable_expert as resolve_attributable_expert_row,
)
from backend.data.expert_run_output import (
    OutputType,
    classify_run_output,
    moderation_cleared_io,
    reconstruct_run_outputs,
)
from backend.data.expert_spend import (
    SpendWindow,
    get_spend,
    get_weekly_spend,
    reset_window_spend,
    spend_now,
    window_end,
)
from backend.data.expert_workflow_lock import workflow_trigger_lock
from backend.data.onboarding import complete_onboarding_step
from backend.data.onboarding_steps import OnboardingStep
from backend.data.tenancy import (
    agent_graph_attachment_barrier,
    has_live_resource_access,
)
from backend.data.user import get_user_by_id
from backend.util import type as type_utils
from backend.util.background import spawn_background_task
from backend.util.exceptions import (
    ConflictError,
    ExpertNotFoundError,
    ExpertPrivateTenancyNotFoundError,
    ExpertWriteNotReadableError,
    NotFoundError,
)
from backend.util.funnel_analytics import emit_funnel_event
from backend.util.posthog_events import PostHogEvent
from backend.util.sql import escape_like
from backend.util.timezone_utils import get_user_timezone_or_utc

if TYPE_CHECKING:
    from backend.executor.cluster_lock import AsyncClusterLock

logger = logging.getLogger(__name__)

# A setup job holding its lease longer than this died with its process; the
# longest measured setup (8 skills) is ~25 s per attempt.
SETUP_LEASE = timedelta(minutes=10)
_SETUP_ATTEMPTS = 3
_SETUP_RETRY_DELAY_SECONDS = 5


def raised_identity(name: str) -> str:
    # f-string, not str.format on a template: user names may contain { or },
    # which str.format would choke on.
    return f"I'm {name}, an AI Expert created by you. I use your instructions to help with your work."


# Postgres promises no row order without this, so the profile's workflow grid
# could reshuffle between loads; createdAt keeps the roster's authored order.
_WORKFLOW_ORDER = [{"createdAt": "asc"}, {"id": "asc"}]
# A template workflow has no LibraryAgent until hired (template rows always
# carry storeListingVersionId), whereas a row whose library agent was deleted
# (or orphaned with both source columns NULL) would link to a page that 404s.
LIVE_WORKFLOWS: prisma.types.ExpertWorkflowWhereInput = {
    "OR": [
        {"libraryAgentId": None, "NOT": [{"storeListingVersionId": None}]},
        {"LibraryAgent": {"is": {"isDeleted": False}}},
    ]
}

_WORKFLOW_ROW_INCLUDE: prisma.types.ExpertWorkflowInclude = {
    # AgentGraph carries the name/description of a user-created library agent;
    # LibraryAgent.name is only populated from a marketplace snapshot.
    "LibraryAgent": {"include": {"AgentGraph": {"include": {"Nodes": True}}}},
    "StoreListingVersion": True,
}
WORKFLOW_INCLUDE = {
    "Workflows": {
        "where": LIVE_WORKFLOWS,
        "include": _WORKFLOW_ROW_INCLUDE,
        "order_by": _WORKFLOW_ORDER,
    }
}
_ROSTER_WORKFLOW_INCLUDE: prisma.types.ExpertInclude = {
    "Workflows": {
        "where": LIVE_WORKFLOWS,
        "include": {
            "LibraryAgent": {"include": {"AgentGraph": True}},
            "StoreListingVersion": True,
        },
        "order_by": _WORKFLOW_ORDER,
    }
}
# A template workflow has no LibraryAgent — that row is created at hire time —
# so its chain has to come from the listing's own graph. Without it the
# marketplace profile cannot say what a workflow connects to.
_TEMPLATE_WORKFLOW_INCLUDE: prisma.types.ExpertInclude = {
    "Workflows": {
        "include": {
            "LibraryAgent": {"include": {"AgentGraph": True}},
            "StoreListingVersion": {
                "include": {"AgentGraph": {"include": {"Nodes": True}}}
            },
        },
        "order_by": _WORKFLOW_ORDER,
    }
}
_MAX_EXPERT_RUNS = 20
# One year: the window the at-a-glance activity graph draws.
EXPERT_ACTIVITY_DAYS = 365

FirstJobUnavailableError = raise_attachments.RaiseAttachmentUnavailableError


def _to_workflow_ref(row: prisma.models.ExpertWorkflow) -> ExpertWorkflowRef:
    listing = row.StoreListingVersion
    library_agent = row.LibraryAgent
    # A listing always carries both name and description (non-null columns), so
    # the pair is taken from one source or the other — never mixed, which would
    # pair a published title with the creator's private description.
    if listing is not None:
        name, description = listing.name, listing.description
    elif library_agent is not None:
        name, description = _library_agent_labels(library_agent)
    else:
        name, description = None, None
    nodes = _chain_nodes(row)
    return ExpertWorkflowRef(
        id=row.id,
        store_listing_version_id=row.storeListingVersionId,
        library_agent_id=row.libraryAgentId,
        graph_id=library_agent.agentGraphId if library_agent else None,
        name=name,
        description=description,
        schedule_cron=row.scheduleCron,
        schedule_id=row.scheduleId,
        chain=build_workflow_chain(nodes),
        integration_providers=integration_providers(nodes),
    )


def _chain_nodes(
    row: prisma.models.ExpertWorkflow,
) -> Sequence[prisma.models.AgentNode]:
    """The graph whose blocks the chain summarises: the hire's own library
    agent, or the marketplace listing behind a template that has none yet."""
    library_graph = row.LibraryAgent.AgentGraph if row.LibraryAgent else None
    if library_graph and library_graph.Nodes:
        return library_graph.Nodes
    listing_graph = (
        row.StoreListingVersion.AgentGraph if row.StoreListingVersion else None
    )
    if listing_graph and listing_graph.Nodes:
        return listing_graph.Nodes
    return []


def _library_agent_labels(
    row: prisma.models.LibraryAgent,
) -> tuple[str | None, str | None]:
    """Name/description of a library agent, mirroring ``LibraryAgent.from_db``.

    The columns hold a marketplace snapshot and are NULL on a user's own agent,
    whose real title lives on the graph.
    """
    graph = row.AgentGraph
    return (
        row.name if row.name is not None else (graph.name if graph else None),
        (
            row.description
            if row.description is not None
            else (graph.description if graph else None)
        ),
    )


def to_model(
    row: prisma.models.Expert,
    latest_run: prisma.models.AgentGraphExecution | None = None,
    weekly_spend: int = 0,
    daily_spend: int = 0,
    five_hour_spend: int = 0,
    spend_read_at: datetime | None = None,
) -> Expert:
    """Translate the overloaded ``voicePreferences`` column safely.

    Template rows store an internal ``{description, samples}`` JSON envelope
    so the hire flow can present choices. Hired rows must store only the final
    plain-text preference that is safe to render in prompts. Keep this branch
    on ``isTemplate`` until those representations have separate columns.
    """
    if row.isTemplate:
        voice_preferences, voice_samples = decode_voice_preferences(
            row.voicePreferences
        )
    else:
        voice_preferences, voice_samples = row.voicePreferences, []
    presentation = template_presentation(row)
    # Reset times come from the clock the spend was read with, so a read just
    # before a day or 5-hour boundary never pairs the old bucket's spend with
    # the next bucket's reset time.
    now = spend_read_at or spend_now()
    return Expert(
        id=row.id,
        name=row.name,
        avatar_url=presentation["avatarUrl"],
        color=row.color,
        role=row.role,
        job_title=row.jobTitle,
        tagline=presentation["tagline"],
        bio=presentation["bio"],
        skills=row.skills or [],
        categories=row.categories or [],
        identity=presentation["identity"],
        voice_preferences=voice_preferences,
        voice_samples=voice_samples,
        day_one=decode_day_one(row.dayOne),
        boundaries=row.boundaries,
        protected_soul_rules=list(PROTECTED_SOUL_RULES),
        is_template=row.isTemplate,
        is_draft=row.isDraft,
        access_flag=row.accessFlag,
        source_template_id=row.sourceTemplateId,
        is_archived=row.isArchived,
        workflows=[_to_workflow_ref(w) for w in row.Workflows or []],
        last_run_at=latest_run.createdAt if latest_run else None,
        last_run_status=run_status(latest_run) if latest_run else None,
        weekly_budget=scheduling.effective_weekly_budget(row),
        weekly_spend=weekly_spend,
        daily_budget=scheduling.effective_daily_budget(row),
        daily_spend=daily_spend,
        daily_resets_at=window_end("day", now),
        five_hour_budget=scheduling.effective_five_hour_budget(row),
        five_hour_spend=five_hour_spend,
        five_hour_resets_at=window_end("fivehour", now),
        schedules_paused_at=row.schedulesPausedAt,
        learning_paused_at=row.learningPausedAt,
        autopilot_mode=autopilot_mode_of(row),
        pod_id=row.podId,
        organization_id=row.organizationId,
        team_id=row.teamId,
        setup_status=_setup_status(row),
        setup_failures=row.setupFailures or [],
    )


async def set_expert_learning_paused(
    user_id: str, expert_id: str, paused: bool
) -> Expert | None:
    """Pause or resume nightly skill learning for one owned expert.

    Only future automated learning is affected: existing skills stay
    available and ordinary work continues. Returns ``None`` when the caller
    does not own an active expert with this id.
    """
    updated = await prisma.models.Expert.prisma().update_many(
        where={
            "id": expert_id,
            **owned_rows_where(user_id),
            "isTemplate": False,
            "isArchived": False,
        },
        data={"learningPausedAt": datetime.now(UTC) if paused else None},
    )
    if updated == 0:
        return None
    return await get_expert(user_id, expert_id, include_workflows=False)


def _setup_status(row: prisma.models.Expert) -> ExpertSetupStatus:
    # A job whose lease ran out died with its process; show it as retryable.
    if row.setupStatus == prisma.enums.ExpertSetupStatus.INSTALLING and (
        row.setupStartedAt is None
        or row.setupStartedAt < datetime.now(UTC) - SETUP_LEASE
    ):
        return "failed"
    return cast(ExpertSetupStatus, row.setupStatus.lower())


def run_status(execution: prisma.models.AgentGraphExecution) -> str:
    """The run's status as an expert surface reports it.

    A step that fails without a typed reason (a bad credential, say) leaves
    the run COMPLETED (executor/manager.py), but a run with a failed step
    must never read as done, so it reports FAILED."""
    status = str(execution.executionStatus)
    stats = execution.stats if isinstance(execution.stats, dict) else {}
    try:
        failed_steps = int(stats.get("node_error_count") or 0)
    except (TypeError, ValueError):
        failed_steps = 0
    if status == prisma.enums.AgentExecutionStatus.COMPLETED and failed_steps > 0:
        return str(prisma.enums.AgentExecutionStatus.FAILED)
    return status


async def _latest_runs(
    expert_ids: list[str],
) -> dict[str, prisma.models.AgentGraphExecution]:
    """Latest execution per expert, one indexed query via Prisma distinct."""
    if not expert_ids:
        return {}
    rows = await prisma.models.AgentGraphExecution.prisma().find_many(
        where={"expertId": {"in": expert_ids}, "isDeleted": False},
        order=[{"expertId": "asc"}, {"createdAt": "desc"}],
        distinct=["expertId"],
    )
    return {row.expertId: row for row in rows if row.expertId is not None}


async def list_templates(
    search_query: str | None = None,
    category: str | None = None,
    *,
    user_id: str | None = None,
) -> list[Expert]:
    """The roster templates *user_id* may see; None is a signed-out caller."""
    return await visible_templates(
        await list_all_templates(search_query, category), user_id
    )


async def list_all_templates(
    search_query: str | None = None,
    category: str | None = None,
) -> list[Expert]:
    """Every template, drafts and flagged ones included: only for a cache that
    every user shares, and that filters each read with ``visible_templates``."""
    rows = await prisma.models.Expert.prisma().find_many(
        where=_template_where(search_query, category),
        include=_TEMPLATE_WORKFLOW_INCLUDE,
    )
    return [to_model(row) for row in rows]


async def get_template(template_id: str, user_id: str | None = None) -> Expert | None:
    """One live roster template, read by id rather than found in the roster."""
    row = await _visible_template(template_id, user_id, _TEMPLATE_WORKFLOW_INCLUDE)
    return to_model(row) if row else None


async def _visible_template(
    template_id: str, user_id: str | None, include: prisma.types.ExpertInclude
) -> prisma.models.Expert | None:
    row = await template_row(template_id, include)
    if row is None or not await template_visible(row.isDraft, row.accessFlag, user_id):
        return None
    return row


async def get_held_template(template_id: str, user_id: str) -> Expert | None:
    """The live template behind an active hire *user_id* holds, whether or
    not they may still see it: re-hiring that hire starts its failed setup
    again, which ``hire_expert`` allows."""
    held = await prisma.models.Expert.prisma().count(
        where={
            **owner_access_where(user_id),
            "sourceTemplateId": template_id,
            "isArchived": False,
        }
    )
    if not held:
        return None
    row = await template_row(template_id, _TEMPLATE_WORKFLOW_INCLUDE)
    return to_model(row) if row else None


async def template_row(
    template_id: str, include: prisma.types.ExpertInclude
) -> prisma.models.Expert | None:
    """One live template, hidden or not: callers filter it."""
    return await prisma.models.Expert.prisma().find_first(
        where={"id": template_id, **TEMPLATE_ROWS}, include=include
    )


def _template_where(
    search_query: str | None, category: str | None
) -> prisma.types.ExpertWhereInput:
    where: prisma.types.ExpertWhereInput = {**TEMPLATE_ROWS}
    if category:
        # Not `category_filter_values`: with the canonical-category setting
        # on, that one hides uncategorised experts from the unfiltered roster.
        where["categories"] = {"has_some": category_match_values(category)}
    if search_query and (needle := escape_like(search_query.strip())):
        where["OR"] = [
            {"name": {"contains": needle, "mode": "insensitive"}},
            {"role": {"contains": needle, "mode": "insensitive"}},
            {"jobTitle": {"contains": needle, "mode": "insensitive"}},
            {"tagline": {"contains": needle, "mode": "insensitive"}},
            {"bio": {"contains": needle, "mode": "insensitive"}},
        ]
    return where


async def with_bundled_skills(
    templates: list[Expert], user_id: str | None
) -> list[ExpertTemplate]:
    """Attach to each template the live Skills Hub listings it bundles —
    exactly what ``hire_expert`` installs."""
    bundled = await _live_bundled_skills([t.id for t in templates])
    return [
        ExpertTemplate(
            **template.model_dump(), bundled_skills=bundled.get(template.id, [])
        )
        for template in templates
    ]


async def _live_bundled_skills(
    template_ids: list[str],
) -> dict[str, list[ExpertBundledSkill]]:
    """Per template id, the live Hub listings it bundles, in roster order."""
    rows = await prisma.models.ExpertSkillListing.prisma().find_many(
        where={"expertId": {"in": template_ids}}, order={"position": "asc"}
    )
    live = await skill_db.get_live_skills(sorted({r.skillListingId for r in rows}))
    return {
        template_id: [
            ExpertBundledSkill(
                id=row.skillListingId,
                slug=skill.slug,
                title=skill.title,
                description=skill.description,
            )
            for row in rows
            if row.expertId == template_id and (skill := live.get(row.skillListingId))
        ]
        for template_id in template_ids
    }


# Ceiling on in-flight Redis reads inside ``_weekly_spends``. The roster is
# user-controlled and unbounded, so an uncapped ``gather`` would ask the shared
# Redis pool for one connection per hired expert on every team-page load.
_WEEKLY_SPEND_READ_CONCURRENCY = 10


async def _weekly_spends(expert_ids: list[str]) -> dict[str, int]:
    """Weekly spend per expert, one Redis read each, run concurrently.

    A read that fails degrades that expert to 0 rather than failing the whole
    roster: the team page still renders, just without that spend figure.
    """
    semaphore = asyncio.Semaphore(_WEEKLY_SPEND_READ_CONCURRENCY)

    async def read(expert_id: str) -> tuple[str, int]:
        async with semaphore:
            try:
                return expert_id, await get_weekly_spend(expert_id)
            except Exception:
                logger.warning(
                    "Failed to read weekly spend for expert #%s",
                    expert_id,
                    exc_info=True,
                )
                return expert_id, 0

    return dict(await asyncio.gather(*(read(expert_id) for expert_id in expert_ids)))


async def _short_window_spends(
    rows: list[prisma.models.Expert], now: datetime
) -> dict[str, tuple[int, int]]:
    """(daily, 5-hour) spend for the experts that set either cap. Experts
    with neither cost no Redis read, so the roster stays as cheap as before
    for owners who never use the extra limits."""
    semaphore = asyncio.Semaphore(_WEEKLY_SPEND_READ_CONCURRENCY)

    async def read(row: prisma.models.Expert) -> tuple[str, tuple[int, int]]:
        async with semaphore:
            try:
                return row.id, (
                    await get_spend(row.id, "day", now),
                    await get_spend(row.id, "fivehour", now),
                )
            except Exception:
                logger.warning(
                    "Failed to read short-window spend for expert #%s",
                    row.id,
                    exc_info=True,
                )
                return row.id, (0, 0)

    wanted = [
        row
        for row in rows
        if scheduling.effective_daily_budget(row) is not None
        or scheduling.effective_five_hour_budget(row) is not None
    ]
    return dict(await asyncio.gather(*(read(row) for row in wanted)))


async def expert_team_names(user_id: str, expert_ids: list[str]) -> dict[str, str]:
    """The name of the team each of these experts of *user_id*'s is in."""
    rows = await prisma.models.Expert.prisma().find_many(
        where={**owner_access_where(user_id), "id": {"in": expert_ids}},
        include={"Team": True},
    )
    return {row.id: row.Team.name for row in rows if row.Team}


async def list_experts(
    user_id: str,
    *,
    with_metrics: bool = True,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    team_ids: list[str] | None = None,
    personal_only: bool = False,
) -> list[Expert]:
    """List the user's hired roster, with workflow names always included.

    Set ``with_metrics=False`` to skip the ``AgentGraphExecution`` lookup and
    the per-expert Redis spend reads — callers that only render name/role/id
    and workflow names (e.g. the copilot team-context roster) would otherwise
    pay for ``latest_run``/``weekly_spend`` data they discard. Those fields
    come back as their unset defaults (``None`` / ``0``) in that case.
    """
    where: prisma.types.ExpertWhereInput = {
        **owner_access_where(user_id),
        "isArchived": False,
    }
    if organization_id is None:
        organization_id, _ = await get_user_default_team(user_id)
    if organization_id is None or not await has_live_resource_access(
        user_id, organization_id, team_id_restriction, "view"
    ):
        return []
    where["organizationId"] = organization_id
    if team_id_restriction is not None:
        where["teamId"] = team_id_restriction
    rows = await prisma.models.Expert.prisma().find_many(
        where=where,
        include=_ROSTER_WORKFLOW_INCLUDE,
    )
    if not with_metrics:
        return [to_model(row) for row in rows]
    latest_runs = await _latest_runs([row.id for row in rows])
    weekly_spends = await _weekly_spends([row.id for row in rows])
    spend_read_at = spend_now()
    short_spends = await _short_window_spends(rows, spend_read_at)
    credential_providers = await _credential_providers(user_id, rows)
    return [
        to_model(
            row,
            latest_runs.get(row.id),
            weekly_spends.get(row.id, 0),
            *short_spends.get(row.id, (0, 0)),
            spend_read_at=spend_read_at,
        ).model_copy(update=_credential_fields(credential_providers.get(row.id, [])))
        for row in rows
    ]


async def _credential_providers(
    user_id: str, rows: list[prisma.models.Expert]
) -> dict[str, list[str]]:
    """Each expert's live grants, or nothing when the read fails.

    The logos are decoration on the roster and the expert page; a credential
    outage must not take the whole expert with it.
    """
    try:
        return await expert_credential_providers(user_id, rows)
    except Exception:
        logger.exception("Failed to read credential providers for experts")
        return {}


def _credential_fields(providers: list[str]) -> dict[str, object]:
    """The count is every grant; the logos show each provider once, in the
    order it was first granted."""
    return {
        "credential_count": len(providers),
        "credential_providers": list(dict.fromkeys(providers)),
    }


async def list_expert_identities(
    user_id: str, *, organization_id: str | None = None
) -> list[ExpertIdentity]:
    """Return the lifetime roster without hydrating team-page details.

    Raw SQL rather than a Prisma projection: ``find_many`` has no partial
    ``select`` in prisma-client-py, so the ORM path would hydrate every Expert
    column (including the Soul text this endpoint exists to avoid) on every
    copilot mount. Only ``{schema_prefix}`` and ``OWNED_ROWS_SQL`` are
    interpolated, both server-side constants and never request data, and
    ``user_id`` is bound as ``$1``. ``experts_db_test.py`` asserts the selected
    columns so a ``schema.prisma`` rename fails in CI instead of at runtime.
    """
    if organization_id is None:
        organization_id, _ = await get_user_default_team(user_id)
    if organization_id is None or not await has_live_resource_access(
        user_id, organization_id, None, "view"
    ):
        return []
    return await query_raw_with_schema(
        f"""
        SELECT "id", "name", "avatarUrl" AS "avatar_url", "color", "role",
               "jobTitle" AS "job_title", "isArchived" AS "is_archived",
               CASE
                   WHEN "autopilotMode" IN ('ask_first', 'auto', 'unsupervised')
                   THEN "autopilotMode"
                   ELSE NULL
               END AS "autopilot_mode",
               "createdAt" AS "created_at"
        FROM {{schema_prefix}}"Expert"
        WHERE {OWNED_ROWS_SQL} AND "isTemplate" = false AND "organizationId" = $2
        """,
        user_id,
        organization_id,
        model=ExpertIdentity,
    )


async def owns_active_expert(user_id: str, expert_id: str) -> bool:
    """True iff *user_id* owns *expert_id* and that expert is still hireable.

    The ownership half is the point: callers use this to authorise writes, so
    a fired (archived), template, or someone else's expert must all answer
    False here rather than being distinguished by the caller.
    """
    return await _owned_active_expert(user_id, expert_id) is not None


async def active_expert_ids(user_id: str, expert_ids: set[str]) -> set[str]:
    """Which of *expert_ids* are live hires of *user_id*, in one query.

    The batched form of :func:`owns_active_expert`, for callers holding a set:
    a per-id loop is unbounded in the number of experts on a request that
    previously did no expert work at all.
    """
    if not expert_ids:
        return set()
    rows = await prisma.models.Expert.prisma().find_many(
        where={
            "id": {"in": sorted(expert_ids)},
            **owner_access_where(user_id),
            "isArchived": False,
        }
    )
    accessible = {
        (row.organizationId, row.teamId): await has_live_resource_access(
            user_id, row.organizationId, row.teamId, "execute"
        )
        for row in rows
        if row.organizationId is not None
    }
    return {
        row.id
        for row in rows
        if row.organizationId is not None
        and accessible.get((row.organizationId, row.teamId), False)
    }


async def owns_private_active_expert(
    user_id: str, expert_id: str, *, organization_id: str | None = None
) -> bool:
    """True iff *user_id* owns *expert_id* as a live, private hire.

    A TEAM/ORG expert has no sharing rules, so writing its folder would
    mutate an expert the chat side resolves to no grants at all.
    """
    expert = await _owned_active_expert(user_id, expert_id)
    return expert is not None and (
        organization_id is None or expert.organizationId == organization_id
    )


async def get_expert(
    user_id: str,
    expert_id: str,
    *,
    include_workflows: bool = True,
    include_archived: bool = False,
    include_credentials: bool = False,
    organization_id: str | None | ExpertLookupScope = ExpertLookupScope.SAVED,
) -> Expert | None:
    """Fetch a hired expert owned by *user_id*.

    Set ``include_workflows=False`` to skip the ExpertWorkflow → LibraryAgent
    + StoreListingVersion joins when the caller only needs the expert's own
    columns. The returned model then always carries an empty ``workflows``
    list — never use that flag to decide whether workflows are installed.

    Set ``include_credentials=True`` to fill ``credential_count`` and
    ``credential_providers`` the way the roster does. Off by default because
    the read seeds the expert's allow-list on first touch, and most callers
    (hire, raise, the scheduler's scope gate) only need the expert's columns.

    Archived experts are hidden by default so product surfaces treat them as
    gone. Set ``include_archived=True`` when the caller must distinguish
    "archived" (reversible — re-hire revives) from "deleted": the scheduler's
    scope gate uses this to skip firings without destroying schedules that
    an un-archive should bring back.
    """
    where: prisma.types.ExpertWhereInput = {
        "id": expert_id,
        **owner_access_where(user_id),
    }
    if organization_id is None:
        organization_id, _ = await get_user_default_team(user_id)
        if organization_id is None:
            return None
    if organization_id != ExpertLookupScope.SAVED:
        where["organizationId"] = organization_id
    if not include_archived:
        where["isArchived"] = False
    row = await prisma.models.Expert.prisma().find_first(
        where=where,
        include=WORKFLOW_INCLUDE if include_workflows else None,
    )
    if (
        row is None
        or row.organizationId is None
        or not await has_live_resource_access(
            user_id, row.organizationId, row.teamId, "view"
        )
    ):
        return None
    latest_runs = await _latest_runs([row.id])
    spend_read_at = spend_now()
    short_spends = await _short_window_spends([row], spend_read_at)
    expert = to_model(
        row,
        latest_runs.get(row.id),
        await get_weekly_spend(row.id),
        *short_spends.get(row.id, (0, 0)),
        spend_read_at=spend_read_at,
    )
    if not include_credentials:
        return expert
    credential_providers = await _credential_providers(user_id, [row])
    return expert.model_copy(
        update=_credential_fields(credential_providers.get(row.id, []))
    )


async def list_expert_runs(
    user_id: str, expert_id: str, limit: int = _MAX_EXPERT_RUNS
) -> list[ExpertRun]:
    """Recent expert-attributed executions with a classified output type.

    Owner-scoped: the execution, review and workflow lookups all filter by
    *user_id*, so one user's Work surface can never surface another's runs.
    Raises :class:`ExpertNotFoundError` when the expert isn't a live hire of
    this user.
    """
    expert = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        },
        include=WORKFLOW_INCLUDE,
    )
    if expert is None:
        raise ExpertNotFoundError(expert_id)

    workflow_by_graph = {
        w.LibraryAgent.agentGraphId: w
        for w in expert.Workflows or []
        if w.LibraryAgent is not None
    }

    executions = await prisma.models.AgentGraphExecution.prisma().find_many(
        where={"userId": user_id, "expertId": expert_id, "isDeleted": False},
        order={"createdAt": "desc"},
        take=limit,
        include={"AgentPreset": True},
    )
    if not executions:
        return []
    execution_ids = [execution.id for execution in executions]

    # Exact per-execution review state (WAITING reviews for exactly these
    # ids) — a page of the user's newest reviews could miss an older run
    # that is still genuinely blocked.
    waiting_reviews, classified = await asyncio.gather(
        # Grouped, not loaded: a review row holds its whole payload.
        prisma.models.PendingHumanReview.prisma().group_by(
            by=["graphExecId"],
            where={
                "userId": user_id,
                "status": prisma.enums.ReviewStatus.WAITING,
                "graphExecId": {"in": execution_ids},
            },
        ),
        _classify_run_outputs(execution_ids),
    )
    reviewing = {review["graphExecId"] for review in waiting_reviews}

    return [
        _to_expert_run(
            execution,
            workflow_by_graph.get(execution.agentGraphId),
            *classified.get(execution.id, ("unknown", None)),
            needs_review=execution.id in reviewing,
        )
        for execution in executions
    ]


class _DayCount(BaseModel):
    day: date
    count: int


_ACTIVITY_TABLES: dict[str, str] = {
    "ChatSession": "",
    "AgentGraphExecution": 'AND "isDeleted" = false',
}


async def _count_expert_rows_by_day(
    table: Literal["ChatSession", "AgentGraphExecution"],
    user_id: str,
    expert_id: str,
    since: datetime,
    tz_name: str,
) -> dict[date, int]:
    """Rows of *table* stamped with this expert, bucketed by the owner's
    calendar day. ``createdAt`` is a UTC wall-clock ``timestamp``, so it is
    re-tagged as UTC before shifting into the owner's zone."""
    rows = await query_raw_with_schema(
        f"""
        SELECT (("createdAt" AT TIME ZONE 'UTC') AT TIME ZONE $3::text)::date AS day,
               COUNT(*)::int AS count
        FROM {{schema_prefix}}"{table}"
        WHERE "userId" = $1
          AND "expertId" = $2
          AND "createdAt" >= ($4::timestamptz AT TIME ZONE 'UTC')
          {_ACTIVITY_TABLES[table]}
        GROUP BY day
        """,
        user_id,
        expert_id,
        tz_name,
        since,
        model=_DayCount,
    )
    return {row.day: row.count for row in rows}


async def get_expert_activity(user_id: str, expert_id: str) -> ExpertActivity:
    """Per-day chat sessions and runs for the last :data:`EXPERT_ACTIVITY_DAYS`,
    on the owner's calendar so "today" matches what they see.

    Raises :class:`ExpertNotFoundError` when the expert isn't a live hire of
    this user.
    """
    if not await owns_active_expert(user_id, expert_id):
        raise ExpertNotFoundError(expert_id)

    user = await get_user_by_id(user_id)
    tz_name = get_user_timezone_or_utc(user.timezone if user else None)
    tz = ZoneInfo(tz_name)
    today = datetime.now(tz).date()
    first_day = today - timedelta(days=EXPERT_ACTIVITY_DAYS - 1)
    since = datetime.combine(first_day, time.min, tzinfo=tz)

    sessions, runs = await asyncio.gather(
        _count_expert_rows_by_day("ChatSession", user_id, expert_id, since, tz_name),
        _count_expert_rows_by_day(
            "AgentGraphExecution", user_id, expert_id, since, tz_name
        ),
    )
    days = [
        first_day + timedelta(days=offset) for offset in range(EXPERT_ACTIVITY_DAYS)
    ]
    return ExpertActivity(
        timezone=tz_name,
        days=[
            ExpertActivityDay(
                day=day, sessions=sessions.get(day, 0), runs=runs.get(day, 0)
            )
            for day in days
        ],
    )


async def _classify_run_outputs(
    execution_ids: list[str],
) -> dict[str, tuple[OutputType, str | None]]:
    """Batch-classify run outputs: one bounded query for the OUTPUT-block
    node executions (plus their input and output rows) of all listed
    executions, instead of a full ``get_graph_execution`` per run.

    ``execution_ids`` must already be user-scoped by the caller (they come
    from the owner-filtered executions query). Any per-execution parse
    failure degrades that run to ``("unknown", None)`` — one corrupt run
    must never 500 the whole Work tab.
    """
    node_execs = await prisma.models.AgentNodeExecution.prisma().find_many(
        where={
            "agentGraphExecutionId": {"in": execution_ids},
            "Node": {"is": {"agentBlockId": {"in": list(get_output_block_ids())}}},
            "executionStatus": {"not": prisma.enums.AgentExecutionStatus.INCOMPLETE},
        },
        include={"Input": True, "Output": True},
    )
    by_execution: dict[str, list[prisma.models.AgentNodeExecution]] = defaultdict(list)
    for node_exec in node_execs:
        by_execution[node_exec.agentGraphExecutionId].append(node_exec)

    classified: dict[str, tuple[OutputType, str | None]] = {}
    for execution_id in execution_ids:
        try:
            classified[execution_id] = classify_run_output(
                _outputs_from_node_execs(by_execution.get(execution_id, []))
            )
        except Exception as e:
            logger.warning(
                f"Failed to classify outputs for run #{execution_id}: "
                f"{type(e).__name__}: {e}"
            )
            classified[execution_id] = ("unknown", None)
    return classified


def _outputs_from_node_execs(
    node_execs: list[prisma.models.AgentNodeExecution],
) -> dict[str, list[JsonValue]]:
    return reconstruct_run_outputs(
        [
            (
                node_exec.queuedTime,
                node_exec.addedTime,
                _node_exec_inputs(node_exec),
                _node_exec_outputs(node_exec),
            )
            for node_exec in node_execs
        ]
    )


def _node_exec_inputs(
    node_exec: prisma.models.AgentNodeExecution,
) -> dict[str, JsonValue]:
    """Mirror ``NodeExecutionResult.from_db`` input precedence: moderation-cleared
    inputs win over the denormalized ``executionData`` blob, which wins over the
    Input rows. Skipping the cleared branch would drop the name/value pins of a
    moderated OUTPUT node and misclassify the run as ``unknown``.
    """
    cleared_inputs, _ = moderation_cleared_io(node_exec.stats)
    if cleared_inputs is not None:
        return cleared_inputs
    if node_exec.executionData is not None:
        return cast(
            dict[str, JsonValue],
            type_utils.convert(node_exec.executionData, dict),
        )
    return {
        row.name: type_utils.convert(row.data, JsonValue)
        for row in node_exec.Input or []
    }


def _node_exec_outputs(
    node_exec: prisma.models.AgentNodeExecution,
) -> dict[str, list[JsonValue]]:
    _, cleared_outputs = moderation_cleared_io(node_exec.stats)
    if cleared_outputs is not None:
        return cleared_outputs
    outputs: dict[str, list[JsonValue]] = defaultdict(list)
    for row in node_exec.Output or []:
        outputs[row.name].append(type_utils.convert(row.data, JsonValue))
    return outputs


def _run_source(execution: prisma.models.AgentGraphExecution) -> ExpertRunSource:
    preset = getattr(execution, "AgentPreset", None)
    if preset is None:
        return "manual"
    return "trigger" if preset.webhookId else "scheduled"


def _to_expert_run(
    execution: prisma.models.AgentGraphExecution,
    workflow: prisma.models.ExpertWorkflow | None,
    output_type: OutputType,
    output_key: str | None,
    *,
    needs_review: bool,
) -> ExpertRun:
    listing = workflow.StoreListingVersion if workflow else None
    library_agent = workflow.LibraryAgent if workflow else None
    library_agent_id = workflow.libraryAgentId if workflow else None
    # Library-only workflows carry no listing, so the name comes from the
    # user's own library agent rather than falling through to the placeholder.
    if listing is not None:
        agent_name = listing.name
    elif library_agent is not None:
        agent_name = _library_agent_labels(library_agent)[0] or DEFAULT_AGENT_NAME
    else:
        agent_name = DEFAULT_AGENT_NAME
    return ExpertRun(
        execution_id=execution.id,
        graph_id=execution.agentGraphId,
        agent_name=agent_name,
        library_agent_id=library_agent_id,
        status=cast(ExpertRunStatus, run_status(execution).lower()),
        output_type=output_type,
        output_key=output_key,
        needs_review=needs_review,
        source=_run_source(execution),
        started_at=execution.startedAt,
        ended_at=execution.endedAt,
        link=run_link(
            library_agent_id, execution.id, execution.organizationId, execution.teamId
        ),
        organization_id=execution.organizationId,
        team_id=execution.teamId,
    )


async def installed_workflow_ids(
    user_id: str, expert_id: str, graph_id: str
) -> set[str] | None:
    """IDs of the expert's live installations of *graph_id*, or None when
    *user_id* can no longer reach the expert.

    The same access ``get_expert`` decides, for the scheduler's check of a
    workflow's installations, without loading the expert's workflows, runs
    and spend."""
    row = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        },
        include={
            "Workflows": {
                "where": {
                    "LibraryAgent": {
                        "is": {"isDeleted": False, "agentGraphId": graph_id}
                    }
                }
            }
        },
    )
    if (
        row is None
        or row.organizationId is None
        or not await has_live_resource_access(
            user_id, row.organizationId, row.teamId, "view"
        )
    ):
        return None
    return {workflow.id for workflow in row.Workflows or []}


async def expert_row_exists(user_id: str, expert_id: str) -> bool:
    """Lenient existence check for a hired expert row owned by *user_id*.

    Unlike :func:`get_expert` this ignores visibility and archive state, so
    callers can tell "row exists but is not currently accessible" (archived /
    no-longer-private) apart from "row truly gone". The copilot-turn
    scheduler uses it to keep schedules registered for recovery instead of
    irreversibly self-deleting them.
    """
    count = await prisma.models.Expert.prisma().count(
        where={
            "id": expert_id,
            **owned_rows_where(user_id),
            "isTemplate": False,
        }
    )
    return count > 0


async def expert_setup_status(user_id: str, expert_id: str) -> ExpertSetupStatus:
    """Where the owner's expert is in its hire setup; "ready" if not found."""
    row = await prisma.models.Expert.prisma().find_first(
        where={"id": expert_id, **owned_rows_where(user_id)}
    )
    return _setup_status(row) if row is not None else "ready"


async def resolve_private_expert_tenancy(
    user_id: str, expert_id: str
) -> tuple[str, str | None]:
    """Return the owner scope for an active, owner-only PRIVATE expert.

    TEAM and ORG experts are deliberately unsupported for now. Checking the
    visibility here before resolving or rewriting any child resource keeps
    those future scopes fail-closed instead of silently moving them into the
    owner's personal organization.
    """
    row = await _active_private_expert_row(user_id, expert_id)
    return await _private_expert_owner_scope(user_id, row)


async def check_private_expert(user_id: str, expert_id: str) -> CheckedExpert:
    """The owner's active PRIVATE expert and the scope its work belongs to.

    Everything an expert's turn needs to know about its expert before the
    model runs, in one call: that the expert is still the owner's own (the
    rules of :func:`resolve_private_expert_tenancy`), the saved
    organization and team it works in, how far its hire setup got, and the
    columns its identity prompt is built from. The latest run and the weekly
    spend that :func:`get_expert` adds for the roster are not read.

    The saved expert row determines the scope that is checked for live access.
    """
    row = await _active_private_expert_row(user_id, expert_id)
    organization_id, team_id = await _private_expert_owner_scope(user_id, row)
    return CheckedExpert(
        expert=to_model(row), organization_id=organization_id, team_id=team_id
    )


async def _active_private_expert_row(
    user_id: str, expert_id: str
) -> prisma.models.Expert:
    expert = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        }
    )
    if expert is None:
        raise ExpertNotFoundError(expert_id)
    return expert


async def _private_expert_owner_scope(
    user_id: str, expert: prisma.models.Expert
) -> tuple[str, str | None]:
    if expert.organizationId is None or not await has_live_resource_access(
        user_id, expert.organizationId, expert.teamId, "execute"
    ):
        raise ExpertPrivateTenancyNotFoundError(expert.id)
    return expert.organizationId, expert.teamId


async def hire_expert(
    user_id: str,
    template_id: str,
    name: str | None,
    surface: HireSurface | None = None,
    via: HireVia | None = None,
    *,
    organization_id: str | None = None,
) -> HireResult:
    """Hire *template_id* and return as soon as the expert's row exists.

    Its workflows, skills and routines install afterwards (``_run_hire_setup``);
    the expert reports progress through ``setup_status``. Re-hiring an expert
    whose setup failed or was abandoned starts that setup again.
    """
    try:
        return await _hire_expert_impl(
            user_id, template_id, name, surface, organization_id, via
        )
    except Exception:
        emit_funnel_event(
            user_id,
            PostHogEvent.HIRE_FAILED,
            {"template_id": template_id, "failed_preloads_count": 0},
        )
        raise


async def _hire_expert_impl(
    user_id: str,
    template_id: str,
    name: str | None,
    surface: HireSurface | None,
    organization_id: str | None = None,
    via: HireVia | None = None,
) -> HireResult:
    template = await template_row(template_id, WORKFLOW_INCLUDE)
    if template is None:
        raise ExpertTemplateNotFoundError(template_id)
    # A template the user may not see takes no new hire, but a hire of it they
    # already hold can still start its failed setup again.
    held_only = not await template_visible(
        template.isDraft, template.accessFlag, user_id
    )

    organization_id, team_id = await resolve_expert_creation_scope(
        user_id, organization_id
    )

    create_data: prisma.types.ExpertCreateInput = {
        **template_copy(template, name),
        "ownerUserId": user_id,
        "organizationId": organization_id,
        "teamId": team_id,
        "visibility": ResourceVisibility.PRIVATE,
    }

    try:
        expert, state = await _reserve_hired_expert(
            user_id,
            template_id,
            organization_id,
            team_id,
            create_data,
            held_only=held_only,
        )
    except prisma.errors.UniqueViolationError:
        # A caller running older code may not participate in the advisory lock.
        # Retry after the failed transaction so its winning row is handled by
        # the same capacity-aware path.
        expert, state = await _reserve_hired_expert(
            user_id,
            template_id,
            organization_id,
            team_id,
            create_data,
            held_only=held_only,
        )

    if state == "revived":
        # Resuming the revived expert's schedules resumes its memory crons.
        expert = await _resume_revived_hire(expert)
    elif state == "created":
        _schedule_expert_memory(user_id, expert.id)
    # A hire the user made themselves ticks the wallet's marketplace step and the
    # onboarding wizard's picks don't; recording it never fails the hire.
    if state != "existing" and surface in ("expert_page", "copilot"):
        spawn_background_task(
            complete_onboarding_step(user_id, OnboardingStep.MARKETPLACE_ADD_AGENT),
            name=f"marketplace-step-{expert.id}",
        )
    # A hire that runs setup is counted by its job, once its preloads are
    # known; an idempotent re-hire of an already-active expert is not a hire.
    if state == "created" or await claim_setup(expert.id):
        spawn_background_task(
            _run_hire_setup(
                user_id,
                expert.id,
                template.id,
                count_hire=state != "existing",
                surface=surface,
                via=via,
            ),
            name=f"hire-setup-{expert.id}",
        )
        if state != "created":
            expert = await _reload_expert(expert)
    elif state == "revived":
        _emit_expert_hired(user_id, expert, template.id, 0, surface, via)
    return HireResult.of(to_model(expert), joined=state != "existing")


def template_copy(
    template: prisma.models.Expert, name: str | None
) -> prisma.types.ExpertCreateInput:
    """What a new hire of *template* takes from it, its setup just started.
    Who owns the hire and where it lives are the caller's to add."""
    # Copy the plain description, never the template's sample envelope: a hire
    # that skips the voice pick must not leave raw JSON in the prompt, and the
    # pick (when made) overwrites this via the soul PATCH anyway.
    presentation = template_presentation(template)
    template_voice, _ = decode_voice_preferences(template.voicePreferences)
    copied: prisma.types.ExpertCreateInput = {
        "name": name or template.name,
        "avatarUrl": presentation["avatarUrl"],
        "color": template.color,
        "role": template.role,
        "jobTitle": template.jobTitle,
        "tagline": presentation["tagline"],
        "bio": presentation["bio"],
        # The bundled installs record each name, so the row lists only skills
        # the hire actually owns.
        "skills": [],
        "categories": template.categories or [],
        # No dayOne: it is the template's pre-hire promise, not the hire's.
        "identity": presentation["identity"],
        "voicePreferences": template_voice,
        "boundaries": template.boundaries,
        "sourceTemplateId": template.id,
        "setupStatus": prisma.enums.ExpertSetupStatus.INSTALLING,
        "setupStartedAt": datetime.now(UTC),
    }
    if template.toolProfile is not None:
        copied["toolProfile"] = template.toolProfile
    return copied


def _schedule_expert_memory(user_id: str, expert_id: str) -> None:
    """Register a new expert's memory crons without holding up its hire.

    Safe to race an archive or a pause: registration never resumes a paused
    scope, whenever it lands. Crons registered for a scope paused meanwhile
    are held back by the fire gate and removed by the reconcile pass.
    Only revive and the resume route resume.
    """
    spawn_background_task(
        ensure_expert_scheduled(user_id, expert_id),
        name=f"expert-memory-schedule-{expert_id}",
    )


def _emit_expert_hired(
    user_id: str,
    expert: prisma.models.Expert,
    template_id: str,
    failed_preloads_count: int,
    surface: HireSurface | None,
    via: HireVia | None = None,
) -> None:
    hired: dict[str, str | int] = {
        "expert_id": expert.id,
        "template_id": template_id,
        "name": expert.name,
        "failed_preloads_count": failed_preloads_count,
    }
    if surface is not None:
        hired["surface"] = surface
    if via is not None:
        hired["via"] = via
    emit_funnel_event(user_id, PostHogEvent.EXPERT_HIRED, hired)


async def _reload_expert(row: prisma.models.Expert) -> prisma.models.Expert:
    refreshed = await prisma.models.Expert.prisma().find_unique(
        where={"id": row.id}, include=WORKFLOW_INCLUDE
    )
    return refreshed or row


async def claim_setup(expert_id: str) -> bool:
    """Take the setup lease of a hire whose setup failed or whose job died.

    One conditional update, so two concurrent re-hires start one job.
    """
    now = datetime.now(UTC)
    claimed = await prisma.models.Expert.prisma().update_many(
        where={
            "id": expert_id,
            "OR": [
                {"setupStatus": prisma.enums.ExpertSetupStatus.FAILED},
                {
                    "setupStatus": prisma.enums.ExpertSetupStatus.INSTALLING,
                    "setupStartedAt": {"lt": now - SETUP_LEASE},
                },
            ],
        },
        data={
            "setupStatus": prisma.enums.ExpertSetupStatus.INSTALLING,
            "setupStartedAt": now,
        },
    )
    return claimed == 1


async def _run_hire_setup(
    user_id: str,
    expert_id: str,
    template_id: str,
    *,
    count_hire: bool = False,
    surface: HireSurface | None = None,
    via: HireVia | None = None,
) -> None:
    """Install a hire's workflows, skills and routines, retrying what failed.

    Every step skips what an earlier run installed, so a retry or a re-claimed
    setup finishes the job instead of duplicating it. *count_hire* emits the
    hire's ``expert_hired`` once the failed preloads are known.
    """
    failures: list[str] | None = None
    failed_preloads: list[str] = []
    ready = False
    for attempt in range(_SETUP_ATTEMPTS):
        if attempt:
            await asyncio.sleep(_SETUP_RETRY_DELAY_SECONDS * attempt)
        try:
            failed_preloads, failed_rest = await _install_hire_contents(
                user_id, expert_id, template_id
            )
        except Exception:
            # Keeps the last named failures: a raise tells us nothing new.
            logger.exception(f"Setup attempt {attempt + 1} failed for #{expert_id}")
            continue
        failures = failed_preloads + failed_rest
        ready = not failures
        if ready:
            break
    if failures is None:
        failed_preloads = await _uninstalled_preloads(expert_id, template_id)
        failures = failed_preloads
    settled = await prisma.models.Expert.prisma().update_many(
        where={"id": expert_id, **owned_rows_where(user_id)},
        data={
            "setupStatus": (
                prisma.enums.ExpertSetupStatus.READY
                if ready
                else prisma.enums.ExpertSetupStatus.FAILED
            ),
            "setupFailures": failures or [],
        },
    )
    if not count_hire or not settled:
        return
    hire = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    if hire is not None:
        _emit_expert_hired(
            user_id, hire, template_id, len(failed_preloads), surface, via
        )


async def _uninstalled_preloads(expert_id: str, template_id: str) -> list[str]:
    """The template's preloads the hire still lacks, for a setup that never
    got far enough to name its failures."""
    template = await prisma.models.Expert.prisma().find_unique(
        where={"id": template_id}, include=WORKFLOW_INCLUDE
    )
    installed = {
        w.storeListingVersionId
        for w in await prisma.models.ExpertWorkflow.prisma().find_many(
            where={"expertId": expert_id}
        )
    }
    return [
        w.StoreListingVersion.name if w.StoreListingVersion else w.storeListingVersionId
        for w in (template.Workflows if template else None) or []
        if w.storeListingVersionId and w.storeListingVersionId not in installed
    ]


async def _install_hire_contents(
    user_id: str, expert_id: str, template_id: str
) -> tuple[list[str], list[str]]:
    """Install what the hire does not have yet; return the preloads, then
    the skills and routines, that still failed."""
    template = await prisma.models.Expert.prisma().find_unique(
        where={"id": template_id}, include=WORKFLOW_INCLUDE
    )
    expert = await prisma.models.Expert.prisma().find_unique(
        where={"id": expert_id},
        include={"Workflows": True, "Routines": True},
    )
    if template is None or expert is None:
        raise ExpertNotFoundError(expert_id)
    installed_listings = {w.storeListingVersionId for w in expert.Workflows or []}
    installed_routines = {r.key for r in expert.Routines or []}
    failed_preloads = await _install_preloads(
        expert_id,
        user_id,
        [
            w
            for w in template.Workflows or []
            if w.storeListingVersionId not in installed_listings
        ],
    )
    failed = await _install_bundled_skills(
        user_id, expert_id, template_id, installed=set(expert.skills or [])
    )
    failed += await install_routines(
        expert_id,
        [
            r
            for r in await _template_routines(template_id)
            if r.key not in installed_routines
        ],
    )
    return failed_preloads, failed


async def _reserve_hired_expert(
    user_id: str,
    template_id: str,
    organization_id: str,
    team_id: str | None,
    create_data: prisma.types.ExpertCreateInput,
    *,
    held_only: bool = False,
) -> tuple[prisma.models.Expert, Literal["existing", "revived", "created"]]:
    """Atomically get, revive, or create one hired expert.

    Hires share the same per-user lock and active-team capacity check as
    raised experts. An idempotent retry of an already-active hire does not
    consume capacity, while reviving an archived hire does. With *held_only*,
    for a template the user may no longer see, only their active hire comes
    back; reviving or creating one is refused as if the template were gone.
    """
    async with transaction() as tx:
        await _lock_expert_creation(tx, user_id)
        existing = await tx.expert.find_first(
            where={
                **owned_rows_where(user_id),
                "sourceTemplateId": template_id,
                "organizationId": organization_id,
            },
            include=WORKFLOW_INCLUDE,
        )
        if existing is not None:
            # Fail closed on a hire that would resolve to a non-PRIVATE row:
            # idempotent re-hire must never hand back an expert the rest of
            # the API hides (mirrors get_expert's visibility filter).
            if expert_access(user_id, existing) is not ExpertAccess.OWNER:
                raise ExpertNotFoundError(existing.id)
            if existing.organizationId not in (
                None,
                organization_id,
            ) or existing.teamId not in (None, team_id):
                raise ExpertPrivateTenancyNotFoundError(existing.id)
            scope_data: prisma.types.ExpertUpdateInput = {}
            if existing.organizationId != organization_id:
                scope_data["organizationId"] = organization_id
            if existing.teamId != team_id:
                scope_data["teamId"] = team_id
            if not existing.isArchived:
                if scope_data:
                    existing_id = existing.id
                    existing = await tx.expert.update(
                        where={"id": existing_id},
                        data=scope_data,
                        include=WORKFLOW_INCLUDE,
                    )
                    if existing is None:
                        raise ExpertNotFoundError(existing_id)
                return existing, "existing"
            if held_only:
                raise ExpertTemplateNotFoundError(template_id)
            await _ensure_active_expert_capacity(tx, user_id)
            revived = await tx.expert.update(
                where={"id": existing.id},
                data={"isArchived": False, **scope_data},
                include=WORKFLOW_INCLUDE,
            )
            if revived is None:
                raise ExpertNotFoundError(existing.id)
            return revived, "revived"

        if held_only:
            raise ExpertTemplateNotFoundError(template_id)
        await _ensure_active_expert_capacity(tx, user_id)
        created = await tx.expert.create(
            data=create_data,
            include=WORKFLOW_INCLUDE,
        )
        return created, "created"


async def _resume_revived_hire(row: prisma.models.Expert) -> prisma.models.Expert:
    if row.ownerUserId is None:
        return row
    owner_user_id = row.ownerUserId

    # Fail-closed revive: the personal workspace must exist before schedules
    # re-attach, and a failed reattach rolls the row back to archived so the
    # hire surfaces as retryable instead of returning an expert with dead
    # triggers.
    try:
        await resolve_private_expert_tenancy(owner_user_id, row.id)
    except ExpertPrivateTenancyNotFoundError:
        await _rollback_revive(owner_user_id, row.id)
        raise

    # The lease comes first: lifting the pause resets the spend counters,
    # which the rollback can't put back, so a removal holding the lease
    # refuses the re-hire before anything but the archive flag has changed.
    # Nothing under it runs in a database transaction.
    try:
        async with workflow_trigger_lock(owner_user_id, row.id) as lease:
            await scheduling.resume_expert_schedules(owner_user_id, row.id)
            await scheduling.reattach_expert_triggers(
                owner_user_id, row.id, lease=lease
            )
    except Exception as e:
        logger.exception(f"Failed to reattach triggers while reviving expert #{row.id}")
        await _rollback_revive(owner_user_id, row.id)
        raise ExpertHireUnavailableError(row.id) from e

    # Resume/reattach mutated pause state and workflow scheduleIds after `row`
    # was read — reload so the result isn't stale.
    refreshed = await prisma.models.Expert.prisma().find_unique(
        where={"id": row.id}, include=WORKFLOW_INCLUDE
    )
    return refreshed or row


async def _rollback_revive(owner_user_id: str, expert_id: str) -> None:
    """Best-effort restore of the archived state after a failed revive.

    Pause before re-archiving — ``pause_expert_schedules`` refuses archived
    rows (same ordering as ``archive_expert``).
    """
    try:
        await scheduling.pause_expert_schedules(
            owner_user_id, expert_id, reason="Expert re-hire did not complete"
        )
        await prisma.models.Expert.prisma().update_many(
            where={"id": expert_id, **owned_rows_where(owner_user_id)},
            data={"isArchived": True},
        )
        await scheduling.detach_expert_triggers(owner_user_id, expert_id)
    except Exception:
        logger.exception(f"Failed to restore archived state for expert #{expert_id}")


async def _lock_expert_creation(tx: prisma.Prisma, user_id: str) -> None:
    # execute_raw, not query_raw: pg_advisory_xact_lock returns void,
    # which Prisma cannot deserialize as a result column.
    await tx.execute_raw(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", user_id
    )


async def _ensure_active_expert_capacity(tx: prisma.Prisma, user_id: str) -> None:
    active_count = await tx.expert.count(
        where={
            **owned_rows_where(user_id),
            "isTemplate": False,
            "isArchived": False,
        }
    )
    if active_count >= ACTIVE_EXPERT_LIMIT:
        raise ExpertLimitExceededError(ACTIVE_EXPERT_LIMIT)


async def count_active_experts(user_id: str) -> int:
    """Active hired experts. Lock-free, for preview-time capacity checks only;
    the creation transaction re-enforces the cap."""
    return await prisma.models.Expert.prisma().count(
        where={**owned_rows_where(user_id), "isTemplate": False, "isArchived": False}
    )


async def count_raised_experts(user_id: str) -> int:
    """Lifetime raised experts, archived included. Same preview-only caveat."""
    return await prisma.models.Expert.prisma().count(
        where={
            **owned_rows_where(user_id),
            "isTemplate": False,
            "sourceTemplateId": None,
        }
    )


async def create_raised_expert(
    user_id: str,
    name: str,
    role: str | None,
    voice_preferences: str | None,
    *,
    job_title: str | None = None,
    avatar_url: str | None = None,
    color: str | None = None,
    tagline: str | None = None,
    about: str | None = None,
    boundaries: str | None = None,
    weekly_budget: int | None = None,
    attachments: list[RaiseAttachment] | None = None,
    organization_id: str | None = None,
    category: GenerationCategory | None = None,
) -> RaiseResult:
    """Raise a blank expert owned by *user_id*.

    A raised expert has no source template, so ``sourceTemplateId`` stays
    NULL. Capacity checks and creation share a per-user advisory lock.
    Attachments are validated before creation. A workflow or marketplace-skill
    install failure remains non-fatal and is reported in the result.

    With a *category* the expert also starts with that area's skills
    (``starter_skills``) and, when no *about* came with it, a profile written
    from its name (``raise_profile``).
    """
    organization_id, team_id = await resolve_expert_creation_scope(
        user_id, organization_id
    )
    starters = await starter_skills.starter_skills(category) if category else []
    resolved = await raise_attachments.resolve_attachments(
        user_id,
        attachments or [],
        organization_id=organization_id,
        starter_skill_slugs=[skill.slug for skill in starters],
    )
    expert = await _create_raised_expert_row(
        user_id,
        name,
        role,
        voice_preferences,
        organization_id=organization_id,
        team_id=team_id,
        job_title=job_title,
        avatar_url=avatar_url,
        color=color,
        tagline=tagline,
        about=about,
        boundaries=boundaries,
        weekly_budget=weekly_budget,
        skills=resolved.skill_names,
        categories=starter_skills.stored_categories(category),
    )
    _schedule_expert_memory(user_id, expert.id)
    failed_skill_installs = await raise_attachments.install_marketplace_skills(
        user_id, expert.id, resolved.skills
    )
    failed_marketplace_slugs = {
        failure.id.strip().lower() for failure in failed_skill_installs
    }
    installed_marketplace = {
        skill.marketplace_slug
        for skill in resolved.skills
        if skill.marketplace_slug is not None
        and skill.marketplace_slug not in failed_marketplace_slugs
    }
    installed_library = set(resolved.library_skill_names).difference(
        await _copy_library_skills(user_id, expert.id, resolved.library_skill_names)
    )
    dropped_skills = (
        set(resolved.skill_names) - installed_marketplace - installed_library
    )
    if dropped_skills:
        expert = (
            await prisma.models.Expert.prisma().update(
                where={"id": expert.id},
                data={
                    "skills": [
                        s for s in (expert.skills or []) if s not in dropped_skills
                    ]
                },
                include=WORKFLOW_INCLUDE,
            )
            or expert
        )
    failed_workflows = await raise_attachments.install_workflows(
        user_id, expert.id, resolved.workflows
    )
    failed_attachments = failed_skill_installs + failed_workflows
    if category and not about:
        profile = await raise_profile.draft_profile(
            expert.name,
            category,
            [skill for skill in starters if skill.slug in installed_marketplace],
        )
        if profile is not None:
            expert = await _write_drafted_profile(expert, profile)
    if resolved.workflows and len(failed_workflows) < len(resolved.workflows):
        hydrated = await get_expert(user_id, expert.id)
        if hydrated is None:
            raise ExpertNotFoundError(expert.id)
    else:
        hydrated = to_model(expert)
    return RaiseResult(expert=hydrated, failed_attachments=failed_attachments)


async def _write_drafted_profile(
    expert: prisma.models.Expert,
    profile: raise_profile.DraftedProfile,
) -> prisma.models.Expert:
    """Write the profile only if the expert still matches the draft's input."""
    client = prisma.models.Expert.prisma()
    try:
        await client.update_many(
            where={
                "id": expert.id,
                "name": expert.name,
                "identity": expert.identity,
                "tagline": expert.tagline,
                "jobTitle": expert.jobTitle,
                "isArchived": False,
            },
            data={
                "jobTitle": expert.jobTitle or profile.job_title,
                "tagline": expert.tagline or profile.tagline,
                "identity": profile.identity,
            },
        )
        return (
            await client.find_unique(where={"id": expert.id}, include=WORKFLOW_INCLUDE)
            or expert
        )
    except (prisma.errors.PrismaError, httpx.HTTPError):
        logger.warning(
            f"Could not save the drafted profile for expert #{expert.id}", exc_info=True
        )
        return expert


async def _copy_library_skills(
    user_id: str, expert_id: str, names: list[str]
) -> list[str]:
    """Give a freshly raised expert its own copies of the library skills it
    was raised with. Defaults have nothing to copy; marketplace skills are
    installed from their listing instead and never reach here.
    Returns the names whose copy failed so the caller can drop them from the
    expert's row rather than list a skill the expert cannot read."""
    candidates = [
        name
        for name in names
        if get_default_skill_with_body(name.strip().lower()) is None
    ]
    organization_id, _ = await resolve_private_expert_tenancy(user_id, expert_id)
    folders = await find_user_skill_slugs(
        user_id, candidates, organization_id=organization_id
    )
    failed: list[str] = []
    for name in candidates:
        folder = folders.get(name.strip().lower())
        if folder is None:
            # A default listed under a name that differs from its slug: no
            # folder to copy, and the name is legitimate, so it stays.
            continue
        try:
            if await copy_skill_to_expert(user_id, expert_id, folder) is None:
                failed.append(name)
        except Exception:
            logger.exception(f"Failed to copy skill {name!r} to expert #{expert_id}")
            failed.append(name)
    return failed


async def _create_raised_expert_row(
    user_id: str,
    name: str,
    role: str | None,
    voice_preferences: str | None,
    *,
    organization_id: str,
    team_id: str | None,
    job_title: str | None = None,
    avatar_url: str | None,
    color: str | None,
    tagline: str | None = None,
    about: str | None,
    boundaries: str | None = None,
    weekly_budget: int | None = None,
    skills: list[str] | None = None,
    categories: list[str] | None = None,
) -> prisma.models.Expert:
    async with transaction() as tx:
        await _lock_expert_creation(tx, user_id)
        await _ensure_active_expert_capacity(tx, user_id)
        lifetime_raised_count = await tx.expert.count(
            where={
                **owned_rows_where(user_id),
                "isTemplate": False,
                "sourceTemplateId": None,
            }
        )
        if lifetime_raised_count >= LIFETIME_RAISED_EXPERT_LIMIT:
            raise RaisedExpertLifetimeLimitExceededError(LIFETIME_RAISED_EXPERT_LIMIT)
        return await tx.expert.create(
            data={
                "ownerUserId": user_id,
                "organizationId": organization_id,
                "teamId": team_id,
                "name": name,
                "avatarUrl": avatar_url,
                "color": color or "",
                "role": role or "",
                "jobTitle": job_title,
                "tagline": tagline,
                "identity": about or raised_identity(name),
                "voicePreferences": voice_preferences or "",
                "boundaries": boundaries or "",
                "weeklyBudget": weekly_budget,
                "skills": skills or [],
                "categories": categories or [],
            },
            include=WORKFLOW_INCLUDE,
        )


async def _install_first_job(
    user_id: str,
    expert_id: str,
    store_listing_version_id: str,
) -> None:
    await raise_attachments.install_marketplace_workflow(
        user_id, expert_id, store_listing_version_id
    )


async def update_skills(
    user_id: str,
    expert_id: str,
    skills: list[str],
    marketplace_listing_ids: list[str] | None = None,
    remove: list[str] | None = None,
) -> Expert:
    """Attach ``skills`` to an expert and remove the names in ``remove``.

    Names the expert does not already carry must resolve to a library skill.
    A personal-Otto skill is copied into the expert's own folder so the
    expert owns it from then on; a removed name deletes the expert's copy.
    The stored name is the skill's canonical one so display and lookup agree.

    Only an explicit ``remove`` deletes anything. The expert distils new
    skills into its own folder at any time, so a list the client read earlier
    can be missing one; treating an absent name as a removal destroyed it."""
    if await _owned_active_expert(user_id, expert_id) is None:
        raise ExpertNotFoundError(expert_id)
    row = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        }
    )
    if row is None:
        raise ExpertNotFoundError(expert_id)

    # Resolve every name before any write, so a bad name rejects the whole
    # request instead of leaving a half-applied prefix of copies behind.
    current = {name.lower(): name for name in row.skills or []}
    # One library listing for the whole request: resolving per name turned a
    # single PUT into a storage scan per name.
    folders = await find_user_skill_slugs(
        user_id,
        [current.get(name.lower()) or name for name in skills],
        organization_id=row.organizationId,
    )
    plan = [_plan_skill(current.get(name.lower()), name, folders) for name in skills]
    marketplace = [
        await _resolve_marketplace_skill_name(listing_id)
        for listing_id in marketplace_listing_ids or []
    ]
    removed = {skill_name_key(name) for name in remove or []}
    # A listing resolves to a name only here, so the request validator could
    # not see this contradiction: attaching a marketplace skill and removing
    # it in the same call would delete the copy and then recreate it. Checked
    # before the copies below so a rejected request writes nothing.
    both = sorted(n for n in marketplace if skill_name_key(n) in removed)
    if both:
        raise ValueError(
            f"Skills cannot be both attached and removed: {', '.join(both)}"
        )
    resolved: list[str] = []
    try:
        for canonical, folder in plan:
            if folder is not None:
                # Idempotent: also heals a name kept from before skills were
                # owned per expert, which had no copy in the expert's folder.
                if await copy_skill_to_expert(user_id, expert_id, folder) is None:
                    # Resolved moments ago and gone now. Keeping the name would
                    # leave the row listing a skill the expert cannot read, which
                    # is the one state this whole path exists to prevent.
                    logger.warning(
                        f"Skill {canonical!r} vanished before it could be copied "
                        f"to expert #{expert_id}; dropping it from the list"
                    )
                    continue
            resolved.append(canonical)
        for name in marketplace:
            if name.lower() not in {r.lower() for r in resolved}:
                resolved.append(name)
        for dropped in [n for n in current.values() if skill_name_key(n) in removed]:
            # delete_user_skill drops the row name itself — except for a built-in,
            # where it raises first and _detach_expert_skill swallows that.
            await _detach_expert_skill(user_id, expert_id, dropped)
            await remove_expert_skill_name(user_id, expert_id, dropped)
        # Per-name writes that each re-read the row, not one set computed up front:
        # the expert can append to its own row with store_skill while the copies
        # above run, and an overwrite from the pre-copy read would silently drop it.
        for name in resolved:
            await add_expert_skill_name(user_id, expert_id, name)
    finally:
        # Row-only assignments also change the index. A rebuild can copy an
        # assigned name only when its personal-library package exists.
        # Partially applied row updates must invalidate as well.
        await invalidate_skills_index_cache(user_id, expert_id)
    expert = await get_expert(user_id, expert_id)
    if expert is None:
        raise ExpertNotFoundError(expert_id)
    return expert


async def _resolve_marketplace_skill_name(store_listing_version_id: str) -> str:
    if not await library_db.is_store_listing_version_available_for_install(
        store_listing_version_id
    ):
        raise NotFoundError(f"Marketplace skill #{store_listing_version_id} not found")
    listing = await prisma.models.StoreListingVersion.prisma().find_unique(
        where={"id": store_listing_version_id}
    )
    if listing is None:
        raise NotFoundError(f"Marketplace skill #{store_listing_version_id} not found")
    return listing.name


def _plan_skill(
    kept_name: str | None, name: str, folders: dict[str, str]
) -> tuple[str, str | None]:
    """Decide the stored name and which Otto folder, if any, to copy.

    A name the expert already carries is kept as is; its folder is looked up
    so a legacy assignment without a copy gets one. A new name must be a
    default skill or one of Otto's skills, resolved to its folder (a
    hand-written skill may be listed under a frontmatter name that differs
    from the folder). Raises ``NotFoundError`` before anything is written.
    """
    slug = (kept_name or name).strip().lower()
    default = get_default_skill_with_body(slug)
    if default is not None:
        return default.name, None
    folder = folders.get(slug)
    if kept_name is not None:
        return kept_name, folder
    if folder is None:
        raise NotFoundError(f"Skill '{name}' is not in your library")
    return folder, folder


async def _detach_expert_skill(user_id: str, expert_id: str, name: str) -> None:
    try:
        await delete_user_skill(user_id, name, expert_id=expert_id)
    except (SkillNotFoundError, BuiltInSkillError, ValueError):
        return


async def add_expert_skill_name(user_id: str, expert_id: str, name: str) -> None:
    """Record a skill the expert now owns; idempotent, and a display name and
    its slug count as one name."""
    await add_expert_skill_names(user_id, expert_id, [name])


async def add_expert_skill_names(
    user_id: str, expert_id: str, names: list[str]
) -> None:
    """:func:`add_expert_skill_name` for several names in one row write."""
    await _rewrite_skill_names(
        {
            "id": expert_id,
            **owned_rows_where(user_id),
            "isTemplate": False,
            "isArchived": False,
        },
        lambda current: _with_names(current, names),
    )


def _with_names(current: list[str], names: list[str]) -> list[str]:
    merged = list(current)
    keys = {skill_name_key(n) for n in merged}
    for name in names:
        if skill_name_key(name) not in keys:
            keys.add(skill_name_key(name))
            merged.append(name)
    return merged


async def remove_expert_skill_name(user_id: str, expert_id: str, name: str) -> None:
    """Forget a skill the expert no longer owns, in any spelling of its name."""
    await _rewrite_skill_names(
        {"id": expert_id, **owned_rows_where(user_id)},
        lambda names: [n for n in names if skill_name_key(n) != skill_name_key(name)],
    )


_SKILL_NAME_WRITE_ATTEMPTS = 5


async def _rewrite_skill_names(
    where: prisma.types.ExpertWhereInput,
    rewrite: Callable[[list[str]], list[str]],
) -> None:
    """Compare-and-swap the row's skill list. store_skill can append to it
    while update_skills runs, so a write that lands after the read fails the
    ``equals`` guard and is re-read rather than overwritten."""
    for _ in range(_SKILL_NAME_WRITE_ATTEMPTS):
        row = await prisma.models.Expert.prisma().find_first(where=where)
        if row is None:
            return
        names = rewrite(row.skills)
        if names == row.skills:
            return
        if await prisma.models.Expert.prisma().update_many(
            where={**where, "skills": {"equals": row.skills}},
            data={"skills": {"set": names}},
        ):
            return
    raise ConflictError(
        "This expert's skills were changed by another update at the same time. "
        "Try again."
    )


async def _owned_active_expert(
    user_id: str, expert_id: str
) -> prisma.models.Expert | None:
    row = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        }
    )

    if (
        row is None
        or row.organizationId is None
        or not await has_live_resource_access(
            user_id, row.organizationId, row.teamId, "execute"
        )
    ):
        return None
    return row


async def update_soul(user_id: str, expert_id: str, soul: ExpertSoulUpdate) -> Expert:
    if await _owned_active_expert(user_id, expert_id) is None:
        raise ExpertNotFoundError(expert_id)
    before = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owned_rows_where(user_id),
            "isTemplate": False,
            "isArchived": False,
        },
    )
    updated = await prisma.models.Expert.prisma().update_many(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        },
        data={
            "name": soul.name,
            "identity": soul.identity,
            "voicePreferences": soul.voice_preferences,
            "boundaries": soul.boundaries,
        },
    )
    if updated == 0:
        raise ExpertNotFoundError(expert_id)

    expert = await get_expert(user_id, expert_id)
    if expert is None:
        raise ExpertNotFoundError(expert_id)
    if before is not None:
        _emit_writing_style_added(
            user_id, expert_id, before.voicePreferences, soul.voice_preferences
        )
    return expert


async def update_avatar(user_id: str, expert_id: str, avatar_url: str | None) -> Expert:
    if await _owned_active_expert(user_id, expert_id) is None:
        raise ExpertNotFoundError(expert_id)
    updated = await prisma.models.Expert.prisma().update_many(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        },
        data={"avatarUrl": avatar_url},
    )
    if updated == 0:
        raise ExpertNotFoundError(expert_id)

    expert = await get_expert(user_id, expert_id)
    if expert is None:
        raise ExpertNotFoundError(expert_id)
    return expert


async def update_budget(
    user_id: str,
    expert_id: str,
    weekly_budget: int | None = None,
    *,
    daily_budget: int | None = None,
    five_hour_budget: int | None = None,
    fields: set[str] | None = None,
) -> Expert:
    """Write the caps named in ``fields`` (default: only the weekly one, the
    original contract). ``weekly_budget`` None = platform default; for the
    daily and 5-hour caps None or 0 = no limit, stored as NULL."""
    if await _owned_active_expert(user_id, expert_id) is None:
        raise ExpertNotFoundError(expert_id)
    names = fields if fields is not None else {"weekly_budget"}
    data: prisma.types.ExpertUpdateManyMutationInput = {}
    if "weekly_budget" in names:
        data["weeklyBudget"] = weekly_budget
    if "daily_budget" in names:
        data["dailyBudget"] = daily_budget or None
    if "five_hour_budget" in names:
        data["fiveHourBudget"] = five_hour_budget or None
    if not data:
        expert = await get_expert(user_id, expert_id)
        if expert is None:
            raise ExpertNotFoundError(expert_id)
        return expert
    updated = await prisma.models.Expert.prisma().update_many(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        },
        data=data,
    )
    if updated == 0:
        raise ExpertNotFoundError(expert_id)

    expert = await get_expert(user_id, expert_id)
    if expert is None:
        raise ExpertNotFoundError(expert_id)
    return expert


async def reset_budget_window(
    user_id: str, expert_id: str, window: SpendWindow
) -> Expert:
    """Restart one window's spend counter (the Reset buttons). Only the
    guardrail restarts; the billing ledger is untouched. Resetting the weekly
    window also lifts a pause the weekly budget itself caused (otherwise the
    next fire would find the counter at zero while the schedules stayed
    paused); a manual pause stays until Resume, and the daily and 5-hour
    counters are left alone.

    The open pause event decides, not ``schedulesPausedAt``: a resume cut
    off after clearing that column but before the event and the memory
    crons is finished by the next weekly reset (resuming again is safe)."""
    owned = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        }
    )
    if owned is None:
        raise ExpertNotFoundError(expert_id)
    if not await reset_window_spend(expert_id, window):
        raise BudgetResetFailedError(expert_id)
    if window == "week" and await scheduling.has_open_weekly_budget_pause(expert_id):
        await scheduling.resume_expert_schedules(
            user_id, expert_id, reset_all_windows=False
        )
    expert = await get_expert(user_id, expert_id)
    if expert is None:
        raise ExpertNotFoundError(expert_id)
    return expert


def autopilot_mode_of(row: prisma.models.Expert) -> AutopilotMode | None:
    """The stored default, or None for anything that is not a known mode."""
    mode = row.autopilotMode
    return cast(AutopilotMode, mode) if mode in AUTOPILOT_MODES else None


async def get_autopilot_mode(user_id: str, expert_id: str) -> AutopilotMode | None:
    """The approval mode *expert_id*'s new web chats start on.

    Same ownership predicate as the setters: a shared, template or archived
    expert reads as None, so a session opened on it falls to the platform
    default rather than a default somebody else chose.
    """
    row = await _owned_active_expert(user_id, expert_id)
    return autopilot_mode_of(row) if row is not None else None


async def update_autopilot_mode(
    user_id: str, expert_id: str, mode: AutopilotMode | None
) -> Expert:
    """Set the approval mode new web chats with the expert start on.

    Only the owner of an active, private hire may change it: an unsupervised
    default lets every new thread act without approval, so a shared expert
    must not be flipped by a non-owner. Open threads keep their own mode.
    """
    if await _owned_active_expert(user_id, expert_id) is None:
        raise ExpertNotFoundError(expert_id)
    updated = await prisma.models.Expert.prisma().update_many(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        },
        data={"autopilotMode": mode},
    )
    if updated == 0:
        raise ExpertNotFoundError(expert_id)

    if mode == "unsupervised":
        emit_funnel_event(
            user_id,
            PostHogEvent.EXPERT_MODE_SET_UNSUPERVISED,
            {"expert_id": expert_id},
        )

    expert = await get_expert(user_id, expert_id)
    if expert is None:
        raise ExpertNotFoundError(expert_id)
    return expert


async def update_soul_if_current(
    user_id: str,
    expert_id: str,
    soul: ExpertSoulUpdate,
    *,
    expected_name: str,
    expected_identity: str,
    expected_voice_preferences: str,
    expected_boundaries: str,
) -> Expert | None:
    """Whole-soul :func:`update_soul` that only lands while the soul is unchanged.

    Backs the copilot ``update_expert`` confirm step, which rewrites every
    column from a preview taken minutes earlier — without the comparison a
    concurrent edit from the team UI would be reverted. ``None`` means the
    write was refused (the expert is gone or moved); the caller re-previews.

    The rowcount is the only success signal: once it is non-zero the edit is
    committed, so a read-back that comes up empty must not be reported as a
    refusal. Archived rows are included for that reason, and a row that is
    gone outright raises rather than returning ``None``.

    A soul that no longer matches the preview but already holds what is sent
    is the same success: a resend of this call, made by its client when the
    answer was lost, finds the soul its first send wrote (`_holds_soul`).
    """
    if await _owned_active_expert(user_id, expert_id) is None:
        return None
    sent: prisma.types.ExpertUpdateManyMutationInput = {
        "name": soul.name,
        "identity": soul.identity,
        "voicePreferences": soul.voice_preferences,
        "boundaries": soul.boundaries,
    }
    updated = await prisma.models.Expert.prisma().update_many(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
            "name": expected_name,
            "identity": expected_identity,
            "voicePreferences": expected_voice_preferences,
            "boundaries": expected_boundaries,
        },
        data=sent,
    )
    if updated == 0 and not await _holds_soul(user_id, expert_id, sent):
        return None
    expert = await get_expert(user_id, expert_id, include_archived=True)
    if expert is None:
        raise ExpertWriteNotReadableError(expert_id)
    return expert


def _soul_field_update_data(
    *,
    identity: str | None,
    voice_preferences: str | None,
    boundaries: str | None,
) -> prisma.types.ExpertUpdateManyMutationInput:
    patch = ExpertSoulFieldsPatch(
        identity=identity,
        voice_preferences=voice_preferences,
        boundaries=boundaries,
    )
    data: prisma.types.ExpertUpdateManyMutationInput = {}
    if patch.identity is not None:
        data["identity"] = patch.identity
    if patch.voice_preferences is not None:
        data["voicePreferences"] = patch.voice_preferences
    if patch.boundaries is not None:
        data["boundaries"] = patch.boundaries
    if not data:
        raise ValueError("At least one Soul field must be provided")
    return data


async def update_soul_fields(
    user_id: str,
    expert_id: str,
    *,
    identity: str | None = None,
    voice_preferences: str | None = None,
    boundaries: str | None = None,
) -> Expert:
    """Patch only the supplied Soul fields in one scoped write.

    Backs the copilot Soul-edit tools, which edit identity / voice /
    boundaries but never rename the expert. A single ``update_many`` writes
    only the supplied columns, so concurrent edits to disjoint fields cannot
    clobber each other; per-field validation mirrors ``update_soul`` via
    ``ExpertSoulFieldsPatch``.
    """
    data = _soul_field_update_data(
        identity=identity,
        voice_preferences=voice_preferences,
        boundaries=boundaries,
    )
    if await _owned_active_expert(user_id, expert_id) is None:
        raise ExpertNotFoundError(expert_id)

    updated = await prisma.models.Expert.prisma().update_many(
        where={
            "id": expert_id,
            **owned_rows_where(user_id),
            "isTemplate": False,
            "isArchived": False,
        },
        data=data,
    )
    if updated == 0:
        raise ExpertNotFoundError(expert_id)

    expert = await get_expert(user_id, expert_id, include_workflows=False)
    if expert is None:
        raise ExpertNotFoundError(expert_id)
    return expert


async def update_soul_fields_if_current(
    user_id: str,
    expert_id: str,
    *,
    identity: str | None = None,
    voice_preferences: str | None = None,
    boundaries: str | None = None,
    expected_identity: str | None = None,
    expected_voice_preferences: str | None = None,
    expected_boundaries: str | None = None,
) -> bool:
    """Atomically patch Soul fields only when their previewed values still match.

    Fields that no longer match the preview but already hold what is sent are
    the same success: a resend of this call, made by its client when the
    answer was lost, finds the fields its first send wrote (`_holds_soul`).
    """
    data = _soul_field_update_data(
        identity=identity,
        voice_preferences=voice_preferences,
        boundaries=boundaries,
    )
    comparisons: dict[str, str] = {}
    for field, value, expected in (
        ("identity", identity, expected_identity),
        ("voicePreferences", voice_preferences, expected_voice_preferences),
        ("boundaries", boundaries, expected_boundaries),
    ):
        if value is None:
            continue
        if expected is None:
            raise ValueError(f"Expected value required for {field}")
        comparisons[field] = expected
    if await _owned_active_expert(user_id, expert_id) is None:
        return False

    updated = await prisma.models.Expert.prisma().update_many(
        where={
            "id": expert_id,
            **owned_rows_where(user_id),
            "isTemplate": False,
            "isArchived": False,
            **comparisons,
        },
        data=data,
    )
    if updated != 1:
        # Only the send whose compare-and-set changed the field emits the event.
        return await _holds_soul(user_id, expert_id, data)
    if voice_preferences is not None:
        _emit_writing_style_added(
            user_id, expert_id, expected_voice_preferences, voice_preferences
        )
    return True


async def _holds_soul(
    user_id: str, expert_id: str, fields: prisma.types.ExpertUpdateManyMutationInput
) -> bool:
    """Whether the expert, still *user_id*'s and live, already holds *fields*:
    what a compare-and-set of them that found it changed meets when the
    change is its own first send's.

    The check is by value, on any send, not only a resend
    (`answering_a_resend`): a soul that already holds what is sent is the
    edit applied, whoever applied it. Two sends of one edit at once both
    answer success, and one sending another value is still refused."""
    held = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owned_rows_where(user_id),
            "isTemplate": False,
            "isArchived": False,
            # The update's fields as a filter: each is a plain string set
            # (`_soul_field_update_data`), which as a filter means "equals".
            # An update with an operator, such as {"increment": 1}, would not.
            **cast(prisma.types.ExpertWhereInput, fields),
        }
    )
    return held is not None


def _emit_writing_style_added(
    user_id: str, expert_id: str, before: str | None, after: str | None
) -> None:
    """Only a first blank→nonblank writing style counts; rewrites and removals
    are silent, so the funnel measures personalisation rather than edits."""
    if (before or "").strip() or not (after or "").strip():
        return
    emit_funnel_event(
        user_id, PostHogEvent.WRITING_STYLE_ADDED, {"expert_id": expert_id}
    )


async def _install_preloads(
    expert_id: str, user_id: str, preloads: list[prisma.models.ExpertWorkflow]
) -> list[str]:
    """Install template preloads into the hiring user's library.

    Honest partial hire: a failed preload is logged and reported, never
    fatal to the hire itself. Preloads with a roster cadence also get their
    schedule created here (see ``_schedule_preload``).
    """
    organization_id, team_id = await resolve_private_expert_tenancy(user_id, expert_id)
    failed: list[str] = []
    user_timezone: str | None = None
    if any(p.scheduleCron for p in preloads):
        user = await get_user_by_id(user_id)
        user_timezone = get_user_timezone_or_utc(user.timezone if user else None)
    # Rows first, schedules second: creating a schedule resolves credentials
    # scoped to the expert, which seeds its allow-list from the workflows
    # installed so far. Interleaving would freeze that list after the first one.
    installed: list[
        tuple[
            prisma.models.ExpertWorkflow,
            prisma.models.ExpertWorkflow,
            library_model.LibraryAgent,
        ]
    ] = []
    for preload in preloads:
        if preload.storeListingVersionId is None:
            continue
        try:
            library_agent = await library_db.add_store_agent_to_library(
                preload.storeListingVersionId,
                user_id,
                track_listing_added=False,
                organization_id=organization_id,
                team_id=team_id,
            )
            async with agent_graph_attachment_barrier(library_agent.graph_id):
                row = await prisma.models.ExpertWorkflow.prisma().create(
                    data={
                        "expertId": expert_id,
                        "storeListingVersionId": preload.storeListingVersionId,
                        "libraryAgentId": library_agent.id,
                        "scheduleCron": preload.scheduleCron,
                    }
                )
        except Exception:
            logger.exception(
                f"Failed to install preload {preload.storeListingVersionId} "
                f"on expert #{expert_id} for user #{user_id}"
            )
            failed.append(
                preload.StoreListingVersion.name
                if preload.StoreListingVersion
                else preload.storeListingVersionId
            )
            continue
        installed.append((row, preload, library_agent))
    for row, preload, library_agent in installed:
        if not preload.scheduleCron:
            continue
        listing = preload.StoreListingVersion
        await scheduling.create_workflow_schedule(
            workflow_row_id=row.id,
            expert_id=expert_id,
            user_id=user_id,
            cron=preload.scheduleCron,
            graph_id=library_agent.graph_id,
            graph_version=library_agent.graph_version,
            name=listing.name if listing else "Expert workflow",
            user_timezone=user_timezone or "UTC",
        )
    return failed


async def _template_routines(
    template_id: str,
) -> list[prisma.models.ExpertRoutine]:
    """The proposals a template ships, in the order the roster declares them."""
    return await prisma.models.ExpertRoutine.prisma().find_many(
        where={"expertId": template_id},
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )


async def _install_bundled_skills(
    user_id: str, expert_id: str, template_id: str, *, installed: set[str]
) -> list[str]:
    """Install the Hub skills the template bundles into the new expert's
    folder, skipping names already *installed*; return the titles that failed.

    Each install records its name on the row; a failed one is logged and
    leaves no name, so the hire never lists a skill it does not have.
    """
    bundled = await _live_bundled_skills([template_id])
    missing = [s for s in bundled.get(template_id, []) if s.slug not in installed]
    if not missing:
        return []
    try:
        outcomes: list[object] = list(
            await skill_db.install_marketplace_skills(
                user_id, [s.slug for s in missing], expert_id=expert_id
            )
        )
    except Exception as e:
        outcomes = [e] * len(missing)
    failed: list[str] = []
    for skill, outcome in zip(missing, outcomes):
        if isinstance(outcome, Exception):
            logger.error(
                f"Failed to install bundled skill {skill.slug!r} on expert #{expert_id}",
                exc_info=outcome,
            )
            failed.append(skill.title)
    return failed


async def install_workflow(
    user_id: str,
    expert_id: str,
    *,
    store_listing_version_id: str | None = None,
    library_agent_id: str | None = None,
) -> ExpertWorkflowRef:
    """Attach a workflow to a hired expert.

    Exactly one source: a marketplace listing version, or one of the caller's
    own library agents. The library path records no listing version, so an
    agent that was never published is installable.
    """
    if bool(store_listing_version_id) == bool(library_agent_id):
        raise ValueError(
            "install_workflow takes exactly one of store_listing_version_id, "
            "library_agent_id"
        )

    expert = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        }
    )
    if expert is None:
        raise ExpertNotFoundError(expert_id)

    if library_agent_id is not None:
        return await _install_library_workflow(user_id, expert_id, library_agent_id)
    assert store_listing_version_id is not None
    return await _install_marketplace_workflow(
        user_id, expert_id, store_listing_version_id
    )


async def _install_library_workflow(
    user_id: str, expert_id: str, library_agent_id: str
) -> ExpertWorkflowRef:
    organization_id, team_id = await resolve_private_expert_tenancy(user_id, expert_id)
    library_agent = await prisma.models.LibraryAgent.prisma().find_first(
        where={
            "id": library_agent_id,
            "userId": user_id,
            "isDeleted": False,
            "organizationId": organization_id,
            "teamId": team_id,
        }
    )
    if library_agent is None:
        raise NotFoundError(f"Library agent #{library_agent_id} not found")

    # No listing version means the (expertId, storeListingVersionId) unique
    # index cannot dedupe these rows — Postgres treats each NULL as distinct.
    existing = await prisma.models.ExpertWorkflow.prisma().find_first(
        where={"expertId": expert_id, "libraryAgentId": library_agent_id},
        include=_WORKFLOW_ROW_INCLUDE,
    )
    if existing is not None:
        return _to_workflow_ref(existing)

    row = await prisma.models.ExpertWorkflow.prisma().create(
        data={"expertId": expert_id, "libraryAgentId": library_agent_id},
        include=_WORKFLOW_ROW_INCLUDE,
    )
    emit_funnel_event(
        user_id,
        PostHogEvent.WORKFLOW_INSTALLED_ON_EXPERT,
        {
            "expert_id": expert_id,
            "workflow_source": "library",
            "library_agent_id": library_agent_id,
        },
    )
    return _to_workflow_ref(row)


async def _install_marketplace_workflow(
    user_id: str, expert_id: str, store_listing_version_id: str
) -> ExpertWorkflowRef:
    existing = await prisma.models.ExpertWorkflow.prisma().find_first(
        where={
            "expertId": expert_id,
            "storeListingVersionId": store_listing_version_id,
        },
        include=_WORKFLOW_ROW_INCLUDE,
    )
    if existing is not None:
        if existing.LibraryAgent is not None and not existing.LibraryAgent.isDeleted:
            return _to_workflow_ref(existing)
        # Its library copy was deleted: drop the stale row and its job, install afresh.
        await remove_workflow(user_id, expert_id, existing.id)

    organization_id, team_id = await resolve_private_expert_tenancy(user_id, expert_id)
    library_agent = await library_db.add_store_agent_to_library(
        store_listing_version_id,
        user_id,
        track_listing_added=False,
        organization_id=organization_id,
        team_id=team_id,
    )
    async with agent_graph_attachment_barrier(library_agent.graph_id):
        try:
            row = await prisma.models.ExpertWorkflow.prisma().create(
                data={
                    "expertId": expert_id,
                    "storeListingVersionId": store_listing_version_id,
                    "libraryAgentId": library_agent.id,
                },
                include=_WORKFLOW_ROW_INCLUDE,
            )
        except prisma.errors.UniqueViolationError:
            raced = await prisma.models.ExpertWorkflow.prisma().find_first(
                where={
                    "expertId": expert_id,
                    "storeListingVersionId": store_listing_version_id,
                },
                include=_WORKFLOW_ROW_INCLUDE,
            )
            if raced is None:
                raise
            return _to_workflow_ref(raced)
    emit_funnel_event(
        user_id,
        PostHogEvent.WORKFLOW_INSTALLED_ON_EXPERT,
        {
            "expert_id": expert_id,
            "workflow_source": "marketplace",
            "store_listing_version_id": store_listing_version_id,
        },
    )
    return _to_workflow_ref(row)


# Scheduler time allowed for pausing a workflow's schedules on removal: one
# listing plus a pause per schedule, in sequence.
_REMOVAL_SWEEP_BUDGET = timedelta(seconds=300)


def _sweep_deadline() -> AbstractAsyncContextManager[object]:
    """The deadline of a removal's sweep. Tests replace it with one they
    fire themselves."""
    return asyncio.timeout(_REMOVAL_SWEEP_BUDGET.total_seconds())


async def _lock_installation(
    tx: prisma.Prisma, row: prisma.models.ExpertWorkflow
) -> None:
    """Row-lock the installation, unchanged since removal read it.

    A create or resume writes its job while holding a shared lock on this
    row, so this also waits for any such write already under way."""
    current = await query_raw_with_schema(
        'SELECT id FROM {schema_prefix}"ExpertWorkflow" '
        'WHERE id = $1 AND "expertId" = $2 '
        'AND "scheduleId" IS NOT DISTINCT FROM $3::text FOR UPDATE',
        row.id,
        row.expertId,
        row.scheduleId,
        client=tx,
    )
    if not current:
        raise ConflictError("Workflow changed during removal. Please retry.")


async def remove_workflow(user_id: str, expert_id: str, workflow_id: str) -> list[str]:
    """Detach a workflow from a hired expert and stop its triggers.

    Returns the names of the triggers that were paused or deactivated, so the
    caller can say what it stopped. The library agent itself is left alone — it
    is still the user's, and another expert may share it.

    No scheduler call runs inside a database transaction. Under the expert's
    lease, the workflow's schedules are paused first, then a short transaction
    deactivates its webhooks and unlinks it. If that does not commit, the
    pauses are undone and the workflow stays installed and running. Only once
    it has committed is the install-time schedule, already paused, deleted.
    """
    expert = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        }
    )
    if expert is None:
        raise ExpertNotFoundError(expert_id)

    async with workflow_trigger_lock(user_id, expert_id, removal=True) as lock:
        # A delayed request must see the installation under the lease,
        # before it can pause jobs belonging to a later installation.
        row = await prisma.models.ExpertWorkflow.prisma().find_first(
            where={"id": workflow_id, "expertId": expert_id},
            include={"LibraryAgent": True},
        )
        if row is None:
            raise NotFoundError(f"Workflow #{workflow_id} not found on expert")
        graph_id = row.LibraryAgent.agentGraphId if row.LibraryAgent else None

        # A create or resume whose lease expired mid-write still holds the
        # installation's shared lock. Wait for it, so its job is listed below.
        async with transaction() as tx:
            await _lock_installation(tx, row)
        if not await lock.refresh():
            raise ConflictError("Workflow removal lost its lock. Please retry.")

        paused: list[tuple[str, str, str | None]] = []
        try:
            try:
                async with _sweep_deadline():
                    stopped = await scheduling.suspend_workflow_triggers(
                        user_id,
                        expert_id,
                        graph_id,
                        lock=lock,
                        paused=paused,
                        install_schedule_id=row.scheduleId,
                        workflow_id=row.id,
                    )
            except TimeoutError as exc:
                raise ExpertScheduleCleanupError(
                    "The workflow's schedules could not be paused. Retry removal."
                ) from exc
            stopped[:0] = await _unlink_workflow(user_id, row, graph_id, lock)
        except (Exception, asyncio.CancelledError):
            await _undo_removal_pauses(user_id, row, paused, lock)
            raise

    # The installation is gone. Its install-time schedule is already paused,
    # so if this delete fails it lingers paused, attributed to the expert,
    # and is logged by id.
    install = next((entry for entry in paused if entry[0] == row.scheduleId), None)
    if install is not None:
        # Bound to the job removal paused: never a newer one under its id.
        schedule_id, removal_id, generation = install
        await scheduling.delete_workflow_schedule(
            schedule_id,
            user_id,
            expert_id,
            removal_id=removal_id,
            graph_id=graph_id,
            generation=generation,
        )
    return stopped


async def _unlink_workflow(
    user_id: str,
    row: prisma.models.ExpertWorkflow,
    graph_id: str | None,
    lock: "AsyncClusterLock",
) -> list[str]:
    """In one transaction, turn off the workflow's presets and unlink it.

    Returns the names of the presets it turned off. Runs after the sweep
    paused the workflow's schedules, still under the expert's lease."""
    disabled: list[str] = []
    async with transaction() as tx:
        await _lock_installation(tx, row)
        # Holding the lease all along means no create or resume has
        # written a job since the sweep listed them.
        if not await lock.refresh():
            raise ConflictError("Workflow removal lost its lock. Please retry.")
        if graph_id is not None:
            presets = await query_raw_with_schema(
                'UPDATE {schema_prefix}"AgentPreset" '
                'SET "isActive" = FALSE, "updatedAt" = NOW() '
                'WHERE "expertId" = $1 AND "userId" = $2 '
                'AND "agentGraphId" = $3 AND NOT "isDeleted" AND "isActive" '
                "RETURNING name",
                row.expertId,
                user_id,
                graph_id,
                client=tx,
            )
            # A re-hire must not turn these back on for a removed workflow.
            await execute_raw_with_schema(
                'UPDATE {schema_prefix}"AgentPreset" '
                'SET "deactivatedByExpertArchive" = FALSE, '
                '"updatedAt" = NOW() '
                'WHERE "expertId" = $1 AND "userId" = $2 '
                'AND "agentGraphId" = $3 AND "deactivatedByExpertArchive"',
                row.expertId,
                user_id,
                graph_id,
                client=tx,
            )
            disabled = [preset["name"] for preset in presets]
        await tx.expertworkflow.delete(where={"id": row.id})
    return disabled


async def _still_installed(row: prisma.models.ExpertWorkflow) -> bool:
    """Whether the installation is still there, read under a row lock.

    An unlink whose COMMIT is still in flight (its caller was cancelled while
    it waited for the reply) holds this row's lock until it lands, and a
    plain read on another connection would still see the row. The locking
    read waits for it, then sees the row only if the unlink did not commit."""
    async with transaction() as tx:
        current = await query_raw_with_schema(
            'SELECT id FROM {schema_prefix}"ExpertWorkflow" '
            'WHERE id = $1 AND "expertId" = $2 FOR SHARE',
            row.id,
            row.expertId,
            client=tx,
        )
    return bool(current)


async def _undo_removal_pauses(
    user_id: str,
    row: prisma.models.ExpertWorkflow,
    paused: list[tuple[str, str, str | None]],
    lock: "AsyncClusterLock",
) -> None:
    """Restart the schedules a removal paused, once its unlink is known not
    to have committed.

    Cancellation can also interrupt the unlink, and a committed unlink whose
    reply was lost must never restart the removed workflow's jobs. Never
    raises: the caller re-raises the removal's own error."""
    if not paused:
        return
    try:
        if await _still_installed(row):
            await scheduling.resume_paused_triggers(user_id, paused, lock=lock)
    except Exception:
        logger.exception("Could not verify workflow removal rollback")


async def get_workflow_label(
    user_id: str, workflow_id: str
) -> ExpertWorkflowLabel | None:
    """An installed workflow's name and expert, if *user_id* owns the expert."""
    row = await prisma.models.ExpertWorkflow.prisma().find_first(
        where={
            "id": workflow_id,
            "Expert": {"is": {**owned_rows_where(user_id), "isTemplate": False}},
        },
        include={
            "LibraryAgent": {"include": {"AgentGraph": True}},
            "StoreListingVersion": True,
        },
    )
    if row is None:
        return None
    # Named as the roster names it: the listing's title first.
    if row.StoreListingVersion is not None:
        name = row.StoreListingVersion.name
    elif row.LibraryAgent is not None:
        name = _library_agent_labels(row.LibraryAgent)[0]
    else:
        name = None
    return ExpertWorkflowLabel(expert_id=row.expertId, name=name)


async def resolve_expert_for_graph(
    user_id: str,
    graph_id: str,
    *,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_scope: bool = False,
) -> str | None:
    """Expert attribution for a manually scheduled graph.

    Returns the id of the single active hired expert that has *graph_id*
    installed as a workflow. Two experts can install the same listing and
    share one LibraryAgent, which makes the join ambiguous — on anything
    but a unique match this declines (returns ``None``) rather than guess.

    Fails closed on visibility: a graph mapped to a TEAM/ORG expert raises
    ``ExpertNotFoundError`` (mirroring the 404 an explicit non-private
    ``expert_id`` gets) instead of returning ``None`` — silently detaching
    attribution would create an UNATTRIBUTED run that the expert budget
    guard never sees.

    Raises:
        ExpertNotFoundError: if any matching expert is not PRIVATE.
    """
    library_agent_where: dict[str, object] = {
        "userId": user_id,
        "agentGraphId": graph_id,
        "isDeleted": False,
    }
    if enforce_scope:
        library_agent_where["organizationId"] = organization_id
        library_agent_where["teamId"] = team_id

    rows = await prisma.models.ExpertWorkflow.prisma().find_many(
        where={
            "Expert": {
                "is": {
                    **owned_rows_where(user_id),
                    "isTemplate": False,
                    "isArchived": False,
                }
            },
            "LibraryAgent": {"is": library_agent_where},
        },
        include={"Expert": True},
    )
    for row in rows:
        if row.Expert and (
            expert_access(user_id, row.Expert) is not ExpertAccess.OWNER
        ):
            raise ExpertNotFoundError(row.expertId)
    expert_ids = {row.expertId for row in rows}
    if len(expert_ids) != 1:
        return None
    return expert_ids.pop()


async def resolve_attributable_expert(
    user_id: str, expert_id: str | None
) -> str | None:
    """Read-only expert-attribution lookup.

    Durable writes use the same shared guard with a row lock inside their own
    transaction; this lookup is for discovery and compatibility only.
    """
    return await resolve_attributable_expert_row(
        db_client,
        user_id,
        expert_id,
    )


async def archive_expert(user_id: str, expert_id: str) -> None:
    # Pause BEFORE flipping isArchived: pause_expert_schedules refuses
    # archived rows, and pausing first still records the pause event + stamp
    # for the archive. A nonexistent/foreign expert makes the pause a no-op
    # and the archive update below raises the 404. The pause also pauses the
    # expert's memory crons.
    paused = await scheduling.pause_expert_schedules(
        user_id, expert_id, reason="Expert archived"
    )
    updated = await prisma.models.Expert.prisma().update_many(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
        },
        data={"isArchived": True},
    )
    if updated == 0:
        already_archived = await prisma.models.Expert.prisma().find_first(
            where={
                "id": expert_id,
                **owner_access_where(user_id),
            },
        )
        if already_archived is None:
            raise ExpertNotFoundError(expert_id)
        # Re-archiving is an idempotent no-op; the funnel counts each firing once.
        return
    if not paused:
        # Already paused before the archive (a budget breach), so the pause
        # above did nothing: make sure the memory crons stop too.
        await sync_expert_scope(user_id, expert_id, active=False)
    emit_funnel_event(user_id, PostHogEvent.EXPERT_FIRED, {"expert_id": expert_id})
    try:
        await scheduling.detach_expert_triggers(user_id, expert_id)
    except Exception:
        # The archive itself must not fail on a scheduler hiccup: presets
        # are already deactivated first inside detach, and the run-time
        # gate refuses archived experts as the backstop.
        logger.exception(
            f"Failed to detach triggers while archiving expert #{expert_id}"
        )


# ─── Pods (owner-scoped named groups) ──────────────────────────────────

# Pods are a personal organisation aid, not a modelling primitive: a roster
# large enough to need more groups than this is not a roster any more. The cap
# also bounds what a scripted client can create.
MAX_PODS_PER_USER = 100


async def create_pod(
    user_id: str, name: str, *, organization_id: str | None = None
) -> ExpertPod:
    """Create a pod owned by *user_id*.

    The count is deliberately not serialized against the insert. This cap is a
    guardrail on a self-scoped resource, not a billed quota, so a burst of
    concurrent creates may overshoot by the burst width before the next call is
    rejected — the bound that matters (a scripted client cannot grow the table
    without limit) still holds. Making it exact would mean an advisory lock or
    row lock on every create, which is the treatment ``credit.py`` reserves for
    balances and is not warranted here.
    """
    organization_id, _ = await resolve_expert_creation_scope(user_id, organization_id)
    existing = await prisma.models.ExpertPod.prisma().count(
        where={"userId": user_id, "organizationId": organization_id}
    )
    if existing >= MAX_PODS_PER_USER:
        raise ExpertPodLimitReachedError(MAX_PODS_PER_USER)
    try:
        row = await prisma.models.ExpertPod.prisma().create(
            data={"userId": user_id, "name": name, "organizationId": organization_id}
        )
    except prisma.errors.UniqueViolationError:
        raise ExpertPodNameTakenError(name)
    return _to_pod(row)


async def list_pods(
    user_id: str, *, organization_id: str | None = None
) -> list[ExpertPod]:
    organization_id, _ = await resolve_expert_creation_scope(user_id, organization_id)
    rows = await prisma.models.ExpertPod.prisma().find_many(
        where={"userId": user_id, "organizationId": organization_id},
        order={"createdAt": "asc"},
    )
    return [_to_pod(row) for row in rows]


async def assign_pod(user_id: str, expert_id: str, pod_id: str | None) -> Expert:
    """Move a hired expert into *pod_id*, or clear it when ``None``.

    Both the expert and the target pod must belong to *user_id*; a pod owned
    by someone else is treated as not found rather than silently ignored.
    """
    organization_id, _ = await resolve_private_expert_tenancy(user_id, expert_id)
    if pod_id is not None:
        pod = await prisma.models.ExpertPod.prisma().find_first(
            where={"id": pod_id, "userId": user_id, "organizationId": organization_id}
        )
        if pod is None:
            raise ExpertPodNotFoundError(pod_id)

    try:
        updated = await prisma.models.Expert.prisma().update_many(
            where={
                "id": expert_id,
                **owned_rows_where(user_id),
                "isTemplate": False,
                "isArchived": False,
            },
            data={"podId": pod_id},
        )
    except prisma.errors.ForeignKeyViolationError:
        # Clearing the FK cannot violate it, so pod_id is set here: the pod was
        # deleted between the ownership check above and this write. The None
        # branch is unreachable; re-raise rather than name a pod that isn't.
        if pod_id is None:
            raise
        raise ExpertPodNotFoundError(pod_id)
    if updated == 0:
        raise ExpertNotFoundError(expert_id)

    expert = await get_expert(user_id, expert_id)
    if expert is None:
        raise ExpertNotFoundError(expert_id)
    return expert


def _to_pod(row: prisma.models.ExpertPod) -> ExpertPod:
    return ExpertPod(id=row.id, name=row.name, created_at=row.createdAt)

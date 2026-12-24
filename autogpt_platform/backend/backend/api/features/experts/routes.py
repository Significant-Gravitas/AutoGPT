import logging

import autogpt_libs.auth as autogpt_auth_lib
import fastapi
from autogpt_libs.auth import RequestContext, get_request_context
from fastapi import APIRouter, Depends, Security
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.api.features.experts import (
    avatar_routes,
)
from backend.api.features.experts import credentials as expert_credentials
from backend.api.features.experts import (
    experts_db,
    idle_routes,
    notification_routes,
    onboarding,
)
from backend.api.features.experts import reset as expert_reset
from backend.api.features.experts import routine_routes, scheduling
from backend.api.features.experts import setup as expert_setup
from backend.api.features.experts import starter_skills
from backend.api.features.experts.avatar_generation import GenerationCategory
from backend.api.features.experts.errors import (
    BudgetResetFailedError,
    ExpertScheduleCleanupError,
)
from backend.api.features.experts.kickoff import (
    SERVER_KICKOFF_SURFACES,
    start_expert_kickoff,
)
from backend.api.features.experts.models import (
    EXPERT_AVATAR_URL_MAX_LENGTH,
    EXPERT_COLOR_MAX_LENGTH,
    EXPERT_IDENTITY_MAX_LENGTH,
    MAX_RAISE_ATTACHMENTS,
    WEEKLY_BUDGET_MAX_CREDITS,
    Expert,
    ExpertActivity,
    ExpertAvatarUpdate,
    ExpertBudgetReset,
    ExpertBudgetUpdate,
    ExpertCredentialRef,
    ExpertDetachPreview,
    ExpertIdentity,
    ExpertModeUpdate,
    ExpertPod,
    ExpertRun,
    ExpertSetupItem,
    ExpertSkillsUpdate,
    ExpertSoulUpdate,
    ExpertTemplate,
    ExpertWorkflowRef,
    HireResult,
    HireSurface,
    RaiseAttachment,
    RaiseResult,
    validate_avatar_url,
)
from backend.api.features.experts.reset import ExpertResetResult
from backend.api.features.experts.tenancy import (
    expert_paid_for,
    require_expert_request_scope,
)
from backend.blocks.desktop._api import DesktopStream
from backend.copilot.computer import (
    ComputerInfo,
    DesktopRefused,
    describe_computer,
    mounts_for,
    open_desktop_from_ui,
)
from backend.copilot.config import ChatConfig
from backend.copilot.tools.e2b_sandbox import SandboxOwner, kill_expert_sandbox
from backend.copilot.tools.skills import SkillVersionConflictError, SkillWriteLockError
from backend.data.entitlement import enforce_payment_paywall
from backend.util.background import spawn_background_task
from backend.util.exceptions import NotFoundError
from backend.util.feature_flag import Flag, is_feature_enabled
from backend.util.sandbox_limits import SandboxLimitError

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/experts",
    tags=["experts", "private"],
    dependencies=[
        Security(autogpt_auth_lib.requires_user),
        Security(require_expert_request_scope),
    ],
)

router.include_router(avatar_routes.router)
router.include_router(onboarding.router)
router.include_router(starter_skills.router)
router.include_router(routine_routes.router)
router.include_router(idle_routes.router)
router.include_router(notification_routes.router)

# Templates are marketplace content: the expert page shows them to signed-out
# visitors, so they live on a router without the session requirement. It must
# be mounted before ``router`` so ``/templates`` isn't swallowed by
# ``/{expert_id}``.
public_router = APIRouter(prefix="/experts", tags=["experts"])


class HireRequest(BaseModel):
    template_id: str
    name: str | None = Field(default=None, max_length=100)
    surface: HireSurface | None = None


class InstallWorkflowRequest(BaseModel):
    """One workflow source: a marketplace listing, or the caller's own agent."""

    store_listing_version_id: str | None = None
    library_agent_id: str | None = None

    @model_validator(mode="after")
    def exactly_one_source(self) -> "InstallWorkflowRequest":
        if bool(self.store_listing_version_id) == bool(self.library_agent_id):
            raise ValueError(
                "Provide exactly one of store_listing_version_id, library_agent_id"
            )
        return self


class CreatePodRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Pod name must not be blank")
        return stripped


class AssignPodRequest(BaseModel):
    # Required but nullable: an explicit {"pod_id": null} detaches the
    # expert, while an omitted field is rejected rather than treated as
    # a silent detach.
    pod_id: str | None


class CreateRaisedExpertRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    role: str | None = Field(default=None, max_length=100)
    job_title: str | None = Field(default=None, max_length=100)
    avatar_url: str | None = Field(
        default=None, max_length=EXPERT_AVATAR_URL_MAX_LENGTH
    )
    # Opaque design token (e.g. "sky-300"); the client maps it to a palette.
    color: str | None = Field(default=None, max_length=EXPERT_COLOR_MAX_LENGTH)
    voice_preferences: str | None = Field(default=None, max_length=4_000)
    # Free-text "about them" answer from the raise flow; becomes the identity.
    about: str | None = Field(default=None, max_length=EXPERT_IDENTITY_MAX_LENGTH)
    # Credits (100 = $1). Omitted/null keeps the platform default at read time.
    weekly_budget: int | None = Field(default=None, ge=0, le=WEEKLY_BUDGET_MAX_CREDITS)
    attachments: list[RaiseAttachment] = Field(
        default_factory=list, max_length=MAX_RAISE_ATTACHMENTS
    )
    # The area the expert works in. With one, the expert starts with the
    # area's skills and, when `about` is blank, a profile written from its name.
    category: GenerationCategory | None = None
    # True has the server send the new expert's hello, for a client that
    # opens no page which sends it.
    kickoff: bool = False

    # "before" so the length bounds apply to the trimmed name and a blank one
    # fails with the message below rather than the generic min_length error.
    @field_validator("name", mode="before")
    @classmethod
    def strip_name(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if not stripped:
            raise ValueError("Name must not be blank")
        return stripped

    @field_validator("avatar_url")
    @classmethod
    def check_avatar_url(cls, value: str | None) -> str | None:
        return validate_avatar_url(value)

    @field_validator("job_title", "color", "about", mode="before")
    @classmethod
    def strip_optional_text(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        return value.strip() or None


@public_router.get("/templates", operation_id="list_expert_templates")
async def list_expert_templates(
    search_query: str | None = fastapi.Query(default=None),
    category: str | None = fastapi.Query(default=None),
    user_id: str | None = Security(autogpt_auth_lib.get_optional_user_id),
) -> list[ExpertTemplate]:
    """Roster templates, narrowed by a search term and/or a marketplace category.

    Unpaginated: the roster is small, and every caller reads the whole list.
    """
    templates = await experts_db.list_templates(
        search_query=search_query, category=category, user_id=user_id
    )
    return await experts_db.with_bundled_skills(templates, user_id)


@router.post(
    "",
    operation_id="hire_expert",
    responses={
        404: {"description": "Expert or expert template not found"},
        409: {"description": "Active expert limit reached"},
        503: {"description": "Expert workspace unavailable"},
    },
)
async def hire_expert(
    request: HireRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> HireResult:
    try:
        result = await experts_db.hire_expert(
            user_id,
            request.template_id,
            request.name,
            request.surface,
            organization_id=ctx.org_id,
        )
    except experts_db.ExpertTemplateNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail="Expert not found") from e
    except experts_db.ExpertHireUnavailableError as e:
        raise fastapi.HTTPException(
            status_code=503,
            detail="Your expert is temporarily unavailable. Try again shortly.",
        ) from e
    except experts_db.ExpertPrivateTenancyNotFoundError as e:
        raise fastapi.HTTPException(
            status_code=503,
            detail="Your expert workspace is still being set up. Try again shortly.",
        ) from e
    except experts_db.ExpertLimitExceededError as e:
        raise fastapi.HTTPException(
            status_code=409,
            detail={"code": "active_expert_limit", "limit": e.limit},
        )
    # The expert page and onboarding open the new expert's thread, which
    # sends its kickoff. An API caller naming no surface lands nowhere, so
    # the server sends it.
    if request.surface in SERVER_KICKOFF_SURFACES:
        spawn_background_task(
            start_expert_kickoff(
                user_id,
                result.expert.id,
                organization_id=ctx.org_id,
                team_id=ctx.team_id,
            ),
            name=f"expert-kickoff-{result.expert.id}",
        )
    return result


@router.post(
    "/raise",
    dependencies=[Depends(enforce_payment_paywall)],
    operation_id="create_raised_expert",
    responses={
        404: {"description": "Attachment not found or unavailable"},
        409: {"description": "Active expert limit reached"},
        503: {"description": "Expert workspace unavailable"},
    },
)
async def create_raised_expert(
    request: CreateRaisedExpertRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> RaiseResult:
    try:
        result = await experts_db.create_raised_expert(
            user_id,
            request.name,
            request.role,
            request.voice_preferences,
            job_title=request.job_title,
            avatar_url=request.avatar_url,
            color=request.color,
            about=request.about,
            weekly_budget=request.weekly_budget,
            attachments=request.attachments,
            organization_id=ctx.org_id,
            category=request.category,
        )
    except experts_db.FirstJobUnavailableError as e:
        raise fastapi.HTTPException(
            status_code=404,
            detail={
                "code": "attachment_unavailable",
                "kind": e.kind,
                "source": e.source,
                "id": e.id,
            },
        )
    except experts_db.ExpertLimitExceededError as e:
        raise fastapi.HTTPException(
            status_code=409,
            detail={"code": "active_expert_limit", "limit": e.limit},
        )
    except experts_db.RaisedExpertLifetimeLimitExceededError as e:
        raise fastapi.HTTPException(
            status_code=409,
            detail={"code": "raised_expert_lifetime_limit", "limit": e.limit},
        )
    except experts_db.ExpertPrivateTenancyNotFoundError as e:
        raise fastapi.HTTPException(
            status_code=503,
            detail="Your expert workspace is still being set up. Try again shortly.",
        ) from e
    if request.kickoff:
        spawn_background_task(
            start_expert_kickoff(
                user_id,
                result.expert.id,
                organization_id=ctx.org_id,
                team_id=ctx.team_id,
            ),
            name=f"expert-kickoff-{result.expert.id}",
        )
    return result


@router.get("", operation_id="list_experts")
async def list_experts(
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> list[Expert]:
    """List the user's active hired experts."""
    return await experts_db.list_experts(user_id, organization_id=ctx.org_id)


# Pod routes are declared before "/{expert_id}" so "/experts/pods" is not
# swallowed by the expert-detail path parameter.
@router.post(
    "/pods",
    operation_id="create_expert_pod",
    responses={409: {"description": "Duplicate pod name, or the pod limit is reached"}},
)
async def create_expert_pod(
    request: CreatePodRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> ExpertPod:
    try:
        return await experts_db.create_pod(
            user_id, request.name, organization_id=ctx.org_id
        )
    except (
        experts_db.ExpertPodNameTakenError,
        experts_db.ExpertPodLimitReachedError,
    ) as e:
        # 409 rather than 422: the request is well-formed, it conflicts with
        # the caller's existing pods. Keeping 422 for schema validation alone
        # preserves the generated HTTPValidationError shape on this route.
        raise fastapi.HTTPException(status_code=409, detail=str(e))


@router.get("/pods", operation_id="list_expert_pods")
async def list_expert_pods(
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> list[ExpertPod]:
    return await experts_db.list_pods(user_id, organization_id=ctx.org_id)


@router.patch(
    "/{expert_id}/pod",
    operation_id="assign_expert_pod",
    responses={404: {"description": "Expert or pod not found"}},
)
async def assign_expert_pod(
    expert_id: str,
    request: AssignPodRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> Expert:
    try:
        return await experts_db.assign_pod(user_id, expert_id, request.pod_id)
    except (
        experts_db.ExpertNotFoundError,
        experts_db.ExpertPodNotFoundError,
    ):
        raise fastapi.HTTPException(status_code=404, detail="Expert or pod not found")


@router.get("/identities", operation_id="list_expert_identities")
async def list_expert_identities(
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> list[ExpertIdentity]:
    """List the lightweight active and archived identity projection for chat."""
    return await experts_db.list_expert_identities(user_id, organization_id=ctx.org_id)


@router.get("/setup", operation_id="list_expert_setup_items")
async def list_expert_setup_items(
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> list[ExpertSetupItem]:
    """What still stands between each expert's scheduled workflows and a schedule."""
    return await expert_setup.list_setup_items(user_id, organization_id=ctx.org_id)


@router.get(
    "/{expert_id}",
    operation_id="get_expert",
    responses={404: {"description": "Expert not found"}},
)
async def get_expert(
    expert_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> Expert:
    expert = await experts_db.get_expert(user_id, expert_id, include_credentials=True)
    if expert is None:
        raise fastapi.HTTPException(status_code=404, detail="Expert not found")
    return expert


@router.get(
    "/{expert_id}/runs",
    operation_id="list_expert_runs",
    responses={404: {"description": "Expert not found"}},
)
async def list_expert_runs(
    expert_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> list[ExpertRun]:
    """Recent executions attributed to this expert, with a classified output
    type for the Work surface's typed viewer."""
    try:
        return await experts_db.list_expert_runs(user_id, expert_id)
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))


@router.get(
    "/{expert_id}/activity",
    operation_id="get_expert_activity",
    responses={404: {"description": "Expert not found"}},
)
async def get_expert_activity(
    expert_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> ExpertActivity:
    """Daily chat-session and run counts for the expert's activity graph."""
    try:
        return await experts_db.get_expert_activity(user_id, expert_id)
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))


@router.get(
    "/{expert_id}/computer",
    operation_id="getV2GetExpertComputer",
    responses={404: {"description": "Expert not found"}},
)
async def get_expert_computer(
    expert_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> ComputerInfo:
    """The expert's own computer: its box as E2B lists it, and whether its
    screen is on. E2B knows nothing about the screen; that flag is ours,
    kept beside the box id, because asking the box would wake it.

    Listing never wakes a paused box, so the Computer tab can refresh freely.
    """
    expert = await experts_db.get_expert(user_id, expert_id, include_workflows=False)
    if expert is None:
        raise fastapi.HTTPException(
            status_code=404, detail=f"Expert {expert_id} not found"
        )
    return await describe_computer(
        SandboxOwner(kind="expert", id=expert_id), mounts_for(user_id, expert_id)
    )


@router.post(
    "/{expert_id}/computer/desktop",
    operation_id="postV2StartExpertDesktop",
    responses={
        402: {"description": "The plan of the organization the expert is in"},
        404: {"description": "Expert not found"},
        429: {"description": "Usage allowance spent, or too many sandboxes running"},
        502: {"description": "The desktop could not be started"},
        503: {"description": "E2B is not configured"},
    },
)
async def start_expert_desktop(
    expert_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> DesktopStream:
    """Start or resume the expert's desktop and return its live stream.

    This is the same box the expert's next ``start_desktop`` turn reconnects
    to, so what the user does here is what the expert sees.
    """
    expert = await expert_paid_for(user_id, expert_id, ctx)
    api_key = ChatConfig().active_e2b_api_key
    if not api_key:
        raise fastapi.HTTPException(
            status_code=503, detail="E2B is not configured on this deployment."
        )
    try:
        stream, _created, _shared = await open_desktop_from_ui(
            SandboxOwner(kind="expert", id=expert_id),
            mounts_for(user_id, expert_id),
            api_key,
            user_id=user_id,
            organization_id=expert.organization_id,
        )
    except (DesktopRefused, SandboxLimitError) as refusal:
        raise fastapi.HTTPException(status_code=429, detail=str(refusal))
    except Exception as exc:
        logger.error(
            "[E2B] start_expert_desktop failed for %s: %s",
            expert_id[:12],
            exc,
            exc_info=True,
        )
        # The cause is in the server log; provider errors can carry sandbox
        # ids and infrastructure detail that the client has no use for.
        raise fastapi.HTTPException(
            status_code=502, detail="Failed to start the desktop."
        )
    return stream


class GrantCredentialsRequest(BaseModel):
    credential_ids: list[str] = Field(min_length=1, max_length=50)


@router.get(
    "/{expert_id}/credentials",
    operation_id="list_expert_credentials",
    responses={404: {"description": "Expert not found"}},
)
async def list_expert_credentials(
    expert_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> list[ExpertCredentialRef]:
    """The integrations this expert is allowed to use."""
    try:
        return await expert_credentials.list_expert_credentials(user_id, expert_id)
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))


@router.post(
    "/{expert_id}/credentials",
    operation_id="grant_expert_credentials",
    responses={
        402: {"description": "The plan of the organization the expert is in"},
        404: {"description": "Expert not found"},
        400: {"description": "Unknown credential"},
    },
)
async def grant_expert_credentials(
    expert_id: str,
    request: GrantCredentialsRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> list[ExpertCredentialRef]:
    await expert_paid_for(user_id, expert_id, ctx)
    try:
        return await expert_credentials.grant_expert_credentials(
            user_id, expert_id, request.credential_ids
        )
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise fastapi.HTTPException(status_code=400, detail=str(e))


@router.delete(
    "/{expert_id}/credentials/{credential_id}",
    operation_id="revoke_expert_credential",
    responses={404: {"description": "Expert not found"}},
)
async def revoke_expert_credential(
    expert_id: str,
    credential_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> list[ExpertCredentialRef]:
    try:
        return await expert_credentials.revoke_expert_credential(
            user_id, expert_id, credential_id
        )
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))


@router.patch(
    "/{expert_id}/soul",
    operation_id="update_expert_soul",
    responses={404: {"description": "Expert not found"}},
)
async def update_expert_soul(
    expert_id: str,
    request: ExpertSoulUpdate,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> Expert:
    try:
        return await experts_db.update_soul(user_id, expert_id, request)
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))


@router.put(
    "/{expert_id}/skills",
    operation_id="update_expert_skills",
    responses={
        402: {"description": "The plan of the organization the expert is in"},
        400: {"description": "A marketplace skill is both attached and removed"},
        404: {"description": "Expert or skill not found"},
    },
)
async def update_expert_skills(
    expert_id: str,
    request: ExpertSkillsUpdate,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> Expert:
    await expert_paid_for(user_id, expert_id, ctx)
    try:
        return await experts_db.update_skills(
            user_id,
            expert_id,
            request.skills,
            marketplace_listing_ids=request.marketplace_listing_ids,
            remove=request.remove,
        )
    except NotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        # A listing resolves to its name only inside update_skills, so this
        # attach-and-remove contradiction can't be caught by the request model.
        raise fastapi.HTTPException(status_code=400, detail=str(e))
    except (SkillWriteLockError, SkillVersionConflictError) as e:
        # Removing a skill could not be ordered with another write to the
        # expert's skills; repeating the request is safe.
        raise fastapi.HTTPException(status_code=409, detail=str(e))


@router.patch(
    "/{expert_id}/avatar",
    operation_id="update_expert_avatar",
    responses={404: {"description": "Expert not found"}},
)
async def update_expert_avatar(
    expert_id: str,
    request: ExpertAvatarUpdate,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> Expert:
    current = await experts_db.get_expert(user_id, expert_id)
    if current is None:
        raise fastapi.HTTPException(404, "Expert not found")
    try:
        return await experts_db.update_avatar(user_id, expert_id, request.avatar_url)
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))


@router.patch(
    "/{expert_id}/budget",
    operation_id="update_expert_budget",
    responses={404: {"description": "Expert not found"}},
)
async def update_expert_budget(
    expert_id: str,
    request: ExpertBudgetUpdate,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> Expert:
    try:
        return await experts_db.update_budget(
            user_id,
            expert_id,
            request.weekly_budget,
            daily_budget=request.daily_budget,
            five_hour_budget=request.five_hour_budget,
            fields=set(request.model_fields_set),
        )
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))


@router.post(
    "/{expert_id}/budget/reset",
    operation_id="reset_expert_budget_window",
    responses={
        402: {"description": "The plan of the organization the expert is in"},
        404: {"description": "Expert not found"},
        503: {"description": "Could not reach the spend counter"},
    },
)
async def reset_expert_budget_window(
    expert_id: str,
    request: ExpertBudgetReset,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> Expert:
    """Restart one spend window's counter; the weekly one also lifts a pause
    the weekly budget caused. Billing is unaffected.

    A reset lets the expert spend again at once, and the weekly one lifts the
    budget pause, as Resume does, so the plan of the organization the expert
    is in decides, as for Resume."""
    await expert_paid_for(user_id, expert_id, ctx)
    try:
        return await experts_db.reset_budget_window(user_id, expert_id, request.window)
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))
    except BudgetResetFailedError:
        raise fastapi.HTTPException(
            status_code=503, detail="Could not reset the spend counter, try again."
        )


@router.patch(
    "/{expert_id}/mode",
    operation_id="update_expert_mode",
    responses={
        403: {"description": "Approval modes are not enabled for this account"},
        404: {"description": "Expert not found"},
    },
)
async def update_expert_mode(
    expert_id: str,
    request: ExpertModeUpdate,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> Expert:
    """Set the approval mode new web chats with this expert start on.

    Threads already open keep the mode stored on them, and the composer's
    selector still overrides it per thread. Routines, scheduled follow-ups
    and chats driven from a linked chat platform are not gated by it.
    """
    if not await is_feature_enabled(Flag.COPILOT_AUTO_MODE, user_id, default=False):
        raise fastapi.HTTPException(status_code=403, detail="feature_disabled")
    try:
        return await experts_db.update_autopilot_mode(
            user_id, expert_id, request.autopilot_mode
        )
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))


@router.post(
    "/{expert_id}/workflows",
    operation_id="install_expert_workflow",
    responses={
        402: {"description": "The plan of the organization the expert is in"},
        404: {"description": "Expert or workflow not found"},
    },
)
async def install_expert_workflow(
    expert_id: str,
    request: InstallWorkflowRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> ExpertWorkflowRef:
    await expert_paid_for(user_id, expert_id, ctx)
    try:
        return await experts_db.install_workflow(
            user_id,
            expert_id,
            store_listing_version_id=request.store_listing_version_id,
            library_agent_id=request.library_agent_id,
        )
    except NotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))


@router.delete(
    "/{expert_id}/workflows/{workflow_id}",
    operation_id="remove_expert_workflow",
    status_code=204,
    responses={
        404: {"description": "Expert or workflow not found"},
        503: {"description": "Workflow schedule cleanup temporarily unavailable"},
    },
)
async def remove_expert_workflow(
    expert_id: str,
    workflow_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> None:
    try:
        await experts_db.remove_workflow(user_id, expert_id, workflow_id)
    except NotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))
    except ExpertScheduleCleanupError as e:
        raise fastapi.HTTPException(
            status_code=503,
            detail="Could not remove the workflow schedule. Please try again.",
        ) from e


@router.get(
    "/{expert_id}/detach-preview",
    operation_id="get_expert_detach_preview",
    responses={404: {"description": "Expert not found"}},
)
async def get_expert_detach_preview(
    expert_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> ExpertDetachPreview:
    """What archiving this expert would pause — schedules and triggers —
    so the client can show a clear confirmation prompt."""
    expert = await experts_db.get_expert(user_id, expert_id, include_workflows=False)
    if expert is None:
        raise fastapi.HTTPException(status_code=404, detail="Expert not found")
    return await scheduling.get_detach_preview(user_id, expert_id)


@router.post(
    "/{expert_id}/schedules/resume",
    operation_id="resume_expert_schedules",
    responses={
        402: {"description": "The plan of the organization the expert is in"},
        404: {"description": "Expert not found"},
        503: {
            "description": "Could not reset the spend counters; the expert is "
            "still paused and it is safe to retry"
        },
    },
)
async def resume_expert_schedules(
    expert_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> Expert:
    """One-click reversal of a budget/archive pause."""
    await expert_paid_for(user_id, expert_id, ctx)
    try:
        resumed = await scheduling.resume_expert_schedules(user_id, expert_id)
    except BudgetResetFailedError:
        raise fastapi.HTTPException(
            status_code=503,
            detail="Could not reset the spend counters, try again.",
        )
    if not resumed:
        raise fastapi.HTTPException(status_code=404, detail="Expert not found")
    expert = await experts_db.get_expert(user_id, expert_id)
    if expert is None:
        raise fastapi.HTTPException(status_code=404, detail="Expert not found")
    return expert


@router.post(
    "/{expert_id}/reset",
    operation_id="reset_expert",
    responses={
        404: {"description": "Expert not found"},
        409: {"description": "The expert has a turn running; reset once it ends"},
        503: {"description": "The reset did not finish; it is safe to retry"},
    },
)
async def reset_expert(
    expert_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> ExpertResetResult:
    """Factory-reset a hired expert. Cannot be undone, unlike firing."""
    try:
        return await expert_reset.reset_expert(user_id, expert_id)
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))
    except expert_reset.ExpertBusyError as e:
        raise fastapi.HTTPException(
            status_code=409,
            detail=f"{e.expert_name} is still working. Reset once they finish.",
        )
    except Exception as e:
        # Every step is safe to repeat, so trying again finishes the reset.
        logger.exception(f"Reset of expert #{expert_id} failed")
        raise fastapi.HTTPException(
            status_code=503,
            detail="The expert couldn't be fully reset. Try again.",
        ) from e


@router.delete(
    "/{expert_id}",
    operation_id="archive_expert",
    status_code=204,
    responses={404: {"description": "Expert not found"}},
)
async def archive_expert(
    expert_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> fastapi.Response:
    try:
        await experts_db.archive_expert(user_id, expert_id)
    except experts_db.ExpertNotFoundError as e:
        raise fastapi.HTTPException(status_code=404, detail=str(e))
    # The expert's computer goes with it. Best-effort: the archive is already
    # committed and a slow E2B call must not turn it into a 5xx. Its volume is
    # deliberately kept — files outlive the machine.
    if api_key := ChatConfig().active_e2b_api_key:
        try:
            await kill_expert_sandbox(expert_id, api_key)
        except Exception:
            logger.warning(
                "[E2B] Failed to kill the sandbox for archived expert %s",
                expert_id[:12],
                exc_info=True,
            )
    return fastapi.Response(status_code=204)

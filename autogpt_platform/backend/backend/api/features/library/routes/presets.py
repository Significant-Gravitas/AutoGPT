from collections.abc import AsyncIterator
from typing import Annotated, Any, Optional

import autogpt_libs.auth as autogpt_auth_lib
from autogpt_libs.auth.permissions import OrgAction, TeamAction
from fastapi import (
    APIRouter,
    Body,
    Depends,
    HTTPException,
    Query,
    Security,
    status,
)

from backend.api.features.experts import experts_db
from backend.api.live_auth import live_dependency, requires_live_resource_permission
from backend.data import graph as graph_db
from backend.data.entitlement import enforce_payment_paywall
from backend.data.execution import ExecutionTrigger, GraphExecutionMeta
from backend.data.model import CredentialsMetaInput
from backend.data.tenancy import require_role_where_resource_lives
from backend.executor.utils import _enforce_expert_credential_scope, add_graph_execution
from backend.util.exceptions import (
    ExpertRunPausedError,
    WebhookRegistrationError,
    WebhookSetupUnavailableError,
)
from backend.util.models import MAX_PAGE

from .. import db
from .. import model as models
from ..triggers import (
    delete_preset_detaching_webhook,
    pruning_detached_webhooks,
    refuse_direct_run,
    setup_triggered_preset,
    update_triggered_preset,
)
from .live import require_live_library_create, require_live_library_delete

# The 409 code a template run gets when its saved keys changed since the form
# loaded. The frontend matches it by this exact string
# (`PRESET_CREDENTIALS_CHANGED` in useTemplateMutations.ts).
PRESET_CREDENTIALS_CHANGED = "preset_credentials_changed"

router = APIRouter(
    tags=["presets"],
    dependencies=[Security(autogpt_auth_lib.requires_user)],
)


@router.get(
    "/presets",
    summary="List presets",
    description="Retrieve a paginated list of presets for the current user.",
)
async def list_presets(
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = requires_live_resource_permission(
        OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS
    ),
    page: int = Query(default=1, ge=1, le=MAX_PAGE),
    page_size: int = Query(default=10, ge=1, le=db.MAX_PRESETS_PER_PAGE),
    graph_id: Optional[str] = Query(
        description="Allows to filter presets by a specific agent graph"
    ),
) -> models.LibraryAgentPresetResponse:
    """
    Retrieve a paginated list of presets for the current user.

    Args:
        user_id (str): ID of the authenticated user.
        page (int): Page number for pagination.
        page_size (int): Number of items per page.
        graph_id: Allows to filter presets by a specific agent graph.

    Returns:
        models.LibraryAgentPresetResponse: A response containing the list of presets.
    """
    return await db.list_presets(
        user_id=user_id,
        graph_id=graph_id,
        page=page,
        page_size=page_size,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
        enforce_team_scope=True,
    )


@router.get(
    "/presets/{preset_id}",
    summary="Get a specific preset",
    description="Retrieve details for a specific preset by its ID.",
)
async def get_preset(
    preset_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = requires_live_resource_permission(
        OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS
    ),
) -> models.LibraryAgentPreset:
    """
    Retrieve details for a specific preset by its ID.

    Args:
        preset_id (str): ID of the preset to retrieve.
        user_id (str): ID of the authenticated user.

    Returns:
        models.LibraryAgentPreset: The preset details.

    Raises:
        HTTPException: If the preset is not found.
    """
    preset = await db.get_preset(user_id, preset_id, ctx.org_id, ctx.team_id, True)
    if (
        not preset
        or preset.organization_id != ctx.org_id
        or preset.team_id != ctx.team_id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preset #{preset_id} not found",
        )
    return preset


@router.post(
    "/presets",
    summary="Create a new preset",
    description="Create a new preset for the current user.",
    dependencies=[
        Depends(enforce_payment_paywall),
        live_dependency(require_live_library_create),
    ],
)
async def create_preset(
    preset: (
        models.LibraryAgentPresetCreatable
        | models.LibraryAgentPresetCreatableFromGraphExecution
    ),
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = Security(
        autogpt_auth_lib.requires_resource_permission(
            OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS
        )
    ),
) -> models.LibraryAgentPreset:
    """
    Create a new library agent preset. Automatically corrects node_input format if needed.

    Args:
        preset (models.LibraryAgentPresetCreatable): The preset data to create.
        user_id (str): ID of the authenticated user.

    Returns:
        models.LibraryAgentPreset: The created preset.
    """
    if isinstance(preset, models.LibraryAgentPresetCreatable):
        expert_id = await experts_db.resolve_expert_for_graph(
            user_id,
            preset.graph_id,
            organization_id=ctx.org_id,
            team_id=ctx.team_id,
            enforce_scope=True,
        )
        if expert_id:
            await _enforce_expert_credential_scope(
                user_id, expert_id, preset.credentials
            )
        return await db.create_preset(
            user_id,
            preset,
            expert_id=expert_id,
            organization_id=ctx.org_id,
            team_id=ctx.team_id,
            enforce_scope=True,
        )
    return await db.create_preset_from_graph_execution(
        user_id, preset, organization_id=ctx.org_id, team_id=ctx.team_id
    )


def _trigger_refusal(failure: str, error: WebhookRegistrationError) -> str:
    """*error*'s message for a trigger setup or update the provider refused,
    led by *failure* unless it already says what failed: `triggers._set_up`
    leads its own with "Could not ...", while a provider's refusal ("Failed to
    register webhook: ...", or Telegram's bot already being in use) doesn't
    say whether setup or update failed. Otto reads it too."""
    message = str(error)
    if message.startswith("Could not "):
        return message
    return f"{failure}: {message}"


@router.post(
    "/presets/setup-trigger",
    dependencies=[
        Depends(enforce_payment_paywall),
        live_dependency(require_live_library_create),
    ],
)
async def setup_trigger(
    params: models.TriggeredPresetSetupRequest = Body(),
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = Security(
        autogpt_auth_lib.requires_resource_permission(
            OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS
        )
    ),
) -> models.LibraryAgentPreset:
    """
    Sets up a webhook-triggered `LibraryAgentPreset` for a `LibraryAgent`.
    Returns the correspondingly created `LibraryAgentPreset` with `webhook_id` set.
    """
    # 404s a workflow the request's org does not see. setup_triggered_preset below
    # resolves it by owner, so what this adds is a refusal for the caller's other orgs.
    if not await graph_db.get_graph(
        params.graph_id,
        params.graph_version,
        user_id=user_id,
        organization_id=ctx.org_id,
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow #{params.graph_id} not found.",
        )
    try:
        return await setup_triggered_preset(
            user_id=user_id,
            graph_id=params.graph_id,
            graph_version=params.graph_version,
            name=params.name,
            description=params.description,
            trigger_config=params.trigger_config,
            constant_inputs=params.constant_inputs,
            agent_credentials=params.agent_credentials,
            # Graph-match attribution is resolved by the caller (mirroring
            # create_preset above): setup_triggered_preset itself never
            # infers an expert, so copilot Otto sessions get presets
            # they can actually manage.
            expert_id=await experts_db.resolve_expert_for_graph(
                user_id,
                params.graph_id,
                organization_id=ctx.org_id,
                team_id=ctx.team_id,
                enforce_scope=True,
            ),
            organization_id=ctx.org_id,
            team_id=ctx.team_id,
        )
    except WebhookSetupUnavailableError as e:
        # Server-side availability problem (e.g. Redis lock), not a bad
        # request — retryable, like MissingConfigError's global 503.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Trigger setup is temporarily unavailable: {e}",
        )
    except WebhookRegistrationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_trigger_refusal("Could not set up the trigger", e),
        )


async def _plan_unless_only_switched_off(
    preset: models.LibraryAgentPresetUpdatable,
    ctx: autogpt_auth_lib.RequestContext = Security(
        autogpt_auth_lib.get_request_context
    ),
) -> None:
    """A trigger can be stopped without a plan. Any other change needs one, also
    together with that.

    *preset* is called as in the route, or FastAPI would take the two for two parts of
    a body and ask for both."""
    if preset.model_dump(exclude_none=True) != {"is_active": False}:
        await enforce_payment_paywall(ctx)


@router.patch(
    "/presets/{preset_id}",
    summary="Update an existing preset",
    description="Update an existing preset by its ID.",
    dependencies=[
        Depends(_plan_unless_only_switched_off),
        live_dependency(require_live_library_create),
    ],
)
async def update_preset(
    preset_id: str,
    preset: models.LibraryAgentPresetUpdatable,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = Security(
        autogpt_auth_lib.requires_resource_permission(
            OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS
        )
    ),
) -> models.LibraryAgentPreset:
    """
    Update an existing library agent preset.

    Args:
        preset_id (str): ID of the preset to update.
        preset (models.LibraryAgentPresetUpdatable): The preset data to update.
        user_id (str): ID of the authenticated user.

    Returns:
        models.LibraryAgentPreset: The updated preset.

    Raises:
        HTTPException: If an error occurs while updating the preset.
    """
    # Webhook re-registration + old-webhook pruning lives in the shared
    # update_triggered_preset (see triggers.py) so the copilot update_preset tool
    # reuses the exact same logic. NotFoundError/InvalidInputError are mapped to
    # 404/400 by the global exception handlers; a webhook the provider
    # wouldn't register (or confirm in time) is a 400, and setup that is out
    # of reach a 503, as at setup.
    try:
        return await update_triggered_preset(
            user_id=user_id,
            preset_id=preset_id,
            inputs=preset.inputs,
            credentials=preset.credentials,
            name=preset.name,
            description=preset.description,
            is_active=preset.is_active,
            organization_id=ctx.org_id,
            team_id=ctx.team_id,
            enforce_team_scope=True,
        )
    except WebhookSetupUnavailableError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Trigger update is temporarily unavailable: {e}",
        )
    except WebhookRegistrationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_trigger_refusal("Could not update the trigger", e),
        )


async def _webhooks_to_prune(
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> AsyncIterator[list[str]]:
    """The webhooks a delete detached, pruned once the request is done: after
    its answer is sent, or, when the delete failed, before the error is. Either
    way the route's barrier, whose scope is the function, has let go by then."""
    async with pruning_detached_webhooks(user_id) as detached:
        yield detached


@router.delete(
    "/presets/{preset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a preset",
    description="Delete an existing preset by its ID.",
    dependencies=[live_dependency(require_live_library_delete)],
)
async def delete_preset(
    preset_id: str,
    detached: Annotated[list[str], Depends(_webhooks_to_prune, scope="request")],
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = Security(
        autogpt_auth_lib.requires_resource_permission(
            OrgAction.CREATE_RESOURCES, TeamAction.DELETE_AGENTS
        )
    ),
) -> None:
    """
    Delete a preset by its ID. Returns 204 No Content on success.

    Args:
        preset_id (str): ID of the preset to delete.
        user_id (str): ID of the authenticated user.

    Raises:
        HTTPException: If an error occurs while deleting the preset.
    """
    # Deleted under the route's barrier, which lets go once this returns or
    # raises (its dependency's scope is the function). Deregistering the webhook
    # calls its provider, so it runs after (`_webhooks_to_prune`): a membership
    # change there doesn't wait on it. NotFoundError → 404 via the global handler.
    await delete_preset_detaching_webhook(
        user_id=user_id,
        preset_id=preset_id,
        detached=detached,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
        enforce_team_scope=True,
    )


@router.post(
    "/presets/{preset_id}/execute",
    tags=["presets"],
    summary="Execute a preset",
    description="Execute a preset with the given graph and node input for the current user.",
    dependencies=[Depends(enforce_payment_paywall)],
    responses={
        402: {"description": "Subscription required (NO_TIER user, paywall on)"},
        503: {"description": "Subscription state temporarily unavailable"},
    },
)
async def execute_preset(
    preset_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = Security(
        autogpt_auth_lib.requires_resource_permission(
            OrgAction.EXECUTE_RESOURCES, TeamAction.EXECUTE_AGENTS
        )
    ),
    inputs: dict[str, Any] = Body(..., embed=True, default_factory=dict),
    credential_inputs: dict[str, CredentialsMetaInput] = Body(
        ..., embed=True, default_factory=dict
    ),
    step_credential_fields: Annotated[list[str] | None, Body(embed=True)] = None,
) -> GraphExecutionMeta:
    """
    Execute a preset given graph parameters, returning the execution ID on success.

    Args:
        preset_id: ID of the preset to execute.
        user_id: ID of the authenticated user.
        inputs: Optionally, inputs to override the preset for execution.
        credential_inputs: Optionally, credentials to override the preset for execution.
        step_credential_fields: Fields expected to use the workflow's per-step keys.

    Returns:
        GraphExecutionMeta: Object representing the created execution.

    Raises:
        HTTPException: If the preset is not found or an error occurs while executing the preset.
    """
    preset = await db.get_preset(
        user_id,
        preset_id,
        ctx.org_id,
        ctx.team_id,
        True,
    )
    if (
        not preset
        or preset.organization_id != ctx.org_id
        or preset.team_id != ctx.team_id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preset #{preset_id} not found",
        )
    refuse_direct_run(preset)

    # Resource-follows-parent: the execution attributes (visibility + org
    # credit spend) to the preset's own org/team — set from its parent
    # graph at creation — not the caller's active header org. Untagged
    # legacy presets fall back to the caller's context.
    exec_org_id, exec_team_id = (
        (preset.organization_id, preset.team_id)
        if preset.organization_id
        else (ctx.org_id, ctx.team_id)
    )
    # So the caller's role there must allow the run, not only in the request's.
    await require_role_where_resource_lives(
        user_id,
        exec_org_id,
        exec_team_id,
        autogpt_auth_lib.OrgAction.EXECUTE_RESOURCES,
        autogpt_auth_lib.TeamAction.EXECUTE_AGENTS,
    )

    # Check the authorized snapshot that supplies the run's inputs. Another
    # tab may have added an override for the step keys shown in the form.
    if step_credential_fields and not preset.credentials.keys().isdisjoint(
        step_credential_fields
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": PRESET_CREDENTIALS_CHANGED,
                "message": "Template credentials changed. Reload the template before starting.",
            },
        )

    merged_node_input = preset.inputs | inputs
    merged_credential_inputs = preset.credentials | credential_inputs

    try:
        return await add_graph_execution(
            user_id=user_id,
            graph_id=preset.graph_id,
            graph_version=preset.graph_version,
            preset_id=preset_id,
            expert_id=preset.expert_id,
            inputs=merged_node_input,
            graph_credentials_inputs=merged_credential_inputs,
            organization_id=preset.organization_id,
            team_id=preset.team_id,
            trigger=ExecutionTrigger.MANUAL,
            trigger_ref="preset",
        )
    except ExpertRunPausedError as e:
        # A paused/over-budget expert is a user-visible state, not a server
        # error — tell the user how to unblock instead of 500ing.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))

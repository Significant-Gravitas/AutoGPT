"""
V2 External API - Library Preset Endpoints

Provides endpoints for managing agent presets (saved run configurations) and
the webhook triggers built on them.
"""

import functools
import logging
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, Security
from prisma.enums import APIKeyPermission
from starlette import status

from backend.api.features.experts import experts_db
from backend.api.features.library import db as library_db
from backend.api.features.library import triggers
from backend.api.features.library.model import (
    LibraryAgentPreset,
    LibraryAgentPresetCreatable,
    node_input_mask_key,
    split_stored_trigger_inputs,
    stored_trigger_mask_key,
)
from backend.blocks import get_blocks
from backend.data import graph as graph_db
from backend.data.tenancy import live_resource_delete_barrier
from backend.executor import utils as execution_utils
from backend.util.exceptions import (
    ConflictError,
    ExpertRunPausedError,
    InvalidInputError,
    NotFoundError,
)

from ..errors import ErrorResponse
from ..idempotency import (
    idempotency_key,
    idempotent_run,
    replayed_run,
    request_fingerprint,
)
from ..models import (
    AgentGraphRun,
    AgentPreset,
    AgentPresetCreateRequest,
    AgentPresetRunRequest,
    AgentPresetUpdateRequest,
    AgentTriggerSetupRequest,
)
from ..pagination import Page, PageRequest, page_request
from ..rate_limit import enforce, graph_exec_limiter
from ..tenancy import (
    TenantContext,
    in_tenant,
    pinned_scope,
    require_paid_permission,
    require_permission,
    within_tenant,
)
from .helpers import assert_can_pay, assert_inputs_match

logger = logging.getLogger(__name__)

presets_router = APIRouter(tags=["presets"])


@presets_router.get(
    path="/presets",
    summary="List agent execution presets",
    operation_id="listAgentRunPresets",
)
async def list_presets(
    graph_id: Optional[str] = Query(default=None, description="Filter by graph ID"),
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_LIBRARY)),
) -> Page[AgentPreset]:
    """List presets in the user's library, optionally filtered by graph ID."""
    _, team_id, held = _pinned_preset_scope(auth)
    result = await library_db.list_presets(
        user_id=auth.user_id,
        page=page.page,
        page_size=page.limit,
        graph_id=graph_id,
        organization_id=auth.organization_id,
        team_id=team_id,
        enforce_team_scope=held,
    )

    return page.paged(
        [
            AgentPreset.from_internal(p, secret_trigger_inputs())
            for p in within_tenant(result.presets, auth)
        ],
        total_count=result.pagination.total_items,
    )


@presets_router.get(
    path="/presets/{preset_id}",
    summary="Get agent execution preset",
    operation_id="getAgentRunPreset",
)
async def get_preset(
    preset_id: str,
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_LIBRARY)),
) -> AgentPreset:
    """Get details of a specific preset."""
    return AgentPreset.from_internal(
        await _preset_in_tenant(preset_id, auth), secret_trigger_inputs()
    )


@presets_router.post(
    path="/presets",
    summary="Create agent execution preset",
    operation_id="createAgentRunPreset",
    status_code=status.HTTP_201_CREATED,
)
async def create_preset(
    request: AgentPresetCreateRequest,
    auth: TenantContext = Security(
        require_paid_permission(APIKeyPermission.WRITE_LIBRARY)
    ),
) -> AgentPreset:
    """Create a new preset with saved inputs and credentials for an agent.

    The inputs may leave out required ones, which a run then supplies. An
    active preset of an agent with a webhook trigger also needs `RUN_AGENT`.
    """
    graph = await _graph_in_tenant(request.graph_id, request.graph_version, auth)
    if (
        request.is_active
        and graph.webhook_input_node
        and APIKeyPermission.RUN_AGENT not in auth.scopes
    ):
        raise _run_permission_missing()
    assert_inputs_match(graph.input_schema, request.inputs, partial=True)

    # As on the internal routes: a graph one hired expert installed runs as
    # that expert's, under its budget, pause and credential grants.
    expert_id = await _expert_for_graph(request.graph_id, auth)
    if expert_id:
        await execution_utils._enforce_expert_credential_scope(
            auth.user_id, expert_id, request.credentials_inputs
        )
    # Made where the request acts, as the web app makes one in the team
    # selected or at the organization's home: on a workflow of that scope,
    # or one in its library there.
    preset = await library_db.create_preset(
        user_id=auth.user_id,
        preset=LibraryAgentPresetCreatable(
            graph_id=request.graph_id,
            graph_version=request.graph_version,
            name=request.name,
            description=request.description,
            inputs=request.inputs,
            credentials=request.credentials_inputs,
            is_active=request.is_active,
        ),
        expert_id=expert_id,
        organization_id=auth.organization_id,
        team_id=auth.team_id,
        enforce_scope=True,
    )
    return AgentPreset.from_internal(preset)


@presets_router.post(
    path="/presets/setup-trigger",
    summary="Setup triggered preset",
    operation_id="setupAgentRunTrigger",
    status_code=status.HTTP_201_CREATED,
)
async def setup_trigger(
    request: AgentTriggerSetupRequest,
    auth: TenantContext = Security(
        require_paid_permission(
            APIKeyPermission.WRITE_LIBRARY, APIKeyPermission.RUN_AGENT
        )
    ),
) -> AgentPreset:
    """
    Create a preset with a webhook trigger for automatic execution.

    The agent's `trigger_setup_info` describes the required trigger configuration
    schema and credentials. Use it to populate `trigger_config` and
    `credentials_inputs`, and `inputs` for any inputs of the agent's own. For a
    trigger you set up by hand in the other service,
    the response's `webhook_url` is where that service must send its events.
    This response is the only one that returns the trigger's secret settings.
    """
    await _graph_in_tenant(request.graph_id, request.graph_version, auth)

    # As `create_preset`: set up where the request acts.
    preset = await triggers.setup_triggered_preset(
        user_id=auth.user_id,
        graph_id=request.graph_id,
        graph_version=request.graph_version,
        name=request.name,
        description=request.description,
        trigger_config=request.trigger_config,
        constant_inputs=request.inputs,
        agent_credentials=request.credentials_inputs,
        expert_id=await _expert_for_graph(request.graph_id, auth),
        organization_id=auth.organization_id,
        team_id=auth.team_id,
    )
    return AgentPreset.from_internal(preset)


@presets_router.patch(
    path="/presets/{preset_id}",
    operation_id="updateAgentRunPreset",
    summary="Update agent execution preset",
)
async def update_preset(
    request: AgentPresetUpdateRequest,
    preset_id: str,
    auth: TenantContext = Security(
        require_paid_permission(APIKeyPermission.WRITE_LIBRARY)
    ),
) -> AgentPreset:
    """Update properties of a preset. Only provided fields will be updated.

    New `inputs`, `trigger_config` or `credentials_inputs` on a webhook trigger
    re-register its webhook; whichever the request leaves out keeps its saved
    value, and a new `trigger_config` keeps the secret settings in its
    `hidden_inputs` unless it sets them. Setting `is_active` to true, or
    reconfiguring a trigger that stays active, also needs `RUN_AGENT`: an active
    trigger starts runs.
    """
    current = await _preset_in_tenant(preset_id, auth)
    if APIKeyPermission.RUN_AGENT not in auth.scopes and await _leaves_a_live_trigger(
        request, current, auth.user_id
    ):
        raise _run_permission_missing()

    inputs = await _inputs_to_store(request, current, auth.user_id)
    credentials = request.credentials_inputs
    if inputs is not None and credentials is None:
        # Without credentials the trigger's webhook would keep the old config.
        credentials = current.credentials
    elif credentials is not None and inputs is None:
        # Saved whole, so a trigger's secret settings survive the rewrite.
        inputs = current.inputs

    preset = await triggers.update_triggered_preset(
        user_id=auth.user_id,
        preset_id=preset_id,
        inputs=inputs,
        credentials=credentials,
        name=request.name,
        description=request.description,
        is_active=request.is_active,
    )
    return AgentPreset.from_internal(preset, secret_trigger_inputs())


@presets_router.delete(
    path="/presets/{preset_id}",
    summary="Delete agent execution preset",
    operation_id="deleteAgentRunPreset",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_preset(
    preset_id: str,
    auth: TenantContext = Security(require_permission(APIKeyPermission.WRITE_LIBRARY)),
) -> None:
    """Delete a preset. A webhook trigger's webhook is deregistered with it.

    Needs the role that deletes it in the web app, where the preset lives."""
    preset = await _preset_in_tenant(preset_id, auth)

    # Deregistering the webhook calls its provider, so it waits until the
    # scope's locks are let go, even when the delete fails: a membership change
    # there doesn't wait on it.
    async with triggers.pruning_detached_webhooks(auth.user_id) as detached:
        async with live_resource_delete_barrier(
            auth.user_id, preset.organization_id, preset.team_id
        ):
            await triggers.delete_preset_detaching_webhook(
                user_id=auth.user_id,
                preset_id=preset_id,
                detached=detached,
                organization_id=preset.organization_id,
                team_id=preset.team_id,
                enforce_team_scope=True,
            )


@presets_router.post(
    path="/presets/{preset_id}/execute",
    summary="Execute agent preset",
    operation_id="executeAgentRunPreset",
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        status.HTTP_402_PAYMENT_REQUIRED: {
            "model": ErrorResponse,
            "description": "No active plan, or a credit balance of zero",
        },
        status.HTTP_409_CONFLICT: {
            "model": ErrorResponse,
            "description": "The `Idempotency-Key`'s run has not been recorded yet, "
            "or the expert this preset runs for is paused",
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "model": ErrorResponse,
            "description": "Invalid inputs, or an `Idempotency-Key` already used "
            "for a different request",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": "The `Idempotency-Key` cannot be checked right now",
        },
    },
)
async def execute_preset(
    response: Response,
    preset_id: str,
    request: AgentPresetRunRequest = AgentPresetRunRequest(),
    idempotency: Annotated[Optional[str], Depends(idempotency_key)] = None,
    auth: TenantContext = Security(require_paid_permission(APIKeyPermission.RUN_AGENT)),
) -> AgentGraphRun:
    """
    Execute a preset, optionally overriding saved inputs and credentials.

    Send an `Idempotency-Key` to make a retry safe, as with
    `POST /library/agents/{agent_id}/runs`.

    **Rate limit:** 60 requests per minute per user, shared with that endpoint.
    """
    await enforce(graph_exec_limiter, auth.user_id, response)

    fingerprint = request_fingerprint(
        preset_id=preset_id, request=request.model_dump(mode="json")
    )
    async with idempotent_run(idempotency, auth, fingerprint) as claim:
        if claim.existing_run_id:
            return await replayed_run(claim, auth)

        await assert_can_pay(auth)

        preset = await _preset_in_tenant(preset_id, auth)
        triggers.refuse_direct_run(preset)
        merged_inputs = {**preset.inputs, **request.inputs}
        merged_credentials = {**preset.credentials, **request.credentials_inputs}
        graph = await _graph_in_tenant(preset.graph_id, preset.graph_version, auth)
        assert_inputs_match(graph.input_schema, merged_inputs)

        # The run belongs where the preset does, as on the internal API.
        organization_id, team_id = (
            (preset.organization_id, preset.team_id)
            if preset.organization_id
            else (auth.organization_id, auth.team_id)
        )
        try:
            result = await execution_utils.add_graph_execution(
                graph_id=preset.graph_id,
                user_id=auth.user_id,
                inputs=merged_inputs,
                graph_version=preset.graph_version,
                graph_credentials_inputs=merged_credentials,
                preset_id=preset_id,
                expert_id=preset.expert_id,
                organization_id=organization_id,
                team_id=team_id,
            )
        except ExpertRunPausedError as e:
            # A ValueError, which the global handlers would answer with a 400.
            raise ConflictError(str(e)) from e
        await claim.record(result.id)
        return AgentGraphRun.from_internal(result)


async def _leaves_a_live_trigger(
    request: AgentPresetUpdateRequest, current: LibraryAgentPreset, user_id: str
) -> bool:
    """Whether the update turns the preset on, or re-registers the webhook of a
    trigger that stays on."""
    if request.is_active:
        return True
    if request.is_active is False or not current.is_active:
        return False
    if (
        request.inputs is None
        and request.trigger_config is None
        and request.credentials_inputs is None
    ):
        return False
    graph = await graph_db.get_graph(
        current.graph_id, current.graph_version, user_id=user_id
    )
    return bool(graph and graph.webhook_input_node)


async def _inputs_to_store(
    request: AgentPresetUpdateRequest, current: LibraryAgentPreset, user_id: str
) -> Optional[dict]:
    """The request's `inputs` and `trigger_config` in the shape a preset stores,
    each left out keeping its saved value, as do the hidden secret settings."""
    if request.inputs is None and request.trigger_config is None:
        return None
    saved_inputs, saved_config = split_stored_trigger_inputs(
        current.inputs, bool(current.webhook_id)
    )
    inputs = saved_inputs if request.inputs is None else request.inputs
    if saved_config is None:
        if request.trigger_config is not None:
            raise InvalidInputError(f"Preset #{current.id} is not a webhook trigger")
        return inputs
    config = (
        saved_config
        if request.trigger_config is None
        else {**_kept_secrets(saved_config), **request.trigger_config}
    )
    return {**inputs, await _trigger_config_key(current, user_id): config}


async def _trigger_config_key(current: LibraryAgentPreset, user_id: str) -> str:
    """Where the preset keeps its trigger config; a legacy flat one has no key
    yet, so it is its graph's trigger node's."""
    if key := stored_trigger_mask_key(current.inputs):
        return key
    graph = await graph_db.get_graph(
        current.graph_id, current.graph_version, user_id=user_id
    )
    if not (graph and graph.webhook_input_node):
        raise NotFoundError(f"Graph #{current.graph_id} has no webhook trigger")
    return node_input_mask_key(graph.webhook_input_node.id)


def _run_permission_missing() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Missing required permission(s): RUN_AGENT",
    )


async def _preset_in_tenant(preset_id: str, auth: TenantContext) -> LibraryAgentPreset:
    """The caller's preset, or 404 if the credentials cannot reach it."""
    organization_id, team_id, held = _pinned_preset_scope(auth)
    return in_tenant(
        await library_db.get_preset(
            user_id=auth.user_id,
            preset_id=preset_id,
            organization_id=organization_id,
            team_id=team_id,
            enforce_team_scope=held,
        ),
        auth,
        f"Preset #{preset_id}",
    )


def _pinned_preset_scope(
    auth: TenantContext,
) -> tuple[Optional[str], Optional[str], bool]:
    """`pinned_scope`, and whether a preset lookup holds the key to it: one
    pinned to a team finds presets in its team only."""
    organization_id, team_id = pinned_scope(auth)
    return organization_id, team_id, team_id is not None


async def _graph_in_tenant(
    graph_id: str, graph_version: int, auth: TenantContext
) -> graph_db.GraphModel:
    """404 for a graph the credentials can't see: a preset takes its graph's
    organization, so this keeps it from landing in another one."""
    graph = await graph_db.get_graph(
        graph_id=graph_id,
        version=graph_version,
        user_id=auth.user_id,
        organization_id=auth.organization_id,
        team_id=auth.team_id_restriction,
    )
    if not graph:
        raise NotFoundError(f"Graph #{graph_id} v{graph_version} not found")
    return graph


@functools.cache
def secret_trigger_inputs() -> frozenset[str]:
    """The inputs any webhook trigger block marks secret, which reads leave out."""
    return frozenset(
        name
        for block_cls in get_blocks().values()
        if (block := block_cls()).webhook_config
        for name, spec in block.input_schema.jsonschema().get("properties", {}).items()
        if isinstance(spec, dict) and spec.get("secret") is True
    )


def _kept_secrets(saved: dict) -> dict:
    return {name: saved[name] for name in secret_trigger_inputs() if name in saved}


async def _expert_for_graph(graph_id: str, auth: TenantContext) -> Optional[str]:
    """The hired expert *graph_id* runs as (`resolve_expert_for_graph`), found
    where the request acts, as the internal routes find it."""
    return await experts_db.resolve_expert_for_graph(
        auth.user_id,
        graph_id,
        organization_id=auth.organization_id,
        team_id=auth.team_id,
        enforce_scope=True,
    )

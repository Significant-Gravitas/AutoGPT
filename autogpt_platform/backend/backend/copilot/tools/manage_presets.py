"""Tools for listing, updating, and deleting library agent presets.

A preset is a saved run configuration for a library agent; a webhook trigger is a
preset with an attached webhook. These tools mirror the ``/presets`` routes and
work for any preset (triggered or not). Webhook re-registration + cleanup is
delegated to the shared helpers in ``library/triggers.py`` (RPC-exposed), so the
copilot worker reuses the exact route logic.
"""

import logging
from typing import Any

from prisma.enums import APIKeyPermission
from pydantic import BaseModel

from backend.api.features.library.model import (
    LibraryAgentPreset,
    stored_trigger_mask_key,
)
from backend.copilot.model import ChatSession
from backend.data.db_accessors import library_db, triggers_db
from backend.data.tenancy import ResourceAccess
from backend.util.exceptions import (
    MissingConfigError,
    NotFoundError,
    WebhookRegistrationError,
)

from .base import BaseTool
from .external_scope import graph_in_reach, graph_not_found
from .models import ErrorResponse, ResponseType, ToolResponseBase

logger = logging.getLogger(__name__)

_DEFAULT_PAGE_SIZE = 100
_MAX_PAGE_SIZE = 100


def _is_in_session_scope(preset: LibraryAgentPreset, session: ChatSession) -> bool:
    return (
        preset.expert_id == session.expert_id
        and preset.organization_id == session.organization_id
        and preset.team_id == session.team_id
    )


async def _get_scoped_preset(
    user_id: str, preset_id: str, session: ChatSession
) -> LibraryAgentPreset | None:
    try:
        preset = await library_db().get_preset(
            user_id=user_id,
            preset_id=preset_id,
            organization_id=session.organization_id,
            team_id=session.team_id,
            enforce_team_scope=True,
        )
    except NotFoundError:
        return None
    if preset is None or not _is_in_session_scope(preset, session):
        return None
    return preset


async def _list_scoped_presets(
    user_id: str,
    graph_id: str | None,
    session: ChatSession,
    page: int,
    page_size: int,
) -> tuple[list[LibraryAgentPreset], int]:
    response = await library_db().list_presets(
        user_id=user_id,
        page=page,
        page_size=page_size,
        graph_id=graph_id,
        expert_id=session.expert_id,
        filter_by_expert=True,
        organization_id=session.organization_id,
        team_id=session.team_id,
        enforce_team_scope=True,
    )
    scoped = [
        preset for preset in response.presets if _is_in_session_scope(preset, session)
    ]
    return scoped, response.pagination.total_items


class PresetSummary(BaseModel):
    """Summary of a single preset (saved run config / webhook trigger)."""

    id: str
    name: str
    description: str = ""
    graph_id: str
    graph_version: int
    is_active: bool
    # Webhook-trigger presets only.
    webhook_id: str | None = None
    # Ingress URL for manual-setup webhooks — give to the user verbatim.
    webhook_url: str | None = None
    provider: str | None = None


class PresetListResponse(ToolResponseBase):
    """Response listing the user's presets."""

    type: ResponseType = ResponseType.PRESET_LIST
    presets: list[PresetSummary]
    total_count: int
    page: int
    page_size: int


class PresetUpdatedResponse(ToolResponseBase):
    """Response confirming a preset was updated."""

    type: ResponseType = ResponseType.PRESET_UPDATED
    preset_id: str
    name: str
    is_active: bool
    webhook_url: str | None = None


class PresetDeletedResponse(ToolResponseBase):
    """Response confirming a preset was deleted."""

    type: ResponseType = ResponseType.PRESET_DELETED
    preset_id: str
    name: str


class ListPresetsTool(BaseTool):
    """List the user's presets (saved run configs + webhook triggers).

    Optionally filtered by library agent or graph. Use this to find a
    ``preset_id`` before update_preset / delete_preset.
    """

    @property
    def name(self) -> str:
        return "list_presets"

    @property
    def resource_access(self) -> ResourceAccess:
        return "view"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.READ_LIBRARY]

    @property
    def description(self) -> str:
        return (
            "List the user's presets (saved run configurations and webhook "
            "triggers). Optionally filter by library_agent_id or graph_id. Use "
            "before tool:update_preset / tool:delete_preset to find a preset_id."
        )

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "library_agent_id": {
                    "type": "string",
                    "description": "Filter by library agent.",
                },
                "graph_id": {
                    "type": "string",
                    "description": "Filter by graph.",
                },
                "page": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1,
                    "description": "Page number (1-based).",
                },
                "page_size": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": _MAX_PAGE_SIZE,
                    "default": _DEFAULT_PAGE_SIZE,
                    "description": "Presets per page (1-100).",
                },
            },
            "required": [],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id if session else None
        if not user_id:
            return ErrorResponse(
                message="Authentication required.",
                error="auth_required",
                session_id=session_id,
            )

        library_agent_id: str | None = kwargs.get("library_agent_id")
        graph_id: str | None = kwargs.get("graph_id")
        page = kwargs.get("page", 1)
        page_size = kwargs.get("page_size", _DEFAULT_PAGE_SIZE)
        if (
            isinstance(page, bool)
            or not isinstance(page, int)
            or page < 1
            or isinstance(page_size, bool)
            or not isinstance(page_size, int)
            or not 1 <= page_size <= _MAX_PAGE_SIZE
        ):
            return ErrorResponse(
                message="page must be at least 1 and page_size must be between 1 and 100.",
                error="invalid_pagination",
                session_id=session_id,
            )

        ldb = library_db()
        if library_agent_id:
            try:
                lib_agent = await ldb.get_library_agent(
                    id=library_agent_id,
                    user_id=user_id,
                    organization_id=session.organization_id,
                    team_id_restriction=session.team_id,
                )
                if (lib_agent.organization_id, lib_agent.team_id) != (
                    session.organization_id,
                    session.team_id,
                ):
                    raise NotFoundError("not found")
            except NotFoundError as e:
                return ErrorResponse(
                    message=f"Library workflow not found: {e}",
                    error="library_agent_not_found",
                    session_id=session_id,
                )
            graph_id = lib_agent.graph_id
        elif graph_id is not None and not await graph_in_reach(
            user_id, graph_id, session
        ):
            return graph_not_found(graph_id, "preset", session)

        page_presets, total_count = await _list_scoped_presets(
            user_id, graph_id, session, page, page_size
        )
        start = (page - 1) * page_size
        presets = [
            PresetSummary(
                id=p.id,
                name=p.name,
                description=p.description or "",
                graph_id=p.graph_id,
                graph_version=p.graph_version,
                is_active=p.is_active,
                webhook_id=p.webhook_id,
                webhook_url=p.webhook.url if p.webhook else None,
                provider=p.webhook.provider if p.webhook else None,
            )
            for p in page_presets
        ]

        if not presets:
            message = (
                "No presets found."
                if total_count == 0
                else f"No presets found on page {page}; {total_count} preset(s) match."
            )
        elif start > 0 or start + len(presets) < total_count:
            message = (
                f"Showing presets {start + 1}-{start + len(presets)} of {total_count}."
            )
        else:
            message = f"Found {total_count} preset(s)."
        return PresetListResponse(
            message=message,
            presets=presets,
            total_count=total_count,
            page=page,
            page_size=page_size,
            session_id=session_id,
        )


class UpdatePresetTool(BaseTool):
    """Update a preset: rename, pause/resume, or reconfigure its inputs."""

    @property
    def name(self) -> str:
        return "update_preset"

    @property
    def resource_access(self) -> ResourceAccess:
        return "create"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.WRITE_LIBRARY]

    def external_permissions(self, args: dict[str, Any]) -> list[APIKeyPermission]:
        # An active trigger starts runs, so turning one on, or giving one new
        # inputs or trigger config (re-registering its webhook), is a run. The
        # graph isn't known here, so either counts unless it turns the preset off.
        is_active = args.get("is_active")
        reconfigures = args.get("inputs") or args.get("trigger_config")
        if is_active is True or (reconfigures and is_active is not False):
            return [APIKeyPermission.RUN_AGENT]
        return []

    @property
    def description(self) -> str:
        return (
            "Update a preset by preset_id: rename, change description, pause or "
            "resume it (is_active=false/true), or change its inputs. 'inputs' are "
            "the agent's graph inputs; a webhook trigger's config is "
            "'trigger_config', and changing that re-registers the webhook. Find "
            "preset_id via tool:list_presets."
        )

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "preset_id": {
                    "type": "string",
                    "description": "ID of the preset to update.",
                    "entity": "preset",
                },
                "name": {"type": "string", "description": "New name."},
                "description": {
                    "type": "string",
                    "description": "New description.",
                },
                "is_active": {
                    "type": "boolean",
                    "description": "Set false to pause the trigger, true to resume.",
                    "title": "Active",
                },
                "inputs": {
                    "type": "object",
                    "description": (
                        "Graph inputs to change, merged over the current ones. "
                        "Not the trigger config."
                    ),
                    "additionalProperties": True,
                },
                "trigger_config": {
                    "type": "object",
                    "description": (
                        "Trigger config fields to change (e.g. repo, events), "
                        "merged over the current config."
                    ),
                    "additionalProperties": True,
                },
            },
            "required": ["preset_id"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id if session else None
        if not user_id:
            return ErrorResponse(
                message="Authentication required.",
                error="auth_required",
                session_id=session_id,
            )

        preset_id: str | None = kwargs.get("preset_id")
        if not preset_id:
            return ErrorResponse(
                message="preset_id is required.",
                error="missing_argument",
                session_id=session_id,
            )

        current = await _get_scoped_preset(user_id, preset_id, session)
        if current is None:
            return ErrorResponse(
                message=f"Preset '{preset_id}' not found.",
                error="preset_not_found",
                session_id=session_id,
            )

        merged_inputs = None
        credentials = None
        new_inputs = kwargs.get("inputs")
        new_trigger_config = kwargs.get("trigger_config")
        if new_inputs or new_trigger_config:
            # A triggered preset nests its trigger config under a per-node mask
            # key, beside the graph's own inputs. Merging graph inputs into that
            # mask pollutes the config and leaves the graph input unchanged.
            mask_key = stored_trigger_mask_key(current.inputs)
            if new_inputs and current.webhook_id and not mask_key:
                # Without a mask the backend reads every stored input as trigger
                # config, so a graph input saved now would land inside it.
                return ErrorResponse(
                    message=(
                        "This trigger was saved in an older format. Save its "
                        "trigger settings first, then set its inputs."
                    ),
                    error="preset_update_failed",
                    session_id=session_id,
                )
            if new_trigger_config and not (mask_key or current.webhook_id):
                return ErrorResponse(
                    message="This preset has no webhook trigger to configure.",
                    error="preset_update_failed",
                    session_id=session_id,
                )
            merged_inputs = {**current.inputs, **(new_inputs or {})}
            if mask_key:
                merged_inputs[mask_key] = {
                    **(current.inputs.get(mask_key) or {}),
                    **(new_trigger_config or {}),
                }
            elif new_trigger_config:
                # A flat preset the boot backfill has not converted: its inputs
                # are all trigger config, and update_triggered_preset nests them.
                merged_inputs.update(new_trigger_config)
            # Reuse the stored credentials so the webhook can be re-registered.
            credentials = current.credentials

        try:
            updated = await triggers_db().update_triggered_preset(
                user_id=user_id,
                preset_id=preset_id,
                inputs=merged_inputs,
                credentials=credentials,
                name=kwargs.get("name"),
                # Models often fill optional fields with "", so an empty
                # description here means "not given", never "clear it".
                description=kwargs.get("description") or None,
                is_active=kwargs.get("is_active"),
                organization_id=session.organization_id,
                team_id=session.team_id,
                enforce_team_scope=True,
            )
        except NotFoundError:
            return ErrorResponse(
                message=f"Preset '{preset_id}' not found.",
                error="preset_not_found",
                session_id=session_id,
            )
        except (MissingConfigError, ValueError, WebhookRegistrationError) as e:
            return ErrorResponse(
                message=str(e),
                error="preset_update_failed",
                session_id=session_id,
            )

        return PresetUpdatedResponse(
            message=f"Preset '{updated.name}' updated.",
            preset_id=updated.id,
            name=updated.name,
            is_active=updated.is_active,
            webhook_url=updated.webhook.url if updated.webhook else None,
            session_id=session_id,
        )


class DeletePresetTool(BaseTool):
    """Delete a preset, cleaning up its webhook if it's a trigger."""

    @property
    def name(self) -> str:
        return "delete_preset"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.WRITE_LIBRARY]

    @property
    def description(self) -> str:
        return (
            "Delete a preset by preset_id. If it's a webhook trigger, its webhook "
            "is deregistered and cleaned up. Find preset_id via tool:list_presets."
        )

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "delete"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "preset_id": {
                    "type": "string",
                    "description": "ID of the preset to delete.",
                    "entity": "preset",
                },
            },
            "required": ["preset_id"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id if session else None
        if not user_id:
            return ErrorResponse(
                message="Authentication required.",
                error="auth_required",
                session_id=session_id,
            )

        preset_id: str | None = kwargs.get("preset_id")
        if not preset_id:
            return ErrorResponse(
                message="preset_id is required.",
                error="missing_argument",
                session_id=session_id,
            )

        # Fetch first for the name + a clean not-found message.
        current = await _get_scoped_preset(user_id, preset_id, session)
        if current is None:
            return ErrorResponse(
                message=f"Preset '{preset_id}' not found.",
                error="preset_not_found",
                session_id=session_id,
            )

        await triggers_db().delete_preset_with_webhook_cleanup(
            user_id=user_id,
            preset_id=preset_id,
            organization_id=session.organization_id,
            team_id=session.team_id,
            enforce_team_scope=True,
        )

        return PresetDeletedResponse(
            message=f"Preset '{current.name}' deleted.",
            preset_id=preset_id,
            name=current.name,
            session_id=session_id,
        )

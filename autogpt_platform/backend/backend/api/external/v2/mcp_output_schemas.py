"""JSON Schema output definitions and structured-content parsing for MCP tools.

Every tool exposed on the external MCP server returns one of its typed
``ToolResponseBase`` subclasses as JSON on non-error calls (errors come back
with ``is_error=True`` and bypass output-schema validation). Each tool's
``outputSchema`` is derived directly from those Pydantic response models so the
advertised schema stays in sync with the wire payload:

* Root is always ``{"type": "object", ...}``, matching MCP 2025-11-25's
  ``OutputSchema`` requirement as well as 2026-07-28.
* Multi-variant tools merge their non-error response models into one object
  schema whose ``type`` field enumerates the possible response types and whose
  ``required`` list is the intersection of always-present fields.
* ``session_id`` is omitted (external responses never include it), ``ResponseType``
  is narrowed to each tool's actual ``const`` / ``enum`` values, and nullable
  fields are never listed as ``required`` (``exclude_none=True`` omits them).
* Pydantic's auto-generated titles, defaults, and internal docstrings are
  stripped so ``tools/list`` stays compact and never leaks internal wording.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from backend.copilot.tools.get_agent_building_guide import AgentBuildingGuideResponse
from backend.copilot.tools.list_agent_triggers import AgentTriggerListResponse
from backend.copilot.tools.manage_presets import (
    PresetDeletedResponse,
    PresetListResponse,
    PresetUpdatedResponse,
)
from backend.copilot.tools.manage_schedules import (
    ScheduleDeletedResponse,
    ScheduleListResponse,
    ScheduleToggledResponse,
)
from backend.copilot.tools.models import (
    AgentDetailsResponse,
    AgentOutputResponse,
    AgentPreviewResponse,
    AgentSavedResponse,
    AgentsFoundResponse,
    AgentsMovedToFolderResponse,
    DocPageResponse,
    DocSearchResultsResponse,
    ExecutionStartedResponse,
    FolderCreatedResponse,
    FolderDeletedResponse,
    FolderListResponse,
    FolderMovedResponse,
    FolderUpdatedResponse,
    InputValidationErrorResponse,
    NoResultsResponse,
    PlatformInfoResponse,
    ResponseType,
    ScheduleCreatedResponse,
    SetupRequirementsResponse,
    ToolResponseBase,
    ValidationResultResponse,
)
from backend.copilot.tools.setup_agent_webhook_trigger import (
    TriggerConfigRequiredResponse,
    TriggerSetupResponse,
)
from backend.copilot.tools.share_run import RunShareResponse
from backend.copilot.tools.workspace_files import (
    WorkspaceDeleteResponse,
    WorkspaceFileContentResponse,
    WorkspaceFileListResponse,
    WorkspaceFileMetadataResponse,
    WorkspaceWriteResponse,
)

# Non-error response models each exposed MCP tool can return. Every exposed tool
# must be listed here; ``mcp_output_schemas_test.py`` fails on missing or stale
# entries so new external tools cannot ship without an output schema.
MCP_TOOL_RESPONSE_MODELS: dict[str, tuple[type[ToolResponseBase], ...]] = {
    "find_agent": (AgentsFoundResponse, NoResultsResponse),
    "find_library_agent": (AgentsFoundResponse, NoResultsResponse),
    "list_folders": (FolderListResponse,),
    "create_folder": (FolderCreatedResponse,),
    "update_folder": (FolderUpdatedResponse,),
    "move_folder": (FolderMovedResponse,),
    "delete_folder": (FolderDeletedResponse,),
    "move_agents_to_folder": (AgentsMovedToFolderResponse,),
    "list_agent_triggers": (AgentTriggerListResponse,),
    "setup_agent_webhook_trigger": (
        TriggerSetupResponse,
        TriggerConfigRequiredResponse,
        SetupRequirementsResponse,
    ),
    "list_presets": (PresetListResponse,),
    "update_preset": (PresetUpdatedResponse,),
    "delete_preset": (PresetDeletedResponse,),
    "list_schedules": (ScheduleListResponse,),
    "delete_schedule": (ScheduleDeletedResponse,),
    "pause_schedule": (ScheduleToggledResponse,),
    "resume_schedule": (ScheduleToggledResponse,),
    "share_run": (RunShareResponse,),
    "unshare_run": (RunShareResponse,),
    "view_agent_output": (AgentOutputResponse, NoResultsResponse),
    "list_workspace_files": (WorkspaceFileListResponse,),
    "read_workspace_file": (
        WorkspaceFileContentResponse,
        WorkspaceFileMetadataResponse,
    ),
    "write_workspace_file": (WorkspaceWriteResponse,),
    "delete_workspace_file": (WorkspaceDeleteResponse,),
    "get_platform_info": (PlatformInfoResponse,),
    "search_docs": (DocSearchResultsResponse, NoResultsResponse),
    "get_doc_page": (DocPageResponse,),
    "get_agent_building_guide": (AgentBuildingGuideResponse,),
    "validate_agent_graph": (ValidationResultResponse,),
    "create_agent": (AgentSavedResponse, AgentPreviewResponse),
    "customize_agent": (AgentSavedResponse, AgentPreviewResponse),
    "edit_agent": (AgentSavedResponse, AgentPreviewResponse),
    "run_agent": (
        ExecutionStartedResponse,
        ScheduleCreatedResponse,
        AgentDetailsResponse,
        InputValidationErrorResponse,
    ),
}

_LOCAL_DEFS_PREFIX = "#/$defs/"
# Pydantic docstrings/titles/defaults and AutoGPT block-editor credential hints
# (from `CredentialsMetaInput.json_schema_extra`) are internal metadata, not
# output-schema structure for MCP clients.
_STRIPPED_SCHEMA_KEYS = frozenset(
    {
        "title",
        "description",
        "default",
        "credentials_provider",
        "credentials_types",
        "credentials_scopes",
        "discriminator",
    }
)


def output_schema(tool_name: str) -> dict[str, Any] | None:
    """Return a fresh copy of the JSON Schema for ``tool_name``'s output, or None."""
    cached = _cached_output_schema(tool_name)
    return copy.deepcopy(cached) if cached is not None else None


@lru_cache(maxsize=None)
def expected_response_types(tool_name: str) -> frozenset[str] | None:
    """Return the declared non-error ``type`` values for ``tool_name``, or None."""
    models = MCP_TOOL_RESPONSE_MODELS.get(tool_name)
    if not models:
        return None
    return frozenset(_response_type_value(model) for model in models)


@lru_cache(maxsize=None)
def _cached_output_schema(tool_name: str) -> dict[str, Any] | None:
    models = MCP_TOOL_RESPONSE_MODELS.get(tool_name)
    if not models:
        return None
    return build_output_schema(models)


def build_output_schema(models: Sequence[type[ToolResponseBase]]) -> dict[str, Any]:
    """Build a root-object JSON Schema covering all ``models``."""
    schemas = [_schema_for_model(model) for model in models]
    result = schemas[0] if len(schemas) == 1 else _merge_object_schemas(schemas)
    # Round-trip through JSON so Python-only containers (e.g. tuples) become
    # plain JSON types matching what goes on the wire.
    return json.loads(json.dumps(result))


def parse_structured_content(text: str) -> dict[str, Any] | None:
    """Parse a JSON object tool reply for MCP ``structuredContent``.

    Returns None when ``text`` is not a JSON object (MCP 2025-11-25 restricts
    ``structuredContent`` to JSON objects).
    """
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _response_type_value(model: type[ToolResponseBase]) -> str:
    default = model.model_fields["type"].default
    if isinstance(default, ResponseType):
        return default.value
    if isinstance(default, str):
        return default
    raise ValueError(f"{model.__name__} does not declare a default ResponseType")


def _schema_for_model(model: type[ToolResponseBase]) -> dict[str, Any]:
    raw = model.model_json_schema(mode="serialization")
    cleaned = _clean_schema(raw)
    assert isinstance(cleaned, dict)

    props = dict(cleaned.get("properties", {}))
    props.pop("session_id", None)
    props["type"] = {"type": "string", "const": _response_type_value(model)}

    required = [
        name
        for name in cleaned.get("required", [])
        if name != "session_id" and name in props and not _is_nullable(props[name])
    ]
    if "type" not in required:
        required.insert(0, "type")

    schema: dict[str, Any] = {
        "type": "object",
        "properties": props,
        "required": required,
    }
    if defs := _prune_unused_defs(schema, cleaned.get("$defs") or {}):
        schema["$defs"] = defs
    return schema


def _merge_object_schemas(schemas: Sequence[dict[str, Any]]) -> dict[str, Any]:
    all_defs: dict[str, dict[str, Any]] = {}
    for schema in schemas:
        for name, definition in (schema.get("$defs") or {}).items():
            if name in all_defs and all_defs[name] != definition:
                raise ValueError(f"Conflicting $defs entry {name!r} across variants")
            all_defs[name] = definition

    type_values: list[str] = []
    prop_variants: dict[str, list[dict[str, Any]]] = {}
    for schema in schemas:
        for prop_name, prop_schema in schema.get("properties", {}).items():
            if prop_name == "type":
                const = prop_schema.get("const")
                if isinstance(const, str) and const not in type_values:
                    type_values.append(const)
                continue
            prop_variants.setdefault(prop_name, []).append(prop_schema)

    type_schema: dict[str, Any] = (
        {"type": "string", "const": type_values[0]}
        if len(type_values) == 1
        else {"type": "string", "enum": type_values}
    )
    properties: dict[str, Any] = {"type": type_schema}
    for prop_name, variants in prop_variants.items():
        properties[prop_name] = _merge_property_schemas(variants)

    common_required = set(schemas[0].get("required", []))
    for schema in schemas[1:]:
        common_required &= set(schema.get("required", []))
    required = [
        name for name in schemas[0].get("required", []) if name in common_required
    ]
    if "type" not in required:
        required.insert(0, "type")

    merged: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": required,
    }
    if defs := _prune_unused_defs(merged, all_defs):
        merged["$defs"] = defs
    return merged


def _merge_property_schemas(variants: Sequence[dict[str, Any]]) -> dict[str, Any]:
    branches: list[dict[str, Any]] = []
    seen: set[str] = set()
    for variant in variants:
        candidates = (
            variant["anyOf"]
            if set(variant) == {"anyOf"} and isinstance(variant["anyOf"], list)
            else [variant]
        )
        for branch in candidates:
            key = json.dumps(branch, sort_keys=True)
            if key not in seen:
                seen.add(key)
                branches.append(branch)
    if len(branches) == 1:
        return branches[0]
    return {"anyOf": branches}


def _clean_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [_clean_schema(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key in _STRIPPED_SCHEMA_KEYS:
            continue
        if key == "properties" and isinstance(value, dict):
            cleaned[key] = {k: _clean_schema(v) for k, v in value.items()}
        elif key == "$defs" and isinstance(value, dict):
            cleaned[key] = {k: _clean_schema(v) for k, v in value.items()}
        elif key in ("items", "not") and isinstance(value, dict):
            cleaned[key] = _clean_schema(value)
        elif key == "additionalProperties" and isinstance(value, dict):
            cleaned[key] = _clean_schema(value)
        elif key in ("anyOf", "oneOf", "allOf", "prefixItems") and isinstance(
            value, list
        ):
            cleaned[key] = [_clean_schema(item) for item in value]
        else:
            cleaned[key] = value

    if isinstance(cleaned.get("required"), list) and isinstance(
        cleaned.get("properties"), dict
    ):
        props = cleaned["properties"]
        filtered = [
            name
            for name in cleaned["required"]
            if name in props and not _is_nullable(props[name])
        ]
        if filtered:
            cleaned["required"] = filtered
        else:
            cleaned.pop("required", None)

    return cleaned


def _is_nullable(prop_schema: Any) -> bool:
    if not isinstance(prop_schema, dict):
        return False
    prop_type = prop_schema.get("type")
    if prop_type == "null" or (isinstance(prop_type, list) and "null" in prop_type):
        return True
    for key in ("anyOf", "oneOf"):
        branches = prop_schema.get(key)
        if isinstance(branches, list) and any(
            isinstance(b, dict) and b.get("type") == "null" for b in branches
        ):
            return True
    return False


def _prune_unused_defs(
    root: dict[str, Any], defs: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    if not defs:
        return {}
    referenced: set[str] = set()
    pending = list(_collect_refs(root))
    while pending:
        ref = pending.pop()
        if ref in referenced or ref not in defs:
            continue
        referenced.add(ref)
        pending.extend(_collect_refs(defs[ref]))
    return {name: defs[name] for name in defs if name in referenced}


def _collect_refs(node: Any) -> set[str]:
    refs: set[str] = set()
    if isinstance(node, list):
        for item in node:
            refs.update(_collect_refs(item))
    elif isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith(_LOCAL_DEFS_PREFIX):
            refs.add(ref.removeprefix(_LOCAL_DEFS_PREFIX))
        for key, value in node.items():
            if key != "$defs":
                refs.update(_collect_refs(value))
    return refs

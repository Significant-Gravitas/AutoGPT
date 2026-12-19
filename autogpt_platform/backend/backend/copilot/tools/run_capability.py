"""Run one capability by id: a block, a platform tool, an MCP server or a
skill.

Dispatches to the existing implementations (``RunBlockTool``,
``RunMCPToolTool``, ``ReadSkillTool``, the tool's own ``_execute``) so
credential resolution, pickers, human review, spend approval, dry-run and
error hints all keep working; this module only adds the id resolution and
the per-kind gates.
"""

import json
import logging
from typing import Any
from urllib.parse import urlsplit

from backend.blocks import get_block
from backend.blocks._platform_credentials import is_platform_credential
from backend.blocks.model_catalog.blocks import (
    FAL_QUOTE_NOTICE,
    FalModelCatalogBlock,
    ModelCatalogBase,
)
from backend.blocks.model_catalog.jobs import AlreadySubmitted, Jobs
from backend.copilot.capabilities.block_meta import get_block_provider
from backend.copilot.capabilities.mcp_review import (
    MCPReviewPayload,
    needs_review,
    open_mcp_review,
)
from backend.copilot.capabilities.models import SKILL_TOOL, CapabilityEntry
from backend.copilot.capabilities.registry import configured_tool, get_registry
from backend.copilot.capabilities.resolve import resolve_entry
from backend.copilot.capabilities.sources import skill_name
from backend.copilot.capabilities.sources.mcp_catalog import setup_hint
from backend.copilot.context import get_current_permissions, get_workspace_manager
from backend.copilot.gate import METERED, gate_active
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.subject import NO_OP, Subject, block_subject, mcp_subject
from backend.copilot.model import ChatSession
from backend.copilot.permissions import BLOCK_GATE, MCP_GATE
from backend.copilot.sdk.file_ref import (
    FILE_REF_PREFIX,
    FileRefExpansionError,
    expand_file_refs_in_args,
)
from backend.copilot.tool_display import emit_tool_display_name
from backend.copilot.tree import MICRODOLLARS_PER_CREDIT
from backend.data.activity_event import ActivityEventDraft
from backend.data.execution import ExecutionContext
from backend.util.file import parse_workspace_uri

from .ayrshare_managed import connect_for_block as ayrshare_connect_for_block
from .ayrshare_managed import is_ayrshare
from .base import ARGS_BOUND, GATE_APPROVED, GATE_DECIDED, BaseTool, GateInputError
from .capability_gates import gate_denied, gate_denied_error
from .describe_capability import (
    MCP_RUN_PARAMETERS,
    UNKNOWN_ID_HINT,
    describe_expert,
    describe_skill,
)
from .helpers import (
    missing_picker_fields,
    prepare_block_for_execution,
    required_input_keys,
    resolve_block_credentials,
)
from .models import (
    CapabilityDetailsResponse,
    ErrorResponse,
    ReviewRequiredResponse,
    SetupRequirementsResponse,
    ToolResponseBase,
)
from .review_card import review_card_location
from .run_block import RunBlockTool
from .run_mcp_tool import RunMCPToolTool
from .session_registry import resolve_session_entry
from .skills import ReadSkillTool

logger = logging.getLogger(__name__)


class RunCapabilityTool(BaseTool):
    digest_large_output = True
    has_gate_subject = True

    @property
    def name(self) -> str:
        return "run_capability"

    @property
    def description(self) -> str:
        return (
            "Run a capability by id with its input (blocks: the block's inputs; "
            "MCP servers: {tool, arguments}; platform tools: their parameters; "
            "skills: {}). "
            "Never guess ids: take them from find_capability. An unconnected "
            "capability returns a sign-in card: show it and stop. review_required "
            "means wait for approval, then resume_capability(review_id). "
            "validate_only=true inspects without running."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "Capability id from find_capability, or an MCP server URL.",
                    "entity": None,
                },
                "input": {
                    "type": "object",
                    "description": "Input for the capability; {} to see what it needs.",
                },
                "validate_only": {
                    "type": "boolean",
                    "description": "Describe what the call would need without running it.",
                    "default": False,
                },
            },
            "required": ["id", "input"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def gate_subject(
        self, user_id: str, session: ChatSession, args: dict[str, Any]
    ) -> Subject | None:
        """The block or MCP tool this call runs, or NO_OP where nothing would run."""
        capability_id = str(args.get("id") or "")
        payload = args.get("input")
        if args.get("validate_only") or session.dry_run:
            return NO_OP
        if skill_name(capability_id) is not None or not isinstance(payload or {}, dict):
            return NO_OP
        entry = await resolve_session_entry(user_id, session, capability_id)
        if entry is None and capability_id.strip().lower().startswith("https://"):
            return _mcp_subject(capability_id.strip(), payload or {})
        if entry is None:
            return NO_OP
        if entry.kind == "mcp_server":
            return _mcp_subject(entry.implementations[0].ref, payload or {})
        if entry.kind != "block" or (payload or {}).get("connect", False):
            return NO_OP
        block_id = next(
            (impl.ref for impl in entry.implementations if impl.kind == "block"), ""
        )
        block = get_block(block_id)
        if block is None:
            return NO_OP
        required = required_input_keys(block)
        if not required <= set(payload or {}):
            return NO_OP  # a schema lookup: run_block answers with the schema
        if missing_picker_fields(
            block.input_schema.jsonschema(), required, payload or {}
        ):
            # The card asks for the pick first and nothing runs; the call
            # that carries the pick is the one to approve.
            return NO_OP
        # Priced once, below, with the credentials the run bills with.
        subject = block_subject(block, payload or {}, priced=False)
        if subject.effect not in METERED:
            return subject
        # Most cost tables filter on the credentials, which the run injects.
        matched, _ = await resolve_block_credentials(
            user_id, block, dict(payload or {}), session.expert_id, session.session_id
        )
        if (
            isinstance(block, ModelCatalogBase)
            and payload
            and payload.get("action") in ("prepare", "run")
        ):
            credential = matched.get("credentials")
            if credential is None:
                return subject  # The tool asks for the missing credential before it can run.
            if payload["action"] == "prepare":
                if block.provider == "fal" and is_platform_credential(credential.id):
                    return subject.model_copy(
                        update={"effect": Effect.EXTERNAL, "reason": FAL_QUOTE_NOTICE}
                    )
                return subject
            context = ExecutionContext(
                user_id=user_id,
                organization_id=session.organization_id,
                team_id=session.team_id,
                session_id=session.session_id,
                expert_id=session.expert_id,
            )
            try:
                quote = await Jobs.quote_price(
                    context, credential.id, block.provider, payload.get("request_id")
                )
            except AlreadySubmitted as exc:
                raise GateInputError(str(exc)) from exc
            except ValueError as exc:
                raise GateInputError(
                    "This quote is invalid or expired. Use prepare again in this chat with the same connection before running the model."
                ) from exc
            return subject.model_copy(
                update={"estimate": quote * MICRODOLLARS_PER_CREDIT}
            )
        creds = {field: meta.model_dump() for field, meta in matched.items()}
        # The run bills with the resolved credentials, whatever the model passed.
        return block_subject(block, {**(payload or {}), **creds})

    async def bind_args(
        self, user_id: str | None, session: ChatSession, args: dict[str, Any]
    ) -> dict[str, Any]:
        """A block's file references resolved with its own schema, as
        ``run_block`` would, so the card previews and the approval binds the
        content that runs rather than the reference to it."""
        payload = args.get("input")
        if not user_id or not isinstance(payload, dict) or not payload:
            return args
        raw = json.dumps(payload, default=str)
        has_paths = payload.get("action") == "prepare" and "workspace:///" in raw
        if FILE_REF_PREFIX not in raw and not has_paths:
            return args  # nothing to resolve, and no lookup spent finding out
        entry = await resolve_session_entry(user_id, session, str(args.get("id") or ""))
        if entry is None or entry.kind != "block":
            return args
        block = get_block(
            next((i.ref for i in entry.implementations if i.kind == "block"), "")
        )
        if block is None or (
            FILE_REF_PREFIX not in raw and not isinstance(block, FalModelCatalogBlock)
        ):
            return args
        try:
            resolved = await expand_file_refs_in_args(
                payload, user_id, session, input_schema=block.input_schema.jsonschema()
            )
        except FileRefExpansionError:
            # run_block resolves again and tells the model which reference
            # failed; nothing runs either way.
            return args
        if (
            isinstance(block, FalModelCatalogBlock)
            and resolved.get("action") == "prepare"
            and not args.get("validate_only")
            and not session.dry_run
            and "workspace:///" in json.dumps(resolved.get("inputs"), default=str)
        ):
            manager = await get_workspace_manager(user_id, session.session_id)

            async def pin(value: Any) -> Any:
                if isinstance(value, dict):
                    return {k: await pin(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [await pin(v) for v in value]
                if isinstance(value, str) and value.startswith("workspace:///"):
                    # Overwrite retires the old ID. A held call can only read
                    # this version, even if the path has since been reused.
                    try:
                        file = await manager.get_file_info_by_path(
                            parse_workspace_uri(value).file_ref
                        )
                    except (PermissionError, ValueError):
                        return value  # Pricing refuses any path left unbound.
                    if file:
                        return f"workspace://{file.id}"
                return value

            resolved = {**resolved, "inputs": await pin(resolved["inputs"])}
        return {**args, "input": resolved}

    def activity_event(
        self, session: ChatSession, result: ToolResponseBase, **kwargs
    ) -> ActivityEventDraft | None:
        entry = resolve_entry(get_registry(), str(kwargs.get("id", "")))
        if entry is None:
            return None
        if entry.kind == "block":
            return RunBlockTool().activity_event(session, result)
        if entry.kind == "tool":
            tool = configured_tool(entry.implementations[0].ref)
            payload = kwargs.get("input") or {}
            return tool.activity_event(session, result, **payload) if tool else None
        return None

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        id: str = "",
        input: dict[str, Any] | None = None,
        validate_only: bool = False,
        **kwargs,
    ) -> ToolResponseBase:
        # The gate's markers are not the model's to set, and nothing a block
        # runs here asks again after the gate, so they are dropped.
        kwargs.pop(GATE_APPROVED, None)
        kwargs.pop(GATE_DECIDED, None)
        bound = bool(kwargs.pop(ARGS_BOUND, False))
        session_id = session.session_id
        if not user_id:
            return ErrorResponse(
                message="Authentication required", session_id=session_id
            ).from_outside()
        if input is not None and not isinstance(input, dict):
            return ErrorResponse(
                message="input must be an object", session_id=session_id
            ).from_outside()
        payload: dict[str, Any] = dict(input or {})
        entry = await resolve_session_entry(user_id, session, id)
        if entry is None and id.strip().lower().startswith("https://"):
            # Open world: a server URL the catalog does not know.  The MCP
            # path validates the host; writes pause for review.
            return await _run_mcp(
                None, id.strip(), user_id, session, payload, validate_only
            )
        if entry is None and id.strip().lower().startswith("http://"):
            # Saying "unknown capability" here sent the model looking for a
            # typo in an id that was simply the wrong scheme.
            return ErrorResponse(
                message=(
                    "MCP servers must be reached over https. Retry with the "
                    "https:// form of that URL, or ask the user for the "
                    "server's secure endpoint."
                ),
                session_id=session_id,
            ).from_outside()
        if entry is None:
            return ErrorResponse(
                message=UNKNOWN_ID_HINT, session_id=session_id
            ).from_outside()
        if entry.kind == "block":
            return await _run_block(
                entry,
                user_id,
                session,
                payload,
                validate_only,
                bound,
            )
        if entry.kind == "tool":
            return await _describe_tool(entry, session)
        if entry.kind == "skill":
            return await _run_skill(entry, user_id, session, validate_only)
        if entry.kind == "expert":
            # The engines run an expert id as the hire or delegate call it is
            # (``capabilities/dispatch.py``), so this answers validate_only.
            return describe_expert(entry, session_id)
        if entry.kind == "mcp_server":
            server_url = entry.implementations[0].ref
            if not server_url:
                return ErrorResponse(
                    message=setup_hint(entry.schema_ref or entry.id),
                    session_id=session_id,
                ).from_outside()
            return await _run_mcp(
                entry, server_url, user_id, session, payload, validate_only
            )
        return ErrorResponse(
            message=f"Capabilities of kind '{entry.kind}' cannot run yet.",
            session_id=session_id,
        ).from_outside()


async def _run_block(
    entry: CapabilityEntry,
    user_id: str,
    session: ChatSession,
    payload: dict[str, Any],
    validate_only: bool,
    refs_resolved: bool = False,
) -> ToolResponseBase:
    if gate_denied(BLOCK_GATE):
        return gate_denied_error("blocks", session.session_id, describing=validate_only)
    block_id = next(
        (impl.ref for impl in entry.implementations if impl.kind == "block"), ""
    )
    if payload.pop("connect", False):
        permissions = get_current_permissions()
        if permissions is not None and not permissions.is_block_allowed(
            block_id, entry.name
        ):
            return ErrorResponse(
                message=(
                    f"Block '{entry.name}' ({block_id}) is not permitted by the "
                    "current execution permissions. Use find_capability to discover "
                    "blocks that are allowed."
                ),
                session_id=session.session_id,
            )
        block = get_block(block_id)
        # Connecting creates the user's real Ayrshare profile; neither mode may.
        managed = block is not None and is_ayrshare(get_block_provider(block))
        if managed and (validate_only or session.dry_run):
            return CapabilityDetailsResponse(
                message=(
                    f"Connecting {entry.name} creates the user's Ayrshare profile, "
                    "so validate_only and dry runs skip it. Nothing was created."
                ),
                capability=entry.listing(),
                parameters={},
                session_id=session.session_id,
            )
        prep = await prepare_block_for_execution(
            block_id=block_id,
            input_data=payload,
            user_id=user_id,
            session=session,
            session_id=session.session_id,
            dry_run=False,
            validate_only=False,
        )
        picker_only = (
            isinstance(prep, SetupRequirementsResponse)
            and prep.setup_info.user_readiness.has_all_credentials
        )
        if isinstance(prep, ToolResponseBase) and not picker_only:
            return prep
        # Holding the managed Ayrshare credential says nothing about which
        # networks are linked, so connecting shows the connect card.
        if managed and block is not None:
            return await ayrshare_connect_for_block(
                user_id, block, block_id, session.session_id, session.expert_id
            )
        return CapabilityDetailsResponse(
            message=(
                f"The user is already connected for {entry.name}. "
                "Nothing was run. Call again without connect to act."
            ),
            capability=entry.listing(),
            parameters={},
            session_id=session.session_id,
        )
    return await RunBlockTool()._execute(
        user_id,
        session,
        block_id=block_id,
        input_data=payload,
        validate_only=validate_only,
        refs_resolved=refs_resolved,
    )


def _mcp_subject(server_url: str, payload: dict[str, Any]) -> Subject:
    """Listing a server's tools runs none of them, and a catalogued server
    that needs its URL answers with setup help."""
    tool = str(payload.get("tool") or "").strip()
    if not tool or not server_url:
        return NO_OP
    return mcp_subject(server_url, tool)


async def _describe_tool(
    entry: CapabilityEntry, session: ChatSession
) -> ToolResponseBase:
    """What a platform tool needs, without running it.

    Running one never reaches here: the engines resolve the dispatch into a
    call to the tool itself (``capabilities/dispatch.py``) and run it through
    the one tool path, so its gate, announce, history row and events name it.
    """
    name = entry.implementations[0].ref
    tool = configured_tool(name)
    if tool is None:
        return ErrorResponse(
            message=UNKNOWN_ID_HINT, session_id=session.session_id
        ).from_outside()
    if gate_denied(name):
        return gate_denied_error(name, session.session_id, describing=True)
    return CapabilityDetailsResponse(
        message=f"{tool.description} Call again without validate_only to run.",
        capability=entry.listing(),
        parameters=tool.model_parameters,
        session_id=session.session_id,
    ).from_outside()


async def _run_skill(
    entry: CapabilityEntry, user_id: str, session: ChatSession, validate_only: bool
) -> ToolResponseBase:
    """Load a skill: running one is reading it.

    The engines resolve the dispatch into the ``read_skill`` call it is
    (``capabilities/dispatch.py``) and run that through the one tool path,
    so this answers ``validate_only`` and any engine that did not.
    """
    if gate_denied(SKILL_TOOL):
        return gate_denied_error(
            SKILL_TOOL, session.session_id, describing=validate_only
        )
    if validate_only:
        return describe_skill(entry, session.session_id)
    return await ReadSkillTool()._execute(
        user_id, session, name=entry.implementations[0].ref
    )


async def _run_mcp(
    entry: CapabilityEntry | None,
    server_url: str,
    user_id: str,
    session: ChatSession,
    payload: dict[str, Any],
    validate_only: bool,
) -> ToolResponseBase:
    if gate_denied(MCP_GATE):
        return gate_denied_error(
            "MCP servers", session.session_id, describing=validate_only
        )
    tool_name = str(payload.get("tool") or "").strip()
    arguments = payload.get("arguments")
    if arguments is not None and not isinstance(arguments, dict):
        return ErrorResponse(
            message="input.arguments must be an object", session_id=session.session_id
        ).from_outside()
    connect = bool(payload.get("connect", False))
    if validate_only:
        return CapabilityDetailsResponse(
            message=(
                "MCP server input shape. Call without validate_only and without a "
                "tool to list the server's tools."
            ),
            capability=(
                entry.listing() if entry else {"id": server_url, "kind": "mcp_server"}
            ),
            parameters=MCP_RUN_PARAMETERS,
            session_id=session.session_id,
        ).from_outside()
    host = urlsplit(server_url).hostname or server_url
    # Session-bound catalog options do not inherit trust from their preset.
    catalog_server = (
        entry is not None and resolve_entry(get_registry(), server_url) is not None
    )
    # With the gate on it has already decided this call on the server's
    # effect map; the verb heuristic is the flag-off path only.
    if (
        tool_name
        and not session.dry_run
        and needs_review(
            tool_name, catalog_server=catalog_server, server_url=server_url
        )
        and not await gate_active(user_id, session)
    ):
        review = MCPReviewPayload(
            server_url=server_url, tool=tool_name, arguments=dict(arguments or {})
        )
        review_id = await open_mcp_review(
            user_id=user_id,
            session_id=session.session_id,
            host=host,
            payload=review,
            organization_id=session.organization_id,
            team_id=session.team_id,
        )
        return ReviewRequiredResponse(
            message=(
                f"'{tool_name}' on {host} looks like a write and needs the user's "
                "approval. Tell the user; "
                f"after they approve, call resume_capability(review_id='{review_id}'). "
                f"{review_card_location(session.metadata)}"
            ),
            session_id=session.session_id,
            block_id=entry.id if entry else server_url,
            block_name=f"{host}/{tool_name}",
            review_id=review_id,
            input_data=review.model_dump(),
        ).from_outside()
    if tool_name:
        emit_tool_display_name(f"{host}: {tool_name}")
    return await RunMCPToolTool()._execute(
        user_id,
        session,
        server_url=server_url,
        tool_name=tool_name,
        tool_arguments=dict(arguments or {}),
        surface_connect_card=connect,
    )

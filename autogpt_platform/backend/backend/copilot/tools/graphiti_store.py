"""Tool for storing memories in the Graphiti temporal knowledge graph."""

import asyncio
import logging
from typing import Any

from backend.copilot.graphiti.client import derive_org_group_id, derive_team_group_id
from backend.copilot.graphiti.health import (
    probe_embedder,
    probe_llm,
    user_save_problem,
    user_setup_problem,
)
from backend.copilot.graphiti.ingest import (
    MAX_EPISODE_BODY_BYTES,
    enqueue_episode,
    resolve_user_name,
)
from backend.copilot.graphiti.memory_model import (
    MemoryEnvelope,
    MemoryKind,
    MemoryStatus,
    ProcedureMemory,
    ProcedureStep,
    RuleMemory,
    SourceKind,
)
from backend.copilot.graphiti.multiplayer import MULTIPLAYER_MEMORY_OFF
from backend.copilot.graphiti.rollout import (
    SHARED_MEMORY_DISABLED,
    shared_memory_enabled,
)
from backend.copilot.graphiti.scope_resolution import resolve_memory_scope
from backend.copilot.graphiti.tiers import (
    TierError,
    can_write_org_memory,
    hold_buffer_enabled,
    is_org_admin,
    resolve_store_team,
)
from backend.copilot.model import ChatSession
from backend.data.tenancy import ResourceAccess
from backend.util.background import spawn_background_task

from .base import BaseTool
from .models import ErrorResponse, MemoryStoreResponse, ToolResponseBase

logger = logging.getLogger(__name__)

# How long a save waits to learn that a memory key is refused. A refusal comes
# back in well under this; a provider this slow is not what the check is for.
_KEY_CHECK_WAIT_SECONDS = 2.0


class MemoryStoreTool(BaseTool):
    """Store a fact in the current assistant's temporal knowledge graph."""

    @property
    def name(self) -> str:
        return "memory_store"

    @property
    def description(self) -> str:
        return (
            "Store a memory or fact about the user for this assistant to recall "
            "in future sessions. "
            "Use when the user shares preferences, business context, decisions, "
            "relationships, or other important information worth remembering "
            "across sessions. Supports optional metadata for scoping and classification."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Brief descriptive name for this memory (e.g. 'user_prefers_python')",
                },
                "content": {
                    "type": "string",
                    "description": "The information to remember. Be concise but complete.",
                },
                "tier": {
                    "type": "string",
                    "enum": ["personal", "team", "org"],
                    "description": (
                        "Where to store: 'personal' (default, private), 'team' "
                        "(shared with a team), or 'org' (org-wide). Non-admin "
                        "team/org stores may be held for admin review."
                    ),
                    "default": "personal",
                },
                "team_id": {
                    "type": "string",
                    "description": (
                        "Team id for tier='team' when you're in more than one "
                        "team; defaults to the session's team."
                    ),
                },
                "source_description": {
                    "type": "string",
                    "description": "Context about where this info came from",
                    "default": "Conversation memory",
                },
                "source_kind": {
                    "type": "string",
                    "enum": [e.value for e in SourceKind],
                    "description": "Who asserted this: user_asserted (default), assistant_derived, or tool_observed",
                    "default": "user_asserted",
                },
                "scope": {
                    "type": "string",
                    "description": "Namespace for this memory: 'real:global' (default), 'project:<name>', 'book:<title>'",
                    "default": "real:global",
                },
                "memory_kind": {
                    "type": "string",
                    "enum": [e.value for e in MemoryKind],
                    "description": "Type of memory: fact (default), preference, rule, finding, plan, event, procedure",
                    "default": "fact",
                },
                "rule": {
                    "type": "object",
                    "description": (
                        "Structured rule data — use when memory_kind=rule to preserve "
                        "exact operational instructions. Example: "
                        '{"instruction": "CC Sarah on client communications", '
                        '"actor": "Sarah", "trigger": "client-related communications"}'
                    ),
                    "properties": {
                        "instruction": {
                            "type": "string",
                            "description": "The actionable instruction",
                        },
                        "actor": {
                            "type": "string",
                            "description": "Who performs or is subject to the rule",
                        },
                        "trigger": {
                            "type": "string",
                            "description": "When the rule applies",
                        },
                        "negation": {
                            "type": "string",
                            "description": "What NOT to do, if applicable",
                        },
                    },
                    "required": ["instruction"],
                },
                "procedure": {
                    "type": "object",
                    "description": (
                        "Structured procedure data — use when memory_kind=procedure "
                        "for multi-step workflows with ordering, tools, and conditions."
                    ),
                    "properties": {
                        "description": {
                            "type": "string",
                            "description": "What this procedure accomplishes",
                        },
                        "steps": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "order": {
                                        "type": "integer",
                                        "description": "Step number",
                                    },
                                    "action": {
                                        "type": "string",
                                        "description": "What to do",
                                    },
                                    "tool": {
                                        "type": "string",
                                        "description": "Tool or service to use",
                                    },
                                    "condition": {
                                        "type": "string",
                                        "description": "When this step applies",
                                    },
                                    "negation": {
                                        "type": "string",
                                        "description": "What NOT to do",
                                    },
                                },
                                "required": ["order", "action"],
                            },
                        },
                    },
                    "required": ["description", "steps"],
                },
            },
            "required": ["name", "content"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "create"

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        *,
        name: str = "",
        content: str = "",
        source_description: str = "Conversation memory",
        source_kind: str = "user_asserted",
        scope: str = "real:global",
        memory_kind: str = "fact",
        tier: str = "personal",
        team_id: str = "",
        rule: dict | None = None,
        procedure: dict | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        if not user_id:
            return ErrorResponse(
                message="Authentication required to store memories.",
                session_id=session.session_id,
            )
        if not session.has_private_memory:
            return ErrorResponse(
                message=MULTIPLAYER_MEMORY_OFF,
                session_id=session.session_id,
            )

        if not name or not content:
            return ErrorResponse(
                message="Both 'name' and 'content' are required.",
                session_id=session.session_id,
            )

        try:
            memory_scope = await resolve_memory_scope(
                user_id, session.expert_id, session.organization_id
            )
        except ValueError:
            return ErrorResponse(
                message="Invalid user ID for memory operations.",
                session_id=session.session_id,
            )

        rule_model = None
        if rule and memory_kind == "rule":
            try:
                rule_model = RuleMemory(**rule)
            except Exception:
                logger.warning("Invalid rule data, storing as plain fact")
                memory_kind = "fact"

        procedure_model = None
        if procedure and memory_kind == "procedure":
            try:
                steps = [ProcedureStep(**s) for s in procedure.get("steps", [])]
                procedure_model = ProcedureMemory(
                    description=procedure.get("description", content),
                    steps=steps,
                )
            except Exception:
                logger.warning("Invalid procedure data, storing as plain fact")
                memory_kind = "fact"

        try:
            resolved_source = SourceKind(source_kind)
        except ValueError:
            resolved_source = SourceKind.user_asserted
        try:
            resolved_kind = MemoryKind(memory_kind)
        except ValueError:
            resolved_kind = MemoryKind.fact

        # Richer provenance grain so the ratification loop can find the
        # originating message, not just the originating session
        # (audit §6.12 / §6.15 #6).  The latest message in the session
        # is the user turn that triggered the tool call.
        latest_seq: int | None = None
        if session.messages:
            latest_seq = session.messages[-1].sequence
        if latest_seq is not None:
            provenance = f"session:{session.session_id}#msg:{latest_seq}"
        else:
            provenance = f"session:{session.session_id}"

        # --- Tier routing + write governance ---
        # Personal (default): private group, always active — unchanged path.
        # Shared tiers (team/org): governed by membership role + the org's
        # hold-buffer setting. Non-admin writes land 'tentative' (a review
        # buffer) when the buffer is on; admins — and everyone when the
        # buffer is off — land 'active'. The governed status is stamped onto
        # the edge (edge_metadata) so admin review can query it natively.
        resolved_tier = tier if tier in ("personal", "team", "org") else "personal"
        if resolved_tier != "personal" and not await shared_memory_enabled(user_id):
            return ErrorResponse(
                message=SHARED_MEMORY_DISABLED, session_id=session.session_id
            )
        memory_status = MemoryStatus.active
        target_group_id: str | None = None  # None → personal path in enqueue
        resource_org_id: str | None = None
        resource_team_id: str | None = None

        if resolved_tier == "org":
            org_id = session.organization_id
            if not org_id:
                return ErrorResponse(
                    message=(
                        "Storing to organization memory requires a session "
                        "attached to an organization."
                    ),
                    session_id=session.session_id,
                )
            # Re-verify ACTIVE org membership: session.organization_id is only
            # checked at session creation, so a revoked/stale membership must
            # not reach the org write path (mirrors the team tier below).
            if not await can_write_org_memory(user_id, org_id):
                return ErrorResponse(
                    message=(
                        "You do not have resource access to this organization, so "
                        "you cannot store to its organization memory."
                    ),
                    session_id=session.session_id,
                )
            admin = await is_org_admin(user_id, org_id)
            held = (not admin) and await hold_buffer_enabled(org_id)
            memory_status = MemoryStatus.tentative if held else MemoryStatus.active
            target_group_id = derive_org_group_id(org_id)
            resource_org_id = org_id

        elif resolved_tier == "team":
            org_id = session.organization_id
            if not org_id:
                return ErrorResponse(
                    message=(
                        "Storing to team memory requires a session attached to "
                        "an organization."
                    ),
                    session_id=session.session_id,
                )
            try:
                membership = await resolve_store_team(
                    user_id, org_id, session.team_id, team_id or None
                )
            except TierError as exc:
                return ErrorResponse(message=exc.message, session_id=session.session_id)
            admin = membership.is_admin
            held = (not admin) and await hold_buffer_enabled(org_id)
            memory_status = MemoryStatus.tentative if held else MemoryStatus.active
            target_group_id = derive_team_group_id(membership.team_id)
            resource_org_id = org_id
            resource_team_id = membership.team_id

        envelope = MemoryEnvelope(
            user=await resolve_user_name(user_id),
            content=content,
            source_kind=resolved_source,
            scope=scope,
            memory_kind=resolved_kind,
            status=memory_status,
            provenance=provenance,
            rule=rule_model,
            procedure=procedure_model,
        )

        edge_metadata = {
            "status": memory_status.value,
            "source_kind": resolved_source.value,
            "scope": scope,
            "confidence": None,
            "provenance": provenance,
        }

        episode_body = envelope.model_dump_json()

        # ``enqueue_episode`` returns False for BOTH the oversized-body
        # rejection (permanent) and a full queue (transient). Pre-check
        # the size here so the LLM gets an actionable, non-retryable
        # message instead of the retryable queue-full one — retrying an
        # oversized store_memory call can never succeed.
        if len(episode_body.encode("utf-8")) > MAX_EPISODE_BODY_BYTES:
            return ErrorResponse(
                message=(
                    "Memory content is too large to store. Do not retry with "
                    "the same content — split it into smaller, more focused "
                    "memories and store each one separately."
                ),
                session_id=session.session_id,
            )

        # Without a key every queued memory fails later in the background
        # worker and is lost. Say so now, while the chat can tell the user.
        problem = user_setup_problem()
        if problem is not None:
            return ErrorResponse(message=problem, session_id=session.session_id)
        # A key that is set but refused would fail the same way later.
        problem = await _provider_refusal()
        if problem is not None:
            return ErrorResponse(message=problem, session_id=session.session_id)

        queued = await enqueue_episode(
            memory_scope,
            session.session_id,
            name=name,
            episode_body=episode_body,
            source_description=source_description,
            is_json=True,
            group_id=target_group_id,
            edge_metadata=edge_metadata,
            organization_id=resource_org_id,
            team_id=resource_team_id,
        )

        if not queued:
            return ErrorResponse(
                message="Memory queue is full — please try again shortly.",
                session_id=session.session_id,
            )

        if memory_status == MemoryStatus.tentative:
            message = (
                f"Memory '{name}' submitted to {resolved_tier} memory and is "
                f"pending admin review before it becomes active."
            )
        elif resolved_tier == "personal":
            message = f"Memory '{name}' queued for storage."
        else:
            message = f"Memory '{name}' queued for storage in {resolved_tier} memory."

        return MemoryStoreResponse(
            message=message,
            session_id=session.session_id,
            memory_name=name,
        )


async def _provider_refusal() -> str | None:
    """The chat line when a provider refuses one of the two keys memory needs
    in a way that would lose the memory, or None.

    Both are asked at once, and a save waits only ``_KEY_CHECK_WAIT_SECONDS``
    for them. A slower check finishes on its own; its answer is cached for a
    minute, so the next save has it. A check that fails says nothing about the
    key, so the save goes ahead.
    """
    checks = [
        spawn_background_task(probe_embedder(), name="memory embedder key check"),
        spawn_background_task(probe_llm(), name="memory extraction key check"),
    ]
    await asyncio.wait(checks, timeout=_KEY_CHECK_WAIT_SECONDS)
    for check in checks:
        if not check.done() or check.cancelled() or check.exception() is not None:
            continue
        problem = user_save_problem(check.result())
        if problem is not None:
            return problem
    return None

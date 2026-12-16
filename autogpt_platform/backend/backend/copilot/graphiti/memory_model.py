"""Generic memory metadata model for Graphiti episodes.

Domain-agnostic envelope that works across business, fiction, research,
personal life, and arbitrary knowledge domains.  Designed so retrieval
can distinguish user-asserted facts from assistant-derived findings
and filter by scope.

Also holds the fact-status and forget vocabulary shared by the recall
layer (``recall.py``) and the chat tools that report on it.
"""

from enum import Enum

from pydantic import BaseModel, Field, ValidationError
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError


class SourceKind(str, Enum):
    user_asserted = "user_asserted"
    assistant_derived = "assistant_derived"
    tool_observed = "tool_observed"


# ``derived_from`` on a fact extracted only from the assistant's own replies
# (``finding_`` episodes, ``migrations/label_finding_facts.py``). Such a fact
# stays tentative until the user states it (``ingest._promote_restated``):
# being recalled does not ratify it, and the ratification sweep never retires
# it (``dream.ratification``).
DERIVED_FROM_FINDING = "finding"


class MemoryKind(str, Enum):
    fact = "fact"
    preference = "preference"
    rule = "rule"
    finding = "finding"
    plan = "plan"
    event = "event"
    procedure = "procedure"


class MemoryStatus(str, Enum):
    # Only ``active`` and ``tentative`` facts are recalled (``recall.py``);
    # a fact in any other state stays on the graph for audit.
    active = "active"
    tentative = "tentative"
    superseded = "superseded"
    contradicted = "contradicted"
    retracted = "retracted"
    """Set by an explicit user or API forget (``recall_forget.retract``). A
    retracted fact is never recalled; the edge is kept for audit."""


# Every ``MemoryStatus`` but the one only a forget writes. The docstring is
# part of the schema graphiti's extraction model is shown, so the omitted
# value is named only here.
class ExtractedStatus(str, Enum):
    """The lifecycle states graphiti's attribute extraction may give a fact
    (``types.MemoryFact.status``)."""

    active = "active"
    tentative = "tentative"
    superseded = "superseded"
    contradicted = "contradicted"


class MemoryForgetFailureCode(str, Enum):
    """Stable, machine-switchable reason a forget delete failed.

    The frontend/model can branch on this code (retry vs. give up) without
    parsing the free-text ``reason``. New codes may be added over time, so
    consumers must tolerate unknown values.
    """

    NO_MATCH = "no_match"
    QUERY_ERROR = "query_error"
    CLEANUP_ERROR = "cleanup_error"
    """The fact was forgotten, but the clean-up after it (redacting or
    deleting what it came from) failed. Recall keeps the text hidden anyway,
    and forgetting it again is safe."""
    BUSY = "busy"
    """Memory was being written for the whole wait (another writer, usually an
    ingestion, held the graph's write lock, ``graphiti/scope_lock.py``):
    nothing was forgotten, and trying again shortly is safe."""


# Reason given when a forget matched no edge: the UUID is stale, already
# deleted, or not a forgettable edge type.
FORGET_NO_MATCH_REASON = (
    "No matching edge found — it may already be deleted, or the UUID is not a "
    "forgettable edge (RELATES_TO, MENTIONS, HAS_MEMBER)."
)


# Reason given when a forget found memory busy for its whole wait.
FORGET_BUSY_REASON = (
    "Memory is being updated right now, so nothing was forgotten. "
    "Try again in a moment."
)


class MemoryForgetFailure(BaseModel):
    """One edge that could not be deleted, with an actionable reason.

    Surfaced so the assistant (and user) can tell *why* a delete failed —
    e.g. the edge was not found vs. the query itself errored — instead of a
    bare "N failed" count that gives the model nothing to act on.
    """

    uuid: str
    code: MemoryForgetFailureCode
    reason: str

    @classmethod
    def no_match(cls, uuid: str) -> "MemoryForgetFailure":
        return cls(
            uuid=uuid,
            code=MemoryForgetFailureCode.NO_MATCH,
            reason=FORGET_NO_MATCH_REASON,
        )

    @classmethod
    def busy(cls, uuid: str) -> "MemoryForgetFailure":
        return cls(
            uuid=uuid,
            code=MemoryForgetFailureCode.BUSY,
            reason=FORGET_BUSY_REASON,
        )

    @classmethod
    def query_error(cls, uuid: str, exc: Exception) -> "MemoryForgetFailure":
        """Transport failures expose only their type; query failures include
        their first argument (e.g. ``Unknown function 'datetime'``).
        Log the exception where caught.
        """
        return cls(
            uuid=uuid,
            code=MemoryForgetFailureCode.QUERY_ERROR,
            reason=f"Deletion query failed: {_describe(exc)}",
        )

    @classmethod
    def cleanup_error(cls, uuid: str, exc: Exception) -> "MemoryForgetFailure":
        """The fact is forgotten but its clean-up failed; the reason says so,
        so the model neither reports a plain success nor a lost forget."""
        return cls(
            uuid=uuid,
            code=MemoryForgetFailureCode.CLEANUP_ERROR,
            reason=(
                "Forgotten and no longer recalled, but the clean-up after it "
                f"failed: {_describe(exc)}. Forgetting it again is safe."
            ),
        )

    @classmethod
    def derived_left(cls, uuid: str) -> "MemoryForgetFailure":
        """The fact is forgotten, but the forget stopped at its bound before
        retracting everything the dream derived from it
        (``recall_cascade.py``); forgetting it again continues."""
        return cls(
            uuid=uuid,
            code=MemoryForgetFailureCode.CLEANUP_ERROR,
            reason=(
                "Forgotten and no longer recalled, but more facts derived from "
                "it remain than one forget retracts. Forget it again to "
                "continue."
            ),
        )


def _describe(exc: Exception) -> str:
    if isinstance(exc, (OSError, RedisConnectionError, RedisTimeoutError)):
        return type(exc).__name__
    detail = exc.args[0] if exc.args else type(exc).__name__
    return f"{type(exc).__name__}: {detail}"


class ForgetResult(BaseModel):
    """What one ``recall_forget.retract`` call did.

    ``deleted`` lists the edges retracted (soft) or removed (hard);
    ``failures`` holds one entry per requested uuid that was not, in the
    shape ``memory_forget_confirm`` reports, plus a ``cleanup_error`` for an
    edge whose clean-up failed, which is in ``deleted`` too when its own write
    landed. ``derived`` lists the facts the dream derived from them that the
    forget retracted with them (``recall_cascade.py``), a soft retraction in
    either mode, a hard one erasing their text (``recall_erase.py``), and
    ``passed`` the derived facts no longer live it walked through. The
    episode and entity lists record the clean-up done: a hard forget empties
    an episode nothing else cites into a tombstone rather than deleting it,
    so the chat session it came from stays known. ``resumed`` lists the
    requested uuids that were already gone, purged by a hard forget, whose
    cascade this forget went on with, erasing (``recall_forget.py``).
    """

    deleted: list[str] = Field(default_factory=list)
    failures: list[MemoryForgetFailure] = Field(default_factory=list)
    derived: list[str] = Field(default_factory=list)
    passed: list[str] = Field(default_factory=list)
    resumed: list[str] = Field(default_factory=list)
    redacted_episodes: list[str] = Field(default_factory=list)
    tombstoned_episodes: list[str] = Field(default_factory=list)
    deleted_entities: list[str] = Field(default_factory=list)
    # The names of the dream write episodes a hard forget erased, each naming
    # its pass (``dream/forget_copies.py`` blanks that pass's copies).
    dream_writes: list[str] = Field(default_factory=list)


def envelope_provenance(content: str | None) -> str | None:
    """The ``provenance`` an episode body records when it is a
    ``MemoryEnvelope`` (``session:<id>#msg:<n>`` for a stored memory)."""
    try:
        return _EnvelopeProvenance.model_validate_json(content or "").provenance
    except ValidationError:
        return None


class _EnvelopeProvenance(BaseModel):
    provenance: str | None = None


class RuleMemory(BaseModel):
    """Structured representation of a standing instruction or rule.

    Preserves the exact user intent rather than relying on LLM
    extraction to reconstruct it from prose.
    """

    instruction: str = Field(
        description="The actionable instruction (e.g. 'CC Sarah on client communications')"
    )
    actor: str | None = Field(
        default=None, description="Who performs or is subject to the rule"
    )
    trigger: str | None = Field(
        default=None,
        description="When the rule applies (e.g. 'client-related communications')",
    )
    negation: str | None = Field(
        default=None,
        description="What NOT to do, if applicable (e.g. 'do not use SMTP')",
    )


class ProcedureStep(BaseModel):
    """A single step in a multi-step procedure."""

    order: int = Field(description="Step number (1-based)")
    action: str = Field(description="What to do in this step")
    tool: str | None = Field(default=None, description="Tool or service to use")
    condition: str | None = Field(default=None, description="When/if this step applies")
    negation: str | None = Field(
        default=None, description="What NOT to do in this step"
    )


class ProcedureMemory(BaseModel):
    """Structured representation of a multi-step workflow.

    Steps with ordering, tools, conditions, and negations that don't
    decompose cleanly into fact triples.
    """

    description: str = Field(description="What this procedure accomplishes")
    steps: list[ProcedureStep] = Field(default_factory=list)


class MemoryEnvelope(BaseModel):
    """Structured wrapper for explicit memory storage.

    Serialized as JSON and ingested via ``EpisodeType.json`` so that
    Graphiti extracts entities from the ``content`` field while the
    metadata fields survive as episode-level context.

    For ``memory_kind=rule``, populate the ``rule`` field with a
    ``RuleMemory`` to preserve the exact instruction.  For
    ``memory_kind=procedure``, populate ``procedure`` with a
    ``ProcedureMemory`` for structured steps.
    """

    user: str | None = Field(
        default=None,
        description="Display name of the person the memory is about",
    )
    content: str = Field(
        description="The memory content — the actual fact, rule, or finding"
    )
    source_kind: SourceKind = Field(default=SourceKind.user_asserted)
    scope: str = Field(
        default="real:global",
        description="Namespace: 'real:global', 'project:<name>', 'book:<title>', 'session:<id>'",
    )
    memory_kind: MemoryKind = Field(default=MemoryKind.fact)
    status: MemoryStatus = Field(default=MemoryStatus.active)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    provenance: str | None = Field(
        default=None,
        description="Origin reference — session_id, tool_call_id, or URL",
    )
    rule: RuleMemory | None = Field(
        default=None,
        description="Structured rule data — populate when memory_kind=rule",
    )
    procedure: ProcedureMemory | None = Field(
        default=None,
        description="Structured procedure data — populate when memory_kind=procedure",
    )


class RecallStamp(BaseModel):
    """A fact's recall stamps as ``recall_stamp_columns`` reads them; ``None``
    where it has none (never recalled)."""

    uuid: str
    recall_count: int | None = None
    last_recalled_at: str | None = None
    prev_recalled_at: str | None = None

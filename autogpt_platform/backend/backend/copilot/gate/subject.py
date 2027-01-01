"""What a call acts on, when the tool's name alone does not say.

``run_capability`` and ``run_agent`` run a block, a workflow or an MCP tool; the gate
decides on that subject's effect, and the card's headline names it.
"""

import logging
import re
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from backend.blocks._base import Block, BlockEffect
from backend.blocks._preview import ChangePreview
from backend.copilot.constants import AUTOPILOT_NAME
from backend.copilot.tree import MICRODOLLARS_PER_CREDIT
from backend.executor.utils import block_usage_cost
from backend.integrations.mcp_catalog import mcp_tool_effect

from .effects import JUDGED_BLOCKS, block_effect, graph_effect
from .policy import Effect
from .told import Told
from .told_of import told_of_block, told_of_tool

if TYPE_CHECKING:
    from backend.data.graph import GraphModel

logger = logging.getLogger(__name__)


class Subject(BaseModel):
    model_config = ConfigDict(frozen=True)

    # What a chat rule names: ``block:<id>``, ``workflow:<graph id>`` or
    # ``mcp:<host><path>::<tool>``.
    key: str
    name: str
    effect: Effect
    # The line the card shows under the name; empty where nothing asks.
    reason: str = ""
    # Shows "Can't be undone" and keeps the card out of approve-all; a judge
    # rule still covers it.
    irreversible: bool = False
    # What one call is expected to cost, in microdollars; a paid read or
    # workspace step asks once the chat has spent its ceiling.
    estimate: int = 0
    # The call creates a schedule: no supervisor reads its runs, so a judge
    # rule cannot speak for it. Whether Auto lets it be made is the tuned judge's to
    # say, who may not make light of it (``outward_steps._least_of_all``).
    schedules: bool = False
    # What a block will create or change in a connected account, in the
    # user's words, which the card shows in place of the raw inputs.
    preview: ChangePreview | None = None
    # The card's main button approves the subject for the rest of the chat, not
    # this one call: it says so, and its answer sets the chat's rule.
    approve_covers_chat: bool = False
    # Its card offers no rule for later calls, as it can't say what that would cover.
    asks_each_time: bool = False
    # What there is to tell the tuned judge of an outward call; it decides on none
    # without (``deciding.outward_judgement``).
    told: Told | None = None

    def for_one_call(self) -> "Subject":
        """As a card whose yes is for this call alone shows it: headed by what the call
        does where that is told, and with no yes for the rest of the chat."""
        told = self.told
        preview = told.call_preview if told and told.call_preview else self.preview
        return self.model_copy(
            update={"preview": preview, "approve_covers_chat": False}
        )


# A schema lookup, ``validate_only``, a dry run, or a trigger workflow's details:
# nothing runs, so nothing asks, whatever the mode.
NO_OP = Subject(key="", name="", effect=Effect.UNGATED)


def block_subject(
    block: Block, inputs: dict[str, Any], *, priced: bool = True
) -> Subject:
    """``priced=False`` skips the cost lookup, for a caller that prices later."""
    effect = block_effect(block, inputs)
    name = display_name(block)
    if type(block).__name__ in JUDGED_BLOCKS:
        # Judged like the shell: the supervisor's verdict is the reason.
        return Subject(key=f"block:{block.id}", name=name, effect=Effect.SHELL)
    preview = _preview(block, inputs)
    return Subject(
        key=f"block:{block.id}",
        name=name,
        effect=_gate_effect(effect),
        # The preview says what changes, so the line under it needs no block name.
        reason=_PREVIEWED if preview else _reason(effect, name, culprit=None),
        estimate=(
            _priced(effect, lambda: block_usage_cost(block, inputs)[0]) if priced else 0
        ),
        preview=preview,
        told=told_of_block(block, inputs, effect),
    )


_PREVIEWED = "Nothing changes in your account until you approve."


def _preview(block: Block, inputs: dict[str, Any]) -> ChangePreview | None:
    """What the call will change, read with the block's defaults filled in so
    an input the model left out still shows what it creates. A preview that
    cannot be built leaves the card its raw inputs."""
    try:
        defaults = {
            name: field.get_default(call_default_factory=True)
            for name, field in block.input_schema.model_fields.items()
            if not field.is_required()
        }
        return block.change_preview({**defaults, **inputs})
    except Exception:
        logger.warning(f"No change preview for {block.name}", exc_info=True)
        return None


def workflow_subject(
    graph: "GraphModel", *, schedules: bool = False, saves_preset: bool = False
) -> Subject:
    """``schedules`` and ``saves_preset``: the call also creates a platform
    object, so a read workflow is at least a platform edit."""
    effect, decided_by, _ = graph_effect(graph)
    name = graph.name or "Untitled workflow"
    subject = Subject(
        key=f"workflow:{graph.id}",
        name=name,
        effect=_gate_effect(effect),
        reason=_reason(effect, name, culprit=decided_by),
        estimate=0 if schedules else _priced(effect, lambda: graph_cost_credits(graph)),
        schedules=schedules,
    )
    if schedules and subject.effect is Effect.EXTERNAL_JUDGED:
        # No supervisor reads a scheduled run, so making the schedule is itself outward.
        return subject.model_copy(
            update={
                "effect": Effect.EXTERNAL,
                "reason": f"{subject.reason.removesuffix('.')}; this also creates "
                "a schedule.",
            }
        )
    creates = (
        f"Runs {name} and creates a schedule."
        if schedules
        else f"Runs {name} and saves a preset."
    )
    if (schedules or saves_preset) and subject.effect in (
        Effect.READ,
        Effect.WORKSPACE,
    ):
        return subject.model_copy(update={"effect": Effect.PLATFORM, "reason": creates})
    return subject


MCP_PREFIX = "mcp:"


def mcp_key(server_url: str) -> str:
    """A server in a subject's key: host, port and path, since one host can serve many."""
    url = urlsplit(server_url)
    port = f":{url.port}" if url.port not in (None, 443) else ""
    return f"{url.hostname or server_url}{port}{url.path.rstrip('/')}"


def mcp_subject(server_url: str, tool: str) -> Subject:
    """Keyed on the server (host and path, since one host can serve many) and
    the tool, so a rule on one tool leaves every other asking. Only the
    server's effect map decides; a tool's name is no evidence of what it does."""
    host = urlsplit(server_url).hostname or server_url
    mapped = mcp_tool_effect(server_url, tool)
    name = f"{tool} on {host}"
    if mapped is None:
        effect = Effect.EXTERNAL
        reason = f"{AUTOPILOT_NAME} does not know what {name} does, so he asks."
    elif mapped == "read":
        effect, reason = Effect.READ, ""
    else:
        effect = Effect.EXTERNAL
        reason = f"Runs {name}, which reaches outside the platform."
    return Subject(
        key=f"{MCP_PREFIX}{mcp_key(server_url)}::{tool}",
        name=name,
        effect=effect,
        reason=reason,
        irreversible=mapped == "irreversible",
        told=told_of_tool(tool, host, mcp_key(server_url), mapped),
    )


def graph_cost_credits(graph: "GraphModel") -> int:
    """A workflow run's pre-flight estimate: every node once, sub-graphs included."""
    return sum(
        block_usage_cost(node.block, node.input_default)[0]
        for each in (graph, *graph.sub_graphs)
        for node in each.nodes
    )


def display_name(block: Block) -> str:
    """``GmailSendBlock`` -> ``Gmail Send``; the card drops any headline
    containing "Block", so the suffix must go."""
    bare = block.name.removesuffix("Block")
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", bare)


_EFFECTS = {
    BlockEffect.NONE: Effect.READ,
    BlockEffect.READ: Effect.READ,
    BlockEffect.WORKSPACE: Effect.WORKSPACE,
    BlockEffect.PLATFORM: Effect.PLATFORM,
    BlockEffect.EXTERNAL_JUDGED: Effect.EXTERNAL_JUDGED,
    BlockEffect.EXTERNAL: Effect.EXTERNAL,
}


def _priced(effect: BlockEffect | None, credits: Callable[[], int]) -> int:
    # Pure computation never consults money.
    if effect is BlockEffect.NONE:
        return 0
    return credits() * MICRODOLLARS_PER_CREDIT


def _gate_effect(effect: BlockEffect | None) -> Effect:
    # Unreadable is treated as external: it asks wherever an outward act asks.
    return Effect.EXTERNAL if effect is None else _EFFECTS[effect]


def _reason(effect: BlockEffect | None, name: str, culprit: Block | None) -> str:
    """The card's reason line: ``culprit`` is the workflow step that decided."""
    if effect is None:
        step = display_name(culprit) if culprit is not None else name
        return f"{AUTOPILOT_NAME} does not know what {step} does, so he asks."
    does = {
        BlockEffect.EXTERNAL_JUDGED: "reaches outside the platform",
        BlockEffect.EXTERNAL: "reaches outside the platform",
        BlockEffect.PLATFORM: "changes your platform objects",
    }.get(effect)
    if does is None:
        return ""
    if culprit is not None:
        return f"Runs {name}; its step {display_name(culprit)} {does}."
    return f"Runs {name}, which {does}."

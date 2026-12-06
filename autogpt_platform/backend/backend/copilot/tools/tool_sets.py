"""Tool groups: one eager tool standing for several platform tools.

A group's ``action`` names a member tool, and ``dispatch.resolve_tool_dispatch``
turns ``group(action=..., input={...})`` into that tool's own call before it
runs, in both engines. Called with no arguments, a group answers with its
catalogue: one line per action, with its argument names and what it does. The
full inputs of one action come from ``describe_capability(id="group.action")``.
"""

from collections.abc import Callable, Mapping
from typing import Any

from backend.copilot.capabilities.registry import configured_tool
from backend.copilot.capabilities.sources import TOOL_SETS
from backend.copilot.model import ChatSession

from .base import BaseTool
from .capability_gates import gate_denied
from .helpers import hidden_build_tools
from .models import ErrorResponse, ResponseType, ToolResponseBase

Locked = Callable[[ChatSession], frozenset[str]]


class ToolSetCatalogueResponse(ToolResponseBase):
    """A tool group's actions this turn, and how to use them."""

    type: ResponseType = ResponseType.TOOL_SET_CATALOGUE
    actions: dict[str, str]
    guide: list[str] = []


class ToolSetTool(BaseTool):
    def __init__(
        self,
        name: str,
        sign: str,
        *,
        guide: tuple[str, ...] = (),
        folds: Mapping[str, str] | None = None,
        locked: Locked | None = None,
        writes_files: bool = False,
        actions: Mapping[str, str] | None = None,
    ) -> None:
        self._name = name
        self._sign = sign
        self._guide = guide
        self._folds = dict(folds or {})
        self._locked = locked
        self._actions = dict(TOOL_SETS[name] if actions is None else actions)
        # The SDK marks a tool read-only once, so a group holding a writer runs serially.
        self.writes_files = writes_files

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"{self._sign} Call with no arguments for the actions and their inputs."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(self._actions),
                    "description": "Omit for the catalogue.",
                },
                # A string is accepted too: models often send a free-form object as
                # JSON text, and the SDK checks this type before any handler runs.
                "input": {
                    "type": ["object", "string"],
                    "description": "The action's inputs as an object, as the "
                    "catalogue lists them.",
                },
            },
        }

    def for_turn(self, hidden: frozenset[str]) -> "ToolSetTool":
        """Only the actions this turn can run, so none is offered and refused."""
        return ToolSetTool(
            self._name,
            self._sign,
            guide=self._guide,
            folds=self._folds,
            locked=self._locked,
            writes_files=self.writes_files,
            actions={
                action: name
                for action, name in self._actions.items()
                if name not in hidden
                and (tool := configured_tool(name)) is not None
                and tool.is_available
            },
        )

    @property
    def is_available(self) -> bool:
        return any(tool.is_available for tool in self._members().values())

    async def _execute(
        self, user_id: str | None, session: ChatSession, **kwargs: Any
    ) -> ToolResponseBase:
        if action := kwargs.get("action"):
            # A known action with an object input was dispatched before this.
            message = (
                f"'{action}' did not run: input must be an object, as in "
                f'{self._name}(action="{action}", input={{"name": "value"}}), '
                "not a string."
                if action in self._actions
                else f"'{action}' did not run: use one of {', '.join(self._actions)}."
            )
            return ErrorResponse(
                message=message, error="invalid_action", session_id=session.session_id
            )
        locked = self._locked(session) if self._locked else frozenset()
        open_actions = {
            action: tool
            for action, tool in self._members().items()
            if tool.is_available
            and tool.name not in locked
            and not gate_denied(tool.name)
        }
        return ToolSetCatalogueResponse(
            message=f'Call {self._name}(action="...", input={{...}}). For one '
            "action's full inputs, describe_capability"
            f'(id="{self._name}.<action>").',
            session_id=session.session_id,
            actions=self._catalogue(open_actions),
            guide=list(self._guide),
        )

    def _catalogue(self, open_actions: dict[str, BaseTool]) -> dict[str, str]:
        lines: dict[str, str] = {}
        for prefix, purpose in self._folds.items():
            verbs = [
                action.split(".", 1)[1]
                for action in open_actions
                if action.startswith(f"{prefix}.")
            ]
            if verbs:
                lines[f"{prefix}.{{{', '.join(verbs)}}}"] = purpose
        for action, tool in open_actions.items():
            if action.split(".", 1)[0] not in self._folds:
                lines[action] = (
                    f"{_signature(tool)} {_first_sentence(tool.description)}"
                )
        return lines

    def _members(self) -> dict[str, BaseTool]:
        return {
            action: tool
            for action, name in self._actions.items()
            if (tool := configured_tool(name)) is not None
        }


def _signature(tool: BaseTool) -> str:
    schema = tool.model_parameters
    required = set(schema.get("required", []))
    names = [n if n in required else f"{n}?" for n in schema.get("properties", {})]
    return f"({', '.join(names)})"


def _first_sentence(text: str) -> str:
    head, dot, _ = text.strip().partition(". ")
    return head + dot.strip()


TOOL_SET_TOOLS: dict[str, ToolSetTool] = {
    "workflow": ToolSetTool(
        "workflow",
        "The user's workflows (saved automations): find, run or schedule one and "
        "view its runs; plan, customize or build one (create, edit, validate and "
        "fix appear after start_building); manage its triggers, presets and "
        "folders.",
        guide=(
            "To build or edit a workflow, run start_building first: it loads the "
            "building guide into your system prompt, and create, edit, validate "
            "and fix are offered from then on.",
            "To run a workflow on a schedule, use run with schedule_name and cron; "
            "for event-driven runs use trigger.set_up. run with save_as_preset "
            "(and preset_name) saves its inputs as a preset while it runs.",
            "For multi-step build or edit work, keep a build_state.json workspace "
            "file with the ids you will need again: library agent and graph ids "
            "with versions, schedule ids (full UUIDs), trigger and preset ids, "
            "credential status. Update it after each create, edit or schedule "
            "change and re-read it after the conversation is summarized.",
        ),
        folds={
            "folder": "Organize workflows in folders: list, create, rename or "
            "recolor, move, delete, or add workflows to one."
        },
        locked=hidden_build_tools,
    ),
}

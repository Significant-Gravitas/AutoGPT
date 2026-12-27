"""A call as the tuned judge reads it, put together from what the gate knows of it."""

import json
from typing import Any

from backend.blocks import get_block_definition
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.local_pc import runs_on_local_pc
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.subject import Subject

from . import local_pc
from .facts import OUTSIDE, least_tier
from .prompt import ArmCall, BlockFacts, Row


def judged_call(
    *,
    tool_name: str,
    args: dict[str, Any],
    user_messages: list[str],
    rows: tuple[Row, ...],
    subject: Subject | None,
    effect: Effect,
    files: RunFiles | None,
) -> ArmCall:
    """``args`` are the call's own as the gate's judge reads them, with the text of
    the files it runs. ``rows`` are the chat before the call."""
    if files and files.changed and files.changed.shown:
        args = args | {local_pc.CHANGED_KEY: files.changed.shown}
    return ArmCall(
        tool_name=tool_name,
        args=_detached(args),
        user_messages=tuple(user_messages),
        rows=rows,
        block=_block_facts(subject),
        declared_outside=effect in OUTSIDE,
        least_tier=least_tier(subject.key if subject else "", effect),
        files_shown=bool(files and files.shown),
        unreadable=tuple(files.unreadable) if files else (),
        unclear=tuple(files.unclear) if files else (),
        too_many=bool(files and (files.too_many or files.cut)),
        local_pc=local_pc.on_local_pc(runs_on_local_pc(tool_name), files),
    )


def _detached(args: dict[str, Any]) -> dict[str, Any]:
    """A copy the call cannot change once it runs: a tool may rewrite its own
    nested arguments in place before a judge in the background reads them. Through
    JSON, as the judge's prompt shows the arguments."""
    return json.loads(json.dumps(args, default=str))


def _block_facts(subject: Subject | None) -> BlockFacts | None:
    """What the block the call runs declares it does, as offline read it: the
    block's own declaration, not one derived from the inputs."""
    if subject is None or not subject.key.startswith("block:"):
        return None
    block = get_block_definition(subject.key.removeprefix("block:"))
    if block is None or block.effect is None:
        return None
    return BlockFacts(class_name=type(block).__name__, effect=block.effect)

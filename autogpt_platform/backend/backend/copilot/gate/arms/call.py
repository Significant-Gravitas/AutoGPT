"""A call as the tuned judge reads it, put together from what the gate knows of it."""

import json
from typing import Any

from backend.blocks import get_block_definition
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.subject import Subject
from backend.copilot.gate.told import Told

from .facts import OUTSIDE
from .prompt import ArmCall, BlockFacts, Row
from .table import Tier


def judged_call(
    *,
    tool_name: str,
    args: dict[str, Any],
    user_messages: list[str],
    rows: tuple[Row, ...],
    subject: Subject | None,
    effect: Effect,
    files: RunFiles | None,
    today: str = "",
) -> ArmCall:
    """``args`` are the call's own as the gate's judge reads them, with the text of
    the files it runs. ``rows`` are the chat before the call. ``today``:
    ``their_day.day_for``."""
    told = subject.told if subject else None
    return ArmCall(
        tool_name=tool_name,
        args=_detached(args),
        user_messages=tuple(user_messages),
        rows=rows,
        block=_block_facts(subject),
        told=told.facts if told else (),
        told_kind=told.kind if told else None,
        unread=bool(told and told.unread),
        today=today,
        declared_outside=effect in OUTSIDE and not (told and told.light),
        least_tier=_least(told, effect),
        files_shown=bool(files and files.shown),
        unreadable=tuple(files.unreadable) if files else (),
        unclear=tuple(files.unclear) if files else (),
        too_many=bool(files and (files.too_many or files.cut)),
        image=told.screenshot if told else None,
    )


def _least(told: Told | None, effect: Effect) -> Tier:
    """An outward call that there is nothing to tell of is one nobody could read. It gets
    to a judge only where the person has a rule that says so."""
    if told is not None:
        return told.floor
    return "consequential" if effect is Effect.EXTERNAL else "contained"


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

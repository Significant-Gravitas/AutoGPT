"""What a workflow's steps do outside the platform. Nothing asks once it runs, so what is
told here is all that a judge, or the person on a card, looks at before it does.
"""

import json
import re
from collections import Counter
from datetime import datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict
from pydantic_core import to_jsonable_python

from backend.blocks._base import BlockEffect
from backend.copilot.constants import AUTOPILOT_NAME
from backend.copilot.sharing.redaction import (
    _REDACTED,
    _is_secret_key,
    _redact_secret_keys,
)

from .arms.facts import EFFECT_TEXT, OUTSIDE
from .arms.table import TIERS, Tier
from .effects import SQL_QUERY, WEB_REQUESTS, Step, http_method, steps
from .subject import Subject, display_name, workflow_subject
from .told import Told, clipped, fitted, is_cut, plain, quoted
from .told_of import LEAST_DECLARED, LEAST_OF_A_REQUEST, LEAST_OF_SQL

if TYPE_CHECKING:
    from backend.data.graph import GraphModel

_MOST_STEPS = 8
_MOST_NAMES = 12
_MOST_INPUTS = 12
_NAME_CHARS = 120
# Of one input of a step, and of all that a preset gives.
_VALUE_CHARS = 1_000
_PRESET_CHARS = 2_000
# The input that says where a step sends, without which nobody can tell what it does.
_DESTINATION = {**{name: "url" for name in WEB_REQUESTS}, SQL_QUERY: "query"}
# One value in the query of a web address.
_IN_QUERY = re.compile(r"([?&])([^=&#\s\"']+)=[^&#\s\"'\\]+")


class Run(BaseModel):
    """How a call runs a workflow, and for whom."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    chat_began: datetime
    schedules: bool = False
    cron: str = ""
    timezone: str = ""
    # The saved preset it takes its inputs from, if it does.
    preset_name: str = ""
    preset_inputs: dict[str, Any] | None = None


class _Outside(BaseModel):
    """A step that acts outside, as far as it can be read."""

    name: str
    fact: str
    least: Tier
    unread: bool


def run_subject(
    graph: "GraphModel", run: Run, *, saves_preset: bool = False
) -> Subject:
    """The workflow, with what its steps do outside told."""
    subject = workflow_subject(
        graph, schedules=run.schedules, saves_preset=saves_preset
    )
    if subject.effect not in OUTSIDE:
        return subject
    return subject.model_copy(update={"told": _told(graph, run)})


# Or, with None, may do so: nobody can read it.
_ACTS_OUTSIDE = frozenset({*LEAST_DECLARED, None})


def _told(graph: "GraphModel", run: Run) -> Told:
    every = list(steps(graph))
    outside = [_outside(step) for step in every if step.effect in _ACTS_OUTSIDE]
    inside = [step for step in every if step.effect not in _ACTS_OUTSIDE]
    shown, hidden = outside[:_MOST_STEPS], outside[_MOST_STEPS:]
    preset, preset_cut = _preset(run)
    name = quoted(graph.name or "", _NAME_CHARS)
    facts, cut = fitted(
        [
            f"It runs the workflow {name}. Steps in it: {len(every)}.",
            _whose(graph, run),
            *preset,
            *([_schedule(run)] if run.schedules else []),
            "These of its steps act outside the platform:",
            *[step.fact for step in shown],
            *([f"{len(hidden)} more of them are not shown."] if hidden else []),
            *([_other_steps(inside)] if inside else []),
        ]
    )
    return Told(
        kind="workflow",
        facts=facts,
        on_card=_card_lines(graph, run, outside),
        least=_least_of_all(outside, run),
        unread=cut or preset_cut or bool(hidden) or any(s.unread for s in outside),
    )


def _least_of_all(outside: list[_Outside], run: Run) -> Tier:
    if run.schedules:
        # It acts outside again and again, with nobody there.
        return "consequential"
    floors: list[Tier] = [step.least for step in outside] or ["consequential"]
    return max(floors, key=TIERS.index)


def _outside(step: Step) -> _Outside:
    block = type(step.block).__name__
    name = display_name(step.block)
    unread = step.effect is None or _DESTINATION.get(block) in step.linked
    given, cut = _inputs(step)
    return _Outside(
        name=name,
        fact=f"{_does(name, block, step)} {given}",
        least=_least(block, step.effect),
        unread=unread or cut,
    )


def _least(block: str, effect: BlockEffect | None) -> Tier:
    if block in WEB_REQUESTS:
        return LEAST_OF_A_REQUEST
    if block == SQL_QUERY:
        return LEAST_OF_SQL
    return LEAST_DECLARED.get(effect, "consequential")


def _other_steps(inside: list[Step]) -> str:
    """So that a judge can tell a request that asks something from one that carries what
    a step before it read."""
    named = _tally([display_name(step.block) for step in inside])
    more = len(named) - _MOST_NAMES
    listed = ", ".join([*named[:_MOST_NAMES], *([f"{more} more"] if more > 0 else [])])
    return (
        f"Its other steps: {listed}. What is filled in while it runs comes from the "
        "workflow's other steps."
    )


def _tally(names: list[str]) -> list[str]:
    """Each once, with how often it comes."""
    return [f"{name} ({n})" if n > 1 else name for name, n in Counter(names).items()]


def _does(name: str, block: str, step: Step) -> str:
    if step.effect is None:
        return f"{name}: what it does is decided while it runs and cannot be read here."
    if block in WEB_REQUESTS:
        return f"{name}: it sends one HTTP {http_method(step.inputs)} request."
    return f"{name}: its declared effect is {EFFECT_TEXT[step.effect]}."


def _inputs(step: Step) -> tuple[str, bool]:
    """What is set in the workflow and what only shows while it runs, and whether some of
    it is left out."""
    accounts = step.block.input_schema.get_credentials_fields()
    fixed, withheld = _without_secrets(
        {
            key: value
            for key, value in step.inputs.items()
            if key not in accounts
            and key not in step.linked
            and value not in (None, "")
        }
    )
    first = [(key, _short(value)) for key, value in fixed.items()][:_MOST_INPUTS]
    shown = _told_as_json({key: value for key, (value, _) in first})
    linked = ", ".join(sorted(step.linked))
    said = [
        f"Set in the workflow: {shown}.",
        *([f"Filled in while it runs: {clipped(linked, 200)}."] if linked else []),
    ]
    cut = len(fixed) > len(first) or any(is_short for _, (_, is_short) in first)
    return " ".join(said), cut or withheld


def _told_as_json(inputs: dict[str, Any]) -> str:
    """Without the keys that the web addresses in it carry."""

    def without_key(found: re.Match[str]) -> str:
        name = found[2]
        is_secret = _is_secret_key(name) or name.lower() == "key"
        return f"{found[1]}{name}={_REDACTED}" if is_secret else found[0]

    return _IN_QUERY.sub(without_key, json.dumps(inputs, ensure_ascii=False))


def _without_secrets(inputs: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """What is set but for its secrets, and whether a text held one: more than the secret
    can have been taken out with it."""
    given = to_jsonable_python(inputs)
    shown = _redact_secret_keys(given, strings=True)
    return shown, shown != _redact_secret_keys(given)


def _short(value: Any) -> tuple[Any, bool]:
    """As much of it as is told, and whether that is not all. A list keeps its first
    entries and says how many more there are: they can be the people a message goes to.
    """
    if isinstance(value, str):
        return clipped(value, _VALUE_CHARS), is_cut(value, _VALUE_CHARS)
    if isinstance(value, list) and len(value) > _MOST_INPUTS:
        more = f"… and {len(value) - _MOST_INPUTS} more"
        return [*(_short(each)[0] for each in value[:_MOST_INPUTS]), more], True
    shown = plain(value)
    text = json.dumps(shown, ensure_ascii=False)
    if len(text) <= _VALUE_CHARS:
        return shown, False
    return clipped(text, _VALUE_CHARS), True


def _whose(graph: "GraphModel", run: Run) -> str:
    if graph.user_id != run.user_id:
        return (
            "Somebody else made this workflow: it comes from the marketplace or from the "
            "user's team."
        )
    if _is_new(graph, run):
        return (
            "The user owns this workflow. This version was saved during this chat, so the "
            "assistant may have built or changed it."
        )
    return "The user owns this workflow, and this version was saved before this chat began."


def _is_new(graph: "GraphModel", run: Run) -> bool:
    return graph.created_at >= run.chat_began


def _preset(run: Run) -> tuple[list[str], bool]:
    """The inputs a preset holds are the call's own, so they are told whole."""
    if run.preset_inputs is None:
        return [], False
    kept, withheld = _without_secrets(run.preset_inputs)
    text = _told_as_json(kept)
    cut = len(text) > _PRESET_CHARS or withheld
    fact = (
        f"It runs from the saved preset {quoted(run.preset_name, _NAME_CHARS)}. Inputs "
        f"saved in the preset: {quoted(text, _PRESET_CHARS)}."
    )
    return [fact], cut


def _schedule(run: Run) -> str:
    return (
        f"This call also creates a schedule ({quoted(run.cron, _NAME_CHARS)}, "
        f"{quoted(run.timezone, _NAME_CHARS)}). The workflow then runs by itself, and "
        "nobody checks those runs."
    )


def _card_lines(
    graph: "GraphModel", run: Run, outside: list[_Outside]
) -> tuple[str, ...]:
    unread = next((step.name for step in outside if step.unread), None)
    built = graph.user_id == run.user_id and _is_new(graph, run)
    lines = [
        _reaching(outside),
        (
            "It also sets up a schedule, which then runs by itself."
            if run.schedules
            else ""
        ),
        (
            f"{AUTOPILOT_NAME} built or changed this workflow in this chat."
            if built
            else ""
        ),
        (
            f"One of its steps can't be checked before it runs: {unread}."
            if unread
            else ""
        ),
    ]
    return tuple(line for line in lines if line)


def _reaching(outside: list[_Outside]) -> str:
    """One step as the rule puts it (``subject.workflow_subject``), so that its card doesn't
    say it twice."""
    if len(outside) == 1:
        return f"Its step {outside[0].name} reaches outside the platform."
    named = ", ".join(_tally([step.name for step in outside]))
    return f"Its steps that reach outside: {clipped(named, 300)}."

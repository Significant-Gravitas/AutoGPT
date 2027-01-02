"""What a computer-use call does, a step at a time, in the words of
``computer_use_words``: to the tuned judge and to the person on a card for that one call,
and whether anybody can tell what it lands on.

A tool or an argument that can't be read is an act whose target is unread, never one
taken to be harmless.
"""

from typing import Any, Callable

from pydantic import BaseModel, ConfigDict

from backend.copilot.gate.seen_page import Control
from backend.copilot.gate.told import clipped, is_cut, on_card, quoted

from . import computer_use_words as words
from .computer_use_seen import Look, Seen

# As much of a name as the judge reads, and as a card shows in a line.
_JUDGED_CHARS, _SHOWN_CHARS = 200, 80
_KEY_CHARS = 20
# The keys of a ``run_steps`` step besides its tool: ``{tool, args}`` or ``{<tool>: args}``.
_STEP_KEYS = frozenset({"args", "expect", "timeout_ms", "tool", "wait_for"})


class Act(BaseModel):
    """One thing a call does on the computer."""

    model_config = ConfigDict(frozen=True)

    # To the judge, after "It will".
    fact: str
    # To the person: a line of a card, and a headline's words before its object.
    line: str
    ask: str
    object: str | None = None
    # Nobody can tell what it lands on.
    unread: bool = False
    light: bool = False
    # The line shows only the start of what it types.
    is_cut: bool = False
    # The look at a window whose element it acts on.
    look: Look | None = None


class _Target(BaseModel):
    """What an act lands on, where a call names it."""

    judge: str
    card: str
    ask: str
    object: str | None = None
    unread: bool = False
    # What isn't known of it, said after the rest of the act.
    unknown: str = ""
    look: Look | None = None


def _unnamed(said: tuple[str, str], unknown: str = "") -> _Target:
    judge, card = said
    return _Target(judge=judge, card=card, ask=card, unread=True, unknown=unknown)


_NOBODYS = _unnamed(words.NOBODYS, words.LANDS)
_A_POINT = _unnamed(words.A_POINT, words.LANDS)
_THE_FOCUS = _unnamed(words.THE_FOCUS)
_STEPS_UNREAD = Act(
    fact=words.STEPS_UNREAD[0],
    line=words.line(words.STEPS_UNREAD[1]),
    ask=words.STEPS_UNREAD[1],
    unread=True,
)


def acts_of(tool: str, arguments: dict[str, Any], seen: Seen | None) -> list[Act]:
    """What a call of ``tool`` does; ``seen`` None where nothing can be read of what the
    computer showed."""
    if tool == "run_steps":
        return _steps(arguments, seen)
    return [_act(tool, arguments, seen)]


def _act(tool: str, arguments: dict[str, Any], seen: Seen | None) -> Act:
    if tool in words.LOOKS:
        said = words.LOOKS[tool]
        return Act(fact=said, line=words.line(said), ask=said, light=True)
    if tool in words.MOVES:
        said = words.MOVES[tool]
        return Act(fact=said, line=words.line(said), ask=said)
    read = _READERS.get(tool)
    act = read(tool, arguments, seen) if read else None
    return act or _unknown(tool)


def _steps(arguments: dict[str, Any], seen: Seen | None) -> list[Act]:
    steps = arguments.get("steps")
    if not isinstance(steps, list) or not steps:
        return [_STEPS_UNREAD]
    acts = [_step(step, seen) for step in steps]
    if isinstance(arguments.get("observe"), dict):
        acts.append(_act("get_window_state", {}, seen))
    return acts


def _step(step: Any, seen: Seen | None) -> Act:
    if not isinstance(step, dict):
        return _STEPS_UNREAD
    if isinstance(step.get("tool"), str):
        args = step.get("args")
        calls = [(step["tool"], args if isinstance(args, dict) else {})]
    else:
        calls = [
            (name, args)
            for name, args in step.items()
            if name not in _STEP_KEYS and isinstance(args, dict)
        ]
    if len(calls) != 1 or calls[0][0] == "run_steps":
        return _STEPS_UNREAD
    return _act(*calls[0], seen)


def _click(tool: str, arguments: dict[str, Any], seen: Seen | None) -> Act | None:
    button, count = arguments.get("button"), arguments.get("count")
    verb = (
        (words.BUTTONS.get(button) if isinstance(button, str) else None)
        or (words.COUNTS.get(count) if isinstance(count, int) else None)
        or words.CLICKS[tool]
    )
    holding = _holding(arguments.get("modifier"))
    if holding is None:
        return None
    it = _target(arguments, seen) or _NOBODYS
    return Act(
        fact=f"{verb} {it.judge}{holding[0]}{it.unknown}",
        line=words.line(f"{verb} {it.card}{holding[1]}"),
        ask=f"{verb} {it.ask}",
        object=it.object,
        unread=it.unread,
        look=it.look,
    )


def _typing(tool: str, arguments: dict[str, Any], seen: Seen | None) -> Act | None:
    text = arguments.get("text")
    if not isinstance(text, str):
        return None
    it = _target(arguments, seen) or _THE_FOCUS
    return Act(
        fact=f"type {quoted(text, _JUDGED_CHARS)} into {it.judge}{it.unknown}",
        line=words.line(f"type {on_card(text, _SHOWN_CHARS)} into {it.card}"),
        ask=f"type into {it.ask}",
        object=it.object,
        unread=it.unread,
        is_cut=is_cut(text, _SHOWN_CHARS),
        look=it.look,
    )


def _setting(tool: str, arguments: dict[str, Any], seen: Seen | None) -> Act | None:
    value = arguments.get("value")
    if not isinstance(value, str):
        return None
    it = _target(arguments, seen) or _NOBODYS
    return Act(
        fact=f"set {it.judge} to {quoted(value, _JUDGED_CHARS)}{it.unknown}",
        line=words.line(f"set {it.card} to {on_card(value, _SHOWN_CHARS)}"),
        ask=f"set {it.ask}",
        object=it.object,
        unread=it.unread,
        is_cut=is_cut(value, _SHOWN_CHARS),
        look=it.look,
    )


def _pressing(tool: str, arguments: dict[str, Any], seen: Seen | None) -> Act | None:
    """A key presses what has the focus, which no look says."""
    if tool == "hotkey":
        names = arguments.get("keys")
    else:
        held = arguments.get("modifiers") or []
        names = [*held, arguments.get("key")] if isinstance(held, list) else None
    keys = _keys(names)
    if keys is None:
        return None
    moves = _moves_about(names)
    return Act(
        fact=f"press {keys[0]}{words.MOVES_ABOUT if moves else words.KEYS_LAND}",
        line=words.line(f"press {keys[1]}"),
        ask="press",
        object=keys[1],
        unread=not moves,
    )


def _moves_about(names: Any) -> bool:
    """A key that only moves about the window, alone or with Shift."""
    *held, key = [name.lower() for name in names]
    return key in words.MOVING_KEYS and all(each == "shift" for each in held)


def _scrolling(tool: str, arguments: dict[str, Any], seen: Seen | None) -> Act | None:
    direction = arguments.get("direction")
    if direction not in words.SCROLLS:
        return None
    said = f"scroll {direction}"
    return Act(fact=said, line=words.line(said), ask=said)


def _launching(tool: str, arguments: dict[str, Any], seen: Seen | None) -> Act | None:
    given = (arguments.get(name) for name in ("name", "bundle_id", "aumid"))
    name = next((each for each in given if isinstance(each, str) and each), None)
    if name is None:
        return None
    return Act(
        fact=f"start the app {quoted(name, _SHOWN_CHARS)}",
        line=words.line(f"start the app {on_card(name, _SHOWN_CHARS)}"),
        ask="start the app",
        object=clipped(name, _SHOWN_CHARS),
    )


def _unknown(tool: str) -> Act:
    return Act(
        fact=words.UNKNOWN_TOOL.format(tool=quoted(tool, _KEY_CHARS * 3)),
        line=words.line(f"use the tool {on_card(tool, _KEY_CHARS * 3)}"),
        ask="use the tool",
        object=tool,
        unread=True,
    )


_READERS: dict[str, Callable[[str, dict[str, Any], Seen | None], Act | None]] = {
    **dict.fromkeys(words.CLICKS, _click),
    "type_text": _typing,
    "set_value": _setting,
    "press_key": _pressing,
    "hotkey": _pressing,
    "scroll": _scrolling,
    "launch_app": _launching,
}


def _target(arguments: dict[str, Any], seen: Seen | None) -> _Target | None:
    """What the call names it acts on; None where it names nothing."""
    token = arguments.get("element_token")
    if isinstance(token, str):
        found = seen.element(token) if seen else None
        return _named(*found) if found else _NOBODYS
    if "element_index" in arguments:
        # A number in the driver's newest look at the window, which may be one that was
        # never kept here, such as another chat's.
        return _NOBODYS
    return _A_POINT if "x" in arguments or "y" in arguments else None


def _named(look: Look, control: Control) -> _Target:
    role = words.role_words(control.role)
    if not control.label:
        nameless = f"a {role} without a name"
        return _Target(
            judge=f"a {role} that has no name", card=nameless, ask=nameless, look=look
        )
    return _Target(
        judge=f"the {role} {quoted(control.label, _JUDGED_CHARS)}",
        card=f"the {role} {on_card(control.label, _SHOWN_CHARS)}",
        ask=f"the {role}",
        object=clipped(control.label, _SHOWN_CHARS),
        look=look,
    )


def _holding(modifiers: Any) -> tuple[str, str] | None:
    """The keys held down while it clicks, to the judge and to the person; None where
    they can't be read."""
    if not modifiers:
        return "", ""
    keys = _keys(modifiers)
    if keys is None:
        return None
    return f" while holding {keys[0]}", f" while holding {keys[1]}"


def _keys(names: Any) -> tuple[str, str] | None:
    """To the judge and to the person, joined with "+"."""
    if not isinstance(names, list) or not names:
        return None
    if not all(isinstance(name, str) and name for name in names):
        return None
    judged = [words.key_name(name) or quoted(name, _KEY_CHARS) for name in names]
    shown = [words.key_name(name) or on_card(name, _KEY_CHARS) for name in names]
    return "+".join(judged), "+".join(shown)

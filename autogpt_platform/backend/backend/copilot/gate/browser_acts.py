"""The things that a browser call can do on a page, in the words that both browser tools
share: how each is put to a judge and to a person, what a key does, and what an act leaves
the focus on.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.copilot.typed_keys import presses_a_key

from .seen_page import Control

# What types or picks something, which a later click may send.
_TYPING = frozenset({"fill", "type", "select", "check", "uncheck"})
# What may send it, or open something.
_CLICKING = frozenset({"click", "dblclick"})
_LEAVING = frozenset({"goto", "back", "forward", "reload"})
# Keys that only move about a page, and those that also pick something in a list.
_MOVING_KEYS = frozenset({"end", "escape", "home", "pagedown", "pageup", "tab"})
_PICKING_KEYS = frozenset({"arrowdown", "arrowleft", "arrowright", "arrowup"})
# In a field to type in, these pick a suggestion or close the list of them. Enter then
# goes to the field all the same. Elsewhere escape can close what holds the field.
_KEEPING_THE_FIELD = {
    "textbox": _PICKING_KEYS,
    "searchbox": _PICKING_KEYS | {"escape"},
    "combobox": _PICKING_KEYS | {"escape"},
}


class Act(BaseModel):
    """One thing that a call does on the page."""

    model_config = ConfigDict(frozen=True)

    verb: str
    # The ref it acts on ("@e12"). Any other way to name a thing can't be looked up.
    target: str = ""
    # What it types, picks, presses or opens.
    text: str = ""

    @property
    def key(self) -> str:
        """The key that it presses, if it does."""
        if self.verb != "press":
            return ""
        return self.text.lower().removeprefix("shift+")

    @property
    def bare_key(self) -> str:
        """The same, where it doesn't say on what."""
        return "" if self.target else self.key

    @property
    def types(self) -> bool:
        """It leaves something on the page that a later click may send, as a letter or
        the delete key does in a field."""
        if self.verb == "press":
            return self.key not in _MOVING_KEYS | {"enter"}
        return self.verb in _TYPING


class Verb(BaseModel):
    """How an act is put. ``{it}`` is what it acts on, ``{text}`` what it types."""

    # To the judge, who reads the call beside it.
    fact: str
    # To the person: in a headline, before what it acts on, and as a line of its own.
    ask: str
    line: str
    on_control: bool = True
    # It types nothing, so that Jev's word on it may be enough.
    light: bool = True


def _moves(words: str) -> Verb:
    line = f"{words[:1].upper()}{words[1:]}."
    return Verb(fact=words, ask=words, line=line, on_control=False)


VERBS = {
    "click": Verb(fact="click on {it}", ask="click", line="Click {it}."),
    "dblclick": Verb(
        fact="double-click on {it}", ask="double-click", line="Double-click {it}."
    ),
    "hover": Verb(fact="point at {it}", ask="point at", line="Point at {it}."),
    **{
        verb: Verb(
            fact="type the text in the call into {it}",
            ask="type into",
            line="Type {text} into {it}.",
            light=False,
        )
        for verb in ("fill", "type")
    },
    "select": Verb(
        fact="pick the option in the call in {it}",
        ask="choose in",
        line="Choose {text} in {it}.",
        light=False,
    ),
    "check": Verb(fact="tick {it}", ask="tick", line="Tick {it}.", light=False),
    "uncheck": Verb(fact="untick {it}", ask="untick", line="Untick {it}.", light=False),
    "goto": Verb(
        fact="go to the address in the call",
        ask="go to",
        line="Go to {text}.",
        on_control=False,
    ),
    "press": Verb(
        fact="press the key {text}", ask="press", line="Press {text}.", on_control=False
    ),
    "cookies_clear": _moves("delete the browser's cookies").model_copy(
        update={"light": False}
    ),
    "open": _moves("open the browser"),
    "scroll": _moves("scroll"),
    "wait": _moves("wait"),
    "back": _moves("go back"),
    "forward": _moves("go forward"),
    "reload": _moves("reload the page").model_copy(
        update={
            "fact": "reload the page, which sends again what the last click or key sent",
            "light": False,
        }
    ),
    **{verb: _moves("read the page") for verb in ("state", "look", "get_text")},
}
# What a key does is the key's to say, whatever it is pressed on.
PRESS_ON = Verb(
    fact="press the key {text} on {it}",
    ask="press {text} on",
    line="Press {text} on {it}.",
    light=False,
)


def acts_of(actions: Any) -> list[Act]:
    """``desktop_browser``'s list of actions. One of another shape is an act that nobody
    can read; the tool refuses the call too."""
    if not isinstance(actions, list):
        return []
    return [
        _act(each) if isinstance(each, dict) else Act(verb="unknown")
        for each in actions
    ]


def _act(action: dict[str, Any]) -> Act:
    verb = str(action.get("action") or "")
    if verb == "click" and action.get("kind") == "double":
        verb = "dblclick"
    given = (action.get(key) for key in ("text", "value", "key", "url"))
    text = next((value for value in given if isinstance(value, str)), "")
    ref = str(action.get("ref") or "").removeprefix("@")
    return Act(verb=verb, target=f"@{ref}" if ref else "", text=text)


def is_enter(act: Act) -> bool:
    return act.bare_key == "enter"


def is_picking(act: Act) -> bool:
    return act.bare_key in _PICKING_KEYS


def presses_keys(act: Act) -> bool:
    """It is more than typing, and nobody can say what it presses."""
    return act.verb == "type" and presses_a_key(act.text)


def moves_about(act: Act) -> bool:
    """It acts on no thing that anybody would have to name."""
    if act.verb == "press":
        return act.bare_key in _MOVING_KEYS | _PICKING_KEYS
    verb = VERBS.get(act.verb)
    return verb is not None and not verb.on_control


def may_send(act: Act) -> bool:
    """It may send what was typed, open something or change it."""
    if act.verb == "press":
        return not moves_about(act)
    return act.verb in _CLICKING or act.verb == "reload"


def leaves_the_page(act: Act) -> bool:
    return act.verb in _LEAVING


def next_focus(
    focus: Control | None, act: Act, control: Control | None
) -> Control | None:
    """What Enter would press after ``act``, on ``control`` where it names one: a field that
    was typed into or clicked. None for anything else, as a menu's button gives the focus
    to the menu, and once a key may have moved on from the field."""
    if act.verb in _TYPING | _CLICKING:
        is_field = control is not None and control.role in _KEEPING_THE_FIELD
        return control if is_field else None
    if act.verb == "press":
        kept_by = _KEEPING_THE_FIELD.get(focus.role, frozenset()) if focus else ()
        return focus if act.bare_key in kept_by else None
    return None if leaves_the_page(act) else focus

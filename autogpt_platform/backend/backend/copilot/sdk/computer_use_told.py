"""What the tuned judge is told of a computer-use call (``gate/told.py``): that it acts on
the person's own computer, in which window, what each action does in plain words, and
the newest screenshot of that computer to look at beside it.

A call that the judge can't read the target of is told as such, and may not be made
light of (``Told.floor``). The judge still decides it.
"""

from typing import Any

from backend.blocks._preview import ChangePreview
from backend.copilot.gate.told import Told, fitted, quoted

from . import computer_use_words as words
from .computer_use_acts import Act, acts_of
from .computer_use_approval import CALL_ARGUMENTS, Computer
from .computer_use_seen import Seen, Window, whole

# As much of a name as the judge reads.
_NAME_CHARS = 200
# A card whose lines leave some of what is typed out shows the arguments too.
_SAID_IN_LINES = [name for name in CALL_ARGUMENTS if name != "arguments"]


def computer_told(
    tool: str, arguments: dict[str, Any], seen: Seen | None, computer: Computer
) -> Told:
    """``seen`` is what the computer showed this chat, None where it can't be read."""
    acts = acts_of(tool, arguments, seen)
    facts, left_out = fitted(
        [
            words.WHOSE.format(named=_named(computer)),
            *_where(arguments, acts, seen),
            *[f"It will {act.fact}." for act in acts],
            *_screenshot(seen),
        ]
    )
    return Told(
        kind="computer",
        facts=facts,
        on_card=tuple(act.line for act in acts),
        unread=left_out or any(act.unread for act in acts),
        light=all(act.light for act in acts),
        screenshot=seen.screenshot if seen else None,
        call_preview=_preview(acts, computer),
    )


def _named(computer: Computer) -> str:
    return f" {quoted(computer.shown, _NAME_CHARS)}" if computer.shown else ""


def _where(arguments: dict[str, Any], acts: list[Act], seen: Seen | None) -> list[str]:
    """The window the call names, or the one whose element it acts on."""
    window_id, pid = whole(arguments.get("window_id")), whole(arguments.get("pid"))
    look = next((act.look for act in acts if act.look), None)
    if window_id is None and look is not None:
        window_id, pid = look.window_id, pid or look.pid
    if window_id is None and pid is None:
        return []
    window = (seen.window(window_id) if seen else None) or Window()
    app = window.app or (seen.app_of(pid) if seen else "")
    said = _window_words(window.title, app)
    return [f"It acts in {said}." if said else words.NO_WINDOW]


def _screenshot(seen: Seen | None) -> list[str]:
    if seen is None or seen.screenshot is None:
        return []
    window = seen.window(seen.screenshot_of) or Window()
    said = _window_words(window.title, window.app)
    return [words.SCREENSHOT.format(of=f", of {said}" if said else "")]


def _window_words(title: str, app: str) -> str:
    named = f"the window {quoted(title, _NAME_CHARS)}" if title else "a window"
    if app:
        return f"{named} of the app {quoted(app, _NAME_CHARS)}"
    return named if title else ""


def _preview(acts: list[Act], computer: Computer) -> ChangePreview:
    """In rows and notifications a headline stands without the card's lines."""
    where = f"On {computer.where},"
    covers = _SAID_IN_LINES if any(act.is_cut for act in acts) else CALL_ARGUMENTS
    if len(acts) > 1:
        return ChangePreview(ask=f"{where} do {len(acts)} things", covers=covers)
    (act,) = acts
    return ChangePreview(ask=f"{where} {act.ask}", object=act.object, covers=covers)

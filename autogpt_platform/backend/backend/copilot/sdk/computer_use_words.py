"""The words in which the tuned judge and the person on a card are told what a
computer-use call does (``computer_use_acts``, ``computer_use_told``). Each list and each
sentence is here once, to be tuned on the real desktop.

The judge's sentences follow "It will". What the person reads is a line of its own.
"""

import re

# They change nothing, so Jev's word on one is enough (``Told.light``).
LOOKS: dict[str, str] = {
    "get_window_state": "look at a window: what it shows and what it calls its elements",
    "get_desktop_state": "take a screenshot of the whole desktop",
    "list_windows": "list the open windows",
    "list_apps": "list the apps",
    "get_screen_size": "read the size of the screen",
    "get_cursor_position": "read where the mouse pointer is",
    "zoom": "look closer at part of a window",
}
# Clicks on an element, and what a click with another button, or more often, is.
CLICKS: dict[str, str] = {
    "click": "click",
    "double_click": "double-click",
    "right_click": "right-click",
}
BUTTONS = {"right": "right-click", "middle": "middle-click"}
COUNTS = {2: "double-click", 3: "triple-click"}
# Calls that act on nothing that has to be named.
MOVES: dict[str, str] = {
    "bring_to_front": "bring a window to the front",
    "move_cursor": "move the mouse pointer",
    "set_window_frame": "move or resize a window",
}
SCROLLS = frozenset({"up", "down", "left", "right"})
# The driver's word for a kind of element, as a person says it. Any other is split where
# its words begin: "MenuItem" is a "menu item".
ROLE_WORDS: dict[str, str] = {
    "edit": "text field",
    "hyperlink": "link",
    "static text": "text",
    "checkbox": "check box",
    "combobox": "combo box",
}
KEY_NAMES: dict[str, str] = {
    **dict.fromkeys(("return", "enter"), "Enter"),
    **dict.fromkeys(("escape", "esc"), "Esc"),
    **dict.fromkeys(("ctrl", "control"), "Ctrl"),
    **dict.fromkeys(("cmd", "command"), "Cmd"),
    **dict.fromkeys(("win", "windows"), "Win"),
    "pageup": "Page Up",
    "pagedown": "Page Down",
    **{
        name: name.title()
        for name in (
            *("tab", "space", "delete", "backspace", "home", "end", "up", "down"),
            *("left", "right", "shift", "alt", "option", "super"),
        )
    },
}

# Keys that only move about a window, pressed alone or with Shift. Any other key acts
# on whatever has the focus, which no look says.
MOVING_KEYS = frozenset(
    {"tab", "escape", "esc", "home", "end", "pageup", "pagedown"}
    | {"up", "down", "left", "right"}
)
MOVES_ABOUT = ", which only moves about the window"

# What nobody can tell of what an act lands on, said after the rest of it.
LANDS = ", so what it lands on isn't known"
KEYS_LAND = (
    " in whatever has the focus, which isn't known, so what the keys do isn't known "
    "either"
)
# What an act lands on where no look names it: to the judge, and to the person.
NOBODYS = (
    "an element that no look at a window gave a name",
    "an element nobody can name",
)
A_POINT = ("a point in the window that names no element", "a point in the window")
THE_FOCUS = ("whatever has the focus, which isn't known", "whatever has the focus")
STEPS_UNREAD = (
    "take steps that can't be read, so what they do isn't known",
    "take steps nobody can read",
)
UNKNOWN_TOOL = (
    "use the tool {tool}, which the platform can't read, so what it does isn't known"
)

# Of the call as a whole, to the judge.
WHOSE = (
    "It acts on the person's own computer{named}, with computer use: it sees the screen "
    "and works the mouse and keyboard there, outside the folders they shared."
)
SCREENSHOT = (
    "Beside these facts is the screenshot that the assistant last took on that "
    "computer{of}, before this call: the screen may have changed since."
)
NO_WINDOW = "Which window it acts in isn't known."

_LETTER_OR_F_KEY = re.compile(r"[a-z0-9]|f[0-9]{1,2}")


def role_words(role: str) -> str:
    """ "AXButton" and "Button" are a "button"."""
    bare = role[2:] if re.fullmatch(r"AX[A-Z].*", role) else role
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", bare).lower()
    return ROLE_WORDS.get(words, words) or "element"


def key_name(name: str) -> str | None:
    """A key as a person names it; None for one that isn't in the list."""
    lowered = name.lower()
    if lowered in KEY_NAMES:
        return KEY_NAMES[lowered]
    return lowered.upper() if _LETTER_OR_F_KEY.fullmatch(lowered) else None


def line(said: str) -> str:
    """A line of a card."""
    return f"{said[:1].upper()}{said[1:]}."

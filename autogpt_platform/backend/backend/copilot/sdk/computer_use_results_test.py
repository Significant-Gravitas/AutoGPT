"""What Otto is told beside a computer-use tool's own description."""

from typing import Any

import pytest

from backend.copilot.sdk.computer_use_results import catalog_view

_NOTED = ("press_key", "set_value", "type_text")
_OTHERS = ("click", "get_window_state", "hotkey", "run_steps", "scroll")
_CATALOG = {
    "driver": {"name": "cua-driver", "version": "0.38.0", "runtime": "direct"},
    "instructions": "cua-driver: background GUI automation.",
    "tools": [
        {
            "name": name,
            "description": f"What {name} does.",
            "input_schema": {"type": "object"},
        }
        for name in (*_NOTED, *_OTHERS)
    ],
}

# Word for word: these sentences are what Otto reads, so a change to one is a
# change to what it is told.
_ON_EVERY_SYSTEM = {
    "press_key": (
        "In a web form, Return or Enter in a one-line text field sends the form. "
        "Never press it in a form you were not asked to send."
    ),
}
_ON_A_MAC = {
    "press_key": (
        f"{_ON_EVERY_SYSTEM['press_key']} "
        "On a Mac it also sends the form from a checkbox or a closed pop-up menu; "
        "Space does not. So never press Return to choose from a pop-up menu: use "
        "`type_text` on the menu's element, or the arrow keys and Space in a menu "
        "that is open. Escape closes an open menu."
    ),
    "set_value": (
        "Not for a web page in Safari: with Safari's settings as they come the "
        "call fails on a pop-up menu, and on a text field it writes nothing. Use "
        "`type_text` on the element for both."
    ),
    "type_text": (
        "In a web page, pass the field's `element_token`: with `x`,`y` the text "
        "does not reach the field. On a web page's pop-up menu, the option's first "
        "letters typed in one call on the menu's `element_token` choose it without "
        "opening the menu; read the value afterwards. After `type_text "
        "incomplete`, read the field: the lost character can be the first, so "
        "clear the field and type the whole text again, not only the rest."
    ),
}
_OFF_A_MAC = ["linux", "windows", "wsl2", ""]


def _notes(entries: list[dict[str, Any]]) -> dict[str, str]:
    return {entry["name"]: entry["note"] for entry in entries if "note" in entry}


def test_on_a_mac_each_tool_carries_its_own_note_and_no_other_tool_has_one():
    view = catalog_view(_CATALOG, [], "darwin")

    assert _notes(view["tools"]) == _ON_A_MAC


@pytest.mark.parametrize("platform", _OFF_A_MAC)
def test_off_a_mac_only_what_holds_in_any_browser_is_told(platform: str):
    view = catalog_view(_CATALOG, [], platform)

    assert _notes(view["tools"]) == _ON_EVERY_SYSTEM


def test_a_caller_that_names_no_system_gets_what_every_system_is_told():
    view = catalog_view(_CATALOG, [])

    assert _notes(view["tools"]) == _ON_EVERY_SYSTEM


def test_a_tool_without_a_note_keeps_its_entry_as_it_was():
    view = catalog_view(_CATALOG, ["click"], "darwin")

    assert view["tools"][len(_NOTED)] == {
        "name": "click",
        "summary": "What click does.",
    }
    assert view["schemas"]["click"] == {
        "description": "What click does.",
        "input_schema": {"type": "object"},
    }


@pytest.mark.parametrize(
    "platform, expected",
    [("darwin", _ON_A_MAC), *((platform, _ON_EVERY_SYSTEM) for platform in _OFF_A_MAC)],
)
def test_a_full_schema_carries_the_note_beside_the_drivers_description(
    platform: str, expected: dict[str, str]
):
    """The driver's whole description is where it recommends what the note
    says does not work, so the note is returned with it."""
    view = catalog_view(_CATALOG, [*_NOTED, *_OTHERS], platform)

    schemas = [{"name": name, **schema} for name, schema in view["schemas"].items()]
    assert _notes(schemas) == expected
    assert view["schemas"]["press_key"]["description"] == "What press_key does."

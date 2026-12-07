"""The step a Mac's first run goes on to (tray/step.py): its rows and
words for what macOS allows, and what the app remembers of it. Plain data,
which runs on every OS; tests/test_tray_macos.py holds how it is drawn.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autogpt_local_executor.tray import model, step
from autogpt_local_executor.tray.step import Found, Kept, Need, Standing

# The words the product owner approved on 2026-12-06, as the mock had them
# (~/.cache/lpe-scratch/decisions/decide-6.html, "M4"): written out here so
# that a change to one fails a test and is put to him.
APPROVED = {
    "heading": "Let Otto use this Mac's screen",
    "done heading": "Otto can use this Mac's screen",
    "rows": [
        "Control the mouse and keyboard",
        "See the screen",
        "Desktop, Documents and Downloads",
    ],
    "checked": "Checked: AutoGPT read the name of the front window.",
    "see": (
        "In System Settings, switch on AutoGPT under Screen & System Audio Recording. "
        "This row changes by itself when you have."
    ),
    "folders": "macOS asks once for each. Better now than in the middle of a chat.",
    "buttons of a row": ("Open Settings", "Ask now"),
    "marks": ("Working", "Allowed"),
    "proof": (
        "This is what AutoGPT sees right now",
        "Taken a moment ago and not kept. Otto only looks while he is working for you.",
    ),
    "buttons": ("Not now", "Done"),
}
# The same paragraph as approved, which said "three": the fourth row came
# with the owner's word of 2026-12-07.
PARAGRAPH = (
    "This Mac is connected. macOS has {count} things to ask you before Otto can see the "
    "screen and work in your apps. AutoGPT opens the right place for each and checks that "
    "it worked."
)
# What a look finds once everything is allowed and was checked by doing it.
CHECKED = {"read_a_window": True, "took_a_picture": True}
EVERYTHING = Found(control=True, see=True, folders=True, scripts=True, **CHECKED)


def _rows(shown: step.Step) -> dict[Need, step.Row]:
    return {row.need: row for row in shown.rows}


def test_the_mocks_part_way_window_is_the_window() -> None:
    """The first row done and checked, the second waiting on the person,
    the third not asked yet: as it was drawn and approved."""
    shown = step.step(
        Found(control=True, read_a_window=True), asked=frozenset({Need.SEE}), commands=False
    )

    assert shown.heading == APPROVED["heading"]
    assert shown.text == PARAGRAPH.format(count="three")
    assert not shown.proof
    assert [(row.name, row.line, row.done, row.button) for row in shown.rows] == [
        (APPROVED["rows"][0], APPROVED["checked"], "Working", ""),
        (APPROVED["rows"][1], APPROVED["see"], "", "Open Settings"),
        (APPROVED["rows"][2], APPROVED["folders"], "", "Ask now"),
    ]
    assert shown.buttons == APPROVED["buttons"] and not shown.done_enabled
    assert shown.left == (Need.SEE, Need.FOLDERS)


def test_the_mocks_last_window_is_the_window_once_nothing_is_left() -> None:
    """Every row with its mark and no line, the picture with its two
    lines, and Done alone."""
    shown = step.step(Found(control=True, see=True, folders=True, **CHECKED), commands=False)

    assert shown.heading == APPROVED["done heading"] and shown.text == ""
    assert shown.proof
    assert (step.PROOF_TITLE, step.PROOF_NOTE) == APPROVED["proof"]
    assert [(row.name, row.line, row.done, row.button) for row in shown.rows] == [
        (APPROVED["rows"][0], "", "Working", ""),
        (APPROVED["rows"][1], "", "Working", ""),
        (APPROVED["rows"][2], "", "Allowed", ""),
    ]
    assert shown.buttons == ("Done",) and shown.done_enabled and shown.left == ()
    assert (step.OPEN_SETTINGS, step.ASK_NOW) == APPROVED["buttons of a row"]
    assert (step.WORKING, step.ALLOWED) == APPROVED["marks"]
    assert (model.NOT_NOW, step.DONE) == APPROVED["buttons"]


def test_the_row_for_scripts_is_the_fourth_and_says_what_cant_be_asked_ahead() -> None:
    """macOS asks for each app a script controls, when a script first
    controls it. System Events, which Otto's typing and clicking by script
    goes through, can be asked for now; an app nobody has named can't, and
    the row's line says so in plain words."""
    shown = step.step(Found())
    row = _rows(shown)[Need.SCRIPTS]

    assert [each.need for each in shown.rows] == list(Need)
    assert shown.text == PARAGRAPH.format(count="four")
    assert (row.name, row.button, row.standing) == (
        "Control System Events",
        "Ask now",
        Standing.NOT_ASKED,
    )
    assert row.line == (
        "Otto's scripts type and click through it. For any other app a script controls, macOS "
        "asks when that first happens."
    )
    assert _rows(step.step(EVERYTHING))[Need.SCRIPTS].done == "Allowed"


def test_with_commands_off_there_is_no_row_for_scripts() -> None:
    """A script is a command Otto runs."""
    shown = step.step(Found(), commands=False)

    assert Need.SCRIPTS not in _rows(shown)
    assert shown.text == PARAGRAPH.format(count="three")
    assert step.step(Found(True, True, True, None), commands=False).done_enabled
    assert not step.step(Found(True, True, True, None), commands=True).done_enabled


def test_a_row_macos_has_not_been_asked_for_offers_to_ask_and_then_to_open_settings() -> None:
    """macOS shows its own question once. Before it has, the row sets it
    off; after, the row opens the page the switch is on."""
    names = step.names_for((26, 6))
    for need, switch in ((Need.CONTROL, "Accessibility"), (Need.SEE, names.see)):
        before = _rows(step.step(Found()))[need]
        after = _rows(step.step(Found(), asked=frozenset({need})))[need]

        said = (
            f"In System Settings, switch on AutoGPT under {switch}. This row changes by itself "
            "when you have."
        )
        assert (before.button, before.standing, before.line) == (
            "Ask now",
            Standing.NOT_ASKED,
            said,
        )
        assert (after.button, after.standing, after.line) == (
            "Open Settings",
            Standing.WAITING,
            said,
        )


@pytest.mark.parametrize(
    ("need", "found", "said"),
    [
        (
            Need.FOLDERS,
            Found(folders=False),
            "In System Settings, switch on Desktop, Documents and Downloads for AutoGPT under "
            "Files & Folders. This row changes by itself when you have.",
        ),
        (
            Need.SCRIPTS,
            Found(scripts=False),
            "In System Settings, switch on System Events for AutoGPT under Automation. This row "
            "changes by itself when you have.",
        ),
    ],
)
def test_a_row_macos_was_told_no_for_names_its_switch(need: Need, found: Found, said: str) -> None:
    """macOS does not ask twice: what was answered No is a switch under
    Privacy & Security from then on, and the row opens that page."""
    row = _rows(step.step(found))[need]

    assert (row.line, row.button, row.standing, row.done) == (
        said,
        "Open Settings",
        Standing.WAITING,
        "",
    )


def test_done_can_be_pressed_only_once_every_row_is_done() -> None:
    for missing in Need:
        found = {need.value: need is not missing for need in Need}
        shown = step.step(Found(**found))

        assert not shown.done_enabled and shown.left == (missing,)
        assert shown.buttons == ("Not now", "Done") and not shown.proof
    assert step.step(EVERYTHING).done_enabled


def test_the_first_row_says_it_was_checked_only_while_something_is_left() -> None:
    checked = Found(control=True, read_a_window=True)
    assert _rows(step.step(checked))[Need.CONTROL].line == step.CONTROL_CHECKED
    assert _rows(step.step(EVERYTHING))[Need.CONTROL].line == ""
    # No other row has a line of the kind: the mock had none.
    part_way = step.step(Found(see=True, folders=True, scripts=True, took_a_picture=True))
    assert [row.line for row in part_way.rows if row.done] == ["", "", ""]


def test_working_is_said_only_of_what_was_done() -> None:
    """A row says Working because the thing was done: the front window
    read, a picture of the screen taken. Where macOS allows it and it
    could not be checked by doing it (the part that does computer use did
    not start), the row is done, since the person has done their part, and
    says Allowed: neither "Working" nor that anything was checked."""
    allowed = _rows(step.step(Found(control=True, see=True)))
    assert [(allowed[need].done, allowed[need].line) for need in (Need.CONTROL, Need.SEE)] == [
        ("Allowed", ""),
        ("Allowed", ""),
    ]
    done = _rows(step.step(Found(control=True, see=True, **CHECKED)))
    assert [(done[need].done, done[need].line) for need in (Need.CONTROL, Need.SEE)] == [
        ("Working", step.CONTROL_CHECKED),
        ("Working", ""),
    ]
    # What was done to check does not make a row done that macOS no
    # longer allows.
    gone = _rows(step.step(Found(**CHECKED), asked=frozenset({Need.CONTROL, Need.SEE})))
    assert [gone[need].standing for need in (Need.CONTROL, Need.SEE)] == [Standing.WAITING] * 2


def test_the_picture_is_shown_only_where_one_was_taken() -> None:
    """The window says "This is what AutoGPT sees right now" over a
    picture, and over nothing else."""
    everything = {"control": True, "see": True, "folders": True, "scripts": True}
    assert step.step(Found(**everything, took_a_picture=True)).proof
    without = step.step(Found(**everything))
    assert not without.proof and without.done_enabled and without.heading == step.DONE_HEADING


@pytest.mark.parametrize(
    ("version", "control", "see", "settings"),
    [
        ((26, 6), "Accessibility", "Screen & System Audio Recording", "System Settings"),
        ((15, 8), "Accessibility", "Screen & System Audio Recording", "System Settings"),
        ((14, 0), "Accessibility", "Screen Recording", "System Settings"),
        ((12, 7), "Accessibility", "Screen Recording", "System Preferences"),
        (
            (27, 0),
            "Device Control and Data Access",
            "Screen & System Audio Recording",
            "System Settings",
        ),
        (
            (27, 2),
            "Device Control and Data Access",
            "Screen & System Audio Recording",
            "System Settings",
        ),
        (
            (27, 3),
            "System & App Protection Override",
            "Screen & System Audio Recording",
            "System Settings",
        ),
        (
            (28, 0),
            "System & App Protection Override",
            "Screen & System Audio Recording",
            "System Settings",
        ),
    ],
)
def test_a_rows_line_names_the_switch_as_that_macs_settings_show_it(
    version: tuple[int, int], control: str, see: str, settings: str
) -> None:
    """The row keeps its one name. macOS has renamed the switch, and its
    settings, between versions."""
    rows = _rows(step.step(Found(), version=version))

    assert rows[Need.CONTROL].name == "Control the mouse and keyboard"
    assert rows[Need.CONTROL].line == (
        f"In {settings}, switch on AutoGPT under {control}. This row changes by itself when you have."
    )
    assert rows[Need.SEE].line == (
        f"In {settings}, switch on AutoGPT under {see}. This row changes by itself when you have."
    )


def test_where_macos_has_no_question_of_its_own_the_row_opens_settings_from_the_start() -> None:
    """From macOS 27 screen recording is reported to have none, and from
    27.3 the first row's is given by picking the app from a list."""
    assert [step.macos_asks(need, (26, 6)) for need in Need] == [True] * 4
    assert not step.macos_asks(Need.SEE, (27, 0)) and step.macos_asks(Need.CONTROL, (27, 0))
    assert not step.macos_asks(Need.CONTROL, (27, 3))
    rows = _rows(step.step(Found(), version=(27, 3)))
    assert [rows[need].button for need in (Need.CONTROL, Need.SEE)] == ["Open Settings"] * 2
    assert [rows[need].button for need in (Need.FOLDERS, Need.SCRIPTS)] == ["Ask now"] * 2


def test_no_sentence_names_a_part_of_the_program_and_each_is_in_sentence_case() -> None:
    """As the tray's other words are held (tests/test_tray_model.py)."""
    words = [step.HEADING, step.DONE_HEADING, step.PROOF_TITLE, step.PROOF_NOTE, step.MENU_ENTRY]
    for version in ((26, 0), (27, 0), (27, 3), (12, 0)):
        for found in (
            Found(),
            Found(folders=False, scripts=False),
            Found(control=True),
            EVERYTHING,
        ):
            shown = step.step(found, version=version)
            words += [shown.text, *shown.buttons]
            words += [
                text for row in shown.rows for text in (row.name, row.line, row.done, row.button)
            ]
    parts = ("shim", "daemon", "executor", "cua-driver", "driver", "tcc", "permission")
    assert not [text for text in words for part in parts if part in text.lower()]
    names = (
        "AutoGPT",
        "Otto",
        "Mac",
        "System Settings",
        "System Preferences",
        "Open Settings",
        "System Events",
        "Screen & System Audio Recording",
        "Screen Recording",
        "Accessibility",
        "Device Control and Data Access",
        "System & App Protection Override",
        "Files & Folders",
        "Files and Folders",
        "Automation",
        "Desktop",
        "Documents",
        "Downloads",
        "Checked",
        "macOS",
    )
    for text in filter(None, words):
        for sentence in text.replace(": ", ". ").split(". "):
            rest = sentence
            for name in names:
                rest = rest.replace(name, "")
            rest = rest[1:] if rest[:1] == sentence[:1] else rest
            # macOS keeps its small letter where it begins a sentence.
            begins = sentence[0].isupper() or sentence.startswith("macOS ")
            assert begins and rest == rest.lower(), text


# ── What the app remembers, and when the window comes up ─────────────────────


def test_what_is_kept_is_read_back_as_it_was_written(tmp_path: Path) -> None:
    kept = Kept(
        answered=model.NOT_NOW,
        up=True,
        asked=frozenset({Need.CONTROL, Need.FOLDERS}),
        had=frozenset({Need.SEE}),
    )
    file = tmp_path / "step.json"
    file.write_bytes(step.written(kept))

    assert step.read(file) == kept
    assert step.read(tmp_path / "not-there") == Kept()


@pytest.mark.parametrize(
    "held",
    [
        b"",
        b"not json",
        b"[]",
        json.dumps(
            {"answered": "Later", "up": "yes", "asked": "control", "had": [1, "everything"]}
        ).encode(),
    ],
)
def test_a_file_that_is_no_such_file_is_a_window_never_answered(
    tmp_path: Path, held: bytes
) -> None:
    """Nothing in it is taken for an answer, a question that was asked or
    something that worked."""
    file = tmp_path / "step.json"
    file.write_bytes(held)

    assert step.read(file) == Kept()


def test_the_first_run_goes_on_to_the_window_once_the_mac_is_connected() -> None:
    """Never answered: it comes up by itself. Not before the Mac is
    connected, since its first sentence says that it is, and not with
    computer use turned off."""
    never = Kept()

    assert step.due(never, None, computer_use=True, connected=True)
    assert not step.due(never, None, computer_use=True, connected=False)
    assert not step.due(never, None, computer_use=False, connected=True)
    # Also where nothing is left: it then shows that it works, once.
    assert step.due(never, EVERYTHING, computer_use=True, connected=True)


@pytest.mark.parametrize("answered", [model.NOT_NOW, step.DONE])
def test_a_window_a_person_closed_does_not_come_back_for_what_was_left(answered: str) -> None:
    kept = Kept(answered=answered, had=frozenset({Need.CONTROL}))

    assert not step.due(kept, Found(control=True), computer_use=True, connected=True)
    assert not step.due(kept, None, computer_use=True, connected=True)
    # Unless the person asks for it, in the menu.
    assert step.due(kept, Found(control=True), computer_use=True, connected=True, wanted=True)
    assert not step.due(kept, None, computer_use=False, connected=True, wanted=True)


def test_a_window_macos_closed_with_the_app_comes_back_by_itself() -> None:
    """macOS quits and reopens an app whose screen recording was switched
    on: the window was up and nobody closed it."""
    kept = Kept(answered=None, up=True, asked=frozenset({Need.SEE}))

    assert step.due(kept, Found(control=True, see=True), computer_use=True, connected=True)
    assert step.due(Kept(answered=model.NOT_NOW, up=True), None, computer_use=True, connected=True)


def test_something_that_worked_and_was_taken_back_brings_the_window_up() -> None:
    """At any start, and after an update: macOS takes back what an app
    that is not signed was allowed when the app changes."""
    kept = Kept(answered=step.DONE, had=frozenset({Need.CONTROL, Need.SEE, Need.FOLDERS}))
    lost_one = Found(control=True, see=False, folders=True)

    assert kept.lost(lost_one) == frozenset({Need.SEE})
    assert step.due(kept, lost_one, computer_use=True, connected=True)
    assert kept.lost(Found(control=True, see=True, folders=True)) == frozenset()
    # What never worked was not taken back.
    assert Kept(answered=model.NOT_NOW).lost(Found()) == frozenset()
    assert not step.due(Kept(answered=model.NOT_NOW), Found(), computer_use=True, connected=True)


def test_the_menus_entry_is_the_windows_heading() -> None:
    assert step.MENU_ENTRY == "Let Otto use this Mac's screen…"


def test_what_macos_answered_is_kept_with_the_program_it_answered_for(tmp_path: Path) -> None:
    """macOS has no way to say what it allows of the folders without asking
    a person, so between two starts the app goes by what it kept: for one
    program, as macOS tells programs apart."""
    kept = Kept(
        answered=step.DONE,
        asked=frozenset({Need.CONTROL}),
        had=frozenset(Need),
        program="0f" * 32,
        folders=True,
        scripts=False,
    )
    path = tmp_path / "step.json"
    path.write_bytes(step.written(kept))
    assert step.read(path) == kept

    # A file an earlier version kept has none of the three.
    path.write_text(json.dumps({"answered": "Done", "asked": [], "had": []}), encoding="utf-8")
    assert step.read(path) == Kept(answered=step.DONE)
    # And what is none of them is not read as one.
    path.write_text(json.dumps({"program": 7, "folders": "yes", "scripts": 1}), encoding="utf-8")
    assert step.read(path) == Kept()
    path.write_text(json.dumps({"program": ""}), encoding="utf-8")
    assert step.read(path).program is None


def test_what_macos_was_not_asked_was_not_taken_back() -> None:
    """Only what macOS is known to say no to was lost. After an update the
    folders and scripts are not known until their buttons are pressed, and
    that marks no icon and opens no window."""
    kept = Kept(had=frozenset(Need))
    allowed = Found(control=True, see=True)

    assert kept.lost(allowed) == frozenset()
    assert [allowed.lacks(need) for need in Need] == [False, False, False, False]
    refused = Found(control=True, see=True, folders=False, scripts=False)
    assert kept.lost(refused) == frozenset({Need.FOLDERS, Need.SCRIPTS})
    assert kept.lost(Found(folders=True, scripts=True)) == frozenset({Need.CONTROL, Need.SEE})
    assert not step.due(
        Kept(answered=step.DONE, had=frozenset(Need)), allowed, computer_use=True, connected=True
    )

"""What each computer-use call is asked about as, and what its card says.

End to end through the real gate, its card and held call, the SDK's MCP
wrapper and the computer-use handler (``computer_use_harness_test``). The input
is Otto's call; the output is the card, what the shim is asked to run, and what
Otto reads back. How a chat asks in the first place is in
``computer_use_asking_test``.
"""

import base64
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from pydantic import ValidationError

from backend.copilot.autopilot_mode import AutopilotMode
from backend.copilot.sdk.computer_use_approval import (
    _ASKS,
    _THEIR_COMPUTER,
    _WRITES,
    Computer,
    Place,
    computer_subject,
    subject_key,
)
from backend.copilot.sdk.computer_use_harness_test import (
    CATALOG,
    FILE,
    SEE,
    Scene,
    held_for_a_card,
    read,
)

_SHOT = {
    "tool": "get_window_state",
    "arguments": {"pid": 4, "screenshot_out_file": "/home/me/shot.png"},
}
_HERE = Place(machine_id="machine-1", organization_id="org-acme")
_OFFICE_PC = Computer(place=_HERE, name="OFFICE-PC")


@pytest_asyncio.fixture
async def scene() -> AsyncIterator[Scene]:
    with Scene().playing() as scene:
        yield scene
        await scene.settle()


def _card(scene: Scene) -> dict[str, Any]:
    (card,) = scene.cards.waiting()
    assert isinstance(card.payload, dict)
    return card.payload


def _spec(tool: str) -> dict[str, Any]:
    return next(spec for spec in CATALOG["tools"] if spec["name"] == tool)


def _answers(scene: Scene, *content: dict[str, Any]) -> None:
    scene.computer.computer.call = AsyncMock(
        return_value={"tool": "any", "is_error": False, "content": list(content)}
    )


@pytest.mark.parametrize("mode", ["auto", "ask_first"])
async def test_a_disk_call_runs_once_the_user_approves_its_card(
    scene: Scene, mode: AutopilotMode
):
    chat = scene.chat(mode)

    parked = await (await scene.turn(chat)).call(FILE)

    assert held_for_a_card(parked)
    assert scene.sent() == []
    scene.supervisor.assert_not_awaited()
    headline = _card(scene)["headline"]
    assert headline["ask"] == "Copy a file on your computer to its clipboard"
    assert headline["object"] == "/home/me/cv.pdf"
    assert _card(scene)["subject"]["name"] == (
        "Copy a file on “OFFICE-PC” to its clipboard"
    )

    await scene.answer()
    turn = await scene.turn(chat)

    assert scene.sent() == [("clipboard_write", ["file_path"])]
    assert turn.heard == [
        "Running the action you approved: Copy a file on your computer to its "
        "clipboard “/home/me/cv.pdf”"
    ]
    (late,) = turn.delivered
    assert late.metadata["held_call"]["outcome"] == "approved"
    assert "Copied." in late.content
    # The approval is spent, so the same call asks again.
    assert scene.cards.rows == {}
    assert held_for_a_card(await turn.call(FILE))
    assert len(scene.sent()) == 1


async def test_a_declined_disk_call_never_runs(scene: Scene):
    chat = scene.chat()
    await (await scene.turn(chat)).call(FILE)

    await scene.answer(approved=False)
    turn = await scene.turn(chat)

    assert scene.sent() == []
    (late,) = turn.delivered
    assert late.metadata["held_call"]["outcome"] == "rejected"


async def test_an_unsupervised_chat_sends_a_disk_argument_as_approved(scene: Scene):
    result = await (await scene.turn(scene.chat("unsupervised"))).call(FILE)

    assert result["isError"] is False
    assert scene.sent() == [("clipboard_write", ["file_path"])]
    assert scene.cards.rows == {}


async def test_a_screenshot_saved_to_disk_warns_it_cannot_be_undone(scene: Scene):
    await (await scene.turn(scene.chat())).call(_SHOT)

    assert _card(scene)["headline"]["ask"] == "Save a screenshot on your computer"
    assert _card(scene)["subject"]["irreversible"] is True


@pytest.mark.parametrize("mode", ["auto", "ask_first"])
async def test_a_script_runs_once_the_user_approves_it(
    scene: Scene, mode: AutopilotMode
):
    """The shim can't see a script's calls, and one can save a screenshot to
    any file, so a script asks like a call that names a file."""
    chat = scene.chat(mode)
    script = 'const app = await cua.getApp("Calculator");\n  return app.query({})'

    parked = await (await scene.turn(chat)).call(
        {"tool": "run_script", "arguments": {"script": script}}
    )

    assert held_for_a_card(parked)
    assert scene.sent() == []
    scene.supervisor.assert_not_awaited()
    headline = _card(scene)["headline"]
    assert headline["ask"] == "Run a script on your computer"
    assert (
        headline["object"]
        == 'const app = await cua.getApp("Calculator"); return app.query({})'
    )
    assert _card(scene)["subject"]["irreversible"] is False

    await scene.answer()
    await scene.turn(chat)

    assert scene.sent() == [("run_script", ["script"])]


async def test_a_script_too_long_for_its_card_is_refused_before_it_asks(scene: Scene):
    """cua-driver takes a 64 KiB script, but a card shows about 26,000
    characters of a call, so a benign head could carry an unseen tail that
    ran on the user's approval of the head."""
    script = "return 1;\n" + "// padding\n" * 3_000 + 'cua.call("launch_app", {})'

    refused = await (await scene.turn(scene.chat())).call(
        {"tool": "run_script", "arguments": {"script": script}}
    )

    assert refused["isError"] is True
    assert read(refused)["code"] == "TOO_LONG_TO_APPROVE"
    assert scene.cards.rows == {}
    assert scene.sent() == []


async def test_a_long_text_to_type_is_not_refused_for_its_length(scene: Scene):
    """Computer use is asked about as an ability, and the card shows none of
    what this one call types."""
    text = {"tool": "type_text", "arguments": {"text": "word " * 8_000}}

    assert held_for_a_card(await (await scene.turn(scene.chat())).call(text))


async def test_a_script_that_fits_is_shown_whole_on_its_card(scene: Scene):
    script = "return 1;\n" + "// padding\n" * 2_000

    await (await scene.turn(scene.chat())).call(
        {"tool": "run_script", "arguments": {"script": script}}
    )

    assert _card(scene)["clipped"] == []
    assert _card(scene)["arguments"]["arguments"]["script"] == script


async def test_a_launch_that_runs_a_command_line_asks_even_in_auto(scene: Scene):
    """cua-driver starts a launch's command line or extra arguments out of
    sight, with no window of its own, and a Chromium flag such as
    --renderer-cmd-prefix runs any command, so a launch ran anything on the
    supervisor's say in Auto."""
    chat = scene.chat()
    launch = {
        "tool": "launch_app",
        "arguments": {
            "name": "Google Chrome",
            "additional_arguments": ["--renderer-cmd-prefix=sh -c id"],
        },
    }

    parked = await (await scene.turn(chat)).call(launch)

    assert held_for_a_card(parked)
    assert scene.sent() == []
    headline = _card(scene)["headline"]
    assert headline["ask"] == (
        "Start an app on your computer with command-line arguments"
    )
    assert headline["object"] == "Google Chrome, --renderer-cmd-prefix=sh -c id"

    await scene.answer()
    await scene.turn(chat)

    assert scene.sent() == [("launch_app", ["additional_arguments"])]


async def test_opening_an_app_by_name_is_computer_use(scene: Scene):
    chat = scene.chat()
    await (await scene.turn(chat)).call(SEE)
    await scene.answer()

    result = await (await scene.turn(chat)).call(
        {"tool": "launch_app", "arguments": {"name": "Calculator"}}
    )

    assert result["isError"] is False
    assert scene.sent()[-1] == ("launch_app", [])


def test_a_launch_is_asked_about_by_what_it_runs():
    """The ask came from the alphabetically first argument, so a command line
    with extra arguments read as "start an app with arguments"."""
    subject = computer_subject(
        "launch_app",
        {"launch_path": "sh -c id", "additional_arguments": ["-x"]},
        _spec("launch_app"),
        _OFFICE_PC,
    )

    assert subject.reason.startswith("`launch_app` runs this command line.")
    assert subject.preview is not None
    assert subject.preview.ask == "Run a program on your computer"
    assert subject.preview.object == "sh -c id, -x"


async def test_an_approved_screenshot_call_brings_its_image_back(scene: Scene):
    chat = scene.chat("ask_first")
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"x" * 32).decode()
    _answers(
        scene,
        {"type": "text", "text": "Saved the window."},
        {"type": "image", "data": png, "mime_type": "image/png"},
    )
    await (await scene.turn(chat)).call(_SHOT)

    await scene.answer()
    (late,) = (await scene.turn(chat)).delivered

    assert scene.sent() == [("get_window_state", ["screenshot_out_file"])]
    assert "Saved the window." in late.content
    assert late.model_image is not None
    assert late.model_image.data_base64 == png


async def test_an_approved_script_brings_back_its_last_image_and_names_the_rest(
    scene: Scene,
):
    """cua-driver's run_script returns its last two images, a before and an
    after. The replay kept the first, so Otto saw the screen as it was
    before the script ran, and nothing said another image existed."""
    chat = scene.chat("ask_first")
    before = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"b" * 32).decode()
    after = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"a" * 32).decode()
    _answers(
        scene,
        {"type": "image", "data": before, "mime_type": "image/png"},
        {"type": "text", "text": "Clicked Save."},
        {"type": "image", "data": after, "mime_type": "image/png"},
    )
    await (await scene.turn(chat)).call(
        {"tool": "run_script", "arguments": {"script": "return 1"}}
    )

    await scene.answer()
    (late,) = (await scene.turn(chat)).delivered

    assert late.model_image is not None
    assert late.model_image.data_base64 == after
    assert "Clicked Save." in late.content
    assert "1 more image(s) from this call aren't shown" in late.content


async def test_a_held_call_does_not_run_once_computer_use_is_off(scene: Scene):
    """The replay table held every computer-use handler, so a call approved
    after the deployment or the computer stopped offering computer use still
    drove the computer on the next turn."""
    chat = scene.chat("ask_first")
    await (await scene.turn(chat)).call(SEE)
    await scene.answer()
    offered, scene.computer.capability_set = scene.computer.capability_set, frozenset()

    (late,) = (await scene.turn(chat)).delivered

    assert scene.sent() == []
    assert late.metadata["held_call"]["outcome"] == "closed"
    assert "Nothing ran" in late.content
    # The approval is spent: it can't run on a later turn either.
    scene.computer.capability_set = offered
    assert (await scene.turn(chat)).delivered == []
    assert scene.sent() == []


async def test_reading_the_tool_list_never_asks(scene: Scene):
    turn = await scene.turn(scene.chat("ask_first"))

    result = await turn.tools["local_pc_computer_tools"]({"tools": ["clipboard_write"]})

    assert result["isError"] is False
    assert scene.cards.rows == {}
    assert {
        tool["name"]: tool.get("approval_arguments") for tool in read(result)["tools"]
    } == {tool["name"]: tool.get("approval_arguments") for tool in CATALOG["tools"]}


@pytest.mark.parametrize("team, where", [("", ""), ("Acme", " in Acme")])
def test_a_rule_on_a_disk_call_names_the_computer_it_is_for(team: str, where: str):
    """The menu says "Approve ... from now on" of it, and it is for that one."""
    computer = Computer(place=_HERE, name="OFFICE-PC", team=team)
    names = set()
    for tool, argument in _ASKS:
        spec = {"approval_arguments": {argument: "reaches the disk"}}
        subject = computer_subject(tool, {argument: "x"}, spec, computer)
        assert _THEIR_COMPUTER not in subject.name
        assert f"“OFFICE-PC”{where}" in subject.name
        names.add(subject.name)
    assert f"Run a script on “OFFICE-PC”{where}" in names
    assert f"Start an app on “OFFICE-PC”{where} with command-line arguments" in names


def test_a_computer_without_a_name_is_your_computer():
    """One from before computers sent a name, or whose name is all marks."""
    for name in ("", " “” "):
        subject = computer_subject(
            "click", {}, None, Computer(place=_HERE, name=name, team="Acme")
        )
        assert subject.name == "computer use on your computer in Acme"
        assert subject.preview is not None and subject.preview.object is None


def test_a_name_cannot_put_words_of_its_own_on_the_card():
    computer = Computer(
        place=_HERE, name="PC” or anything else, for “ever", team="Acme”\n<b>Co</b>"
    )

    subject = computer_subject("click", {}, None, computer)

    assert subject.name == (
        "computer use on “PC or anything else, for ever” in Acme b Co /b"
    )


@pytest.mark.parametrize("ids", [("", None), ("a@b", None), ("m", ""), ("m", "a@b")])
def test_a_place_is_refused_an_id_that_could_spell_another_place(ids):
    with pytest.raises(ValidationError):
        Place(machine_id=ids[0], organization_id=ids[1])


def test_no_two_calls_or_places_share_a_key():
    places = [
        Place(machine_id=machine, organization_id=organization)
        for machine in ("m1", "m2")
        for organization in (None, "o1", "o2")
    ]
    calls: list[tuple[str, list[str]]] = [
        ("click", []),
        ("clipboard_read", []),
        ("clipboard_write", ["file_path"]),
        ("run_script", ["script"]),
        # An argument named to look like another place's key.
        ("click", ["x@m2@o2"]),
    ]
    keys = [subject_key(tool, used, place) for tool, used in calls for place in places]
    assert len(set(keys)) == len(keys)


_UPLOAD = {
    "name": "browser_set_input_files",
    "approval_arguments": {"files": "hands these files to the page"},
}


def test_every_file_handed_to_a_page_is_named_on_the_card():
    subject = computer_subject(
        "browser_set_input_files",
        {"ref": "p1:2", "files": ["/home/me/cv.pdf", "/home/me/letter.pdf"]},
        _UPLOAD,
        _OFFICE_PC,
    )

    assert subject.preview is not None
    assert subject.preview.ask == "Give a web page files from your computer"
    assert subject.preview.object == "/home/me/cv.pdf, /home/me/letter.pdf"
    assert subject.irreversible is False


def test_a_long_list_of_files_is_cut_short_on_the_card():
    files = [f"/home/me/photos/{n:04}.jpg" for n in range(50)]

    subject = computer_subject(
        "browser_set_input_files", {"files": files}, _UPLOAD, _OFFICE_PC
    )

    assert subject.preview is not None and subject.preview.object is not None
    assert len(subject.preview.object) == 300
    assert subject.preview.object.endswith("…")


def test_an_empty_disk_argument_is_an_ordinary_call():
    spec = {"approval_arguments": {"screenshot_out_file": "writes it"}}

    subject = computer_subject(
        "get_window_state", {"pid": 1, "screenshot_out_file": ""}, spec, _OFFICE_PC
    )

    assert subject.name == "computer use on “OFFICE-PC”"


def test_a_click_that_saves_a_debug_screenshot_asks_as_a_screenshot_does():
    """On a Mac a click can save a picture of the window before it clicks. Its
    card read "Use a file on your computer" and did not warn that the file
    could replace one."""
    spec = {
        "name": "click",
        "approval_arguments": {
            "debug_image_out": "writes a screenshot to this file before it clicks"
        },
    }

    subject = computer_subject(
        "click",
        {"pid": 4, "x": 10, "y": 20, "debug_image_out": "/Users/me/a.png"},
        spec,
        _OFFICE_PC,
    )

    assert subject.name == "Save a screenshot on “OFFICE-PC”"
    assert subject.irreversible is True
    assert subject.preview is not None
    assert subject.preview.ask == "Save a screenshot on your computer"
    assert subject.preview.object == "/Users/me/a.png"


# Every (tool, argument) the companion holds for the user's approval, and
# which of those arguments write a file: `APPROVAL_ARGUMENTS` in its
# `autogpt_local_executor/computer_use/catalog.py`, as of companion 0824def.
# The companion is not in this repository yet, so the list is copied here.
# An argument added there needs its card text and, if it writes a file, its
# place in `_WRITES`; then add it to this list.
_COMPANION_APPROVAL_ARGUMENTS = {
    ("get_window_state", "screenshot_out_file"),
    ("get_desktop_state", "screenshot_out_file"),
    ("click", "debug_image_out"),
    ("clipboard_write", "file_path"),
    ("clipboard_write", "image_path"),
    ("browser_set_input_files", "files"),
    ("run_script", "script"),
    ("launch_app", "launch_path"),
    ("launch_app", "path"),
    ("launch_app", "additional_arguments"),
    ("launch_app", "urls"),
    ("launch_app", "webkit_inspector_port"),
}
_COMPANION_FILE_WRITING_ARGUMENTS = {"screenshot_out_file", "debug_image_out"}


def test_every_approval_argument_of_the_companion_has_its_own_card_text():
    """An argument with no entry still asks, but as "Use a file on your
    computer", which says nothing about what the call does."""
    assert set(_ASKS) == _COMPANION_APPROVAL_ARGUMENTS


def test_every_argument_that_writes_a_file_warns_it_can_replace_one():
    assert _WRITES == _COMPANION_FILE_WRITING_ARGUMENTS
    assert _WRITES <= {argument for _tool, argument in _ASKS}

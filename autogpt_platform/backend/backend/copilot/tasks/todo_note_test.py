"""The note on a to-do list whose step names use a short form, given in the
same turn as the list (the tasks switch stubbed)."""

from unittest.mock import AsyncMock

import pytest

from backend.copilot.tasks import todo_note
from backend.copilot.tasks.todo_note import todo_list_note


def _todos(*names: str) -> dict:
    return {
        "todos": [
            {"content": name, "activeForm": name, "status": "completed"}
            for name in names
        ]
    }


@pytest.fixture
def tasks_on(mocker) -> AsyncMock:
    return mocker.patch.object(todo_note, "tasks_enabled", AsyncMock(return_value=True))


async def test_a_step_named_with_a_short_form_is_pointed_out_in_the_same_turn(
    tasks_on,
):
    """A task listed and finished in one turn never reaches the next turn's
    task block, so the to-do tool's own answer says which name to write out,
    finished steps included: they show on the Done card too."""
    note = await todo_list_note(
        "user-1", _todos("Read the PM's notes", "Draft the brief", "Send it to QA")
    )

    assert 'step 1 ("Read the PM\'s notes") uses PM' in note
    assert 'step 3 ("Send it to QA") uses QA' in note
    assert "step 2" not in note
    assert note.endswith("write each out in full and send the list again.")
    tasks_on.assert_awaited_once_with("user-1")


async def test_with_tasks_off_there_is_no_note(tasks_on):
    tasks_on.return_value = False

    assert await todo_list_note("user-1", _todos("Draft the PM brief")) == ""


async def test_a_list_in_plain_words_has_no_note_and_reads_no_switch(tasks_on):
    note = await todo_list_note("user-1", _todos("Draft the brief", "Send it at 5 PM"))

    assert note == ""
    tasks_on.assert_not_awaited()


@pytest.mark.parametrize(
    "args",
    [None, {}, {"todos": "Draft the PM brief"}, {"todos": [{"status": "pending"}]}],
    ids=["no arguments", "no list", "not a list", "no names"],
)
async def test_a_list_it_cannot_read_has_no_note(tasks_on, args):
    assert await todo_list_note("user-1", args) == ""


async def test_it_never_raises(tasks_on, mocker):
    """The note rides on the to-do tool's answer: a failure costs the note,
    never the tool call."""
    mocker.patch.object(todo_note, "step_names_note", side_effect=RuntimeError("broke"))

    assert await todo_list_note("user-1", _todos("Draft the PM brief")) == ""

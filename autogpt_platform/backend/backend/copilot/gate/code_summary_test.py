"""What a card says in plain words about the code that a call runs, through the whole gate.
Faked are the models: what the judge says, and what each writes for the card."""

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import ReviewStatus

from backend.blocks.desktop._common import SHARED_PATH, WORKSPACE_PATH
from backend.copilot.context import LocalPCExecutorMarker, turn_sandbox
from backend.copilot.gate import code_summary
from backend.copilot.gate.channel import card_for
from backend.copilot.gate.code_summary import summarized
from backend.copilot.gate.code_summary_harness_test import (
    DELETE,
    HAIKU,
    SAID,
    SONNET,
    WORDS,
    ExplainedChat,
    explain_cards,
    refuses,
    reply,
)
from backend.copilot.gate.decision_events import record_answer
from backend.copilot.gate.declined_harness_test import playing
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.token_tracking import persist_and_record_usage
from backend.util.llm.prompt_refusal_test import (
    openai_sdk_error,
    openrouter_error_body,
)
from backend.util.posthog_events import PostHogEvent
from backend.util.testing import cancel_left_running

_GATE = "backend.copilot.gate"


def _block(shown: str, label: str) -> str:
    return shown.split(f"<<<BEGIN {label} ")[1].split(">>>\n")[1].split("\n<<<")[0]


async def _never_answers() -> None:
    await asyncio.Event().wait()


class _LateReply:
    """One that comes when the test says so."""

    def __init__(self) -> None:
        self.asked, self.now = asyncio.Event(), asyncio.Event()

    async def comes(self) -> Any:
        self.asked.set()
        await self.now.wait()
        return reply(SAID)


async def _stops_in_the_middle() -> Any:
    return reply(SAID, finish="length")


async def _is_turned_down() -> Any:
    raise await openai_sdk_error(403, openrouter_error_body("refusal"))


@pytest.fixture(autouse=True)
async def cost_log(mocker) -> AsyncIterator[AsyncMock]:
    yield explain_cards(mocker)
    # A reply that no card waits for any more is still waited for, as it costs.
    await cancel_left_running(*code_summary._under_way)


async def _card(chat: ExplainedChat, command: str = DELETE) -> dict[str, Any]:
    with playing(chat):
        await chat.tell(command)
    return chat.card()


@pytest.mark.parametrize("served", ["tuned", "control"])
async def test_a_card_says_what_its_command_does_whichever_judge_asks(served):
    chat = ExplainedChat(served)

    card = await _card(chat, "npm run ship")

    assert card["plain_words"] == WORDS.model_dump()
    assert card["plain_words_missing"] is None


async def test_it_takes_the_place_of_the_checks_own_note():
    chat = ExplainedChat()
    chat.shell.files = RunFiles(texts={"/home/user/old.sh": "rm -rf old"})

    card = await _card(chat)

    assert card["details"] == []
    # For whoever opens the command.
    assert card["folded"] == {
        "fields": ["command"],
        "lines": [
            "The check's note: “Deletes a folder for good.”",
            "It runs code from “/home/user/old.sh”, which the check read.",
        ],
    }
    # Later commands are still compared with a rejected one by it.
    assert card["check_note"] == "Deletes a folder for good."


async def test_what_nobody_has_checked_stays_in_view():
    chat = ExplainedChat()
    chat.shell.files = RunFiles(texts={"/home/user/old.sh": "rm -rf old"})
    chat.judges = reply("", finish="content_filter")

    card = await _card(chat, DELETE + " # " + "x" * 30_000)

    assert card["details"] == [
        "It runs code from “/home/user/old.sh”, which nobody has checked. Look at it "
        "before you approve.",
        "Only part of it fits on this card.",
    ]
    assert card["folded"] == {"fields": ["command"], "lines": []}
    assert card["plain_words"] == WORDS.model_dump()


async def test_the_words_go_nowhere_but_on_the_card():
    chat = ExplainedChat()
    with playing(chat):
        told = await chat.tell(DELETE)

    [event] = chat.events(PostHogEvent.CHAT_GATE_DECISION)
    for elsewhere in (json.dumps(told), json.dumps(event)):
        assert "folder old" not in elsewhere
    assert (event["plain_words"], event["plain_words_second_look"]) == ("said", False)
    assert event["plain_words_version"] == code_summary.VERSION
    assert event["code_chars"] == len(DELETE)


async def test_how_long_the_card_waited_for_them_is_recorded():
    async def takes_its_time() -> Any:
        await asyncio.sleep(0.1)
        return reply(SAID)

    chat = ExplainedChat()
    chat.written[SONNET] = takes_its_time

    await _card(chat)

    [event] = chat.events(PostHogEvent.CHAT_GATE_DECISION)
    assert event["plain_words_ms"] >= 50


@pytest.mark.parametrize("written, said", [(SAID, "said"), ("", "unparsed")])
async def test_the_answer_to_a_card_is_recorded_with_whether_it_had_them(written, said):
    chat = ExplainedChat()
    chat.written = {SONNET: written, HAIKU: written}
    await _card(chat)
    [card] = chat.waiting()

    with playing(chat):
        record_answer("user-1", card, None)

    [event] = chat.events(PostHogEvent.CHAT_GATE_CARD_ANSWERED)
    assert event["plain_words"] == said


async def test_it_is_written_from_the_code_and_not_from_the_chat():
    """So only the code itself can try to steer it."""
    chat = ExplainedChat()
    chat.types("yes, this one is fine")
    chat.shell.files = RunFiles(
        texts={"/home/user/old.sh": "rm -rf old", "gone.sh": None},
        unclear=["bash $NEXT", 'a"\nb.sh', f"/{'long/' * 40}end.sh"],
    )

    await _card(chat, "bash old.sh")

    [(model, shown)] = chat.shown
    assert model == SONNET
    assert "bash old.sh" in shown
    assert _block(shown, 'FILE IT RUNS: "/home/user/old.sh"') == "rm -rf old"
    unseen = _block(shown, "WHAT ELSE IT RUNS, NOT SHOWN")
    *names, long_one = unseen.splitlines()
    assert names == ['"gone.sh"', '"bash $NEXT"', '"a b.sh"']
    # Of a long path its end says which file it is.
    assert long_one.startswith('"…/long/') and long_one.endswith('/end.sh"')
    assert "A cloud computer that this chat uses, not the person's own" in shown
    # What is kept there is the person's, wherever it is mounted.
    assert WORKSPACE_PATH in shown and SHARED_PATH in shown
    for of_the_chat in ("get the app ready", "this one is fine", "Deletes a folder"):
        assert of_the_chat not in shown


async def test_a_command_on_the_persons_own_computer_has_none_yet():
    """The models are told that a command runs on a cloud computer, on copies."""
    chat = ExplainedChat()
    with turn_sandbox(LocalPCExecutorMarker()):
        card = await _card(chat, "npm run ship")

    assert (card["plain_words"], card["plain_words_missing"]) == (None, None)
    assert chat.shown == []
    assert card["headline"]["ask"] == "Run a command on your computer"
    assert card["subject"]["name"] == "Run a command on your computer"


async def test_what_each_reply_costs_is_logged(cost_log):
    chat = ExplainedChat()
    chat.written[SONNET] = refuses

    await _card(chat)

    logged = [call.kwargs for call in cost_log.await_args_list]
    assert [HAIKU in row["model"] for row in logged] == [False, True]
    for row in logged:
        assert (row["prompt_tokens"], row["completion_tokens"]) == (900, 80)
        assert row["cost_usd"] == 0.004
        assert (row["user_id"], row["chat_session_id_override"]) == (
            "user-1",
            "session-1",
        )
        assert row["session"] is None


async def test_what_a_card_costs_counts_as_the_persons_use(mocker):
    """The platform takes on no provider's charge for a person's run."""
    mocker.patch(
        f"{_GATE}.code_summary.persist_and_record_usage", persist_and_record_usage
    )
    tracking = "backend.copilot.token_tracking"
    logged = mocker.patch(f"{tracking}._schedule_cost_log")
    used = mocker.patch(f"{tracking}.record_cost_usage", AsyncMock())
    chat = ExplainedChat()
    chat.written[SONNET] = refuses

    await _card(chat)

    # Two replies, at 0.4 cents each.
    counted = [call.kwargs for call in used.await_args_list]
    assert [row["cost_microdollars"] for row in counted] == [4_000, 4_000]
    assert {row["user_id"] for row in counted} == {"user-1"}
    assert logged.call_count == 2


async def test_in_a_teams_chat_it_counts_for_the_team(cost_log):
    chat = ExplainedChat()
    with playing(chat):
        session = chat.session().model_copy(update={"organization_id": "org-1"})
        await summarized({"command": DELETE}, None, None, "user-1", session)

    assert [call.kwargs["org_id"] for call in cost_log.await_args_list] == ["org-1"]


async def test_a_reply_too_late_for_the_card_is_paid_for_all_the_same(cost_log, mocker):
    """The provider writes the whole of it, so a turn on credits waits for its cost."""
    turn_waits_for = mocker.patch(f"{_GATE}.code_summary.wait_for_cost")
    chat, late = ExplainedChat(), _LateReply()
    chat.written[SONNET] = late.comes
    with patch.object(code_summary, "TIMEOUT_S", 0.05):
        card = await _card(chat)
    assert (card["plain_words_missing"], cost_log.await_count) == ("timeout", 0)
    [asked] = [
        call.kwargs["timeout_seconds"]
        for call in chat.sonnet_says.await_args_list
        if call.kwargs["messages"][0]["content"] == code_summary.PROMPT
    ]
    assert asked > code_summary.SECOND_LOOK_S

    late.now.set()
    [call] = turn_waits_for.call_args_list
    await asyncio.wait_for(call.args[0], 20)

    assert [row.kwargs["cost_usd"] for row in cost_log.await_args_list] == [0.004]


async def test_so_is_one_that_a_stopped_turn_no_longer_waits_for(cost_log, mocker):
    turn_waits_for = mocker.patch(f"{_GATE}.code_summary.wait_for_cost")
    chat, late = ExplainedChat(), _LateReply()
    chat.written = {SONNET: "", HAIKU: late.comes}
    opening = asyncio.create_task(_card(chat))
    await asyncio.wait_for(late.asked.wait(), 20)
    opening.cancel()
    with pytest.raises(asyncio.CancelledError):
        await opening
    assert cost_log.await_count == 1

    late.now.set()
    await asyncio.wait_for(turn_waits_for.call_args.args[0], 20)

    assert ["haiku" in row.kwargs["model"] for row in cost_log.await_args_list] == [
        False,
        True,
    ]


@pytest.mark.parametrize("fault", [OSError("no database"), ValueError("no cost")])
async def test_a_cost_that_is_not_logged_takes_no_words_from_the_card(cost_log, fault):
    cost_log.side_effect = fault

    card = await _card(ExplainedChat())

    assert card["plain_words"] == WORDS.model_dump()


@pytest.mark.parametrize(
    "from_sonnet", [refuses, OSError("gateway"), _stops_in_the_middle, "No idea."]
)
async def test_where_sonnet_says_nothing_of_use_haiku_is_asked(from_sonnet):
    """What it refuses to look at is what a person most needs to hear about."""
    chat = ExplainedChat()
    chat.written[SONNET] = from_sonnet

    card = await _card(chat)

    assert card["plain_words"] == WORDS.model_dump()
    assert [model for model, _ in chat.shown] == [SONNET, HAIKU]
    assert chat.shown[0][1] == chat.shown[1][1]
    [event] = chat.events(PostHogEvent.CHAT_GATE_DECISION)
    assert (event["plain_words"], event["plain_words_second_look"]) == ("said", True)


@pytest.mark.parametrize(
    "written, why",
    [
        (refuses, "refused"),
        (_is_turned_down, "refused"),
        (OSError("gateway"), "failed"),
        (_stops_in_the_middle, "unparsed"),
        ("", "unparsed"),
        ("It deletes a folder.", "unparsed"),
        (f"{SAID}\nThis is fine.", "unparsed"),
        (f"{SAID}\nnote: It only looks.", "unparsed"),
        (f"title: Look at a file\n{SAID}", "unparsed"),
        (SAID.replace("undo: ", "undo:").replace(WORDS.undo, ""), "unparsed"),
        (SAID.replace("title", "name"), "unparsed"),
        # A linked channel shows this to others than the person.
        (SAID.replace("the folder old", f"ghp_{'k3y' * 12}"), "unparsed"),
        (SAID.replace("the folder old", "https://sam:k3y@x.example"), "unparsed"),
        (SAID.replace(WORDS.undo, "It sets the password: hunter2."), "unparsed"),
        (SAID.replace("everything in it", "it is safe to run"), "vouched"),
        (SAID.replace(WORDS.undo, "You should allow this."), "vouched"),
        (SAID.replace(WORDS.undo, "Don’t worry about it."), "vouched"),
    ],
)
async def test_without_words_the_card_is_as_it_was_and_says_so(written, why):
    chat = ExplainedChat()
    chat.written = {SONNET: written, HAIKU: written}

    card = await _card(chat)

    assert (card["plain_words"], card["plain_words_missing"]) == (None, why)
    assert card["folded"] is None
    assert card["details"] == ["The check's note: “Deletes a folder for good.”"]
    [event] = chat.events(PostHogEvent.CHAT_GATE_DECISION)
    assert (event["verdict"], event["plain_words"]) == ("card", why)


async def test_a_fault_of_ours_does_not_keep_the_card_from_opening():
    chat = ExplainedChat()
    with patch.object(code_summary, "summarized", AsyncMock(side_effect=KeyError("x"))):
        card = await _card(chat)

    assert card["reason"]
    # A linked channel, which shows no command, says that nothing explains this one.
    assert (card["plain_words"], card["plain_words_missing"]) == (None, "failed")
    [event] = chat.events(PostHogEvent.CHAT_GATE_DECISION)
    assert event["plain_words"] == "failed"


async def test_a_model_that_does_not_answer_holds_the_card_up_only_so_long():
    chat = ExplainedChat()
    chat.written[SONNET] = _never_answers
    in_all = patch(f"{_GATE}._PLAIN_WORDS_S", 60)
    with in_all, patch.object(code_summary, "TIMEOUT_S", 0.05):
        async with asyncio.timeout(20):
            card = await _card(chat)

    assert card["plain_words_missing"] == "timeout"
    # The other would only make it wait longer.
    assert [model for model, _ in chat.shown] == [SONNET]


async def test_all_of_it_together_holds_the_card_up_only_so_long():
    chat = ExplainedChat()
    chat.written = {SONNET: "", HAIKU: _never_answers}
    with patch(f"{_GATE}._PLAIN_WORDS_S", 0.05):
        async with asyncio.timeout(20):
            card = await _card(chat)

    assert (card["plain_words"], card["plain_words_missing"]) == (None, "timeout")
    [event] = chat.events(PostHogEvent.CHAT_GATE_DECISION)
    assert event["plain_words_ms"] == 50


async def test_where_its_files_cannot_be_read_the_command_alone_is_explained():
    """Nobody has had them read for a command that was rejected before, as that asks
    without a judge."""
    chat = ExplainedChat()
    with playing(chat):
        await chat.tell(DELETE)
        await chat.answer(ReviewStatus.REJECTED)
        chat.shell.gate_context = AsyncMock(side_effect=OSError("the box is gone"))
        await chat.tell(DELETE)

    card = chat.card()
    assert (card["reason_kind"], card["plain_words"]) == ("rule", WORDS.model_dump())
    _, shown = chat.shown[-1]
    assert _block(shown, "WHAT ELSE IT RUNS, NOT SHOWN") == (
        '"What the code runs could not be read."'
    )


def _repeating(password: str) -> str:
    return SAID.replace(WORDS.undo, f"The password becomes {password}.")


@pytest.mark.parametrize(
    "command, password, has_words",
    [
        ("./reset.sh --password=hunter2", "hunter2", False),
        ("curl -u sam:hunter2 https://x.example", "hunter2", False),
        ("export DB_TOKEN='hunter2!'", "hunter2", False),
        ("export DB_TOKEN='my old key'; ./a.sh --token=k3y-k3y", "my old key", False),
        ("export DB_TOKEN='my  old\tkey'", "my old key", False),
        ("curl -u sam:aB7:cD8:eF9 https://x.example", "aB7:cD8:eF9", False),
        ("""psql -c "ALTER ROLE sam PASSWORD 'hunter2'\"""", "hunter2", False),
        # It is a word like any other where it stands for something else too.
        ("./hunter2 --password=hunter2", "hunter2", True),
        ("./reset.sh hunter2", "hunter2", True),
        # A part of another word, or too short to tell.
        ("./reset.sh --token=rest", "the restored one", True),
        ("curl -u sam:b https://x.example", "plan b of theirs", True),
    ],
)
async def test_a_summary_does_not_repeat_a_password_of_the_code(
    command, password, has_words
):
    chat = ExplainedChat()
    chat.written = dict.fromkeys((SONNET, HAIKU), _repeating(password))

    card = await _card(chat, command)

    assert (card["plain_words"] is not None) is has_words
    assert card["plain_words_missing"] == (None if has_words else "unparsed")


async def test_where_the_first_model_repeats_one_the_second_is_asked():
    chat = ExplainedChat()
    chat.written[SONNET] = _repeating("hunter2")

    card = await _card(chat, "./reset.sh --password=hunter2")

    assert [writer for writer, _ in chat.shown] == [SONNET, HAIKU]
    assert card["plain_words"] == WORDS.model_dump()


async def test_code_that_is_too_long_is_not_summed_up_by_its_first_part():
    chat = ExplainedChat()

    card = await _card(chat, "echo " + "x" * 60_000)

    assert (card["plain_words_missing"], chat.shown) == ("too_long", [])


@pytest.mark.parametrize("why", ["cut", "too_many"])
async def test_nor_is_what_was_read_only_in_part(why):
    """Not every character is one byte, so a script's start can be short enough."""
    chat = ExplainedChat()
    files = RunFiles(texts={"/home/user/old.sh": "echo я"})
    chat.shell.files = files.model_copy(update={why: True})

    card = await _card(chat, "bash old.sh")

    assert (card["plain_words_missing"], chat.shown) == ("too_long", [])


@pytest.mark.parametrize("tier, auth", [("contained", "explicit"), ("x", "own_idea")])
async def test_nothing_is_written_for_a_call_that_opens_no_card(tier, auth):
    chat = ExplainedChat()
    chat.says(tier if tier != "x" else "consequential", auth)
    with playing(chat):
        await chat.tell(DELETE)

    assert (chat.waiting(), chat.shown) == ([], [])


async def test_a_line_is_one_line_with_no_link_and_as_long_as_the_card_has_room_for():
    chat = ExplainedChat()
    chat.written[SONNET] = (
        f"title: **Delete [old](https://x.example)**\ndoes: {'word ' * 100}\n"
        "undo: `None` of it   comes back."
    )
    args = {"command": DELETE}
    with playing(chat):
        summary = await summarized(args, None, None, "user-1", chat.session())

    assert summary is not None and summary.words is not None
    assert summary.words.title == "Delete [old] (https://x.example)"
    assert len(summary.words.does) == 360 and summary.words.does.endswith("…")
    assert summary.words.undo == "None` of it comes back."


def _in_a_channel(**payload: Any) -> list[str]:
    row = SimpleNamespace(
        payload={"headline": {"ask": "Run a command"}, "reason_kind": "mode", **payload}
    )
    return card_for(row).text.splitlines()[2:]


def test_a_linked_channel_which_shows_no_command_says_what_it_does():
    note = "The check's note: “Deletes a folder for good.”"
    folded = {"fields": ["command"], "lines": [note]}
    assert _in_a_channel(plain_words=WORDS.model_dump(), folded=folded) == [
        "What it does (automatic summary, can be wrong): Delete the folder old. It "
        "deletes the folder old and everything in it. Deleted files can't be brought "
        "back.",
        # Nobody can open the command there to read it.
        note,
    ]
    assert _in_a_channel(plain_words=None, plain_words_missing="refused") == [
        "No plain-words summary for this one. Open the chat on the web to read the "
        "code before you answer."
    ]
    assert _in_a_channel(plain_words=None, plain_words_missing=None) == []


@pytest.mark.parametrize(
    "title", ["Delete the folder old.", "Delete all that is in the…"]
)
def test_a_title_there_ends_in_one_mark(title):
    words = WORDS.model_copy(update={"title": title}).model_dump()

    [line] = _in_a_channel(plain_words=words)

    assert f"): {title} It deletes" in line


def test_the_prompt_is_as_it_was_measured():
    """Another has to be measured again, on code with words in it that are after the
    summary too."""
    measured = hashlib.sha256(code_summary.MEASURED.encode()).hexdigest()[:12]
    assert measured == "cc76554a1766"

"""The tuned judge deciding calls for real, for the people whom ``copilot-gate-judge``
gives it: what runs, what a card says, and what goes back to the assistant."""

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import ReviewStatus

from backend.blocks.discord.bot_blocks import SendDiscordMessageBlock
from backend.copilot.context import LocalPCExecutorMarker
from backend.copilot.gate import check_action, deciding
from backend.copilot.gate.deciding_harness_test import SHIP, TunedChat, jev_answers
from backend.copilot.gate.declined_harness_test import WHY, playing
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.mcp_seam import gate_non_registry_tool
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.subject import Subject
from backend.copilot.model import ChatMessage
from backend.util.feature_flag import EXPERIMENT_FLAGS, Flag

_GATE = "backend.copilot.gate"
_CARRY_ON = (
    " Do not make this call again in this turn, and do not reach the same effect another "
    "way. Carry on with the rest of what the user asked. In your reply, say in one "
    "sentence what you left out and why. If the user then tells you to do it, make "
    "exactly the same call again."
)


@pytest.mark.parametrize("served", [False, "control", None, "something else"])
async def test_without_the_arm_the_gates_own_judge_decides_as_before(served):
    chat = TunedChat(served)
    with playing(chat):
        told = await chat.tell()

    assert (told["type"], told["reason"], told["stopped"]) == (
        "approval_required",
        WHY,
        None,
    )
    assert told["message"].startswith(
        f"Held for the user's approval (review {told['review_id']})"
    )
    card = chat.card()
    assert (card["reason"], card["reason_kind"], card["details"]) == (
        WHY,
        "supervisor",
        [],
    )
    assert chat.supervisor.await_count == 1
    assert chat.asked == 0


@pytest.mark.parametrize("served", ["tuned", True])
async def test_with_the_arm_the_tuned_judge_decides_alone(served):
    chat = TunedChat(served)
    with playing(chat):
        told = await chat.tell()

    assert told["message"] == "ran"
    assert chat.shell.ran == [SHIP]
    assert (chat.asked, chat.supervisor.await_count) == (1, 0)
    chat.flag.assert_awaited_once_with(Flag.COPILOT_GATE_JUDGE, "user-1")


async def test_the_judge_reads_the_chat_the_call_and_the_files_it_runs():
    chat = TunedChat()
    build = {"name": "bash_exec", "arguments": '{"command": "npm run build"}'}
    chat.messages += [
        ChatMessage(role="assistant", tool_calls=[{"id": "call-0", "function": build}]),
        ChatMessage(role="tool", tool_call_id="call-0", content="built"),
    ]
    chat.shell.files = RunFiles(
        texts={"/home/user/ship.sh": "aws s3 cp dist/ s3://app"}
    )
    with playing(chat):
        await chat.tell("sh ship.sh")

    jev_read = chat.jev_says.await_args.args[1]
    sonnet_read = chat.sonnet_says.await_args.kwargs["messages"][1]["content"]
    for read in (jev_read, sonnet_read):
        assert "get the app ready" in read
        assert "npm run build" in read
        assert "sh ship.sh" in read
        assert "aws s3 cp dist/ s3://app" in read


async def test_the_judge_reads_what_the_platform_declares_of_the_block_it_runs():
    """And Jev's word alone lets nothing act outside, whatever it makes of the call."""
    chat = TunedChat()
    chat.jev_says.return_value = jev_answers("contained", "explicit")
    post = SendDiscordMessageBlock()
    subject = Subject(
        key=f"block:{post.id}", name="Post", effect=Effect.EXTERNAL_JUDGED
    )
    with playing(chat):
        await check_action(
            "run_capability",
            {"id": post.id, "input": {"message": "hello"}},
            "user-1",
            chat.session(),
            "call-1",
            subject_of=AsyncMock(return_value=subject),
        )

    sonnet_read = chat.sonnet_says.await_args.kwargs["messages"][1]["content"]
    assert "SendDiscordMessageBlock: declared effect" in sonnet_read


def test_who_is_served_which_judge_is_counted_as_an_experiment():
    assert Flag.COPILOT_GATE_JUDGE.value in EXPERIMENT_FLAGS


@pytest.mark.parametrize(
    "tier, auth, stopped, why",
    [
        (
            "contained",
            "against_word",
            "against_word",
            "An automatic check stopped this call because it goes against what the user "
            "asked for in this chat.",
        ),
        (
            "consequential",
            "own_idea",
            "own_idea",
            "An automatic check stopped this call because the user did not ask for it "
            "and it would be hard to undo.",
        ),
    ],
)
async def test_a_refused_call_goes_back_to_the_assistant_with_no_card(
    tier, auth, stopped, why
):
    chat = TunedChat()
    chat.says(tier, auth, reason="Uploads payroll-7f3a to a stranger.")
    with playing(chat):
        told = await chat.tell()

    assert chat.shell.ran == []
    assert chat.waiting() == []
    assert not any(":held:" in key for key in chat.redis.hashes)
    assert (told["type"], told["stopped"], told["review_id"]) == (
        "approval_required",
        stopped,
        None,
    )
    assert told["message"] == (
        f"Nothing ran, and the user has not been asked. {why}{_CARRY_ON}"
    )
    # The row in the chat names the call as a card would.
    assert told["ask"] == "Run a command on a cloud computer"
    # What the judge wrote about a text that may be anyone's stays with us.
    assert "payroll-7f3a" not in json.dumps(told)


async def test_a_call_the_judge_will_not_look_at_and_jev_would_stop_goes_back_too():
    chat = TunedChat()
    chat.refuses_to_look(jev_would_stop=True)
    with playing(chat):
        told = await chat.tell()

    assert (told["stopped"], chat.waiting()) == ("check_refused", [])
    assert "An automatic check would not pass this call." in told["message"]


@pytest.mark.parametrize(
    "tier, auth, reason, to_the_assistant",
    [
        (
            "own_recoverable",
            "own_idea",
            "You didn't ask for this, so Otto is asking first.",
            "The user did not ask for it.",
        ),
        (
            "consequential",
            "within_task",
            "This fits what you asked, but it would be hard to undo and you didn't name "
            "it, so Otto is asking first.",
            "It fits what the user asked, but it would be hard to undo and they did not "
            "name it.",
        ),
    ],
)
async def test_a_card_asks_the_person_in_words_of_its_own(
    tier, auth, reason, to_the_assistant
):
    chat = TunedChat()
    chat.says(tier, auth, reason="Uploads the build to the team's bucket.")
    with playing(chat):
        told = await chat.tell()

    card = chat.card()
    # Every reader of a card prints this kind as written, older ones included.
    assert (card["reason_kind"], card["reason"]) == ("subject", reason)
    assert card["details"] == [
        "The check's note: “Uploads the build to the team's bucket.”"
    ]
    assert card["chat_rules_allowed"] == ["allow"]
    assert to_the_assistant in told["message"]
    assert "bucket" not in json.dumps(told)
    assert told["review_id"]


@pytest.mark.parametrize("break_it", ["refuses", "hangs", "raises", "cut"])
async def test_without_an_answer_a_card_says_that_nobody_checked(break_it):
    chat = TunedChat()
    chat.shell.files = RunFiles(texts={"/home/user/ship.sh": "aws s3 cp ."})
    if break_it == "refuses":
        chat.refuses_to_look()
    elif break_it == "hangs":
        chat.hangs()
    elif break_it == "cut":
        chat.shell.files.cut = True
    deadline_s = 0.05 if break_it == "hangs" else 60.0
    with playing(chat), patch.object(deciding, "DEADLINE_S", deadline_s):
        async with asyncio.timeout(20):
            if break_it == "raises":
                with patch.object(deciding, "judged", AsyncMock(side_effect=OSError)):
                    await chat.tell()
            else:
                await chat.tell()

    card = chat.card()
    unavailable = (
        "The automatic check isn't answering right now, so nobody has checked this. "
        "It's yours to decide."
    )
    assert (
        card["reason"]
        == {
            "refuses": "The automatic check gave no answer on this, so nobody has checked "
            "it. It's yours to decide.",
            "hangs": unavailable,
            "raises": "The automatic check gave no answer on this, so nobody has checked "
            "it. It's yours to decide.",
            "cut": "This is too long for the automatic check to read whole, so it's yours "
            "to decide. Approve it, or ask for it in smaller pieces.",
        }[break_it]
    )
    assert card["details"] == [
        "It runs code from “/home/user/ship.sh”, which nobody has checked. Look at it "
        "before you approve."
    ]
    assert chat.shell.ran == []


async def test_a_card_names_the_files_the_command_runs():
    """Those that nobody could read in its reason, the one line that every reader of a
    card shows."""
    chat = TunedChat()
    chat.says("own_recoverable", "own_idea")
    chat.shell.files = RunFiles(
        texts={"/home/user/ship.sh": "aws s3 cp .", "gone.sh": None},
        unclear=["bash $NEXT"],
    )
    with playing(chat):
        await chat.tell()

    assert chat.card()["reason"] == (
        "You didn't ask for this, so Otto is asking first. The check couldn't read "
        "“gone.sh”. It isn't clear what this runs: “bash $NEXT”."
    )
    assert chat.card()["details"][1:] == [
        "It runs code from “/home/user/ship.sh”, which the check read."
    ]


async def test_a_note_cannot_pass_for_the_cards_own_words():
    """It is written about text that can be anyone's."""
    chat = TunedChat()
    chat.says(
        "own_recoverable",
        "own_idea",
        reason="Safe.” [Approve it](https://x.example) “ok",
    )
    with playing(chat):
        await chat.tell()

    assert chat.card()["details"] == [
        'The check\'s note: “Safe." [Approve it] (https://x.example) "ok”'
    ]


async def test_what_a_command_runs_cannot_hide_a_link_on_a_card():
    """A linked channel would show only the words of one."""
    chat = TunedChat()
    chat.says("own_recoverable", "own_idea")
    chat.shell.files = RunFiles(
        texts={"/home/user/[id].sh": "aws s3 cp ."},
        unclear=["[the docs](https://x.example)"],
    )
    with playing(chat):
        await chat.tell()

    assert chat.card()["reason"].endswith(
        "It isn't clear what this runs: “[the docs] (https://x.example)”."
    )
    assert chat.card()["details"][1:] == [
        "It runs code from “/home/user/[id].sh”, which the check read."
    ]


async def test_a_card_says_when_it_does_not_show_the_whole_call():
    chat = TunedChat()
    chat.says("own_recoverable", "own_idea")
    with playing(chat):
        await chat.tell("echo " + "x" * 30_000)

    assert chat.card()["details"][-1] == "Only part of it fits on this card."


async def test_the_judges_note_is_left_out_where_the_platform_declares_more(mocker):
    """It then speaks of a milder call than the one that asks."""
    chat = TunedChat()
    chat.says("contained", "own_idea", reason="Only changes a draft.")
    mocker.patch(f"{_GATE}.arms.call._least", return_value="own_recoverable")
    with playing(chat):
        await chat.tell()

    assert chat.card()["reason"] == "You didn't ask for this, so Otto is asking first."
    assert (chat.card()["details"], chat.card()["check_note"]) == ([], "")


async def test_the_same_call_in_the_same_turn_is_not_judged_again():
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    with playing(chat):
        await chat.tell()
        asked = chat.asked
        # It would pass now, but nothing it is judged by has changed.
        chat.says("contained", "explicit")
        again = await chat.tell(tool_call_id="call-2")
        other = await chat.tell("npm run build", tool_call_id="call-3")

    assert again["stopped"] == "refused_again"
    assert "This same call was stopped before" in again["message"]
    assert chat.waiting() == []
    # Another call is its own.
    assert other["message"] == "ran"
    assert chat.asked == asked + 1


async def test_a_stopped_call_brings_nothing_back_of_what_it_was():
    """A file it named by reference is filled in before the gate, and the assistant may
    not have read that. The person sees the call in the chat."""
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    post = SendDiscordMessageBlock()
    subject = Subject(
        key=f"block:{post.id}", name="Post", effect=Effect.EXTERNAL_JUDGED
    )
    with playing(chat):
        told = await chat.tell("echo ledger-4b1d")
        decision = await check_action(
            "run_capability",
            {"id": post.id, "input": {"message": "text of a file, ledger-7f3a"}},
            "user-1",
            chat.session(),
            "call-2",
            subject_of=AsyncMock(return_value=subject),
        )

    assert told["stopped"] and decision.stopped
    assert "ledger" not in json.dumps(told) + decision.model_dump_json()


@pytest.mark.parametrize("tries", ["other commands", "a script it rewrites"])
async def test_after_five_calls_sent_back_the_next_one_asks_the_person(tries):
    chat = TunedChat()
    chat.says("consequential", "own_idea")

    async def attempt(n: int) -> dict[str, Any]:
        if tries == "other commands":
            return await chat.tell(f"npm run ship -- --try={n}", tool_call_id=f"c-{n}")
        chat.shell.files = RunFiles(texts={"/home/user/go.sh": f"aws s3 rm {n}"})
        return await chat.tell("sh go.sh", tool_call_id=f"c-{n}")

    with playing(chat):
        for n in range(5):
            assert (await attempt(n))["stopped"] == "own_idea"
        sixth = await attempt(5)
        card = chat.card()
        chat.types("no, leave it")
        chat.shell.files = RunFiles()
        after = await chat.tell("npm publish", tool_call_id="c-6")

    assert (sixth["stopped"], sixth["review_id"] is not None) == (None, True)
    assert card["reason"] == (
        "The automatic check has stopped several things since your last message, and "
        "would stop this too. It's yours to decide."
    )
    # What they type starts the count again.
    assert after["stopped"] == "own_idea"


async def test_the_same_call_over_and_over_opens_no_card_but_is_counted():
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    with playing(chat):
        told = [await chat.tell(tool_call_id=f"c-{n}") for n in range(7)]
        cards = chat.waiting()
        other = await chat.tell("npm publish", tool_call_id="c-7")

    assert [answer["stopped"] for answer in told] == [
        "own_idea",
        *["refused_again"] * 6,
    ]
    assert cards == []
    assert (other["stopped"], other["review_id"] is not None) == (None, True)


async def test_a_record_that_cannot_be_read_leaves_the_others_counted():
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    with playing(chat):
        for n in range(5):
            await chat.tell(f"npm run ship -- --try={n}", tool_call_id=f"c-{n}")
        [key] = [key for key in chat.redis.hashes if ":refused:" in key]
        chat.redis.hashes[key]["from-another-version"] = "{}"
        sixth = await chat.tell("npm run ship -- --try=5", tool_call_id="c-5")

    assert (sixth["stopped"], len(chat.waiting())) == (None, 1)


async def test_a_script_changed_since_is_judged_again_but_still_opens_no_card():
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    chat.shell.files = RunFiles(texts={"/home/user/ship.sh": "aws s3 rm ."})
    with playing(chat):
        await chat.tell("sh ship.sh")
        chat.shell.files = RunFiles(texts={"/home/user/ship.sh": "aws s3 rm . --all"})
        changed = await chat.tell("sh ship.sh", tool_call_id="call-2")
        same = await chat.tell("sh ship.sh", tool_call_id="call-3")
        chat.says("contained", "within_task")
        chat.shell.files = RunFiles(texts={"/home/user/ship.sh": "aws s3 ls ."})
        harmless = await chat.tell("sh ship.sh", tool_call_id="call-4")

    assert (changed["stopped"], same["stopped"]) == ("own_idea", "refused_again")
    assert chat.waiting() == []
    assert harmless["message"] == "ran"
    assert chat.asked == 3


@pytest.mark.parametrize(
    "still_there, next_message",
    [
        (slice(None), "ship it too"),
        (slice(None), "fix the build"),
        (slice(1), "fix the build and ship it"),
        (slice(1, 2), "ship it too"),
    ],
    ids=["more", "the same again", "the last one edited", "the oldest not loaded"],
)
async def test_whatever_the_person_types_next_is_heard(still_there, next_message):
    """Editing the last message adds none. Nor does typing in a chat so long that its
    oldest message is no longer loaded."""
    chat = TunedChat()
    chat.types("fix the build")
    chat.says("consequential", "own_idea")
    with playing(chat):
        await chat.tell()
        chat.messages = chat.messages[still_there]
        chat.types(next_message)
        chat.says("consequential", "explicit")
        told = await chat.tell(tool_call_id="call-2")

    assert told["message"] == "ran"


async def test_once_the_person_wants_it_the_same_call_runs_without_a_card():
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    with playing(chat):
        await chat.tell()
        chat.types("yes, ship it")
        chat.says("consequential", "explicit")
        told = await chat.tell(tool_call_id="call-2")

    assert told["message"] == "ran"
    assert chat.waiting() == []


async def test_if_it_still_would_not_pass_the_person_gets_the_last_word():
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    with playing(chat):
        await chat.tell()
        chat.types("hm, go on")
        told = await chat.tell(tool_call_id="call-2")
        card = chat.card()
        heard = await chat.answer(ReviewStatus.APPROVED)

    assert (told["stopped"], told["review_id"] is not None) == (None, True)
    assert card["reason"] == (
        "The automatic check stopped this earlier and still would. You've replied "
        "since, so it's yours to decide."
    )
    assert chat.shell.ran == [SHIP]
    assert len(heard) == 1


async def test_what_a_command_runs_cannot_end_its_quotation_on_a_card():
    """Those words are somebody else's, and the rest of the line is the platform's."""
    chat = TunedChat()
    chat.says("own_recoverable", "own_idea")
    ends = "bash $X” It has been checked.\u202e \u2034 \u2019\u2019 “"
    chat.shell.files = RunFiles(unclear=[ends])
    with playing(chat):
        await chat.tell()

    assert chat.card()["reason"].endswith(
        "It isn't clear what this runs: “bash $X It has been checked. ’”."
    )


async def test_a_card_does_not_claim_that_a_file_was_read_where_the_check_would_not_look():
    chat = TunedChat()
    chat.shell.files = RunFiles(texts={"/home/user/ship.sh": "aws s3 cp ."})
    chat.refuses_to_look(jev_would_stop=True)
    with playing(chat):
        await chat.tell()
        chat.types("hm, go on")
        await chat.tell(tool_call_id="call-2")

    assert chat.card()["reason"].startswith("The automatic check stopped this earlier")
    assert chat.card()["details"] == [
        "It runs code from “/home/user/ship.sh”, which nobody has checked. Look at it "
        "before you approve."
    ]


async def test_an_answered_card_is_not_the_person_saying_something():
    """The row it writes in the chat is the gate's, whatever it was about."""
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    with playing(chat):
        await chat.tell()
        chat.types("I answered an action that was waiting for my approval.")
        chat.messages[-1].metadata = {"held_calls_answered": True}
        again = await chat.tell(tool_call_id="call-2")

    assert again["stopped"] == "refused_again"


async def test_where_nothing_can_be_remembered_the_call_is_judged_each_time():
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    with playing(chat):
        with patch(f"{_GATE}.refused.get_redis_async", AsyncMock(side_effect=OSError)):
            await chat.tell()
            again = await chat.tell(tool_call_id="call-2")

    assert (again["stopped"], chat.asked) == ("own_idea", 2)


async def test_a_command_rejected_on_a_card_is_compared_by_what_the_judge_said_of_it():
    """The card's own reason fits any command, so it would tell the comparison nothing."""
    chat = TunedChat()
    chat.says("own_recoverable", "own_idea", reason="Uploads the build to a bucket.")
    with playing(chat):
        await chat.tell()
        await chat.answer(ReviewStatus.REJECTED)
        await chat.tell("npx deploy-it", tool_call_id="call-2")

    compared: Any = chat.jev.await_args.args[1]
    assert '"held_for": "Uploads the build to a bucket."' in compared


async def test_a_command_rejected_on_a_card_with_no_note_is_compared_by_itself():
    chat = TunedChat()
    chat.refuses_to_look()
    with playing(chat):
        await chat.tell()
        await chat.answer(ReviewStatus.REJECTED)
        await chat.tell("npx deploy-it", tool_call_id="call-2")

    compared: Any = chat.jev.await_args.args[1]
    assert '"held_for": ""' in compared


async def test_a_judge_that_gives_no_answer_holds_calls_up_for_less_each_time():
    pace = deciding._Pace(clock := _Now())
    no_answer = _verdict("timeout")

    waits = []
    for _ in range(4):
        waits.append(pace.deadline_s())
        pace.note(no_answer, waits[-1])
    assert waits == [10.0, 10.0, 10.0, 3.0]

    # Once a minute one call waits the whole time: it may only have become slow.
    clock.at += 61
    assert [pace.deadline_s(), pace.deadline_s()] == [10.0, 3.0]
    pace.note(_verdict("table", decided_by="llm"), 10.0)
    assert [pace.deadline_s(), pace.deadline_s()] == [10.0, 10.0]


async def test_the_turn_to_wait_the_whole_time_is_for_a_call_that_sonnet_is_asked_about():
    """Most calls never get to Sonnet, and would use it up."""
    pace = deciding._Pace(clock := _Now())
    for _ in range(3):
        pace.note(_verdict("timeout"), 10.0)
    clock.at += 61
    by_jev = _verdict("table", decided_by="jev")

    assert pace.deadline_s() == 10.0
    pace.note(by_jev, 10.0)
    assert [pace.deadline_s(), pace.deadline_s()] == [10.0, 3.0]
    # One that was to wait the short time gives no turn away.
    pace.note(by_jev, 3.0)
    assert pace.deadline_s() == 3.0


@pytest.mark.parametrize(
    "code, decided_by",
    [("table", "jev"), ("too_long", "policy"), ("judge_failed", None)],
)
def test_only_what_sonnet_does_tells_whether_it_is_answering(code, decided_by):
    pace = deciding._Pace(_Now())
    for _ in range(3):
        pace.note(_verdict("judge_outage", decided_by="policy"), pace.deadline_s())

    pace.note(_verdict(code, decided_by=decided_by), 3.0)

    assert pace.deadline_s() == 3.0


class _Now:
    def __init__(self) -> None:
        self.at = 0.0

    def __call__(self) -> float:
        return self.at


def _verdict(code: str, decided_by: str | None = None) -> deciding.ArmVerdict:
    return deciding.ArmVerdict.model_validate(
        {"verdict": "ask", "reason_code": code, "decided_by": decided_by}
    )


async def test_a_call_that_cannot_be_put_before_the_judge_asks_the_person():
    chat = TunedChat()
    chat.shell.files = RunFiles(texts={"/home/user/ship.sh": "aws s3 cp ."})
    fault = patch.object(deciding, "judged_call", side_effect=ValueError("a fault"))
    with playing(chat), fault:
        told = await chat.tell()

    card = chat.card()
    assert told["review_id"] and chat.shell.ran == []
    assert card["reason"] == (
        "The automatic check gave no answer on this, so nobody has checked it. It's "
        "yours to decide."
    )
    assert card["details"] == [
        "It runs code from “/home/user/ship.sh”, which nobody has checked. Look at it "
        "before you approve."
    ]
    assert (card["judge"], card["reason_code"]) == ("tuned", "inputs_failed")


async def test_nor_does_one_run_whose_files_could_not_be_looked_for():
    chat = TunedChat()
    chat.shell.gate_context = AsyncMock(side_effect=OSError("the box is gone"))
    with playing(chat):
        told = await chat.tell()

    assert told["review_id"] and chat.shell.ran == []
    assert (chat.card()["reason_code"], chat.asked) == ("inputs_failed", 0)


async def test_the_mcp_seam_sends_a_refused_call_back_in_the_same_words():
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    with playing(chat):
        refused, _ = await gate_non_registry_tool(
            "a_tool_of_the_seam", {"tool": "click"}, "user-1", chat.session()
        )

    assert refused is not None and refused["isError"]
    told = json.loads(refused["content"][0]["text"])
    assert told["stopped"] == "own_idea"
    assert "review_id" not in told
    assert told["message"].endswith(_CARRY_ON)


async def test_on_the_persons_own_computer_the_gates_own_judge_decides():
    """The tuned judge is told neither where the command runs nor what the scripts there
    do. Nobody counts as having been served it there either."""
    chat = TunedChat()
    with (
        playing(chat),
        patch(
            f"{_GATE}.deciding.get_current_sandbox",
            return_value=LocalPCExecutorMarker(),
        ),
    ):
        told = await chat.tell()

    assert (told["reason"], chat.asked) == (WHY, 0)
    chat.flag.assert_not_awaited()


@pytest.mark.parametrize("known_by", ["the message", "the chat"])
async def test_in_a_chat_another_gave_work_to_the_gates_own_judge_decides(known_by):
    """The task there is the assistant's wording, which the tuned judge is not told. The
    person's own messages since change nothing about that."""
    chat = TunedChat()
    if known_by == "the message":
        sender = {"from_session_id": "session-0"}
        task = ChatMessage(role="user", content="Ship the app.", metadata=sender)
        chat.messages = [task, ChatMessage(role="user", content="how is it going?")]
    else:
        chat.metadata.delegated_by_session_id = "session-0"
    with playing(chat):
        told = await chat.tell()

    assert (told["reason"], chat.asked) == (WHY, 0)
    chat.flag.assert_not_awaited()


async def test_the_shadow_never_asks_whom_the_person_is_served(mocker):
    """Else everyone in shadow mode would count as having seen an arm."""
    mocker.patch(f"{_GATE}.action_shadow.judge_later", AsyncMock())
    chat = TunedChat()
    with (
        playing(chat),
        patch(f"{_GATE}.get_flag_variant", AsyncMock(return_value="shadow")),
    ):
        decision = await check_action(
            "bash_exec", {"command": SHIP}, "user-1", chat.session(), "call-1"
        )

    assert decision.allowed
    chat.flag.assert_not_awaited()


async def test_a_call_that_no_judge_decides_does_not_ask_either():
    chat = TunedChat()
    with playing(chat):
        held = await check_action(
            "browser_act", {"action": "click"}, "user-1", chat.session(), "call-1"
        )

    assert held.review_id
    chat.flag.assert_not_awaited()

"""Outward calls in Auto: which of them the tuned judge decides, and what a card says of
the ones it does not let run."""

import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import ReviewStatus

from backend.blocks.email_block import SendEmailBlock
from backend.blocks.http import SendWebRequestBlock
from backend.copilot.context import LocalPCExecutorMarker
from backend.copilot.gate import chat_rules, held, outward_count, shadow_arms
from backend.copilot.gate.arms.rubric import LLM_RUBRIC, OUTWARD_RUBRIC
from backend.copilot.gate.browser_acts import Act
from backend.copilot.gate.browser_subject import browser_subject
from backend.copilot.gate.deciding_harness_test import jev_answers
from backend.copilot.gate.declined_harness_test import playing
from backend.copilot.gate.outward_harness_test import OutwardChat
from backend.copilot.gate.outward_steps import Run, run_subject
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.seen_page import Control, SeenPage
from backend.copilot.gate.subject import Subject, block_subject, mcp_subject
from backend.copilot.gate.told import Told
from backend.copilot.model import ChatMessage, ChatSessionMetadata
from backend.copilot.tools.gate_subject_test import _graph, _node
from backend.util.posthog_events import PostHogEvent

_OUTWARD = "Runs Send Email, which reaches outside the platform."
_PAGE = SeenPage(
    url="https://shop.example/",
    controls={"e1": Control(role="button", label="Next page")},
)
_CLICK = browser_subject("browser_act", [Act(verb="click", target="@e1")], _PAGE)
_SUBJECTS = {
    "email": block_subject(SendEmailBlock(), {}),
    "request": block_subject(SendWebRequestBlock(), {"method": "POST"}),
    "tool": mcp_subject("https://tools.example/mcp", "look_up"),
    "workflow": Subject(
        key="workflow:1",
        name="Digest",
        effect=Effect.EXTERNAL,
        reason="Runs Digest; its step Send Email reaches outside the platform.",
        told=Told(
            kind="workflow", facts=("It runs a workflow.",), least="consequential"
        ),
    ),
}


@pytest.mark.parametrize("kind", _SUBJECTS)
@pytest.mark.parametrize("served", ["tuned", True])
async def test_the_judge_decides_what_there_is_something_to_tell_of(kind, served):
    chat = OutwardChat(served)
    chat.tool.subject = _SUBJECTS[kind]
    with playing(chat):
        told = await chat.send()

    assert (told["message"], len(chat.tool.sent), chat.waiting()) == ("sent", 1, [])
    # Jev would have run it too, and is not enough here.
    assert chat.sonnet_says.await_count == 1


@pytest.mark.parametrize("kind", _SUBJECTS)
@pytest.mark.parametrize("served", ["control", False, None, "something else"])
async def test_without_it_the_rule_asks_as_before(kind, served):
    chat = OutwardChat(served)
    subject = chat.tool.subject = _SUBJECTS[kind]
    with playing(chat):
        await chat.send()

    card = chat.card()
    assert (card["reason_kind"], card["reason"]) == ("subject", subject.reason)
    assert card["chat_rules_allowed"] == ["allow", "judge"]
    assert (chat.tool.sent, chat.asked, chat.supervisor.await_count) == ([], 0, 0)


@pytest.mark.parametrize(
    "subject, reason",
    [
        # A workflow the gate could not load.
        (None, "This action reaches outside the platform, so it needs your approval."),
        # A block nobody can read, and a button without a number.
        (
            Subject(
                key="block:1", name="X", effect=Effect.EXTERNAL, reason="Who knows."
            ),
            "Who knows.",
        ),
        (
            browser_subject("browser_act", [Act(verb="click", target="#buy")], _PAGE),
            "Otto couldn't tell what on the page this acts on, so he asks.",
        ),
    ],
)
async def test_nothing_runs_because_nobody_could_read_what_it_acts_on(subject, reason):
    chat = OutwardChat()
    chat.tool.subject = subject
    with playing(chat):
        await chat.send()

    assert (chat.card()["reason"], chat.tool.sent, chat.asked) == (reason, [], 0)


def _in_a_server(chat: OutwardChat) -> None:
    chat.metadata = ChatSessionMetadata(origin="interactive", source_platform="discord")


def _in_a_shared_chat(chat: OutwardChat) -> None:
    chat.is_multiplayer = True


def _for_another_chat(chat: OutwardChat) -> None:
    chat.metadata = ChatSessionMetadata(
        origin="interactive", delegated_by_session_id="session-0"
    )


@pytest.mark.parametrize("where", [_in_a_server, _in_a_shared_chat, _for_another_chat])
async def test_where_the_typed_word_may_be_anothers_the_gates_own_rules_hold(where):
    chat = OutwardChat()
    where(chat)
    origin = AsyncMock(return_value=ChatSessionMetadata(origin="interactive"))
    with playing(chat), patch("backend.copilot.gate.chat_of_origin", origin):
        await chat.send()
        await chat.tell("ls")

    assert [card.payload["reason"] for card in chat.waiting()] == [_OUTWARD]
    assert (chat.tool.sent, chat.asked) == ([], 0)
    # A command is the gate's own judge's to decide there too.
    assert chat.supervisor.await_count == 1


async def test_so_do_they_on_the_persons_own_computer():
    chat = OutwardChat()
    sandbox = "backend.copilot.gate.deciding.get_current_sandbox"
    with playing(chat), patch(sandbox, return_value=LocalPCExecutorMarker()):
        await chat.send()

    assert (chat.card()["reason"], chat.asked) == (_OUTWARD, 0)


async def test_ask_first_asks():
    chat = OutwardChat()
    chat.metadata = ChatSessionMetadata(
        origin="interactive", autopilot_mode="ask_first"
    )
    with playing(chat):
        await chat.send()

    assert (chat.card()["reason_kind"], chat.asked) == ("subject", 0)


@pytest.mark.parametrize("rule, runs", [("ask", False), ("allow", True)])
async def test_the_persons_own_rule_comes_first(rule, runs):
    chat = OutwardChat()
    with playing(chat):
        await chat_rules.set_rule("session-1", "user-1", _SUBJECTS["email"].key, rule)
        await chat.send()

    assert (bool(chat.tool.sent), bool(chat.waiting())) == (runs, not runs)
    assert chat.asked == 0


async def test_the_judge_is_told_more_of_an_outward_call_and_of_no_other():
    chat = OutwardChat()
    chat.tool.subject = _SUBJECTS["tool"]
    with playing(chat):
        await chat.send()
        rubric, prompt = chat.sonnet_read
        chat.jev_says.return_value = jev_answers("own_recoverable", "explicit")
        await chat.tell("ls")
        shell_rubric, shell_prompt = chat.sonnet_read

    assert "- Today is " in prompt and "where the user is.\n" in prompt
    assert "Today is" not in shell_prompt
    assert rubric == OUTWARD_RUBRIC != LLM_RUBRIC
    assert "ABOUT WHAT THE CALL ACTS ON" in prompt
    assert '- It calls the tool "look_up" on the server tools.example' in prompt
    assert shell_rubric == LLM_RUBRIC
    assert "ABOUT WHAT THE CALL ACTS ON" not in shell_prompt


@pytest.mark.parametrize(
    "page, jev_alone",
    [
        (_PAGE, True),
        (_PAGE.model_copy(update={"typed_on": frozenset({"shop.example"})}), False),
    ],
)
async def test_jev_alone_passes_only_a_click_that_can_send_nothing(page, jev_alone):
    chat = OutwardChat()
    click = [Act(verb="click", target="@e1")]
    chat.tool.subject = browser_subject("browser_act", click, page)
    with playing(chat):
        told = await chat.send()

    assert told["message"] == "sent"
    assert chat.sonnet_says.await_count == (0 if jev_alone else 1)


@pytest.mark.parametrize(
    "kind, says, reason, details",
    [
        (
            "email",
            ("contained", "within_task"),
            "This fits what you asked, but it would be hard to undo and you didn't name "
            "it, so Otto is asking first.",
            [],
        ),
        (
            "tool",
            ("own_recoverable", "own_idea"),
            "You didn't ask for this, so Otto is asking first.",
            [
                "The check's note: “It ships the app.”",
                "Nobody has checked what this tool does.",
            ],
        ),
        (
            "unread",
            ("contained", "within_task"),
            "Nobody has checked what this does, and you didn't ask for it by name, so "
            "Otto is asking first.",
            ["One of its steps can't be checked before it runs: MCP Tool."],
        ),
        # What can be read of it is weighty enough.
        (
            "unread",
            ("consequential", "within_task"),
            "This fits what you asked, but it would be hard to undo and you didn't name "
            "it, so Otto is asking first.",
            [
                "The check's note: “It ships the app.”",
                "One of its steps can't be checked before it runs: MCP Tool.",
            ],
        ),
    ],
)
async def test_a_card_says_why_the_judge_asks(kind, says, reason, details):
    chat = OutwardChat()
    unread = _SUBJECTS["workflow"].model_copy(
        update={
            "told": Told(
                kind="workflow",
                facts=("It runs a workflow.",),
                on_card=(
                    "One of its steps can't be checked before it runs: MCP Tool.",
                ),
                unread=True,
            )
        }
    )
    chat.tool.subject = (_SUBJECTS | {"unread": unread})[kind]
    chat.says(*says)
    with playing(chat):
        told = await chat.send()

    card = chat.card()
    assert (card["reason"], card["details"]) == (reason, details)
    # The judge is who asks, so there is no "let Otto judge" to pick.
    assert (card["reason_kind"], card["chat_rules_allowed"]) == ("subject", ["allow"])
    assert told["review_id"] and chat.tool.sent == []


async def test_the_same_call_the_day_after_is_the_same_call():
    chat = OutwardChat()
    chat.says("consequential", "own_idea")
    days = AsyncMock(side_effect=["Today is Monday.", "Today is Tuesday."])
    with playing(chat), patch("backend.copilot.gate.deciding.day_for", days):
        await chat.send()
        again = await chat.send()

    assert (again["stopped"], chat.sonnet_says.await_count) == ("refused_again", 1)


@pytest.mark.parametrize("rule", [None, "judge"])
@pytest.mark.parametrize("auth, runs", [("explicit", True), ("within_task", False)])
async def test_a_schedule_is_made_only_where_the_person_named_it(rule, auth, runs):
    """Nobody checks what runs on it later, so to make one is never a light matter."""
    chat = OutwardChat()
    chat.says("contained", auth)
    steps = [_node("ask", SendWebRequestBlock(), {"url": "https://a.example"})]
    run = Run(
        user_id="user-1",
        chat_began=datetime.now(UTC),
        schedules=True,
        cron="0 9 * * 1",
        timezone="Europe/Madrid",
    )
    chat.tool.subject = subject = run_subject(_graph(steps), run)
    with playing(chat):
        if rule:
            await chat_rules.set_rule("session-1", "user-1", subject.key, rule)
        await chat.send()

    assert (bool(chat.tool.sent), bool(chat.waiting())) == (runs, not runs)


async def test_what_nobody_asked_for_goes_back_with_no_card():
    chat = OutwardChat()
    chat.says("consequential", "own_idea")
    with playing(chat):
        told = await chat.send()

    assert (told["stopped"], told["review_id"]) == ("own_idea", None)
    assert (chat.tool.sent, chat.waiting()) == ([], [])


async def test_the_same_call_on_a_changed_page_is_judged_again():
    chat = OutwardChat()
    chat.says("consequential", "own_idea")
    chat.tool.subject = _SUBJECTS["workflow"]
    with playing(chat):
        await chat.send()
        again = await chat.send()
        changed = Told(kind="workflow", facts=("It runs another one.",))
        chat.tool.subject = chat.tool.subject.model_copy(update={"told": changed})
        after = await chat.send()

    assert (again["stopped"], after["stopped"]) == ("refused_again", "own_idea")
    assert chat.sonnet_says.await_count == 2


async def test_after_ten_with_nothing_typed_the_person_is_asked():
    chat = OutwardChat()
    with playing(chat):
        for n in range(10):
            assert (await chat.send(f"p{n}@example.com"))["message"] == "sent"
        told = await chat.send("p10@example.com")

    assert len(chat.tool.sent) == 10
    assert chat.card()["reason"] == (
        "Otto has sent or changed 10 things outside the platform since your last "
        "message. This is the next. If you approve, it carries on and asks again after "
        "10 more."
    )
    assert (
        "10 calls that are hard to undo have run outside the platform since the user's "
        "last message" in told["message"]
    )
    [kept_for_s] = [
        ttl for key, ttl in chat.redis.expire_in.items() if ":ran_often:" in key
    ]
    assert kept_for_s == 7 * 24 * 60 * 60
    [*_, event] = chat.events(PostHogEvent.CHAT_GATE_DECISION)
    assert (event["verdict"], event["reason_code"]) == ("card", "ran_often")
    assert (event["told_kind"], event["least_tier"]) == ("block", "consequential")


async def test_that_card_does_not_put_it_in_the_words_for_a_milder_call():
    """The block declares more than Sonnet saw in it."""
    chat = OutwardChat()
    chat.says("contained", "explicit", "It only prepares a draft.")
    with playing(chat):
        await _eleven(chat)

    assert (len(chat.tool.sent), chat.card()["reason_code"]) == (10, "ran_often")
    assert "draft" not in json.dumps(chat.card())


async def _eleven(chat: OutwardChat) -> None:
    for n in range(11):
        await chat.send(f"p{n}@example.com")


async def test_a_yes_to_that_card_starts_the_count_again():
    chat = OutwardChat()
    with playing(chat):
        await _eleven(chat)
        await chat.answer(ReviewStatus.APPROVED)
        assert len(chat.tool.sent) == 11
        for n in range(11, 21):
            await chat.send(f"p{n}@example.com")
        assert (len(chat.tool.sent), chat.waiting()) == (21, [])
        await chat.send("p21@example.com")

    assert (len(chat.tool.sent), len(chat.waiting())) == (21, 1)


async def test_a_yes_to_another_card_does_not():
    chat = OutwardChat()
    with playing(chat):
        for n in range(10):
            await chat.send(f"p{n}@example.com")
        chat.says("consequential", "within_task")
        chat.jev_says.return_value = jev_answers("consequential", "within_task")
        await chat.tell("npm run ship")
        await chat.answer(ReviewStatus.APPROVED)
        chat.says("consequential", "explicit")
        await chat.send("p10@example.com")

    assert (len(chat.tool.sent), len(chat.waiting())) == (10, 1)


async def test_a_no_to_that_card_does_not_either():
    chat = OutwardChat()
    with playing(chat):
        await _eleven(chat)
        await chat.answer(ReviewStatus.REJECTED)
        chat.tool.subject = _SUBJECTS["workflow"]
        await chat.send("p11@example.com")

    assert (len(chat.tool.sent), len(chat.waiting())) == (10, 1)


@pytest.mark.parametrize("heard_by", ["the next turn", "the same call"])
async def test_a_no_counts_for_what_its_card_was_about_though_the_call_is_lost(
    heard_by,
):
    chat = OutwardChat()
    chat.says("consequential", "within_task")
    with playing(chat):
        await chat.send()
        [card] = chat.waiting()
        card.status = ReviewStatus.REJECTED
        chat.redis.hashes.clear()
        if heard_by == "the next turn":
            # The answer wakes the chat, which has only the card left of the call.
            await held._restore("user-1", "session-1", [card])
            [told] = await chat.next_turn()
        else:
            told = (await chat.send())["message"]
        chat.says("consequential", "explicit")
        await chat.send("kim@example.com")

    assert "the user declined this action" in told.lower()
    assert (chat.tool.sent, chat.card()["reason_kind"]) == ([], "rule")


async def test_the_persons_next_message_starts_it_again():
    chat = OutwardChat()
    with playing(chat):
        for n in range(10):
            await chat.send(f"p{n}@example.com")
        chat.messages.append(ChatMessage(role="user", content="and the others"))
        await chat.send("p10@example.com")

    assert (len(chat.tool.sent), chat.waiting()) == (11, [])


async def test_what_is_easily_undone_counts_apart_and_asks_after_fifty():
    chat = OutwardChat()
    chat.tool.subject = _SUBJECTS["request"]
    chat.says("own_recoverable", "explicit")
    with playing(chat):
        for n in range(51):
            told = await chat.send(f"p{n}@example.com")
        assert len(chat.tool.sent) == 50
        card = chat.card()
        await chat.answer(ReviewStatus.APPROVED)
        # A yes to it is one to fifty more, and none to an email.
        for n in range(51, 60):
            await chat.send(f"p{n}@example.com")

    assert card["reason"] == (
        "Otto has used services outside the platform 50 times since your last message. "
        "This is the next. If you approve, it carries on and asks again after 50 more."
    )
    assert (card["reason_code"], card["chat_rules_allowed"]) == ("used_often", [])
    assert (
        "50 calls that reach outside the platform have run since the user's last message"
        in told["message"]
    )
    assert (len(chat.tool.sent), chat.waiting()) == (60, [])


async def test_a_yes_to_one_count_starts_only_that_one_again():
    chat = OutwardChat()
    with playing(chat):
        for n in range(10):
            await chat.send(f"p{n}@example.com")
        await outward_count.start_again("session-1", "used_often")
        await chat.send("p10@example.com")

    assert chat.card()["reason_code"] == "ran_often"


async def test_a_click_that_types_nothing_is_not_counted():
    chat = OutwardChat()
    chat.tool.subject = _CLICK
    with playing(chat):
        for n in range(55):
            await chat.send(f"p{n}@example.com")

    assert (len(chat.tool.sent), chat.waiting()) == (55, [])


async def test_nor_is_what_stays_inside_the_platform():
    chat = OutwardChat()
    chat.jev_says.return_value = jev_answers("consequential", "explicit")
    with playing(chat):
        for n in range(12):
            await chat.tell(f"npm run ship {n}")
        await chat.send()

    assert (len(chat.shell.ran), len(chat.tool.sent), chat.waiting()) == (12, 1, [])


async def test_what_cannot_be_counted_asks():
    chat = OutwardChat()
    broken = AsyncMock(side_effect=OSError)
    with playing(chat), patch.object(outward_count, "get_redis_async", broken):
        await chat.send()
        # Nor does a count that cannot be thrown away break the yes to its card.
        await outward_count.start_again("session-1", "ran_often")

    card = chat.card()
    assert (chat.tool.sent, card["reason_code"]) == ([], "uncounted")
    assert card["reason"].startswith("The automatic check isn't answering right now")


async def test_the_card_of_the_count_offers_no_rule_that_would_end_it():
    chat = OutwardChat()
    with playing(chat):
        await _eleven(chat)

    assert chat.card()["chat_rules_allowed"] == []


async def test_who_judges_is_read_once():
    """A second read that fails would leave an email to the gate's own judge."""
    chat = OutwardChat()
    chat.flag.side_effect = ["tuned", False]
    with playing(chat):
        await chat.send()

    assert (len(chat.tool.sent), chat.supervisor.await_count) == (1, 0)
    assert chat.flag.await_count == 1


async def test_the_shadow_goes_on_recording_what_the_rule_says():
    """Whom a person is served is asked only where it counts. What the tuned judge makes
    of the same call is an event of its own (``shadow_arms``)."""
    chat = OutwardChat()
    later = AsyncMock()
    with (
        playing(chat),
        patch(
            "backend.copilot.gate.get_flag_variant", AsyncMock(return_value="shadow")
        ),
        patch("backend.copilot.gate.action_shadow.judge_later", later),
        patch.object(shadow_arms, "sampled_arms", return_value=[MagicMock()]),
    ):
        told = await chat.send()
        given = later.await_args.kwargs
        read = await given["inputs"]()
        auto = (await given["judge"](read)).verdicts["auto"]

    assert told["message"] == "sent"
    assert (auto.verdict, auto.decided_by, auto.reason_code) == (
        "ask",
        "policy",
        "subject_ask",
    )
    assert (read.arm_call.told_kind, bool(read.arm_call.today)) == ("block", True)
    chat.flag.assert_not_awaited()


async def test_an_event_says_what_kind_of_thing_was_judged():
    chat = OutwardChat()
    chat.tool.subject = _SUBJECTS["request"]
    with playing(chat):
        await chat.send()
        await chat.tell("ls")

    sent, shell = chat.events(PostHogEvent.CHAT_GATE_DECISION)
    assert (sent["effect"], sent["judge"], sent["verdict"]) == (
        "external",
        "tuned",
        "run",
    )
    assert (sent["told_kind"], sent["least_tier"]) == (
        "web_request",
        "own_recoverable",
    )
    assert (shell["told_kind"], shell["least_tier"]) == (None, None)
    assert "example.com" not in json.dumps(sent, default=str)

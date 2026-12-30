"""The packet the keeper reads about one task: one size whatever the task,
the newest message and the step in progress always in it, nothing secret."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.model import ChatMessage, ChatSessionInfo
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    TURN_ENDED,
    assistant_row,
    call_row,
    held_result,
    todo_call,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper_fixtures import LIMITS, make_task, many_steps, steps
from backend.copilot.tasks.packet import SCAN_ROWS, build_packet
from backend.copilot.tasks.packet_fit import render_record
from backend.copilot.tasks.packet_text import clean_text

SMALL_TASK_PACKET = """\
Task: Email the venues
Status: working
Where it stood: Drafting the emails
Steps: 1 of 3 done
  2. [in progress] Draft the emails
  3. [to do] Send them
Customer's last ask: Email the three venues about the 12th
Latest messages:
  expert: On it. First I will find them.
  expert: Found three venues. Drafting now.
This turn's actions:
  - updated the to-do list (1 of 3 done)
  - called web_search -> ok: Found 3 venues"""


def _small_chat() -> list[ChatMessage]:
    return [
        user_row(1, "Email the three venues about the 12th"),
        assistant_row(2, "On it. First I will find them."),
        *todo_call(
            3,
            "todo-1",
            ("Find the venues", "completed"),
            ("Draft the emails", "in_progress"),
            ("Send them", "pending"),
        ),
        call_row(5, "find-1", "web_search", {"query": "venues"}),
        tool_row(6, "find-1", {"type": "web_results", "message": "Found 3 venues"}),
        assistant_row(7, "Found three venues. Drafting now."),
    ]


def test_the_packet_of_a_small_task_reads_like_this():
    task = make_task(
        steps=steps(
            ("Find the venues", "done"),
            ("Draft the emails", "doing"),
            ("Send them", "todo"),
        ),
        standing="Drafting the emails",
        last_sequence=2,
    )

    packet = build_packet(
        task, _small_chat(), LIMITS.model_copy(update={"message_count": 2})
    )

    assert packet.render() == SMALL_TASK_PACKET


def _long_chat(message_chars: int, *, actions: int = 40) -> list[ChatMessage]:
    """Long messages, many actions, and the newest message last."""
    rows: list[ChatMessage] = [user_row(1, "OLDEST ASK " + "a " * message_chars)]
    seq = 2
    for n in range(actions):
        rows += [
            call_row(seq, f"call-{n}", f"tool_{n}", {"n": n}),
            tool_row(seq + 1, f"call-{n}", {"type": "ok", "message": "m " * 400}),
            assistant_row(seq + 2, f"Reply {n} " + "b " * message_chars),
        ]
        seq += 3
    rows.append(assistant_row(seq, "NEWEST " + "c " * message_chars))
    return rows


@pytest.mark.parametrize("total", [3, 30, 300])
def test_a_task_of_any_length_gives_a_packet_within_the_same_cap(total):
    task = make_task(steps=many_steps(total, done=total // 2))

    packet = build_packet(task, _long_chat(600), LIMITS)

    assert len(packet.render().encode()) <= LIMITS.max_bytes
    assert packet.record.total == total
    assert packet.record.done == total // 2
    assert len(packet.record.window) <= LIMITS.step_window + 1


@pytest.mark.parametrize("max_bytes", [1_000, 2_000, 4_000, 12_000])
@pytest.mark.parametrize("total", [3, 30, 300])
@pytest.mark.parametrize("message_chars", [10, 600, 50_000])
def test_the_newest_message_and_the_current_step_survive_every_trim(
    max_bytes, total, message_chars
):
    done = total - 2
    task = make_task(
        title="T " * 500,
        standing="S " * 2_000,
        waiting_on="W " * 500,
        steps=many_steps(total, done=done),
    )
    limits = LIMITS.model_copy(update={"max_bytes": max_bytes})

    packet = build_packet(task, _long_chat(message_chars), limits)

    text = packet.render()
    assert len(text.encode()) <= max_bytes
    assert packet.turn.messages[-1].text.startswith("NEWEST")
    assert "NEWEST" in text
    assert packet.record.window
    assert packet.record.window[0].number == done + 1
    assert f"Step number {done + 1}" in text


def test_steps_finished_collapse_to_a_count_and_the_window_is_bounded():
    task = make_task(steps=many_steps(30, done=12))

    packet = build_packet(task, [], LIMITS)

    assert "Steps: 12 of 30 done" in packet.render()
    assert [s.number for s in packet.record.window] == list(range(13, 20))
    assert packet.record.later == 11
    assert "Step number 12" not in packet.render()


def test_a_long_chat_is_read_from_its_tail_only():
    rows = [user_row(0, "FIRST ASK IN THE CHAT")]
    rows += [assistant_row(n, f"reply {n}") for n in range(1, 2_000)]

    packet = build_packet(make_task(last_sequence=1_990), rows, LIMITS)

    text = packet.render()
    assert "FIRST ASK IN THE CHAT" not in text
    assert "reply 1999" in text
    assert len(text.encode()) <= LIMITS.max_bytes
    assert SCAN_ROWS <= 300


async def test_a_2000_message_chat_builds_its_packet_from_a_bounded_read():
    chat = [user_row(0, "Plan it")]
    chat += [assistant_row(n, f"reply {n}") for n in range(1, 2_000)]
    asked: list[int] = []

    async def page(_chat_id, *, limit, user_id, after_sequence, **_):
        asked.append(limit)
        rows = [r for r in chat if (r.sequence or 0) >= after_sequence][:limit]
        session = MagicMock(
            spec=ChatSessionInfo,
            archived_at=None,
            user_id=user_id,
            is_multiplayer=False,
        )
        return MagicMock(messages=rows, session=session)

    chats = MagicMock(get_chat_messages_paginated=AsyncMock(side_effect=page))
    turn = keeper.TurnEnd(
        user_id="user-1",
        session_id="chat-1",
        turn_id="turn-1",
        started_at=BASE_TIME,
        ended_at=TURN_ENDED,
        outcome="completed",
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(keeper, "chat_db", lambda: chats)
        read = await keeper.read_chat(turn, watermark=1_000, has_task=True)

    assert read is not None and asked == [300]
    assert len(read.rows) == 300
    packet = build_packet(make_task(last_sequence=1_000), read.rows, LIMITS)
    assert len(packet.render().encode()) <= LIMITS.max_bytes


def test_secrets_and_file_contents_never_go_in():
    rows = [
        user_row(1, "Use my key sk-proj-abcdefghijklmnopqrstuv\nand email them"),
        user_row(2, "password: hunter2hunter2"),
        assistant_row(3, "Here it is:\n```\nSECRET FILE BODY\n```\nAll read."),
        call_row(4, "read-1", "read_workspace_file", {"path": "notes.txt"}),
        tool_row(
            5,
            "read-1",
            {"type": "file_content", "content": "FILE BODY", "message": "Read it"},
        ),
        call_row(6, "fetch-1", "fetch", {"url": "https://x.example/?q=SECRETARG"}),
        tool_row(7, "fetch-1", "<html>PAGE BODY</html>"),
        call_row(8, "send-1", "send_email", {"body": "EMAIL BODY ARG"}),
        tool_row(
            9,
            "send-1",
            {"type": "email_sent", "message": "Sent, Bearer abcdefghijklmnopqrstuvwx"},
        ),
        assistant_row(10, "See https://x.example/report?token=abcd1234abcd1234"),
    ]

    text = build_packet(make_task(), rows, LIMITS).render()

    for leaked in (
        "sk-proj-abc",
        "hunter2",
        "SECRET FILE BODY",
        "FILE BODY",
        "PAGE BODY",
        "SECRETARG",
        "EMAIL BODY ARG",
        "abcdefghijklmnopqrstuvwx",
        "abcd1234abcd1234",
    ):
        assert leaked not in text
    assert "and email them" in text
    assert "called read_workspace_file -> ok\n" in text
    assert "called fetch -> ok\n" in text
    assert "called send_email -> ok: [withheld]" in text


def test_this_turns_actions_are_short_lines_of_what_came_back():
    rows = [
        call_row(1, "send-1", "send_email", {}),
        tool_row(
            2,
            "send-1",
            {"type": "approval_required", "tool_name": "send_email", "review_id": "r"},
        ),
        held_result(3, review_id="r", tool_call_id="send-1", outcome="approved"),
        held_result(
            4, review_id="r2", tool_call_id="s2", outcome="approved", succeeded=False
        ),
        held_result(5, review_id="r3", tool_call_id="s3", outcome="unknown"),
        call_row(6, "save-1", "write_workspace_file", {"content": "BODY"}),
        tool_row(
            7,
            "save-1",
            {"type": "workspace_file_written", "file_id": "f1", "name": "plan.md"},
        ),
        call_row(8, "bad-1", "fetch", {}),
        tool_row(9, "bad-1", {"type": "error", "message": "Site said 404"}),
        call_row(10, "slow-1", "run_block", {}),
    ]

    packet = build_packet(make_task(), rows, LIMITS)

    assert packet.turn.actions == [
        "called send_email -> waiting for the customer's approval",
        "the customer approved send_email; it ran",
        "the customer approved send_email; it failed",
        "send_email may have run; it cannot be confirmed",
        "called write_workspace_file -> saved a file: plan.md",
        "called fetch -> error: Site said 404",
        "called run_block -> no answer yet",
    ]


def test_only_rows_new_to_the_task_count_as_this_turns_actions():
    rows = [
        call_row(1, "old-1", "web_search", {}),
        tool_row(2, "old-1", {"type": "ok"}),
        call_row(3, "new-1", "send_email", {}),
        tool_row(4, "new-1", {"type": "ok"}),
    ]

    packet = build_packet(make_task(last_sequence=2), rows, LIMITS)

    assert packet.turn.actions == ["called send_email -> ok"]


def test_one_task_per_packet_with_its_status_in_words():
    task = make_task(status=ExpertTaskStatus.NEEDS_YOU, waiting_on="Your answer")

    text = build_packet(task, [], LIMITS).render()

    assert text.count("Task: ") == 1
    assert "Status: needs you" in text
    assert "Waiting on: Your answer" in text


def test_a_secret_cut_by_the_read_bound_is_dropped_not_half_kept():
    """Only a bounded head of a message is read. Once its code block is gone,
    the word that bound cut through would sit inside the kept text."""
    block = "```\n" + "y" * 2_000 + "\n```\n"
    # The bound falls ten characters into the key: too few for its shape.
    text = block + "z " * 190 + " sk-proj-abcdefghijklmnopqrstu and more words"

    packet = build_packet(make_task(), [assistant_row(1, text)], LIMITS)

    [message] = packet.turn.messages
    assert message.text.startswith("[code] z z")
    assert "sk-" not in message.text


def test_a_message_that_is_one_huge_token_is_withheld():
    packet = build_packet(make_task(), [assistant_row(1, "Q" * 10_000)], LIMITS)

    assert [m.text for m in packet.turn.messages] == ["[withheld]"]


def _fake(prefix: str, body: str) -> str:
    """A made-up credential, put together here so no scanner reads the source
    as a real one."""
    return prefix + body


@pytest.mark.parametrize(
    "secret",
    [
        _fake("sk_" + "live_", "51Habcdef" + "GHIJ1234" * 3),
        _fake("rk_" + "live_", "51Habcdef" + "GHIJ1234" * 3),
        _fake("whsec_", "abcdef" + "GHIJ1234" * 3),
        _fake("AKIA", "IOSFODNN7" + "EXAMPLE"),
        _fake("wJalrXUtnFEMI/K7MDENG/", "bPxRfiCYEXAMPLEKEY"),
        _fake("AIza", "SyD-abcdefghijklmnopqrstuvwxyz12345"),
        _fake("glpat-", "abcdefghij" + "klmnopqrst"),
        _fake("hf_", "abcdefghij" + "klmnopqrstuvwxyzABCDEFGH"),
        _fake("npm_", "abcdefghij" + "klmnopqrstuvwxyzABCDEFGHIJ"),
        _fake("SG.", "abcdefghijklmnopqrstuv." + "abcdefghij" * 4),
        _fake("9f8e7d6c5b4a", "39281706f5e4d3c2b1a0"),
    ],
)
def test_a_credential_of_a_known_shape_never_goes_in(secret):
    rows = [user_row(1, f"Use this one {secret} for the report")]

    text = build_packet(make_task(), rows, LIMITS).render()

    assert secret not in text
    assert secret[6:20] not in text


@pytest.mark.parametrize(
    "said",
    [
        "API key: 9f8e7d6c5b4a",
        "token: 9f8e7d6c5b4a",
        "auth token 9f8e7d6c5b4a",
        "my password is hunter22",
    ],
)
def test_a_value_given_for_a_secret_s_name_never_goes_in(said):
    rows = [user_row(1, f"Here: {said} thanks")]

    text = build_packet(make_task(), rows, LIMITS).render()

    assert said.split()[-1] not in text


@pytest.mark.parametrize(
    "said, kept_out",
    [
        ("card 4242 4242 4242 4242 exp 12/29 cvc 123", ["4242", "cvc 123"]),
        ("the card is 4242-4242-4242-4242", ["4242"]),
        ("amex 3782 822463 10005 please", ["822463"]),
        ("card 4242424242424242", ["4242424242424242"]),
        ("My login is jane and my pw is Tr0ub4dor&3", ["Tr0ub4dor"]),
        ("the cvv: 4821 for it", ["4821"]),
        ("my PIN is 9021", ["9021"]),
        # The same data in other common layouts.
        ("card 4242\t4242\t4242\t4242 exp 12/29", ["4242"]),
        ("card 4242 4242\n4242 4242 exp 12/29", ["4242"]),
        ("card 4242\n4242\n4242\n4242 exp 12/29", ["4242"]),
        ("card 4242  4242  4242  4242", ["4242"]),
        ("card 4242.4242.4242.4242 exp 12/29", ["4242"]),
        ("card 4242 - 4242 - 4242 - 4242", ["4242"]),
        ("pass: Tr0ub4dor&3", ["Tr0ub4dor"]),
        ("my pass is Tr0ub4dor&3", ["Tr0ub4dor"]),
        ("security code 123", ["123"]),
        ("the security code: 4821", ["4821"]),
        ("Password:\nTr0ub4dor&3 for the bank", ["Tr0ub4dor"]),
        ("my PIN is\n9021", ["9021"]),
    ],
)
def test_a_payment_card_or_a_short_code_never_goes_in(said, kept_out):
    text = clean_text(f"Here: {said} thanks", 600)

    assert not any(part in text for part in kept_out)


@pytest.mark.parametrize(
    "said",
    [
        "Invoice 2026-12-04 for order 1234 5678",
        "Call 415 555 0132 at 9",
        "Call 415.555.0132 at 9",
        "Release 1.2.3 is out on 2026.12.04",
        "Bought 3 passes for 120",
    ],
)
def test_an_ordinary_number_still_goes_in(said):
    assert clean_text(said, 600) == said


def test_a_private_key_withholds_the_whole_message():
    key = "\n".join(
        [
            "Here is the key",
            _fake("-----BEGIN RSA ", "PRIVATE KEY-----"),
            "MIIEowIBAAKCAQEA",
            "Zm9vYmFy",
            _fake("-----END RSA ", "PRIVATE KEY-----"),
            "use it",
        ]
    )

    packet = build_packet(make_task(), [user_row(1, key)], LIMITS)

    assert [m.text for m in packet.turn.messages] == ["[withheld]"]


def test_a_broken_character_in_a_tool_result_never_breaks_the_packet():
    rows = [
        user_row(1, "Find it"),
        call_row(2, "find-1", "web_search", {}),
        tool_row(3, "find-1", {"type": "ok", "message": "Found \ud83d one"}),
        call_row(4, "save-1", "write_workspace_file", {}),
        tool_row(
            5,
            "save-1",
            {"type": "workspace_file_written", "file_id": "f1", "name": "a\ud83d.md"},
        ),
    ]

    text = build_packet(make_task(), rows, LIMITS).render()

    assert "called web_search -> ok: Found one" in text
    assert "saved a file: a.md" in text
    text.encode()


def test_open_steps_before_the_one_in_progress_are_counted_apart():
    task = make_task(
        steps=steps(
            ("one", "todo"), ("two", "todo"), ("three", "doing"), ("four", "todo")
        )
    )

    packet = build_packet(task, [], LIMITS)

    assert (packet.record.earlier, packet.record.later) == (2, 0)
    assert render_record(packet.record)[3:] == [
        "Steps: 0 of 4 done",
        "  (2 earlier steps not done)",
        "  3. [in progress] three",
        "  4. [to do] four",
    ]


def test_the_customer_s_ask_survives_a_trim_of_the_latest_messages():
    text = "日本語の文章です。" * 70
    rows = [user_row(1, "ASK " + text)]
    rows += [assistant_row(n, f"R{n} " + text) for n in (2, 3, 4)]

    packet = build_packet(make_task(), rows, LIMITS)

    assert packet.turn.ask is not None and packet.turn.ask.startswith("ASK")
    assert all(m.who == "expert" for m in packet.turn.messages)
    assert packet.turn.messages[-1].text.startswith("R4")
    assert len(packet.render().encode()) <= LIMITS.max_bytes

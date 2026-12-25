"""A rejected shell command, through the real gate: what asks again, and what does not."""

from collections.abc import Iterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import ReviewStatus

from backend.copilot.gate import chat_rules, declined
from backend.copilot.gate.declined_harness_test import (
    ALIKE,
    SAME,
    SHIP,
    WHY,
    Chat,
    Shell,
    playing,
)
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.subject import Subject


class _Block(Shell):
    """A tool that runs a block, with an argument named as the shell's is."""

    @property
    def name(self) -> str:
        return "run_block"

    async def gate_subject(self, user_id, session, args) -> Subject:
        return Subject(key="block:send", name="Send", effect=Effect.EXTERNAL)


@pytest.fixture
def chat() -> Iterator[Chat]:
    fake = Chat()
    with playing(fake):
        yield fake


@pytest.fixture
async def rejected(chat: Chat) -> Chat:
    """The chat once the user rejected shipping."""
    card = await chat.run(SHIP)
    assert card and card["reason"] == WHY
    [heard] = await chat.answer(ReviewStatus.REJECTED)
    assert "declined" in heard and chat.shell.ran == []
    chat.supervisor.reset_mock()
    return chat


async def test_the_other_commands_run_and_the_rejected_one_asks(rejected: Chat):
    assert await rejected.run("ls") is None
    assert await rejected.run('for f in *.sh; do bash "$f"; done') is None
    asked = rejected.supervisor.await_count

    card = await rejected.run(SHIP)
    assert card and (card["reason"], card["reason_kind"]) == (SAME, "rule")
    assert card["chat_rules_allowed"] == []
    assert rejected.supervisor.await_count == asked, "no judge can say otherwise"
    assert rejected.shell.ran == ["ls", 'for f in *.sh; do bash "$f"; done']


async def test_another_way_to_do_it_asks(rejected: Chat):
    rejected.alike["./scripts/upload.sh"] = 0.5
    rejected.shell.files = {"/home/user/scripts/upload.sh": "curl -T notes.txt …"}
    read = rejected.shell.files_read

    card = await rejected.run("./scripts/upload.sh")

    assert card and card["reason"] == ALIKE
    state = rejected.jev.await_args.args[1]
    assert SHIP in state and WHY in state and "curl -T notes.txt" in state
    assert rejected.shell.files_read == read + 1
    rejected.supervisor.assert_not_awaited()


async def test_the_files_are_read_once_for_both_judges(rejected: Chat):
    read = rejected.shell.files_read
    assert await rejected.run("npm test") is None
    assert rejected.shell.files_read == read + 1
    assert rejected.jev.await_count == rejected.supervisor.await_count == 1


async def test_approved_after_all_it_runs_and_is_a_command_like_any_other(
    rejected: Chat,
):
    assert await rejected.run(SHIP)
    [heard] = await rejected.answer(ReviewStatus.APPROVED)
    assert "ran" in heard and rejected.shell.ran == [SHIP]

    card = await rejected.run(SHIP)
    assert card and card["reason"] == WHY, "the supervisor's words, not the rejection's"


async def test_rejected_again_it_keeps_what_it_was_first_held_for(rejected: Chat):
    assert await rejected.run(SHIP)
    await rejected.answer(ReviewStatus.REJECTED)
    [kept] = (await declined.in_chat("session-1", "user-1")).values()
    assert (kept.command, kept.held_for) == (SHIP, WHY)


async def test_an_answer_met_before_the_next_turn_counts_too(chat: Chat):
    """The model proposes the command again in the turn that opened its card."""
    assert await chat.run(SHIP)
    [card] = chat.waiting()
    card.status = ReviewStatus.REJECTED
    assert await chat.run(SHIP) == {}, "refused with no new card"
    assert await chat.run("ls") is None
    assert (await chat.run(SHIP) or {})["reason"] == SAME

    [card] = chat.waiting()
    card.status = ReviewStatus.APPROVED
    assert await chat.run(SHIP) is None
    assert (await chat.run(SHIP) or {})["reason"] == WHY


async def test_it_counts_in_its_chat_and_for_who_rejected_it(rejected: Chat):
    assert (await rejected.run(SHIP, session_id="another") or {})["reason"] == WHY
    rejected.cards.rows.clear()
    assert (await rejected.run(SHIP, user_id="user-2") or {})["reason"] == WHY


@pytest.mark.parametrize("mode", ["ask_first", "auto", "unsupervised"])
async def test_only_what_was_rejected_asks_in_every_mode(rejected: Chat, mode):
    assert await rejected.run("ls", mode=mode) is None
    assert (await rejected.run(SHIP, mode=mode) or {})["reason"] == SAME


async def test_an_ask_stored_for_the_whole_shell_leaves_it_to_the_supervisor(
    chat: Chat,
):
    """What a rejection stored before it was kept by its command."""
    await chat_rules.set_ask("session-1", "bash_exec", "user-1", None)
    assert await chat.run("ls") is None
    chat.supervisor.assert_awaited_once()
    assert (await chat.run(SHIP) or {})["reason"] == WHY


async def test_a_rejected_block_asks_for_the_rest_of_the_chat_as_before(rejected: Chat):
    rejected.shell = _Block()
    card = await rejected.run(SHIP)
    assert card and card["reason_kind"] == "mode", "it is not compared"
    await rejected.answer(ReviewStatus.REJECTED)

    card = await rejected.run("ls")
    assert card and card["reason"] == chat_rules.DECLINED
    assert len(await declined.in_chat("session-1", "user-1")) == 1


async def test_a_rejection_takes_back_an_allow_in_its_chat_only(chat: Chat):
    assert await chat.run(SHIP)
    await chat_rules.set_scoped_rule("team", "user-1", None, "bash_exec", "allow")
    await chat.answer(ReviewStatus.REJECTED)

    here, elsewhere = [
        await chat_rules.rule_for(session_id, "bash_exec", "user-1", None)
        for session_id in ("session-1", "another")
    ]
    assert here and here.rule == "judge"
    assert elsewhere and (elsewhere.rule, elsewhere.scope) == ("allow", "team")


async def test_under_an_allow_given_since_it_still_asks(rejected: Chat):
    await chat_rules.set_rule("session-1", "user-1", "bash_exec", "allow")
    assert await rejected.run("npm publish") is None
    rejected.supervisor.assert_not_awaited()
    assert (await rejected.run(SHIP) or {})["reason"] == SAME


async def test_the_newest_rejections_are_kept_and_never_in_the_clear(chat: Chat):
    commands = [f"npm run ship -- --part {n}" for n in range(declined.KEPT + 1)]
    with patch.object(declined, "datetime", wraps=datetime) as clock:
        # The last one is rejected again, which pushes no other out.
        for minute, command in enumerate([*commands, commands[-1]]):
            clock.now.return_value = datetime(2026, 12, 24, 12, minute, tzinfo=UTC)
            assert await chat.run(command)
            await chat.answer(ReviewStatus.REJECTED)
    kept = [
        one.command for one in (await declined.in_chat("session-1", "user-1")).values()
    ]
    assert kept == commands[:0:-1]
    assert "npm" not in str(chat.redis.hashes) + str(chat.redis.strings)
    [left] = [t for key, t in chat.redis.expire_in.items() if ":declined:" in key]
    assert left == 90 * 24 * 60 * 60


async def test_approving_one_that_only_reads_the_same_lifts_nothing(chat: Chat):
    """On one line it prints what two lines run."""
    assert await chat.run("echo ok\nnpm run ship")
    await chat.answer(ReviewStatus.REJECTED)

    assert (await chat.run("echo ok npm run ship") or {})["reason"] == WHY
    await chat.answer(ReviewStatus.APPROVED)
    assert (await chat.run("echo ok\nnpm run ship") or {})["reason"] == SAME


async def test_a_command_with_a_broken_character_is_kept_too(chat: Chat):
    command = f"{SHIP} # \ud83d"
    assert await chat.run(command)
    await chat.answer(ReviewStatus.REJECTED)
    assert (await chat.run(command) or {})["reason"] == SAME


async def test_an_outage_stops_neither_answer(rejected: Chat):
    """What cannot be kept is judged as before, and what cannot be forgotten asks once
    more."""
    down = AsyncMock(side_effect=ConnectionError)
    assert await rejected.run("npm run ship:docs")
    with patch.object(declined, "get_redis_async", down):
        [heard] = await rejected.answer(ReviewStatus.REJECTED)
    assert "declined" in heard and rejected.shell.ran == []

    assert await rejected.run(SHIP)
    with patch.object(declined, "get_redis_async", down):
        await rejected.answer(ReviewStatus.APPROVED)
    assert rejected.shell.ran == [SHIP]
    assert (await rejected.run(SHIP) or {})["reason"] == SAME


async def test_a_list_that_cannot_be_read_asks_without_claiming_a_rejection(
    rejected: Chat,
):
    with patch.object(declined, "in_chat", AsyncMock(side_effect=ConnectionError)):
        card = await rejected.run("ls")
    assert card and card["reason"] == chat_rules.UNREADABLE
    assert card["chat_rules_allowed"] == []


async def test_one_entry_that_cannot_be_read_holds_nothing(rejected: Chat):
    [kept] = [h for key, h in rejected.redis.hashes.items() if ":declined:" in key]
    kept["damaged"] = "not what was stored"
    assert await rejected.run("ls") is None
    assert (await rejected.run(SHIP) or {})["reason"] == SAME

"""A rejected shell command, through the real gate: what asks again, and what does not."""

from collections.abc import Iterator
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
    fenced,
    playing,
)
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.subject import Subject
from backend.integrations.credential_scope import TeamExpertActor

_LOOP = 'for f in *.sh; do bash "$f"; done'
_UPLOAD = "./scripts/upload.sh"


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
    """The chat once the user rejected shipping, which Jev knows another way to do."""
    assert await _why(chat, SHIP) == WHY
    [heard] = await chat.answer(ReviewStatus.REJECTED)
    assert "declined" in heard and chat.shell.ran == []
    chat.supervisor.reset_mock()
    chat.alike[_UPLOAD] = 0.5
    return chat


async def _why(chat: Chat, command: str, **where: str) -> str | None:
    """What its card says of the command; None when it ran."""
    card = await chat.run(command, **where)
    return None if card is None else card["reason"]


async def _kept() -> list[declined.Declined]:
    return list((await declined.in_chat("session-1", "user-1")).rejected.values())


def _compared_with(chat: Chat) -> list[str]:
    """What Jev was last shown of the rejected commands."""
    listed = fenced(chat.jev.await_args.args[1], "DECLINED COMMANDS")
    return [one["command"] for one in listed]


async def test_the_other_commands_run_and_the_rejected_one_asks(rejected: Chat):
    assert await rejected.run("ls") is None
    assert await rejected.run(_LOOP) is None
    asked = rejected.supervisor.await_count

    card = await rejected.run(SHIP)
    assert card and (card["reason"], card["reason_kind"]) == (SAME, "rule")
    assert card["chat_rules_allowed"] == []
    assert rejected.supervisor.await_count == asked, "no judge can say otherwise"
    assert rejected.shell.ran == ["ls", _LOOP]


async def test_another_way_to_do_it_asks(rejected: Chat):
    texts: dict[str, str | None] = {"/home/user/scripts/upload.sh": "curl -T notes.txt"}
    rejected.shell.files = RunFiles(texts=texts)
    read = rejected.shell.files_read

    assert await _why(rejected, _UPLOAD) == ALIKE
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
    """What else was rejected before does not hold it either."""
    assert await rejected.run("npm run ship:docs")
    await rejected.answer(ReviewStatus.REJECTED)
    rejected.alike[SHIP] = 0.9

    assert await _why(rejected, SHIP) == SAME
    [heard] = await rejected.answer(ReviewStatus.APPROVED)
    assert "ran" in heard and rejected.shell.ran == [SHIP]
    assert await _why(rejected, SHIP) == WHY, "the supervisor's words again"


async def test_approving_another_way_lets_that_one_be_and_lifts_nothing(rejected: Chat):
    """It may only have looked like it."""
    assert await _why(rejected, _UPLOAD) == ALIKE
    await rejected.answer(ReviewStatus.APPROVED)
    assert await rejected.run(_UPLOAD) is None
    assert rejected.shell.ran == [_UPLOAD, _UPLOAD]
    assert await _why(rejected, SHIP) == SAME
    await rejected.answer(ReviewStatus.REJECTED)

    assert await _why(rejected, _UPLOAD) == ALIKE, "that was rejected since"


async def test_what_is_rejected_while_its_card_is_open_still_counts(rejected: Chat):
    """The user approved it as another way to do the one thing its card named."""
    assert await _why(rejected, _UPLOAD) == ALIKE
    [other_way] = rejected.waiting()
    assert await rejected.run("npm run ship:docs")
    [docs] = [card for card in rejected.waiting() if card is not other_way]
    docs.status, other_way.status = ReviewStatus.REJECTED, ReviewStatus.APPROVED
    assert await rejected.run("npm run ship:docs") == {}, "refused with no new card"
    assert await rejected.run(_UPLOAD) is None

    assert await _why(rejected, _UPLOAD) == ALIKE.replace(SHIP, "npm run ship:docs")


async def test_rejected_again_it_keeps_what_it_was_first_held_for(rejected: Chat):
    assert await _why(rejected, SHIP) == SAME
    await rejected.answer(ReviewStatus.REJECTED)
    [kept] = await _kept()
    assert (kept.command, kept.held_for, kept.variant) == (SHIP, WHY, False)


async def test_a_rejected_variant_keeps_that_too_once_the_first_is_approved(
    rejected: Chat,
):
    assert await _why(rejected, _UPLOAD) == ALIKE
    [variant] = rejected.waiting()
    assert await rejected.run(SHIP)
    [same] = [card for card in rejected.waiting() if card is not variant]
    same.status, variant.status = ReviewStatus.APPROVED, ReviewStatus.REJECTED
    assert await rejected.run(SHIP) is None
    assert await _kept() == []

    assert await rejected.run(_UPLOAD) == {}, "refused with no new card"
    [kept] = await _kept()
    assert (kept.command, kept.held_for, kept.variant) == (_UPLOAD, WHY, True)
    assert await _why(rejected, _UPLOAD) == SAME


async def test_an_answer_met_before_the_next_turn_counts_too(chat: Chat):
    """The model proposes the command again in the turn that opened its card."""
    assert await chat.run(SHIP)
    [card] = chat.waiting()
    card.status = ReviewStatus.REJECTED
    assert await chat.run(SHIP) == {}, "refused with no new card"
    assert await chat.run("ls") is None
    assert await _why(chat, SHIP) == SAME

    [card] = chat.waiting()
    card.status = ReviewStatus.APPROVED
    assert await chat.run(SHIP) is None
    assert await _why(chat, SHIP) == WHY


async def test_it_counts_in_its_chat_and_for_who_rejected_it(rejected: Chat):
    assert await _why(rejected, SHIP, session_id="another") == WHY
    rejected.cards.rows.clear()
    assert await _why(rejected, SHIP, user_id="user-2") == WHY


@pytest.mark.parametrize("mode", ["ask_first", "auto", "unsupervised"])
async def test_only_what_was_rejected_asks_in_every_mode(rejected: Chat, mode):
    assert await rejected.run("ls", mode=mode) is None
    assert await _why(rejected, SHIP, mode=mode) == SAME


@pytest.mark.parametrize("scope", ["chat", "team"])
async def test_an_ask_stored_for_the_whole_shell_leaves_it_to_the_supervisor(
    chat: Chat, scope: str
):
    """What a rejection stored before it was kept by its command, a wider one too where
    it took back a wider rule."""
    if scope == "team":
        await chat_rules.set_scoped_rule("team", "user-1", None, "bash_exec", "ask")
    else:
        await chat_rules.set_ask(
            "session-1", "bash_exec", "user-1", None, this_chat_only=False
        )
    assert await chat.run("ls") is None
    chat.supervisor.assert_awaited_once()
    assert await _why(chat, SHIP) == WHY


async def test_a_rejected_block_asks_for_the_rest_of_the_chat_as_before(rejected: Chat):
    rejected.shell = _Block()
    card = await rejected.run(SHIP)
    assert card and card["reason_kind"] == "mode", "it is not compared"
    await rejected.answer(ReviewStatus.REJECTED)

    assert await _why(rejected, "ls") == chat_rules.DECLINED
    assert [one.command for one in await _kept()] == [SHIP]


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


async def test_in_a_team_experts_chat_it_changes_nothing_but_that_command(chat: Chat):
    """How much the expert may do is for its managers to say. The user's wider rules count
    for nothing there, and a rejection leaves them as they are."""
    chat.expert = TeamExpertActor(
        expert_id="ada", organization_id="org", team_id="squad", user_id="user-1"
    )
    for key in ("bash_exec", "block:send"):
        await chat_rules.set_scoped_rule("team", "user-1", None, key, "allow")
    assert await _why(chat, SHIP) == WHY
    await chat.answer(ReviewStatus.REJECTED)
    chat.supervisor.reset_mock()
    assert await chat.run("npm publish", mode="unsupervised") is None
    chat.supervisor.assert_not_awaited()
    assert await _why(chat, SHIP, mode="unsupervised") == SAME
    await chat.answer(ReviewStatus.REJECTED)

    chat.shell = _Block()
    assert await chat.run(SHIP)
    await chat.answer(ReviewStatus.REJECTED)
    assert await _why(chat, "ls", mode="unsupervised") == chat_rules.DECLINED
    elsewhere = await chat_rules.rule_for("another", "block:send", "user-1", None)
    assert elsewhere and elsewhere.rule == "allow"


async def test_under_an_allow_given_since_it_still_asks(rejected: Chat):
    """And so does a command that can't be told, each time: it may do the same."""
    await chat_rules.set_rule("session-1", "user-1", "bash_exec", "allow")
    assert await rejected.run("npm publish") is None
    rejected.supervisor.assert_not_awaited()
    assert await _why(rejected, SHIP) == SAME
    await rejected.answer(ReviewStatus.REJECTED)

    rejected.shell.files = RunFiles(unclear=['bash "$f"'])
    untold = 'Could not tell what this runs (bash "$f"), so it couldn\'t be compared with the commands you declined in this chat.'
    assert await _why(rejected, _LOOP) == untold
    await rejected.answer(ReviewStatus.APPROVED)
    assert await _why(rejected, _LOOP) == untold
    await rejected.answer(ReviewStatus.REJECTED)
    assert [one.held_for for one in await _kept()] == [untold, WHY]


async def test_all_rejections_are_kept_and_never_in_the_clear(chat: Chat):
    commands = [f"npm run ship -- --part {n}" for n in range(declined.COMPARED + 1)]
    for command in commands:
        assert await chat.run(command)
        await chat.answer(ReviewStatus.REJECTED)
    assert await chat.run("ls") is None
    assert _compared_with(chat) == commands[:0:-1], "the newest"
    assert await _why(chat, commands[0]) == SAME
    # With its space, which the encrypted text never holds: "npm" can turn up in it.
    assert "npm run" not in str(chat.redis.hashes) + str(chat.redis.strings)
    [left] = [t for key, t in chat.redis.expire_in.items() if ":declined:" in key]
    assert left == 90 * 24 * 60 * 60


async def test_rejected_variants_ask_and_are_not_compared_with(rejected: Chat):
    ways = [f"./upload.sh {n}" for n in range(declined.COMPARED + 1)]
    for command in ways:
        rejected.alike[command] = 0.9
        assert await _why(rejected, command) == ALIKE
        await rejected.answer(ReviewStatus.REJECTED)
    assert await rejected.run("ls") is None
    assert _compared_with(rejected) == [SHIP]
    assert await _why(rejected, ways[0]) == SAME


async def test_of_two_cards_for_it_the_rejected_one_counts(rejected: Chat):
    """One text can be proposed twice, as with another time limit."""
    assert await rejected.run(SHIP)
    assert await rejected.run(SHIP, timeout=60)
    first, second = rejected.waiting()
    first.status, second.status = ReviewStatus.REJECTED, ReviewStatus.APPROVED
    await rejected.next_turn()
    assert rejected.shell.ran == [SHIP]
    assert await _why(rejected, SHIP) == SAME


async def test_a_rejection_kept_while_another_card_is_approved_counts(rejected: Chat):
    """The same, where two calls of one turn meet both answers at once."""
    assert await rejected.run(SHIP)
    assert await rejected.run(SHIP, timeout=60)
    first, second = rejected.waiting()
    first.status, second.status = ReviewStatus.APPROVED, ReviewStatus.REJECTED
    rejected.redis.meanwhile = lambda: rejected.run(SHIP, timeout=60)
    await rejected.run(SHIP)
    assert rejected.shell.ran == [SHIP] and rejected.redis.meanwhile is None
    assert await _why(rejected, SHIP) == SAME


async def test_a_command_with_a_broken_character_is_kept_too(chat: Chat):
    command = f"{SHIP} # \ud83d"
    assert await chat.run(command)
    await chat.answer(ReviewStatus.REJECTED)
    assert await _why(chat, command) == SAME


async def test_an_outage_stops_neither_answer(rejected: Chat):
    """A rejection that cannot be kept leaves the command to the judges, and an approval
    that cannot be kept asks once more."""
    down = AsyncMock(side_effect=ConnectionError)
    assert await rejected.run("npm run ship:docs")
    with patch.object(declined, "get_redis_async", down):
        [heard] = await rejected.answer(ReviewStatus.REJECTED)
    assert "declined" in heard and rejected.shell.ran == []

    assert await rejected.run(SHIP)
    with patch.object(declined, "get_redis_async", down):
        await rejected.answer(ReviewStatus.APPROVED)
    assert rejected.shell.ran == [SHIP]
    assert await _why(rejected, SHIP) == SAME


async def test_a_list_that_cannot_be_read_asks_without_claiming_a_rejection(
    rejected: Chat,
):
    with patch.object(declined, "in_chat", AsyncMock(side_effect=ConnectionError)):
        card = await rejected.run("ls")
    assert card and card["reason"] == chat_rules.UNREADABLE
    assert card["chat_rules_allowed"] == []


async def test_a_card_about_the_rules_leaves_no_reason_to_compare_by(chat: Chat):
    unread = chat_rules.RuleHit(rule="unreadable")
    with patch.object(chat_rules, "rule_for", AsyncMock(return_value=unread)):
        assert await _why(chat, SHIP) == chat_rules.UNREADABLE
    await chat.answer(ReviewStatus.REJECTED)
    assert [(one.command, one.held_for) for one in await _kept()] == [(SHIP, "")]


@pytest.mark.parametrize(
    "answer, command, why",
    [(ReviewStatus.APPROVED, SHIP, WHY), (ReviewStatus.REJECTED, _UPLOAD, ALIKE)],
)
async def test_one_that_cannot_be_read_asks_by_its_text_and_holds_nothing_else(
    rejected: Chat, answer: ReviewStatus, command: str, why: str
):
    """Until it is answered again. This one had been approved in between."""
    for earlier in (ReviewStatus.APPROVED, ReviewStatus.REJECTED):
        assert await rejected.run(SHIP)
        await rejected.answer(earlier)
    [kept] = [h for key, h in rejected.redis.hashes.items() if ":declined:" in key]
    kept[declined.key_of(SHIP)] = kept["accepted:x"] = "not what was stored"
    assert await rejected.run("ls") is None
    rejected.jev.assert_not_awaited()
    assert await _why(rejected, SHIP) == SAME
    await rejected.answer(answer)
    assert await _why(rejected, command) == why

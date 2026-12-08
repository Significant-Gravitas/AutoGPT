"""The ``SessionStart`` hook hands the model back what compaction dropped.

Compaction replaces the session's first user message, and the first-turn
blocks at its start, with a summary. With matcher ``compact`` the CLI starts
these callbacks right after it, all at the same time, and puts every one's
``additionalContext`` after the summary in the order the callbacks answer.
Each callback's context is capped on its own, so the re-send goes out in
parts, one per callback.
"""

import asyncio
import logging
import re

import pytest

from . import after_compaction_handout
from .after_compaction import AFTER_COMPACTION_MAX_PARTS
from .after_compaction_handout import AfterCompactionHandout
from .security_hooks import create_security_hooks

# Only stops a hung test: these waits finish in milliseconds.
_HANG_SECONDS = 10


@pytest.fixture
def patient_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """An order wait no slow runner can outlast, so a test that checks the
    answer order checks the handout, not the 2-second fallback."""
    monkeypatch.setattr(after_compaction_handout, "_ORDER_WAIT_S", 60.0)


def _session_start_matcher(context_after_compaction):
    hooks = create_security_hooks(
        user_id="u1",
        context_after_compaction=context_after_compaction,
        allowed_tools=(),
    )
    (matcher,) = hooks["SessionStart"]
    return matcher


async def _fire_hooks(
    hooks, source: str = "compact", *, start_order=None, **fields: str
):
    """Run one compaction's callbacks the way the CLI and SDK do: every
    callback in its own task, all in flight together.

    Returns each callback's result by part, and the parts in the order their
    callbacks answered. ``start_order`` is the order the callbacks start in
    (registration order when not given); ``fields`` go into the hook input.
    """
    answered: list[int] = []

    async def run(part: int) -> dict:
        result = await hooks[part](
            {"hook_event_name": "SessionStart", "source": source, **fields},
            None,
            {"signal": None},
        )
        answered.append(part)
        return result

    order = list(start_order or range(len(hooks)))
    results = await asyncio.gather(*(run(part) for part in order))
    return [results[order.index(part)] for part in range(len(hooks))], answered


async def _fire(context_after_compaction, source: str, **fields: str) -> list[dict]:
    results, _ = await _fire_hooks(
        _session_start_matcher(context_after_compaction).hooks, source, **fields
    )
    return results


def _resent(part: str) -> dict:
    return {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": part,
        }
    }


def test_not_registered_without_a_context_source():
    hooks = create_security_hooks(user_id="u1", allowed_tools=())

    assert "SessionStart" not in hooks


def test_one_bounded_callback_per_part_for_compaction():
    async def _context() -> list[str]:
        return ["ctx"]

    matcher = _session_start_matcher(_context)

    assert matcher.matcher == "compact"
    assert len(matcher.hooks) == AFTER_COMPACTION_MAX_PARTS
    # The CLI waits on these before it carries on after the summary.
    assert matcher.timeout is not None and matcher.timeout > 0


@pytest.mark.asyncio
async def test_compaction_hands_back_the_context():
    async def _context() -> list[str]:
        return ["<available_skills>\n- name: weekly-report\n</available_skills>"]

    first, *rest = await _fire(_context, "compact")

    assert first == _resent(
        "<available_skills>\n- name: weekly-report\n</available_skills>"
    )
    assert rest == [{}] * (AFTER_COMPACTION_MAX_PARTS - 1)


@pytest.mark.asyncio
async def test_parts_go_out_in_order_from_one_rebuild():
    rebuilds: list[int] = []

    async def _context() -> list[str]:
        rebuilds.append(1)
        return ["lead and skills", "team", "user"]

    results = await _fire(_context, "compact")

    assert results[:3] == [_resent("lead and skills"), _resent("team"), _resent("user")]
    assert results[3:] == [{}] * (AFTER_COMPACTION_MAX_PARTS - 3)
    assert rebuilds == [1]


@pytest.mark.asyncio
async def test_every_compaction_rebuilds():
    versions = iter([["first"], ["second"]])

    async def _context() -> list[str]:
        return next(versions)

    hooks = _session_start_matcher(_context).hooks
    sent = []
    for _ in range(2):
        results, _ = await _fire_hooks(hooks)
        sent.append(
            [r["hookSpecificOutput"]["additionalContext"] for r in results if r]
        )

    assert sent == [["first"], ["second"]]


@pytest.mark.asyncio
@pytest.mark.usefixtures("patient_order")
@pytest.mark.parametrize(
    "start_order",
    [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]],
    ids=["registration", "reversed", "shuffled"],
)
async def test_parts_answer_in_part_order_whichever_callback_starts_first(start_order):
    rebuilds: list[int] = []

    async def _context() -> list[str]:
        rebuilds.append(1)
        await asyncio.sleep(0)
        return ["one", "two", "three", "four"]

    hooks = _session_start_matcher(_context).hooks

    results, answered = await _fire_hooks(hooks, start_order=start_order)

    assert results == [_resent(p) for p in ("one", "two", "three", "four")]
    assert answered == [0, 1, 2, 3]
    assert rebuilds == [1]


@pytest.mark.asyncio
@pytest.mark.usefixtures("patient_order")
async def test_a_second_compaction_started_in_reverse_gets_its_own_rebuild():
    versions = iter([["a1", "a2", "a3", "a4"], ["b1", "b2", "b3", "b4"]])

    async def _context() -> list[str]:
        await asyncio.sleep(0)
        return next(versions)

    hooks = _session_start_matcher(_context).hooks

    first, first_answered = await _fire_hooks(hooks)
    second, second_answered = await _fire_hooks(hooks, start_order=[3, 2, 1, 0])

    assert first == [_resent(p) for p in ("a1", "a2", "a3", "a4")]
    assert second == [_resent(p) for p in ("b1", "b2", "b3", "b4")]
    assert first_answered == second_answered == [0, 1, 2, 3]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["startup", "resume", "clear"])
async def test_other_session_starts_send_nothing(source):
    calls: list[str] = []

    async def _context() -> list[str]:
        calls.append(source)
        return ["ctx"]

    assert await _fire(_context, source) == [{}] * AFTER_COMPACTION_MAX_PARTS
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("part", range(AFTER_COMPACTION_MAX_PARTS))
async def test_a_subagents_compaction_gets_nothing(part, caplog):
    """The blocks are the chat's, so a sub-agent's compaction (``agent_id``
    set) starts no rebuild in any callback, and part 0 alone logs it, with
    the CLI's values escaped."""
    rebuilds: list[int] = []

    async def _context() -> list[str]:
        rebuilds.append(1)
        return ["ctx"]

    callback = _session_start_matcher(_context).hooks[part]
    with caplog.at_level(logging.INFO, logger=after_compaction_handout.__name__):
        (result,), _ = await _fire_hooks(
            [callback], agent_id="a1\n-forged‮", agent_type="general-purpose"
        )

    assert result == {}
    assert rebuilds == []
    logged = [r.getMessage() for r in caplog.records if "sub-agent" in r.getMessage()]
    assert len(logged) == (1 if part == 0 else 0)
    assert not [line for line in logged if "\n" in line or "‮" in line]


@pytest.mark.asyncio
async def test_a_main_thread_with_an_agent_type_still_gets_its_context():
    """A main thread started with ``--agent`` has an ``agent_type`` but no
    ``agent_id``: it is the chat, so its context comes back."""

    async def _context() -> list[str]:
        return ["ctx"]

    first, *rest = await _fire(_context, "compact", agent_type="general-purpose")

    assert first == _resent("ctx")
    assert rest == [{}] * (AFTER_COMPACTION_MAX_PARTS - 1)


@pytest.mark.asyncio
async def test_nothing_to_resend_sends_nothing():
    async def _context() -> list[str]:
        return []

    assert await _fire(_context, "compact") == [{}] * AFTER_COMPACTION_MAX_PARTS


@pytest.mark.asyncio
async def test_a_failed_rebuild_does_not_fail_the_hooks():
    async def _context() -> list[str]:
        raise RuntimeError("understanding lookup failed")

    assert await _fire(_context, "compact") == [{}] * AFTER_COMPACTION_MAX_PARTS


@pytest.mark.asyncio
async def test_a_rebuild_nobody_waits_for_any_more_is_stopped(caplog):
    """A stopped turn, or the CLI's hook timeout, cancels the callbacks; the
    rebuild they shared stops with them rather than running on with the
    closed turn's state, and the log says so."""
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def rebuild() -> list[str]:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return []

    handout = AfterCompactionHandout(rebuild)
    callbacks = [
        asyncio.create_task(handout.part(i)) for i in range(AFTER_COMPACTION_MAX_PARTS)
    ]
    with caplog.at_level(logging.WARNING, logger=after_compaction_handout.__name__):
        try:
            await asyncio.wait_for(started.wait(), _HANG_SECONDS)
        finally:
            # The stopped turn: every callback goes, even if the wait failed.
            for callback in callbacks:
                callback.cancel()
            await asyncio.gather(*callbacks, return_exceptions=True)

    await asyncio.wait_for(cancelled.wait(), _HANG_SECONDS)
    (warning,) = [r for r in caplog.records if "rebuild abandoned" in r.getMessage()]
    assert re.search(r"rebuild abandoned after \d+\.\ds", warning.getMessage())


@pytest.mark.asyncio
async def test_a_callback_racing_a_stopped_rebuild_starts_a_fresh_one():
    """The last waiter cancels the rebuild, but the task reports cancelled only
    once it runs again; a callback that joins in between gets its own
    rebuild rather than the one being stopped."""
    calls = 0

    async def rebuild() -> list[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.Event().wait()
        return ["", "fresh"]

    handout = AfterCompactionHandout(rebuild, order_wait_s=0.05)
    stopped = asyncio.create_task(handout.part(0))
    await asyncio.sleep(0)
    # The late callback runs right after the stopped one cancels the rebuild,
    # before the rebuild task has run again to finish cancelling.
    stopped.cancel()
    late = asyncio.create_task(handout.part(1))

    assert await asyncio.wait_for(late, _HANG_SECONDS) == "fresh"
    assert calls == 2
    assert stopped.cancelled()


@pytest.mark.asyncio
async def test_one_cancelled_callback_leaves_the_rebuild_to_the_others():
    release = asyncio.Event()

    async def rebuild() -> list[str]:
        await release.wait()
        return ["first", "second"]

    handout = AfterCompactionHandout(rebuild, order_wait_s=0.1)
    first = asyncio.create_task(handout.part(0))
    second = asyncio.create_task(handout.part(1))
    await asyncio.sleep(0)
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    release.set()

    assert await asyncio.wait_for(second, _HANG_SECONDS) == "second"


@pytest.mark.asyncio
async def test_a_callback_after_a_stopped_rebuild_starts_a_fresh_one():
    calls = 0

    async def rebuild() -> list[str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.Event().wait()
        return ["", "fresh"]

    handout = AfterCompactionHandout(rebuild, order_wait_s=0.05)
    stopped = asyncio.create_task(handout.part(0))
    await asyncio.sleep(0)
    stopped.cancel()
    await asyncio.gather(stopped, return_exceptions=True)

    assert await asyncio.wait_for(handout.part(1), _HANG_SECONDS) == "fresh"
    assert calls == 2


@pytest.mark.asyncio
async def test_a_part_whose_predecessor_never_comes_goes_out_and_says_so(caplog):
    """If the CLI stops calling every callback, a part goes out out of order
    rather than not at all, and the log says which one it gave up on."""

    async def rebuild() -> list[str]:
        return ["first", "second"]

    handout = AfterCompactionHandout(rebuild, order_wait_s=0.05)

    with caplog.at_level(logging.WARNING):
        assert await asyncio.wait_for(handout.part(1), _HANG_SECONDS) == "second"

    assert "part 1 went out without part 0" in caplog.text

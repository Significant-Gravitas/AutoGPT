"""A keyed create looks its key up before it writes (`created_once`), or,
with nothing to check before its insert, inserts first and looks the key up
only when refused on it (`inserted_once`); either answers a send that lost
the race to insert it with what the winner wrote. A resend is an attempt
after the first (`answering_a_resend`) (`backend.data.keyed_writes`)."""

from contextvars import copy_context
from unittest.mock import AsyncMock

import pytest
from prisma.errors import UniqueViolationError

from backend.data.db_accessors import context_without_live_leases
from backend.data.keyed_writes import (
    answering_a_resend,
    created_once,
    inserted_once,
)
from backend.util.rpc_metrics import answering_attempt


def _unique_violation() -> UniqueViolationError:
    return UniqueViolationError(
        {
            "user_facing_error": {
                "message": "Unique constraint failed on the fields: (`id`)"
            }
        }
    )


async def test_without_a_key_it_writes_and_looks_nothing_up():
    made, make = AsyncMock(return_value="first"), AsyncMock(return_value="new")

    assert await created_once(None, made, make) == "new"
    made.assert_not_awaited()


async def test_a_key_already_written_is_answered_without_writing():
    made, make = AsyncMock(return_value="first"), AsyncMock(return_value="new")

    assert await created_once("key-1", made, make) == "first"
    make.assert_not_awaited()


async def test_a_key_not_written_yet_is_written():
    made, make = AsyncMock(return_value=None), AsyncMock(return_value="new")

    assert await created_once("key-1", made, make) == "new"
    assert (made.await_count, make.await_count) == (1, 1)


async def test_a_send_that_loses_the_race_to_insert_answers_with_the_winners_row():
    """Both sends looked the key up before either wrote it: the second's
    insert is refused on the key, and it answers with what the first wrote."""
    made = AsyncMock(side_effect=[None, "the winner's"])
    make = AsyncMock(side_effect=_unique_violation())

    assert await created_once("key-1", made, make) == "the winner's"


async def test_a_conflict_on_something_else_than_the_key_is_raised():
    """Refused on another unique rule, with the key still free: the refusal
    is this write's, as it would be without the key."""
    made = AsyncMock(return_value=None)
    make = AsyncMock(side_effect=_unique_violation())

    with pytest.raises(UniqueViolationError):
        await created_once("key-1", made, make)
    assert made.await_count == 2


async def test_an_insert_first_create_looks_nothing_up_when_it_writes():
    made, make = AsyncMock(return_value="first"), AsyncMock(return_value="new")

    assert await inserted_once("key-1", made, make) == "new"
    made.assert_not_awaited()


async def test_an_insert_first_create_refused_on_its_key_answers_with_the_row():
    """Its earlier send, or another send of it, wrote the key first: the
    insert is refused on it, and the answer is that row."""
    made = AsyncMock(return_value="the first send's")
    make = AsyncMock(side_effect=_unique_violation())

    assert await inserted_once("key-1", made, make) == "the first send's"


async def test_an_insert_first_create_refused_on_something_else_is_raised():
    made = AsyncMock(return_value=None)
    make = AsyncMock(side_effect=_unique_violation())

    with pytest.raises(UniqueViolationError):
        await inserted_once("key-1", made, make)


async def test_an_insert_first_create_without_a_key_looks_nothing_up():
    made, make = AsyncMock(return_value="first"), AsyncMock(
        side_effect=_unique_violation()
    )

    with pytest.raises(UniqueViolationError):
        await inserted_once(None, made, make)
    made.assert_not_awaited()


@pytest.mark.parametrize(("attempt", "resend"), [(1, False), (2, True), (5, True)])
def test_a_resend_is_an_attempt_after_the_first(attempt: int, resend: bool):
    token = answering_attempt.set(attempt)
    try:
        assert answering_a_resend() is resend
    finally:
        answering_attempt.reset(token)


def test_a_function_called_in_process_is_a_first_send():
    assert answering_a_resend() is False


def test_work_a_resend_leaves_running_is_a_first_send():
    """A task a resend awaits is part of its answer, but work it leaves
    running once answered, started where such work starts, is not: its
    writes are first sends of their own."""
    token = answering_attempt.set(2)
    try:
        awaited = copy_context().run(answering_a_resend)
        left_running = context_without_live_leases().run(answering_a_resend)
    finally:
        answering_attempt.reset(token)

    assert (awaited, left_running) == (True, False)

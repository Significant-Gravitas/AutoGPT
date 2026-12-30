"""Opening and answering reviews, against the real Postgres."""

import asyncio
import logging
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma.actions import PendingHumanReviewActions
from prisma.enums import ReviewStatus
from prisma.models import PendingHumanReview

from backend.data import human_review
from backend.data.expert_task_fixtures import task_user
from backend.data.human_review import (
    get_or_create_human_review,
    process_all_reviews_for_execution,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


async def test_two_opens_of_one_new_review_at_once_keep_one_waiting_row(
    user_id, mocker, caplog
):
    """The same gated call twice in one parallel tool batch: both share the
    review id and open it at the same moment. Both read no row and both
    create it, so the second create fails on the id. The open that loses the
    race reads back the row the other made: both are left waiting on it, and
    nothing is logged as an error."""
    both_read_before_either_writes(mocker)
    node_exec_id = f"copilot-node-gate-post:{uuid4().hex[:16]}"

    with caplog.at_level(logging.ERROR):
        opened = await asyncio.wait_for(
            asyncio.gather(_open(user_id, node_exec_id), _open(user_id, node_exec_id)),
            timeout=10,
        )

    rows = await PendingHumanReview.prisma().find_many(
        where={"nodeExecId": node_exec_id}
    )
    assert opened == [None, None]
    assert [row.status for row in rows] == [ReviewStatus.WAITING]
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


async def test_a_grouped_answer_beaten_to_one_card_outside_the_lock_lands_none_of_it(
    user_id, monkeypatch
):
    """Not every writer takes a scope's lock: resetting an expert declines its
    chats' waiting cards without it, as stopping a run does its reviews. One
    lands after a grouped answer has read its three cards under the lock, on
    the card it writes last, so its first two writes are in when it finds
    that one taken: it is refused whole, and those two still wait."""
    chat_session_id = f"chat-{uuid4().hex}"
    *first, last = sorted([await _open_in(user_id, chat_session_id) for _ in range(3)])
    answer_all = human_review._answer_all

    async def declined_outside_the_lock(*args, **kwargs):
        await asyncio.wait_for(
            PendingHumanReview.prisma().update_many(
                where={"nodeExecId": last, "status": ReviewStatus.WAITING},
                data={"status": ReviewStatus.REJECTED},
            ),
            timeout=10,
        )
        return await answer_all(*args, **kwargs)

    monkeypatch.setattr(human_review, "_answer_all", declined_outside_the_lock)

    with pytest.raises(ValueError, match="already processed"):
        await asyncio.wait_for(
            process_all_reviews_for_execution(
                user_id,
                {card: (ReviewStatus.APPROVED, None, None) for card in (*first, last)},
            ),
            timeout=10,
        )

    rows = await PendingHumanReview.prisma().find_many(
        where={"chatSessionId": chat_session_id}, order={"nodeExecId": "asc"}
    )
    assert [row.status for row in rows] == [
        ReviewStatus.WAITING,
        ReviewStatus.WAITING,
        ReviewStatus.REJECTED,
    ]


def both_read_before_either_writes(mocker) -> None:
    """Prisma's upsert reads the row, then creates it when there is none, in
    two statements. Hold the first two opens between the two until both have
    read, the order two identical calls of one parallel batch can take; any
    later open goes straight through."""
    real_find_unique = PendingHumanReviewActions.find_unique
    real_create = PendingHumanReviewActions.create
    real_upsert = PendingHumanReviewActions.upsert
    both_read = asyncio.Barrier(2)
    held: list[int] = []

    async def upsert(self, where, data, **kwargs):
        if len(held) >= 2:
            return await real_upsert(self, where=where, data=data, **kwargs)
        held.append(1)
        found = await real_find_unique(self, where=where)
        await both_read.wait()
        if found is not None:
            return found
        return await real_create(self, data=data["create"])

    mocker.patch.object(PendingHumanReviewActions, "upsert", upsert)


async def _open(user_id: str, node_exec_id: str) -> None:
    return await get_or_create_human_review(
        user_id=user_id,
        node_exec_id=node_exec_id,
        chat_session_id=f"chat-{node_exec_id}",
        input_data={"content": "Ship it"},
        message="Post to Discord",
        editable=False,
        alert=False,
    )


async def _open_in(user_id: str, chat_session_id: str) -> str:
    node_exec_id = f"copilot-node-gate-post:{uuid4().hex[:16]}"
    await get_or_create_human_review(
        user_id=user_id,
        node_exec_id=node_exec_id,
        chat_session_id=chat_session_id,
        input_data={"content": "Ship it"},
        message="Post to Discord",
        editable=False,
        alert=False,
    )
    return node_exec_id

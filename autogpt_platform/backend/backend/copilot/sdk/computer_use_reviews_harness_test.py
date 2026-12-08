"""The review table a chat's review cards live in, in memory, for the tests
of computer use on an account without the approval system
(``computer_use_review_test``, ``recording_tools_test`` and the whole turns of
``local_pc_turn_test``). No tests of its own.

What runs for real: the handler, ``computer_use_asking``, the
``resume_capability`` tool, and the review route's own rule for where an
"approve future" is kept. What stands in is the table: each function here
does what its namesake in ``data/human_review.py`` does to a row.
"""

import contextlib
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

from prisma.enums import ReviewStatus

from backend.api.features.graph_executions.review import service as review_service
from backend.api.features.graph_executions.review.model import (
    PendingHumanReviewModel,
    ReviewItem,
)
from backend.copilot.constants import (
    COPILOT_SESSION_PREFIX,
    parse_node_id_from_exec_id,
)
from backend.data.human_review import ReviewResult, get_auto_approve_key


class Reviews:
    """What the review table holds for one user: the cards their chats
    opened, the answers, and what they allowed for the rest of a chat."""

    def __init__(self, user_id: str = "user-1") -> None:
        self.user_id = user_id
        self.rows: dict[str, PendingHumanReviewModel] = {}

    @contextlib.contextmanager
    def in_place(self) -> Iterator["Reviews"]:
        with contextlib.ExitStack() as stack:
            for target in (
                "backend.copilot.sdk.computer_use_asking.review_db",
                "backend.copilot.tools.resume_capability.review_db",
            ):
                stack.enter_context(patch(target, lambda: self))
            yield self

    # What the user does.

    def waiting(self) -> list[PendingHumanReviewModel]:
        return [row for row in self.rows.values() if row.status == ReviewStatus.WAITING]

    async def answer(
        self, approved: bool = True, *, remember: bool | None = None
    ) -> PendingHumanReviewModel:
        """Answer the one card that waits, as the chat page does. *remember*
        is its "Allow for the rest of this chat" switch; left out, the switch
        is as the card opened it. The page sends the card's data back with
        the answer, and the route keeps an "approve future" under the node the
        review's id names."""
        (row,) = self.waiting()
        assert isinstance(row.payload, dict)
        switch = row.payload["remember"] if remember is None else remember
        item = ReviewItem(
            node_exec_id=row.node_exec_id,
            approved=approved,
            message=None,
            reviewed_data=None if switch and approved else row.payload,
            auto_approve_future=bool(switch and approved),
        )
        answered = row.model_copy(
            update={
                "status": (
                    ReviewStatus.APPROVED if approved else ReviewStatus.REJECTED
                ),
                "reviewed_at": datetime.now(UTC),
            }
        )
        self.rows[row.node_exec_id] = answered
        with patch.object(
            review_service, "create_auto_approval_record", self._approve_future
        ):
            failed = await review_service._record_auto_approvals(
                self.user_id,
                {item.node_exec_id: item.auto_approve_future},
                {item.node_exec_id: answered},
                None,
            )
        assert failed == 0
        return answered

    def remembered(self) -> list[str]:
        """The ids of the "approve future" records on the table."""
        return sorted(key for key in self.rows if key.startswith("auto_approve_"))

    # The table, as far as a chat's review uses it.

    async def check_approval(
        self,
        node_exec_id: str,
        node_id: str,
        user_id: str,
        input_data: Any = None,
        graph_exec_id: str | None = None,
        chat_session_id: str | None = None,
    ) -> ReviewResult | None:
        assert chat_session_id and graph_exec_id is None
        keys = [
            node_exec_id,
            get_auto_approve_key(chat_session_id, node_id),
            get_auto_approve_key(f"{COPILOT_SESSION_PREFIX}{chat_session_id}", node_id),
        ]
        for key in keys:
            row = self.rows.get(key)
            if (
                row is not None
                and row.status == ReviewStatus.APPROVED
                and row.user_id == user_id
            ):
                return ReviewResult(
                    data=row.payload,
                    status=ReviewStatus.APPROVED,
                    message="",
                    processed=True,
                    node_exec_id=row.node_exec_id,
                )
        return None

    async def get_pending_reviews_for_chat_session(
        self, chat_session_id: str, user_id: str
    ) -> list[PendingHumanReviewModel]:
        return [
            row
            for row in self.waiting()
            if row.session_id == chat_session_id and row.user_id == user_id
        ]

    async def get_or_create_human_review(
        self,
        user_id: str,
        node_exec_id: str,
        input_data: Any,
        message: str,
        editable: bool,
        chat_session_id: str | None = None,
        organization_id: str | None = None,
        team_id: str | None = None,
    ) -> ReviewResult | None:
        assert chat_session_id
        self.rows.setdefault(
            node_exec_id,
            PendingHumanReviewModel(
                node_exec_id=node_exec_id,
                node_id=parse_node_id_from_exec_id(node_exec_id),
                user_id=user_id,
                session_id=chat_session_id,
                payload=input_data,
                instructions=message,
                editable=editable,
                status=ReviewStatus.WAITING,
                created_at=datetime.now(UTC),
            ),
        )
        return None

    async def get_reviews_by_node_exec_ids(
        self, node_exec_ids: list[str], user_id: str
    ) -> dict[str, PendingHumanReviewModel]:
        return {
            key: self.rows[key]
            for key in node_exec_ids
            if key in self.rows and self.rows[key].user_id == user_id
        }

    async def claim_approved_review(self, node_exec_id: str, user_id: str) -> bool:
        row = self.rows.get(node_exec_id)
        if (
            row is None
            or row.user_id != user_id
            or row.status != ReviewStatus.APPROVED
            or row.processed
        ):
            return False
        self.rows[node_exec_id] = row.model_copy(update={"processed": True})
        return True

    async def delete_review_by_node_exec_id(
        self, node_exec_id: str, user_id: str
    ) -> int:
        row = self.rows.get(node_exec_id)
        return int(
            row is not None
            and row.user_id == user_id
            and self.rows.pop(node_exec_id) is row
        )

    async def _approve_future(
        self,
        user_id: str,
        node_id: str,
        payload: Any,
        graph_exec_id: str | None = None,
        graph_id: str | None = None,
        graph_version: int | None = None,
        chat_session_id: str | None = None,
    ) -> None:
        """``create_auto_approval_record`` for a chat's review."""
        assert chat_session_id and graph_exec_id is None
        key = get_auto_approve_key(chat_session_id, node_id)
        self.rows.setdefault(
            key,
            PendingHumanReviewModel(
                node_exec_id=key,
                node_id=node_id,
                user_id=user_id,
                session_id=chat_session_id,
                payload=payload,
                instructions="Auto-approval record",
                editable=False,
                status=ReviewStatus.APPROVED,
                processed=True,
                created_at=datetime.now(UTC),
            ),
        )

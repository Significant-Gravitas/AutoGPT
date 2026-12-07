"""The approval system's stores, in memory, for the tests of computer use
(``computer_use_approval_test`` and the whole turns of ``local_pc_turn_test``).
No tests of its own.

The gate, its cards, its held calls and its rules run for real. What stands
in: the review table, the held-call store, the Redis the rules are kept in,
the supervisor's model call and the account's flag.
"""

import contextlib
from collections.abc import Iterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import AsyncMock, patch

from prisma.enums import ReviewStatus

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.gate import chat_rules, held
from backend.copilot.gate import review as review_store
from backend.copilot.gate.classifier import Judgement
from backend.copilot.trial_cost_context import TrialCostContext
from backend.util.json import sanitize_json

_GATE = "backend.copilot.gate"
Scope = Literal["chat", "expert", "team"]


class Approvals:
    """What the approval system has on record for one user: the cards it
    opened, the calls it holds for them and the rules the user set."""

    def __init__(self, user_id: str = "user-1", *, turned_on: bool = True) -> None:
        self.user_id = user_id
        # Whether the account has the approval system at all.
        self.turned_on = turned_on
        self.rows: dict[str, SimpleNamespace] = {}
        self.held: list[held.HeldCall] = []
        # The rule store's keys, as Redis holds them.
        self.rules: dict[str, str] = {}
        # A supervisor that would let anything run: only the user's word may
        # stand for a call that asks.
        self.supervisor = AsyncMock(
            return_value=Judgement(allowed=True, reason="looks fine")
        )

    @contextlib.contextmanager
    def in_place(self) -> Iterator["Approvals"]:
        with contextlib.ExitStack() as stack:
            for target, value in {
                f"{_GATE}.is_feature_enabled": AsyncMock(return_value=self.turned_on),
                f"{_GATE}.supervise": self.supervisor,
                f"{_GATE}.capture_cost_context": AsyncMock(
                    return_value=TrialCostContext(user_id=self.user_id, trial_id=None)
                ),
                f"{_GATE}.chat_rules.get_redis_async": AsyncMock(return_value=self),
                f"{_GATE}.chat_rules.get_chat_session_metadata": AsyncMock(
                    return_value=SimpleNamespace(expert_id=None)
                ),
            }.items():
                stack.enter_context(patch(target, value))
            for module, name, fake in (
                (review_store, "find_review", self.find_review),
                (review_store, "consume", self.consume),
                (review_store, "discard", self.discard),
                (review_store, "open_review_row", self.open_review_row),
                (held, "remember", self.remember),
                (held, "_held", self.held_calls),
                (held, "_claim", self.claim),
                (held, "review_db", lambda: self),
            ):
                stack.enter_context(patch.object(module, name, fake))
            yield self

    # What the user does.

    async def answer(
        self,
        status: ReviewStatus = ReviewStatus.APPROVED,
        *,
        rule: chat_rules.ChatRule | None = None,
        scope: Scope = "chat",
    ) -> SimpleNamespace:
        """Answer the one card that waits, as the review route does: with
        ``rule``, the menu's "from now on" for the card's own subject, at the
        scope picked there."""
        (row,) = [
            row for row in self.rows.values() if row.status == ReviewStatus.WAITING
        ]
        # Read before the answer lands, from the held call the gate stored: a
        # click can only rule on a subject the server put on a card.
        keys = await held.subject_keys(row.session_id, [row.node_exec_id])
        row.status = status
        row.reviewed_at = datetime.now(UTC)
        if rule is not None:
            await chat_rules.set_answer_rules(
                row.session_id,
                self.user_id,
                # The row stands in for the table's own model.
                cast(dict[str, PendingHumanReviewModel], {row.node_exec_id: row}),
                {row.node_exec_id: rule},
                keys,
                {row.node_exec_id: scope},
            )
        return row

    def waiting(self) -> list[SimpleNamespace]:
        return [r for r in self.rows.values() if r.status == ReviewStatus.WAITING]

    # The review table, as far as the gate uses it.

    async def find_review(self, review_id, user_id, session_id):
        row = self.rows.get(review_id)
        # A copy, as a read is: answering the card later leaves it as read.
        return SimpleNamespace(**vars(row)) if row else None

    async def consume(self, review, user_id):
        # The row as read: answered differently or replaced since, it stays.
        stored = self.rows.get(review.node_exec_id)
        if stored is None or (stored.status, stored.created_at) != (
            review.status,
            review.created_at,
        ):
            return False
        del self.rows[review.node_exec_id]
        return True

    async def discard(self, review, user_id):
        await self.consume(review, user_id)

    async def get_reviews_by_node_exec_ids(self, ids, user_id):
        return {i: self.rows[i] for i in ids if i in self.rows}

    async def open_review_row(self, review_id, user_id, session, payload, message):
        self.rows[review_id] = SimpleNamespace(
            node_exec_id=review_id,
            session_id=session.session_id,
            status=ReviewStatus.WAITING,
            created_at=datetime.now(UTC),
            updated_at=None,
            reviewed_at=None,
            payload=sanitize_json(payload),
            # What Home and a channel show for the card.
            message=message,
        )
        return True

    # The held-call store.

    async def remember(self, session_id, call):
        self.held.append(call)
        return True

    async def held_calls(self, session_id):
        return {call.review_id: call for call in self.held}

    async def claim(self, session_id, call):
        kept = [held for held in self.held if held is not call]
        claimed, self.held = len(kept) < len(self.held), kept
        return claimed

    # The Redis the rules are kept in, as far as ``chat_rules`` uses it.

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self.rules[key] = value

    async def get(self, key: str) -> str | None:
        return self.rules.get(key)

    async def mget_nonatomic(self, keys: list[str]) -> list[Any]:
        return [self.rules.get(key) for key in keys]

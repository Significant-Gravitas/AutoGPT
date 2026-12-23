"""What each take of the onboarding interview showed, kept in Postgres.

A take is a typed interview (one chat session) or a voice call that went
live. Its row (``OnboardingInterviewTake``) holds counts and outcomes only:
when it started and ended and why, how many answers the person gave and how
many words each had, whether a first task was agreed, and whether the person
confirmed the profile card, changed or not. No text of what anyone said is
stored here.

Every write here is best-effort: bounded by :data:`TAKE_WRITE_TIMEOUT_S`,
logged with the take's id cut short and the error's type, and never raised,
so it cannot fail or change an interview, a call or a finish. Each is keyed
on ``takeId`` and creates the row when it is missing, so a write that lands
before the row exists still lands. Every change to a row names its owner
too, so a take is only ever changed for the person it belongs to.

Writers: the typed interview (``onboarding_dump.interview``), the voice relay
as a call ends and once its transcript of record is made
(``voice_relay.session``, ``voice_relay.postcall``), and the finish routes
for the profile (``onboarding_dump.routes``).
"""

import asyncio
import logging
from collections.abc import Awaitable, Mapping
from datetime import UTC, datetime
from typing import Literal

import prisma.models
from prisma.errors import UniqueViolationError
from prisma.types import (
    OnboardingInterviewTakeCreateInput,
    OnboardingInterviewTakeUpdateManyMutationInput,
    OnboardingInterviewTakeWhereInput,
)
from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

TakeMode = Literal["typed", "voice"]

TakeEndReason = Literal[
    # Otto ended it: his end signal on a typed interview, his end tool on a
    # call.
    "otto",
    "turn_cap",
    # A call's time limit.
    "clock",
    "spend_cap",
    # The person's "I'm done" on a typed interview.
    "user_done",
    # The person hung up the call.
    "hangup",
    "scope",
    "idle",
    # A dropped connection, or a vendor, room or server failure, a crashed
    # server included.
    "cut_off",
    # Another take replaced it: a call that took the interview closes the
    # typed one; a call ended from another tab or by choosing to type.
    "superseded",
    # A reason this mapping does not know.
    "other",
]

# The typed interview's ending reasons (``InterviewEndReason``), and the
# close of one whose interview a call already took.
TYPED_END_REASONS: Mapping[str, TakeEndReason] = {
    "confirmed": "otto",
    "cap": "turn_cap",
    "idle": "idle",
    "scope": "scope",
    "user": "user_done",
    "superseded": "superseded",
}

# The voice relay's end reasons (``voice_relay.session.EndReason``), and the
# post-call job's for a call whose server died (``postcall.CRASHED``).
CALL_END_REASONS: Mapping[str, TakeEndReason] = {
    "finished": "otto",
    "wall_clock": "clock",
    "turn_cap": "turn_cap",
    "idle": "idle",
    "scope": "scope",
    "spend_cap": "spend_cap",
    "user_hangup": "hangup",
    "superseded": "superseded",
    "client_gone": "cut_off",
    "vendor_error": "cut_off",
    "room_error": "cut_off",
    "server_restart": "cut_off",
    "crashed": "cut_off",
}

PROFILE_UNCHANGED = "unchanged"
PROFILE_EDITED = "edited"

# How long one write may take before it is given up.
TAKE_WRITE_TIMEOUT_S = 5.0


def take_end_reason(mode: TakeMode, reason: str) -> TakeEndReason:
    """The row's ``endReason`` for a take of *mode* that ended on the code's
    *reason*; ``other`` for one this mapping does not know."""
    table = TYPED_END_REASONS if mode == "typed" else CALL_END_REASONS
    return table.get(reason, "other")


class AnswerCounts(BaseModel):
    """The person's answers in a take: how many, and their words in total and
    per answer (``plan_context.answer_counts``)."""

    model_config = ConfigDict(frozen=True)

    answers: int = 0
    words: int = 0
    answer_words: list[int] = []


def _counts(counts: AnswerCounts) -> OnboardingInterviewTakeUpdateManyMutationInput:
    return {
        "answers": counts.answers,
        "words": counts.words,
        "answerWords": {"set": list(counts.answer_words)},
    }


async def open_take(
    user_id: str, take_id: str, *, mode: TakeMode, started_at: datetime
) -> None:
    """The take's row, created once; a row that exists is left as it is."""
    await _best_effort(
        "opening", take_id, _ensure(user_id, take_id, mode=mode, started_at=started_at)
    )


async def set_take_counts(
    user_id: str,
    take_id: str,
    *,
    mode: TakeMode,
    started_at: datetime,
    counts: AnswerCounts,
) -> None:
    """Set the take's answer counts as they stand, while it has not ended: a
    take that ended keeps the counts it ended on."""

    async def write() -> None:
        await _ensure(user_id, take_id, mode=mode, started_at=started_at)
        await _table().update_many(
            where={**_theirs(user_id, take_id), "endedAt": None}, data=_counts(counts)
        )

    await _best_effort("counts", take_id, write())


async def end_take(
    user_id: str,
    take_id: str,
    *,
    mode: TakeMode,
    started_at: datetime,
    ended_at: datetime,
    end_reason: TakeEndReason,
    counts: AnswerCounts,
    first_task_agreed: bool,
) -> None:
    """Record how the take ended, with its counts and whether a first task
    was agreed. The first end recorded wins: a take that ended already is
    left as it is."""
    ending: OnboardingInterviewTakeUpdateManyMutationInput = {
        **_counts(counts),
        "endedAt": ended_at,
        "endReason": end_reason,
        "firstTaskAgreed": first_task_agreed,
    }

    async def write() -> None:
        await _ensure(user_id, take_id, mode=mode, started_at=started_at)
        await _table().update_many(
            where={**_theirs(user_id, take_id), "endedAt": None}, data=ending
        )

    await _best_effort("ending", take_id, write())


async def settle_call_take(
    user_id: str,
    take_id: str,
    *,
    started_at: datetime,
    counts: AnswerCounts,
    first_task_agreed: bool,
    end_reason: TakeEndReason | None,
) -> None:
    """Set a call's counts and first task from its transcript of record, over
    those its end recorded from the captions. *end_reason* is recorded only
    on a call whose end recorded none, as for one whose server died."""

    async def write() -> None:
        await _ensure(user_id, take_id, mode="voice", started_at=started_at)
        await _table().update_many(
            where=_theirs(user_id, take_id),
            data={**_counts(counts), "firstTaskAgreed": first_task_agreed},
        )
        if end_reason is not None:
            await _table().update_many(
                where={**_theirs(user_id, take_id), "endReason": None},
                data={"endReason": end_reason},
            )

    await _best_effort("transcript", take_id, write())


async def confirm_take_profile(
    user_id: str,
    take_id: str,
    *,
    mode: TakeMode,
    started_at: datetime,
    edited: bool,
) -> None:
    """The person confirmed the take's profile card: ``edited`` when they
    changed it on this finish or an earlier one, else ``unchanged``.
    ``profileConfirmedAt`` is set the first time only, and ``edited`` never
    goes back to ``unchanged``."""

    async def write() -> None:
        await _ensure(user_id, take_id, mode=mode, started_at=started_at)
        await _table().update_many(
            where={**_theirs(user_id, take_id), "profileConfirmedAt": None},
            data={"profileConfirmedAt": datetime.now(UTC)},
        )
        if edited:
            await _table().update_many(
                where=_theirs(user_id, take_id), data={"profile": PROFILE_EDITED}
            )
        else:
            await _table().update_many(
                where={**_theirs(user_id, take_id), "profile": None},
                data={"profile": PROFILE_UNCHANGED},
            )

    await _best_effort("profile", take_id, write())


def _table():
    return prisma.models.OnboardingInterviewTake.prisma()


def _theirs(user_id: str, take_id: str) -> OnboardingInterviewTakeWhereInput:
    """The take *take_id* while it is *user_id*'s."""
    return {"takeId": take_id, "userId": user_id}


async def _ensure(
    user_id: str, take_id: str, *, mode: TakeMode, started_at: datetime
) -> None:
    """Create the take's row unless it exists. Two first writes at once both
    find the row one of them created."""
    create = OnboardingInterviewTakeCreateInput(
        userId=user_id, takeId=take_id, mode=mode, startedAt=started_at
    )
    try:
        await _table().upsert(
            where={"takeId": take_id}, data={"create": create, "update": {}}
        )
    except UniqueViolationError:
        pass


async def _best_effort(what: str, take_id: str, write: Awaitable[None]) -> None:
    try:
        async with asyncio.timeout(TAKE_WRITE_TIMEOUT_S):
            await write
    except Exception as exc:
        logger.warning(
            f"Onboarding interview take {take_id[:12]}: {what} not recorded: "
            f"{type(exc).__name__}"
        )

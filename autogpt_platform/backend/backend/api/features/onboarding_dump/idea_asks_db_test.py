"""The plan job's idea asks against Postgres: written once the plan lands, off
the plan's path, only with tasks on, and never over a change made since.

The model call is patched (``idea_asks.ask_model``); the writes are real, so a
write from a stale read really loses.
"""

import asyncio
import uuid
from collections.abc import AsyncGenerator
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from prisma import Json
from prisma.enums import BrainDumpInputMode, BrainDumpStatus
from prisma.models import User
from pytest_mock import MockerFixture

from backend.api.features.onboarding_dump import db, idea_asks, plan_job
from backend.api.features.onboarding_dump.idea_asks import (
    GetWords,
    IdeaWords,
    IdeaWordsReply,
)
from backend.api.features.onboarding_dump.models import (
    ExpertRecommendations,
    RecommendedExpert,
)

RECORDING_ID = "rec-asks"
TRANSCRIPT = "I run a subscription app and churn eats my Mondays."
GREETING_ROWS = [
    {
        "title": "every Monday, a churn and trial-to-paid digest, in Slack",
        "prompt": "Send me a churn digest every Monday in Slack.",
        "icon": "chart-bar",
    },
    {"title": "Chase failed payments", "prompt": "Chase them.", "icon": "bell"},
]
TEAM = ExpertRecommendations(
    experts=[RecommendedExpert(template_id="tpl-mina", name="Mina", role="Finance")],
    source="llm",
).model_dump(mode="json")
CHURN_ASK = "Want a churn and trial-to-paid digest every Monday, in Slack?"
WHO = GetWords(label="Who churned", detail="accounts that cancelled, with their plan")
REPLY = IdeaWordsReply(
    ideas=[
        IdeaWords(id="0", ask=CHURN_ASK, gets=[WHO]),
        IdeaWords(id="1", ask="Want your failed payments chased?"),
    ]
)


@pytest_asyncio.fixture(loop_scope="session")
async def user_id(server) -> AsyncGenerator[str, None]:
    user_id = str(uuid.uuid4())
    await User.prisma().create(data={"id": user_id, "email": f"{user_id}@example.com"})
    await db.start_dump(user_id, RECORDING_ID, BrainDumpInputMode.voice)
    await db.update_dump(
        user_id,
        RECORDING_ID,
        status=BrainDumpStatus.extracting,
        transcript=TRANSCRIPT,
        greeting="Let's take churn off your Mondays.",
        suggestedPrompts=Json(GREETING_ROWS),
        recommendedExperts=Json(TEAM),
    )
    yield user_id
    await User.prisma().delete(where={"id": user_id})


@pytest.fixture
def writes(mocker: MockerFixture) -> list[asyncio.Task]:
    """The background asks writes the plan job starts, to await."""
    tasks: list[asyncio.Task] = []

    def spawn(coro: Any, *, name: str) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        tasks.append(task)
        return task

    mocker.patch.object(idea_asks, "spawn_background_task", side_effect=spawn)
    return tasks


@pytest.fixture
def model(mocker: MockerFixture) -> AsyncMock:
    """The model call, answering ``REPLY``."""
    return mocker.patch.object(idea_asks, "ask_model", AsyncMock(return_value=REPLY))


async def _rows(user_id: str) -> list[dict[str, Any]]:
    dump = await db.get_dump(user_id)
    assert dump is not None and isinstance(dump.suggestedPrompts, list)
    return dump.suggestedPrompts


async def _run_plan(user_id: str) -> None:
    await plan_job.store_ranked_plan(user_id, RECORDING_ID, TRANSCRIPT, None, [])


async def test_with_tasks_on_the_asks_are_written_after_the_plan_lands(
    user_id: str,
    tasks_off: AsyncMock,
    writes: list[asyncio.Task],
    model: AsyncMock,
):
    tasks_off.return_value = True
    seen: list[list[dict[str, Any]]] = []
    release = asyncio.Event()

    async def answer(*_: Any) -> IdeaWordsReply:
        seen.append(await _rows(user_id))
        await release.wait()
        return REPLY

    model.side_effect = answer

    await _run_plan(user_id)

    planned = await _rows(user_id)
    assert [row["id"] for row in planned] == ["0", "1"]
    assert not any("ask" in row or "gets" in row for row in planned)
    release.set()
    await asyncio.gather(*writes)

    assert seen == [planned], "asked once, about the plan as it landed"
    [(_, _, ideas)] = [call.args for call in model.await_args_list]
    assert [(idea.id, idea.title) for idea in ideas] == [
        ("0", GREETING_ROWS[0]["title"]),
        ("1", GREETING_ROWS[1]["title"]),
    ]
    rows = await _rows(user_id)
    assert [(row["id"], row.get("ask"), row.get("gets")) for row in rows] == [
        ("0", CHURN_ASK, [WHO.model_dump()]),
        ("1", "Want your failed payments chased?", None),
    ]
    assert [
        {k: v for k, v in row.items() if k not in ("ask", "gets")} for row in rows
    ] == planned


async def test_with_tasks_off_no_call_is_made_and_the_plan_is_stored_as_before(
    user_id: str, writes: list[asyncio.Task], model: AsyncMock
):
    await _run_plan(user_id)
    await asyncio.gather(*writes)

    model.assert_not_awaited()
    rows = await _rows(user_id)
    assert [row["id"] for row in rows] == ["0", "1"]
    assert not any("ask" in row or "gets" in row for row in rows)


@pytest.mark.parametrize("failure", [None, RuntimeError("the call broke")])
async def test_a_failed_call_leaves_the_plan_untouched(
    user_id: str,
    tasks_off: AsyncMock,
    writes: list[asyncio.Task],
    model: AsyncMock,
    failure: Exception | None,
):
    tasks_off.return_value = True
    if failure is None:
        model.return_value = None
    else:
        model.side_effect = failure

    await _run_plan(user_id)
    planned = await _rows(user_id)
    await asyncio.gather(*writes)

    model.assert_awaited_once()
    assert await _rows(user_id) == planned


async def test_a_row_dismissed_since_stays_dismissed_and_still_gets_its_ask(
    user_id: str,
    tasks_off: AsyncMock,
    writes: list[asyncio.Task],
    model: AsyncMock,
    mocker: MockerFixture,
):
    """The person hides an idea between the asks write's read and its write:
    the write loses, reads again, and keeps the hide."""
    tasks_off.return_value = True
    real_write = db.replace_suggested_prompts
    raced: list[bool] = []

    async def hide_first(uid: str, read_at: Any, rows: list[dict[str, Any]]) -> bool:
        if not raced:
            raced.append(True)
            fresh = await db.get_dump(uid)
            assert fresh is not None
            hidden = [
                {**row, "state": "dismissed"} if row["id"] == "1" else row
                for row in await _rows(uid)
            ]
            assert await real_write(uid, fresh.updatedAt, hidden)
        return await real_write(uid, read_at, rows)

    mocker.patch.object(db, "replace_suggested_prompts", side_effect=hide_first)

    await _run_plan(user_id)
    await asyncio.gather(*writes)

    rows = await _rows(user_id)
    assert [(row["id"], row.get("state"), row.get("ask")) for row in rows] == [
        ("0", None, CHURN_ASK),
        ("1", "dismissed", "Want your failed payments chased?"),
    ]


async def test_a_new_take_since_gets_none_of_the_old_take_s_asks(
    user_id: str,
    tasks_off: AsyncMock,
    writes: list[asyncio.Task],
    model: AsyncMock,
):
    tasks_off.return_value = True

    async def retake(*_: Any) -> IdeaWordsReply:
        await db.start_dump(user_id, "rec-again", BrainDumpInputMode.voice)
        await db.update_dump(user_id, "rec-again", suggestedPrompts=Json(GREETING_ROWS))
        return REPLY

    model.side_effect = retake

    await _run_plan(user_id)
    await asyncio.gather(*writes)

    assert await _rows(user_id) == GREETING_ROWS

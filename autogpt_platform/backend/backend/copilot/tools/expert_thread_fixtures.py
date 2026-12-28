"""Work sent to an Expert's chat, for tests of the tools that send it
(``delegate_to_expert``, ``handoff_to_expert``): the Expert as the tool has it
in hand, and the receiving chat's first turn with its keeper run."""

from unittest.mock import Mock

from prisma.models import ExpertTask as PrismaExpertTask

from backend.api.features.experts.models import Expert
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    TURN_ENDED,
    assistant_row,
    save_rows,
    user_row,
)
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tools.expert_delegation import DELEGATED_TASK_KEY


def target_expert(expert_id: str) -> Mock:
    """The Expert the work goes to, as the tool has it in hand."""
    target = Mock(spec=Expert)
    target.id = expert_id
    target.name = "Scout"
    target.role = "Research"
    target.avatar_url = None
    target.color = "violet"
    target.autopilot_mode = None
    target.organization_id = None
    target.team_id = None
    return target


async def thread_turn_tasks(user_id: str, thread_id: str, from_id: str) -> int:
    """The thread's first turn, on the work *from_id* sent it, and its keeper
    run; then how many tasks the thread has."""
    await save_rows(
        thread_id,
        [
            user_row(
                0,
                "Write the weekly report",
                from_session_id=from_id,
                from_expert_id=None,
                **{DELEGATED_TASK_KEY: "task-1"},
            ),
            assistant_row(1, "On it."),
        ],
    )
    await keep_tasks_after_turn(
        TurnEnd(
            user_id=user_id,
            session_id=thread_id,
            turn_id="thread-turn-1",
            started_at=BASE_TIME,
            ended_at=TURN_ENDED,
            outcome="completed",
        )
    )
    return await PrismaExpertTask.prisma().count(where={"sessionId": thread_id})

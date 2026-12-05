import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks.asana.comments import AsanaAddCommentBlock
from backend.blocks.asana.projects import (
    AsanaListProjectsBlock,
    AsanaListSectionsBlock,
    AsanaMoveTaskToSectionBlock,
)
from backend.blocks.asana.task_lists import (
    AsanaListSubtasksBlock,
    AsanaListTasksBlock,
    AsanaSearchTasksBlock,
)
from backend.blocks.asana.tasks import (
    AsanaCompleteTaskBlock,
    AsanaCreateSubtaskBlock,
    AsanaCreateTaskBlock,
    AsanaGetTaskBlock,
    AsanaUpdateTaskBlock,
)
from backend.blocks.asana.workspaces import (
    AsanaListUsersBlock,
    AsanaListWorkspacesBlock,
)


@pytest.mark.parametrize(
    ("block", "effect"),
    [
        (AsanaGetTaskBlock, BlockEffect.READ),
        (AsanaListTasksBlock, BlockEffect.READ),
        (AsanaSearchTasksBlock, BlockEffect.READ),
        (AsanaListSubtasksBlock, BlockEffect.READ),
        (AsanaListProjectsBlock, BlockEffect.READ),
        (AsanaListSectionsBlock, BlockEffect.READ),
        (AsanaListWorkspacesBlock, BlockEffect.READ),
        (AsanaListUsersBlock, BlockEffect.READ),
        (AsanaCreateTaskBlock, BlockEffect.EXTERNAL_JUDGED),
        (AsanaUpdateTaskBlock, BlockEffect.EXTERNAL_JUDGED),
        (AsanaCompleteTaskBlock, BlockEffect.EXTERNAL_JUDGED),
        (AsanaCreateSubtaskBlock, BlockEffect.EXTERNAL_JUDGED),
        (AsanaAddCommentBlock, BlockEffect.EXTERNAL_JUDGED),
        (AsanaMoveTaskToSectionBlock, BlockEffect.EXTERNAL_JUDGED),
    ],
)
def test_block_declares_what_it_does(block: type[Block], effect: BlockEffect):
    # AutoPilot runs reads without asking; anything that changes Asana goes
    # through the action gate, which asks unless the user has a standing rule.
    assert block().effect is effect

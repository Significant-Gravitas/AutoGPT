from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.data.execution import (
    ExecutionStatus,
    get_node_executions,
    update_node_execution_status,
)


async def _write_status(
    current: ExecutionStatus, requested: ExecutionStatus
) -> MagicMock:
    """Write `requested` to a node execution that is `current`, with the update
    matching no row (VALID_STATUS_TRANSITIONS doesn't allow it), and return the
    module logger's mock."""
    row = MagicMock(executionStatus=current)
    with patch("backend.data.execution.AgentNodeExecution") as mock_node, patch(
        "backend.data.execution.NodeExecutionResult.from_db",
        side_effect=lambda db_row: db_row,
    ), patch("backend.data.execution.logger") as mock_logger:
        mock_node.prisma.return_value.update = AsyncMock(return_value=None)
        mock_node.prisma.return_value.find_unique = AsyncMock(return_value=row)
        result = await update_node_execution_status("node-exec-1", requested)
    assert result is row
    return mock_logger


@pytest.mark.asyncio
async def test_a_rejected_node_transition_is_logged():
    """A write that VALID_STATUS_TRANSITIONS rejects leaves the row as it was,
    and the caller gets that row back without knowing. Skipped nodes were
    written straight from QUEUED to COMPLETED this way and sat QUEUED unnoticed,
    so a rejection must at least be logged."""
    mock_logger = await _write_status(ExecutionStatus.QUEUED, ExecutionStatus.COMPLETED)

    mock_logger.warning.assert_called_once()
    message = mock_logger.warning.call_args.args[0]
    assert "node-exec-1" in message
    assert "QUEUED" in message and "COMPLETED" in message


@pytest.mark.asyncio
async def test_writing_the_status_a_node_already_has_is_not_logged():
    """Writing the status a node already has changes nothing and isn't a
    rejection worth a warning, e.g. a node resumed while RUNNING that passes
    through RUNNING again when it's skipped."""
    mock_logger = await _write_status(ExecutionStatus.RUNNING, ExecutionStatus.RUNNING)

    mock_logger.warning.assert_not_called()


@pytest.mark.parametrize("saved", [None, 1, 2])
async def test_retried_status_write_requires_the_same_input_checkpoint(mocker, saved):
    status = ExecutionStatus.COMPLETED
    prisma = mocker.patch(
        "backend.data.execution.AgentNodeExecution.prisma"
    ).return_value
    prisma.update = AsyncMock(return_value=None)
    row = MagicMock(
        executionStatus=status,
        stats={"input_buffer": {"sequence": saved, "consumed": True}} if saved else {},
    )
    prisma.find_unique = AsyncMock(return_value=row)
    mocker.patch("backend.data.execution.NodeExecutionResult.from_db", return_value=row)
    stats = {"input_buffer": {"sequence": 2, "consumed": True}}
    if saved == 2:
        assert await update_node_execution_status("step", status, stats=stats) is row
    else:
        with pytest.raises(RuntimeError, match="checkpoint"):
            await update_node_execution_status("step", status, stats=stats)


async def test_resume_skips_terminated_drains_but_keeps_pending_steps(mocker):
    prisma = mocker.patch(
        "backend.data.execution.AgentNodeExecution.prisma"
    ).return_value
    pending, interrupted, delivered = [
        MagicMock(
            executionStatus=ExecutionStatus.TERMINATED,
            stats={
                "input_buffer": {
                    "sequence": 1,
                    "consumed": consumed,
                    "outputs_complete": complete,
                }
            },
        )
        for consumed, complete in [(False, False), (True, False), (True, True)]
    ]
    prisma.find_many = AsyncMock(return_value=[pending, interrupted, delivered])
    mocker.patch(
        "backend.data.execution.NodeExecutionResult.from_db",
        side_effect=lambda row: row,
    )
    assert await get_node_executions("run", for_resume=True) == [pending, interrupted]
    assert await get_node_executions("run") == [pending, interrupted, delivered]

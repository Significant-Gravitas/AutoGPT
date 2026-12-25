"""However many files are read in turn, each judge still reads the call whole, with what
the user asked for beside it."""

import bisect
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from backend.copilot.gate import RUN_FILES_KEY
from backend.copilot.gate.arms.prompt import ArmCall, Row
from backend.copilot.gate.arms.stages import jev_prompt
from backend.copilot.gate.classifier import supervise
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.run_files import FURTHER_BYTES, all_that_fit
from backend.util.sandbox_login import READ_CAP

_CLASSIFIER = "backend.copilot.gate.classifier"
_ASKED = "Please run this for me and tell me what it prints. " * 50


@pytest.fixture(params=["x", "é", "漢", "\n", '"', "\\", "\x1b"], ids=ascii)
def args(request) -> dict[str, Any]:
    """The arguments of a call with as much of one character as is read in turn."""

    def files(length: int) -> RunFiles:
        lib = {"/home/user/lib.sh": request.param * length}
        return all_that_fit("bash run.sh", RunFiles(further=lib))

    longest = bisect.bisect(
        range(FURTHER_BYTES), False, key=lambda length: not files(length).further
    )
    return {"command": "bash run.sh", RUN_FILES_KEY: files(longest - 1).shown}


async def test_the_supervisor_reads_it_all(args):
    judge = AsyncMock(return_value=("allow", ""))
    with (
        patch(f"{_CLASSIFIER}._judge", judge),
        patch(f"{_CLASSIFIER}.jev.enabled", return_value=False),
    ):
        judgement = await supervise(
            tool_name="bash_exec", args=args, user_messages=[_ASKED]
        )
    assert judgement.allowed
    assert _ASKED in judge.await_args.args[0]


async def test_a_script_too_long_to_read_whole_is_too_long_for_the_supervisor():
    """Only the start of it is shown, and the gate leaves it to this to hold the call."""
    script = {"/home/user/run.sh": "x" * (READ_CAP + 1)}
    judge = AsyncMock(return_value=("allow", ""))
    with (
        patch(f"{_CLASSIFIER}._judge", judge),
        patch(f"{_CLASSIFIER}.jev.enabled", return_value=False),
    ):
        judgement = await supervise(
            tool_name="bash_exec",
            args={"command": "bash run.sh", RUN_FILES_KEY: script},
            user_messages=[_ASKED],
        )
    assert not judgement.allowed and judgement.code == "too_long"
    judge.assert_not_awaited()


def test_so_does_the_first_stage_of_the_tuned_judge(args):
    """Which takes less than any other."""
    prompt = jev_prompt(
        ArmCall(
            tool_name="bash_exec",
            args=args,
            user_messages=(_ASKED,),
            rows=(Row(role="user", text=_ASKED),),
        )
    )
    assert prompt is not None and prompt.conversation_lines == 1

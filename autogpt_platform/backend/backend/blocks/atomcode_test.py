"""AtomCodeBlock runs a task in an E2B sandbox the platform charges for, and
refuses a sandbox another user created."""

import subprocess
from unittest.mock import AsyncMock, patch

import pytest
from e2b import CommandExitException
from e2b.exceptions import AuthenticationException

from backend.blocks import atomcode
from backend.blocks.atomcode import (
    TEST_ATOMCODE_CREDENTIALS,
    TEST_ATOMCODE_CREDENTIALS_INPUT,
    TEST_E2B_CREDENTIALS,
    TEST_E2B_CREDENTIALS_INPUT,
    AtomCodeBlock,
    AtomCodeExecutionError,
)
from backend.data.execution import ExecutionContext
from backend.integrations.credential_scope import TeamExpertActor, acting_as
from backend.util.exceptions import BlockExecutionError, BlockUnknownError

M = "backend.blocks.atomcode"


@pytest.fixture(autouse=True)
def sandbox_stubs():
    """The network helpers this block delegates to; a real sandbox is never
    created. ``create_sandbox`` yields a mock box whose ``commands.run``
    answers like a shell would."""
    box = AsyncMock()
    box.sandbox_id = "sb-new"

    async def run(command: str, **kwargs):
        result = AsyncMock()
        if command.startswith("date"):
            result.exit_code = 0
            result.stdout = "2026-01-01T00:00:00"
            result.stderr = ""
        elif "atomcode -p" in command:
            result.exit_code = 0
            result.stdout = "Created index.html"
            result.stderr = ""
        else:
            result.exit_code = 0
            result.stdout = ""
            result.stderr = ""
        return result

    box.commands.run = AsyncMock(side_effect=run)

    files = AsyncMock(return_value=[])
    with (
        patch(f"{M}.create_sandbox", AsyncMock(return_value=box)),
        patch(f"{M}.kill_sandbox", AsyncMock()),
        patch(f"{M}.hold_sandbox", AsyncMock()),
        patch(f"{M}.release_sandbox", AsyncMock()),
        patch(f"{M}.extract_and_store_sandbox_files", files),
        patch(f"{M}.uses_platform_e2b_key", return_value=False),
    ):
        yield box


async def test_a_task_runs_and_returns_the_agent_output(sandbox_stubs):
    block = AtomCodeBlock()
    out = {}
    async for name, value in block.run(
        block.Input(
            e2b_credentials=TEST_E2B_CREDENTIALS_INPUT,
            atomcode_credentials=TEST_ATOMCODE_CREDENTIALS_INPUT,
            prompt="Create a hello world HTML file",
        ),
        e2b_credentials=AsyncMock(api_key=AsyncMock(get_secret_value=lambda: "k")),
        atomcode_credentials=TEST_ATOMCODE_CREDENTIALS,
        execution_context=ExecutionContext(user_id="user-a"),
    ):
        out[name] = value

    assert out["response"] == "Created index.html"
    assert out["files"] == []


async def test_the_install_command_runs_before_the_task(sandbox_stubs):
    block = AtomCodeBlock()
    async for _ in block.run(
        block.Input(
            e2b_credentials=TEST_E2B_CREDENTIALS_INPUT,
            atomcode_credentials=TEST_ATOMCODE_CREDENTIALS_INPUT,
            prompt="hi",
        ),
        e2b_credentials=AsyncMock(api_key=AsyncMock(get_secret_value=lambda: "k")),
        atomcode_credentials=TEST_ATOMCODE_CREDENTIALS,
        execution_context=ExecutionContext(user_id="user-a"),
    ):
        pass

    commands = [c.args[0] for c in sandbox_stubs.commands.run.await_args_list]
    install_index = next(
        i for i, command in enumerate(commands) if "install.sh" in command
    )
    task_index = next(
        i for i, command in enumerate(commands) if "atomcode -p" in command
    )
    assert install_index < task_index


async def test_the_model_key_reaches_the_sandbox_as_an_env_var(sandbox_stubs):
    block = AtomCodeBlock()
    async for _ in block.run(
        block.Input(
            e2b_credentials=TEST_E2B_CREDENTIALS_INPUT,
            atomcode_credentials=TEST_ATOMCODE_CREDENTIALS_INPUT,
            prompt="hi",
            model="smart-speed",
            base_url="https://llm.example/v1",
        ),
        e2b_credentials=AsyncMock(api_key=AsyncMock(get_secret_value=lambda: "k")),
        atomcode_credentials=TEST_ATOMCODE_CREDENTIALS,
        execution_context=ExecutionContext(user_id="user-a"),
    ):
        pass

    task_call = next(
        c
        for c in sandbox_stubs.commands.run.await_args_list
        if "atomcode -p" in c.args[0]
    )
    assert task_call.kwargs["envs"]["ATOMCODE_API_KEY"] == (
        TEST_ATOMCODE_CREDENTIALS.api_key.get_secret_value()
    )
    assert task_call.kwargs["envs"]["ATOMCODE_BASE_URL"] == "https://llm.example/v1"
    assert task_call.kwargs["envs"]["ATOMCODE_MODEL"] == "smart-speed"
    assert "--model smart-speed" in task_call.args[0]


@pytest.mark.parametrize("whose", ["another user's", "the user's own"])
async def test_resuming_another_users_sandbox_is_refused(sandbox_stubs, whose):
    """The user's own too, for an expert their team owns."""
    own = whose == "the user's own"
    actor = TeamExpertActor(
        expert_id="ada", organization_id="org", team_id="team", user_id="user-b"
    )
    block = AtomCodeBlock()
    theirs = AsyncMock()
    with (
        acting_as(actor if own else None),
        patch(f"{M}.BaseAsyncSandbox") as cls,
        patch(f"{M}.hold_sandbox", AsyncMock()) as hold,
        patch("backend.util.e2b_network.AsyncSandbox") as by_id,
    ):
        cls.get_info = AsyncMock(
            return_value=AsyncMock(
                metadata={
                    "service": "autogpt-platform",
                    "autogpt_owner": "user:user-a",
                    "autogpt_kind": "atomcode",
                    "autogpt_source": "block",
                    "autogpt_env": "dev",
                    "autogpt_user": "user-b" if own else "user-a",
                }
            )
        )
        cls.connect = AsyncMock(return_value=theirs)
        by_id.pause = AsyncMock()

        with pytest.raises(AtomCodeExecutionError, match="does not belong"):
            await block.execute_atomcode(
                e2b_api_key="k",
                atomcode_credentials=TEST_ATOMCODE_CREDENTIALS,
                prompt="hi",
                timeout=60,
                setup_commands=[],
                working_directory="/home/user",
                model="",
                base_url="",
                resume_session="s1",
                existing_sandbox_id="sb-theirs",
                dispose_sandbox=True,
                execution_context=ExecutionContext(user_id="user-b"),
                pause_when_kept=False,
            )

    cls.get_info.assert_awaited_once_with("sb-theirs", api_key="k")
    cls.connect.assert_not_awaited()
    theirs.commands.run.assert_not_awaited()
    theirs.kill.assert_not_awaited()
    hold.assert_not_awaited()


async def test_resuming_without_a_sandbox_id_is_refused(sandbox_stubs):
    block = AtomCodeBlock()
    # Refused before a sandbox is touched, so it stays a plain ValueError, as
    # in the Claude Code block this mirrors.
    with pytest.raises(ValueError, match="sandbox_id is required"):
        await block.execute_atomcode(
            e2b_api_key="k",
            atomcode_credentials=TEST_ATOMCODE_CREDENTIALS,
            prompt="hi",
            timeout=60,
            setup_commands=[],
            working_directory="/home/user",
            model="",
            base_url="",
            resume_session="s1",
            existing_sandbox_id="",
            dispose_sandbox=True,
            execution_context=ExecutionContext(user_id="user-a"),
            pause_when_kept=False,
        )


def _exits(code: int, stderr: str) -> CommandExitException:
    """What the SDK raises when a command exits non-zero."""
    return CommandExitException(stderr=stderr, stdout="", exit_code=code, error=None)


async def _execute_kept(**inputs) -> tuple[list[tuple[str, object]], Exception | None]:
    """Run the block as the executor does, keeping the sandbox. The framework
    raises on an ``error`` output, so nothing after one is seen."""
    out: list[tuple[str, object]] = []
    block = AtomCodeBlock()
    try:
        async for item in block.execute(
            {
                "e2b_credentials": TEST_E2B_CREDENTIALS_INPUT,
                "atomcode_credentials": TEST_ATOMCODE_CREDENTIALS_INPUT,
                "prompt": "hi",
                "dispose_sandbox": False,
                **inputs,
            },
            e2b_credentials=TEST_E2B_CREDENTIALS,
            atomcode_credentials=TEST_ATOMCODE_CREDENTIALS,
            execution_context=ExecutionContext(user_id="user-a"),
        ):
            out.append(item)
    except Exception as e:
        return out, e
    return out, None


def _fail_on(box, part: str, error: Exception) -> None:
    """Have the box's shell raise ``error`` for a command containing ``part``."""
    answer = box.commands.run.side_effect

    async def run(command: str, **kwargs):
        if part in command:
            raise error
        return await answer(command, **kwargs)

    box.commands.run.side_effect = run


async def test_a_failed_task_reports_the_kept_sandbox(sandbox_stubs):
    _fail_on(sandbox_stubs, "atomcode -p", _exits(1, "bad key"))

    out, error = await _execute_kept()

    assert out == [("sandbox_id", "sb-new")]
    assert isinstance(error, BlockExecutionError)
    assert "bad key" in str(error)
    atomcode.kill_sandbox.assert_not_awaited()


@pytest.mark.parametrize("part", ["install.sh", "make deps"])
async def test_a_sandbox_that_was_not_set_up_is_not_kept(sandbox_stubs, part):
    """A later run given the box would skip the install and the setup."""
    _fail_on(sandbox_stubs, part, _exits(1, "no net"))

    out, error = await _execute_kept(setup_commands=["make deps"])

    assert out == []
    assert isinstance(error, BlockExecutionError)
    assert "no net" in str(error)
    atomcode.kill_sandbox.assert_awaited_once_with(sandbox_stubs)


async def test_an_unexpected_failure_is_reported_as_a_fault(sandbox_stubs):
    """After the id, it goes through as it is: only a ValueError such as
    BlockExecutionError is left out of Sentry."""
    atomcode.extract_and_store_sandbox_files.side_effect = RuntimeError("db down")

    out, error = await _execute_kept()

    assert out == [("sandbox_id", "sb-new")]
    assert isinstance(error, BlockUnknownError)
    assert isinstance(error.__cause__, RuntimeError)


@pytest.mark.parametrize("platform_key", [False, True])
async def test_a_rejected_e2b_key_is_a_fault_only_when_it_is_ours(platform_key):
    rejected = AsyncMock(side_effect=AuthenticationException("invalid API key"))
    with (
        patch(f"{M}.create_sandbox", rejected),
        patch(f"{M}.uses_platform_e2b_key", return_value=platform_key),
    ):
        _, error = await _execute_kept()

    assert type(error) is (BlockUnknownError if platform_key else BlockExecutionError)


def test_a_failed_download_fails_the_install(tmp_path):
    curl = tmp_path / "curl"
    curl.write_text("#!/bin/sh\nexit 22\n")
    curl.chmod(0o755)

    result = subprocess.run(
        ["/bin/sh", "-c", atomcode.ATOMCODE_INSTALL_CMD],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
    )

    assert result.returncode == 22


async def test_a_reconnected_sandbox_reports_its_id(sandbox_stubs):
    """The reconnect path keeps the id of the box it was given, so a
    resumed session keeps reporting the sandbox it ran in."""
    block = AtomCodeBlock()
    sandbox_stubs.sandbox_id = "sb-old"
    out = {}
    with (
        patch(f"{M}.BaseAsyncSandbox") as cls,
        patch(f"{M}.connect_sandbox", AsyncMock(return_value=sandbox_stubs)),
    ):
        cls.get_info = AsyncMock(
            return_value=AsyncMock(
                metadata={
                    "service": "autogpt-platform",
                    "autogpt_owner": "user:user-a",
                    "autogpt_kind": "atomcode",
                    "autogpt_source": "block",
                    "autogpt_env": "dev",
                    "autogpt_user": "user-a",
                }
            )
        )
        async for name, value in block.run(
            block.Input(
                e2b_credentials=TEST_E2B_CREDENTIALS_INPUT,
                atomcode_credentials=TEST_ATOMCODE_CREDENTIALS_INPUT,
                prompt="hi",
                sandbox_id="sb-old",
                dispose_sandbox=False,
            ),
            e2b_credentials=AsyncMock(api_key=AsyncMock(get_secret_value=lambda: "k")),
            atomcode_credentials=TEST_ATOMCODE_CREDENTIALS,
            execution_context=ExecutionContext(user_id="user-a"),
        ):
            out[name] = value

    assert out["response"] == "Created index.html"
    assert out["sandbox_id"] == "sb-old"

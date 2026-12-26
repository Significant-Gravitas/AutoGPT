"""AtomCodeBlock runs a task in an E2B sandbox the platform charges for, and
refuses a sandbox another user created."""

from unittest.mock import AsyncMock, patch

import pytest

from backend.blocks.atomcode import (
    TEST_ATOMCODE_CREDENTIALS,
    TEST_ATOMCODE_CREDENTIALS_INPUT,
    TEST_E2B_CREDENTIALS_INPUT,
    AtomCodeBlock,
    AtomCodeExecutionError,
)
from backend.data.execution import ExecutionContext
from backend.integrations.credential_scope import TeamExpertActor, acting_as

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


async def test_a_failed_install_still_reports_the_sandbox_id(sandbox_stubs):
    """A retained sandbox that fails during install/setup stays identifiable:
    the id is captured before those commands, so the error carries it."""
    block = AtomCodeBlock()
    failing_install = AsyncMock(return_value=AsyncMock(exit_code=1, stderr="no net"))
    out = {}
    with patch(f"{M}.run_sandbox_command", failing_install):
        async for name, value in block.run(
            block.Input(
                e2b_credentials=TEST_E2B_CREDENTIALS_INPUT,
                atomcode_credentials=TEST_ATOMCODE_CREDENTIALS_INPUT,
                prompt="hi",
                dispose_sandbox=False,
            ),
            e2b_credentials=AsyncMock(api_key=AsyncMock(get_secret_value=lambda: "k")),
            atomcode_credentials=TEST_ATOMCODE_CREDENTIALS,
            execution_context=ExecutionContext(user_id="user-a"),
        ):
            out[name] = value

    assert "Failed to install AtomCode" in out["error"]
    assert out["sandbox_id"] == "sb-new"


async def test_a_reconnected_sandbox_reports_its_id(sandbox_stubs):
    """The reconnect path captures the box id right after the connect, so a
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

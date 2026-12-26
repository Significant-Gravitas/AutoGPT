import asyncio
import contextlib
import socket
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from autogpt.agents.agent import Agent
from autogpt.agents.prompt_strategies.one_shot import (
    AssistantThoughts,
    OneShotAgentActionProposal,
)
from autogpt.app.agent_protocol_server import AgentProtocolServer
from autogpt.app.config import AppConfig
from tests.unit.test_prompt_strategies import tool_calls

from forge.agent.protocols import AfterParse
from forge.agent_protocol.database import AgentDB
from forge.agent_protocol.models import Step, StepRequestBody, TaskRequestBody
from forge.components.file_manager import FileManagerComponent
from forge.file_storage import FileStorage
from forge.llm.prompting import ChatPrompt
from forge.llm.providers import MultiProvider
from forge.llm.providers.schema import AssistantChatMessage, AssistantFunctionCall


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _non_loopback_ip() -> str | None:
    # Connecting a UDP socket sends nothing; it only picks the outgoing interface.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
        except OSError:
            return None
        ip = s.getsockname()[0]
    return None if ip.startswith("127.") or ip == "0.0.0.0" else ip


async def _accepts(host: str, port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), 1)
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    await writer.wait_closed()
    return True


@contextlib.asynccontextmanager
async def _running(server: AgentProtocolServer, port: int, probe: str = "127.0.0.1"):
    task = asyncio.create_task(server.start(port=port))
    try:
        for _ in range(100):
            if await _accepts(probe, port):
                break
            if task.done():
                task.result()  # surface the startup error
                pytest.fail("server exited before listening")
            await asyncio.sleep(0.05)
        else:
            pytest.fail(f"server did not start listening on {probe}")
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@pytest.fixture
def server(
    config: AppConfig,
    storage: FileStorage,
    llm_provider: MultiProvider,
    tmp_path: Path,
) -> AgentProtocolServer:
    return AgentProtocolServer(
        app_config=config,
        database=AgentDB(f"sqlite:///{tmp_path / 'ap_server.db'}"),
        file_storage=storage,
        llm_provider=llm_provider,
    )


@pytest.fixture
def lan_ip() -> str:
    ip = _non_loopback_ip()
    if ip is None:
        pytest.skip("no non-loopback IPv4 address on this machine")
    return ip


@pytest.mark.parametrize("host", [None, ""], ids=["unset", "empty"])
async def test_server_listens_on_localhost_only_by_default(
    server: AgentProtocolServer,
    lan_ip: str,
    host: str | None,
    monkeypatch: pytest.MonkeyPatch,
):
    if host is None:
        monkeypatch.delenv("AP_SERVER_HOST", raising=False)
    else:
        monkeypatch.setenv("AP_SERVER_HOST", host)
    port = _free_port()
    async with _running(server, port):
        assert not await _accepts(lan_ip, port)


async def test_server_listens_on_all_interfaces_when_host_is_0_0_0_0(
    server: AgentProtocolServer, lan_ip: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("AP_SERVER_HOST", "0.0.0.0")
    port = _free_port()
    async with _running(server, port):
        assert await _accepts(lan_ip, port)


async def test_server_starts_on_configured_host_when_loopback_port_is_taken(
    server: AgentProtocolServer, lan_ip: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("AP_SERVER_HOST", lan_ip)
    port = _free_port()
    with socket.socket() as loopback:
        loopback.bind(("127.0.0.1", port))
        async with _running(server, port, probe=lan_ip):
            assert await _accepts(lan_ip, port)


def command(name: str, **arguments: str) -> AssistantFunctionCall:
    return AssistantFunctionCall(name=name, arguments=arguments)


def script_proposals(
    monkeypatch: pytest.MonkeyPatch,
    *script: AssistantFunctionCall | list[AssistantFunctionCall] | Exception,
) -> list[str]:
    """Let agents propose these commands, or fail. Returns the prompts they get."""
    remaining = list(script)
    prompts: list[str] = []

    async def propose(agent: Agent, prompt: ChatPrompt, exception=None):
        prompts.append("\n".join(str(message.content) for message in prompt.messages))
        scripted = remaining.pop(0)
        if isinstance(scripted, Exception):
            raise scripted
        commands = scripted if isinstance(scripted, list) else [scripted]
        proposal = OneShotAgentActionProposal(
            thoughts=AssistantThoughts(
                observations="", reasoning="", self_criticism="", plan=[]
            ),
            use_tool=commands[0],
            use_tools=commands if len(commands) > 1 else None,
            raw_message=AssistantChatMessage(content=""),
        )
        await agent.run_pipeline(AfterParse.after_parse, proposal)
        return proposal

    monkeypatch.setattr(Agent, "complete_and_parse", propose)
    return prompts


async def take_steps(
    server: AgentProtocolServer, *inputs: str
) -> tuple[str, list[Step]]:
    """Create a task and request a step with each of these inputs."""
    task = await server.create_task(TaskRequestBody(input="Do it"))
    steps = [
        await server.execute_step(task.task_id, StepRequestBody(input=text))
        for text in ("Do it", *inputs)
    ]
    return task.task_id, steps


async def test_step_reports_the_tool_result_as_json(
    server: AgentProtocolServer, monkeypatch: pytest.MonkeyPatch
):
    add_todo = command("todo_add", content="Café 世界", active_form="Adding")
    script_proposals(monkeypatch, add_todo, command("finish", reason=""))

    _, (_, step) = await take_steps(server, "")

    assert step.additional_output
    result = step.additional_output["last_action"]["result"]
    assert result["status"] == "success"
    assert result["outputs"]["item"]["content"] == "Café 世界"
    assert result["outputs"]["total_items"] == 1


MODEL_IS_DOWN = RuntimeError("The model is down")


async def test_an_approved_command_runs_once_if_the_model_fails_after_it(
    server: AgentProtocolServer, monkeypatch: pytest.MonkeyPatch
):
    prompts = script_proposals(
        monkeypatch,
        command("append_to_file", filename="log.txt", contents="x"),
        MODEL_IS_DOWN,
        command("finish", reason=""),
    )

    task_id, (_, failed, _) = await take_steps(server, "", "")

    workspace = server._get_task_agent_file_workspace(task_id)
    assert workspace.read_file("log.txt") == "x"
    assert "Content appended to log.txt successfully" in prompts[-1]
    # The client hears what the command did, although the step failed after it
    assert failed.output
    assert "Content appended to log.txt successfully" in failed.output
    assert "The model is down" in failed.output
    assert failed.additional_output
    assert failed.additional_output["last_action"]["result"]["status"] == "success"


async def test_a_denied_command_does_not_run_if_the_model_fails_after_it(
    server: AgentProtocolServer, monkeypatch: pytest.MonkeyPatch
):
    prompts = script_proposals(
        monkeypatch,
        command("append_to_file", filename="log.txt", contents="x"),
        MODEL_IS_DOWN,
        command("finish", reason=""),
    )

    task_id, (_, failed, _) = await take_steps(server, "Leave that file alone", "")

    assert not server._get_task_agent_file_workspace(task_id).exists("log.txt")
    assert "Leave that file alone" in prompts[-1]
    assert failed.additional_output
    result = failed.additional_output["last_action"]["result"]
    assert result["status"] == "interrupted_by_human"


async def test_an_answer_reaches_the_agent_if_the_model_fails_after_it(
    server: AgentProtocolServer, monkeypatch: pytest.MonkeyPatch
):
    prompts = script_proposals(
        monkeypatch,
        command("ask_user", question="Which color?"),
        MODEL_IS_DOWN,
        command("finish", reason=""),
    )

    _, (_, failed, _) = await take_steps(server, "Turquoise", "")

    assert "Turquoise" in prompts[-1]
    assert failed.output and "returned:" not in failed.output
    assert failed.additional_output
    result = failed.additional_output["last_action"]["result"]
    assert result["outputs"] == "Turquoise"


async def test_input_after_a_failed_step_reaches_the_agent(
    server: AgentProtocolServer, monkeypatch: pytest.MonkeyPatch
):
    prompts = script_proposals(
        monkeypatch,
        command("append_to_file", filename="log.txt", contents="x"),
        MODEL_IS_DOWN,
        MODEL_IS_DOWN,
        command("finish", reason=""),
    )

    await take_steps(server, "", "Use another file next time", "")

    # The model gets it twice, because it was down the first time
    for prompt in prompts[-2:]:
        assert "Use another file next time" in prompt
        # It is no reason to report that the command was interrupted: it did run
        assert "Content appended to log.txt successfully" in prompt


async def test_commands_proposed_at_once_are_all_shown_and_reported(
    server: AgentProtocolServer, monkeypatch: pytest.MonkeyPatch
):
    write = command("write_file", filename="a.txt", contents="Hello")
    read = command("read_file", filename="missing.txt")
    script_proposals(monkeypatch, [write, read], command("finish", reason="Done"))

    task_id, (proposal, step) = await take_steps(server, "")

    assert proposal.output
    assert proposal.output.endswith(f"Next Commands:\n- {write}\n- {read}")
    assert server._get_task_agent_file_workspace(task_id).read_file("a.txt") == "Hello"
    assert step.output
    assert (
        f"`{write}` returned: File a.txt has been written successfully" in step.output
    )
    assert f"`{read}` returned: Action failed: '[Errno 2] No such file" in step.output
    assert step.output.endswith("Next Command: finish(reason='Done')")
    assert step.additional_output
    first, second = step.additional_output["last_actions"]
    assert first == step.additional_output["last_action"]
    assert (first["name"], first["result"]["status"]) == ("write_file", "success")
    assert (second["name"], second["args"]) == (
        "read_file",
        {"filename": "missing.txt"},
    )
    assert "No such file" in second["result"]["reason"]


async def test_a_question_is_answered_before_other_commands_run(
    server: AgentProtocolServer, monkeypatch: pytest.MonkeyPatch
):
    prompts = script_proposals(
        monkeypatch,
        [
            command("write_file", filename="a.txt", contents="Red"),
            command("ask_user", question="Which color?"),
        ],
        command("finish", reason=""),
    )

    task_id, (question, _) = await take_steps(server, "Turquoise")

    assert question.output and question.output.endswith("Which color?")
    assert "write_file" not in question.output
    # The user has not seen that command, let alone approved it
    assert not server._get_task_agent_file_workspace(task_id).exists("a.txt")
    assert "Turquoise" in prompts[-1]
    assert "Not executed, because the user had to answer a question" in prompts[-1]


async def test_y_answers_a_question_and_approves_other_commands(
    server: AgentProtocolServer, monkeypatch: pytest.MonkeyPatch
):
    script_proposals(
        monkeypatch,
        command("ask_user", question="Shall I write it down?"),
        command("write_file", filename="a.txt", contents="Hello"),
        command("finish", reason=""),
    )

    task_id, (_, step, _) = await take_steps(server, "y", "y")

    assert step.additional_output
    assert step.additional_output["last_action"]["result"]["outputs"] == "y"
    assert server._get_task_agent_file_workspace(task_id).read_file("a.txt") == "Hello"


async def test_an_answer_goes_to_every_question(
    server: AgentProtocolServer, monkeypatch: pytest.MonkeyPatch
):
    prompts = script_proposals(
        monkeypatch,
        [
            command("ask_user", question="Which color?"),
            command("ask_user", question="Which size?"),
        ],
        command("finish", reason=""),
    )

    _, (questions, step) = await take_steps(server, "Turquoise and large")

    assert questions.output and questions.output.endswith("Which color?\n\nWhich size?")
    assert prompts[-1].count("ask_user returned: `Turquoise and large`") == 2
    assert step.additional_output
    results = [a["result"] for a in step.additional_output["last_actions"]]
    assert [r["outputs"] for r in results] == ["Turquoise and large"] * 2


@pytest.mark.parametrize(
    "filename, finishes", [("a.txt", True), ("missing.txt", False)]
)
async def test_a_step_is_the_last_if_the_agent_has_finished(
    server: AgentProtocolServer,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    finishes: bool,
):
    finish = command("finish", reason="It says Hello")
    script_proposals(
        monkeypatch,
        command("write_file", filename="a.txt", contents="Hello"),
        [command("read_file", filename=filename), finish],
        finish,
    )

    _, (_, _, step) = await take_steps(server, "", "")

    assert step.is_last is finishes
    assert step.status.value == "completed"
    if finishes:
        read = "`read_file(filename='a.txt')` returned: Hello"
        assert step.output == f"{read}\n\nIt says Hello"
    else:
        assert step.output and "Not finished, because another command" in step.output


async def test_finishing_alone_ends_the_task(
    server: AgentProtocolServer, monkeypatch: pytest.MonkeyPatch
):
    script_proposals(monkeypatch, command("finish", reason="All done"))

    _, (_, step) = await take_steps(server, "")

    assert (step.is_last, step.output) == (True, "All done")
    assert step.status.value == "completed"


PLAN = """1. Ask for a color - Command: ask_user
2. Write it down - Command: write_file

Plan: Ask for a color.
#E1 = ask_user(question="Which color?")
Plan: Write it down.
#E2 = write_file(filename="color.txt", contents=#E1)"""


def follow_plan(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Let the model make this plan and follow it. Returns the prompts for a plan."""
    planning_prompts: list[str] = []

    async def reply(self, model_prompt, model_name, completion_parser, **_):
        last = model_prompt[-1].content
        if "invoke any command yet" in last or "Now create your plan" in last:
            planning_prompts.append(last)
            message = AssistantChatMessage(content=PLAN)
        elif "Current Step: Ask" in last:
            message = tool_calls(command("ask_user", question="Which color?"))
        elif "Current Step: Write" in last:
            write = command("write_file", filename="color.txt", contents="Turquoise")
            message = tool_calls(write)
        else:
            message = tool_calls(command("finish", reason="Done"))
        return Mock(parsed_result=completion_parser(message))

    monkeypatch.setattr(MultiProvider, "create_chat_completion", reply)
    return planning_prompts


@pytest.mark.parametrize("strategy", ["plan_execute", "rewoo"])
async def test_a_plan_goes_on_in_the_next_step(
    strategy: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    monkeypatch.setenv("PROMPT_STRATEGY", strategy)
    server: AgentProtocolServer = request.getfixturevalue("server")
    planning_prompts = follow_plan(monkeypatch)

    task_id, steps = await take_steps(server, "Turquoise", "", "")

    outputs = [str(step.output) for step in steps]
    assert outputs[0].endswith("Which color?")
    assert outputs[1].endswith(
        "Next Command: write_file(filename='color.txt', contents='Turquoise')"
    )
    assert outputs[2].endswith("Next Command: finish(reason='Done')")
    assert steps[-1].is_last
    workspace = server._get_task_agent_file_workspace(task_id)
    assert workspace.read_file("color.txt") == "Turquoise"
    assert len(planning_prompts) == 1


async def test_a_plan_goes_on_after_a_denial(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    monkeypatch.setenv("PROMPT_STRATEGY", "plan_execute")
    server: AgentProtocolServer = request.getfixturevalue("server")
    planning_prompts = follow_plan(monkeypatch)

    _, (_, write, denied, done) = await take_steps(server, "Turquoise", "Not yet", "")

    assert write.output and "Next Command: write_file" in write.output
    assert denied.output and "Next Command: write_file" in denied.output
    assert done.output and "Next Command: finish" in done.output
    assert len(planning_prompts) == 1


async def test_a_plan_goes_on_after_the_model_was_down(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    monkeypatch.setenv("PROMPT_STRATEGY", "plan_execute")
    server: AgentProtocolServer = request.getfixturevalue("server")
    planning_prompts = follow_plan(monkeypatch)
    task_id, _ = await take_steps(server, "Turquoise")
    go_on = StepRequestBody(input="")

    with monkeypatch.context() as patch:
        fail = AsyncMock(side_effect=MODEL_IS_DOWN)
        patch.setattr(MultiProvider, "create_chat_completion", fail)
        failed = await server.execute_step(task_id, go_on)
    step = await server.execute_step(task_id, go_on)

    assert failed.output and "The model is down" in failed.output
    assert step.output and "Next Command: finish" in step.output
    assert len(planning_prompts) == 1


async def test_steps_make_a_new_plan_if_the_last_one_may_not_fit(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    monkeypatch.setenv("PROMPT_STRATEGY", "plan_execute")
    server: AgentProtocolServer = request.getfixturevalue("server")
    planning_prompts = follow_plan(monkeypatch)
    task_id, _ = await take_steps(server, "Turquoise")
    go_on = StepRequestBody(input="")

    # Two steps at once must not change the same plan
    await asyncio.gather(*(server.execute_step(task_id, go_on) for _ in range(2)))
    assert len(planning_prompts) == 2

    # The last step didn't get as far as saving its history
    with monkeypatch.context() as patch:
        patch.setattr(FileManagerComponent, "save_state", Mock(side_effect=OSError))
        with pytest.raises(OSError):
            await server.execute_step(task_id, go_on)
    await server.execute_step(task_id, go_on)
    assert len(planning_prompts) == 3

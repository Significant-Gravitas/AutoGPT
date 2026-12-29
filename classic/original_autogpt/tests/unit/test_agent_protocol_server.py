import asyncio
import contextlib
import socket
from pathlib import Path

import pytest
from autogpt.agents.agent import Agent
from autogpt.agents.prompt_strategies.one_shot import (
    AssistantThoughts,
    OneShotAgentActionProposal,
)
from autogpt.app.agent_protocol_server import AgentProtocolServer
from autogpt.app.config import AppConfig

from forge.agent.protocols import AfterParse
from forge.agent_protocol.database import AgentDB
from forge.agent_protocol.models import Step, StepRequestBody, TaskRequestBody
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
    monkeypatch: pytest.MonkeyPatch, *script: AssistantFunctionCall | Exception
) -> list[str]:
    """Let agents propose these commands, or fail. Returns the prompts they get."""
    remaining = list(script)
    prompts: list[str] = []

    async def propose(agent: Agent, prompt: ChatPrompt, exception=None):
        prompts.append("\n".join(str(message.content) for message in prompt.messages))
        scripted = remaining.pop(0)
        if isinstance(scripted, Exception):
            raise scripted
        proposal = OneShotAgentActionProposal(
            thoughts=AssistantThoughts(
                observations="", reasoning="", self_criticism="", plan=[]
            ),
            use_tool=scripted,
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

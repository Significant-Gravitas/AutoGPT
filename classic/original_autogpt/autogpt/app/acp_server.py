"""Lets other programs, like code editors, run AutoGPT and show what it does.

They start `autogpt acp` and talk to it over its stdin and stdout, with the Agent Client
Protocol (https://agentclientprotocol.com). Each session is an agent that works in the
folder of the session, like one that `autogpt run` starts there.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import importlib.metadata
import json
import logging
import os
import re
import threading
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    BinaryIO,
    Callable,
    Coroutine,
    Iterator,
    Mapping,
    Optional,
    TypeVar,
    cast,
)
from urllib.parse import urlparse
from urllib.request import url2pathname

import acp
import yaml
from acp.interfaces import Client
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    AgentPlanUpdate,
    AgentThoughtChunk,
    CloseSessionResponse,
    ContentToolCallContent,
    EmbeddedResourceContentBlock,
    FileEditToolCallContent,
    Implementation,
    InitializeResponse,
    ListSessionsResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PermissionOption,
    PlanEntry,
    PromptCapabilities,
    PromptResponse,
    ResourceContentBlock,
    ResumeSessionResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionInfo,
    SessionInfoUpdate,
    SessionListCapabilities,
    SessionNotification,
    SessionResumeCapabilities,
    SetSessionConfigOptionResponse,
    TextContentBlock,
    TextResourceContents,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UserMessageChunk,
)
from autogpt.agent_factory.configurators import configure_agent_with_state, create_agent
from autogpt.agents.agent import Agent, AgentSettings
from autogpt.agents.agent_manager import AgentManager
from autogpt.app.config import (
    AppConfig,
    ConfigBuilder,
    PromptStrategyName,
    assert_config_has_required_llm_api_keys,
)
from autogpt.app.configurator import apply_overrides_to_config
from autogpt.app.utils import get_finish_reason
from pydantic import ValidationError
from tenacity import RetryError

from forge.config.ai_profile import AIProfile
from forge.config.workspace_settings import AgentPermissions, WorkspaceSettings
from forge.file_storage import FileStorage, FileStorageBackendName, get_storage
from forge.llm.providers import CHAT_MODELS, ModelName, MultiProvider
from forge.llm.providers.schema import AssistantFunctionCall
from forge.models.action import (
    ActionErrorResult,
    ActionProposal,
    ActionResult,
    ActionSuccessResult,
    combine_results,
)
from forge.permissions import PATH_ARGUMENTS, ApprovalScope, CommandPermissionManager
from forge.utils.const import FINISH_COMMAND, QUESTION_COMMANDS
from forge.utils.exceptions import AgentFinished, InvalidAgentResponseError

logger = logging.getLogger(__name__)

T = TypeVar("T")

DATA = Path.home() / ".autogpt" / "acp"
"""Has the conversations and permissions for each folder.

They are not in the folder itself. What is in there can come from anybody, for example
if the user has cloned a repository. So it must not decide what AutoGPT may do.
"""
MAX_MESSAGE_SIZE = 50 * 1024 * 1024
MAX_UNUSABLE_REPLIES = 3
STOPPED_HERE = "(I stopped you here.)"
MAX_SHOWN = 100_000
"""How many characters of an output the client gets. Longer files have no diff."""
WORKSPACE_FILE = "workspace.txt"
"""Says which folder the data is about"""
TRANSCRIPT = "acp.jsonl"
"""Has everything that a session has shown, to show it again when it is loaded"""

KINDS = {
    "read_file": "read",
    "list_folder": "read",
    "get_file_info": "read",
    "write_file": "edit",
    "append_to_file": "edit",
    "copy_file": "edit",
    "delete_file": "delete",
    "move_file": "move",
    "search_in_files": "search",
    "web_search": "search",
    "execute_python_code": "execute",
    "execute_python_file": "execute",
    "execute_shell": "execute",
    "execute_shell_popen": "execute",
    "fetch_webpage": "fetch",
    "http_get": "fetch",
    "read_webpage": "fetch",
}
"""What a command does, so that the client can show a fitting icon"""

STRATEGIES = {
    "one_shot": ("One shot", "Decides on one step after the other"),
    "plan_execute": ("Plan and execute", "Makes a plan, and follows it step by step"),
    "rewoo": ("ReWOO", "Plans all commands first, which takes the fewest replies"),
    "reflexion": ("Reflexion", "Learns a lesson from each failure"),
    "tree_of_thoughts": (
        "Tree of thoughts",
        "Compares a few approaches, and goes on with the next if one fails",
    ),
    "lats": ("LATS", "Searches through possible steps, and learns from the results"),
    "multi_agent_debate": ("Debate", "Weighs what several experts would do"),
}
EFFORTS = {
    "default": ("Default", None),
    "low": ("Low", None),
    "medium": ("Medium", None),
    "high": ("High", None),
}


def _text(text: str) -> TextContentBlock:
    return TextContentBlock(text=text)


def _shorten(text: str) -> str:
    more = len(text) - MAX_SHOWN
    return f"{text[:MAX_SHOWN]}\n… and {more:,} more characters" if more > 0 else text


def _to_path(uri: str) -> str:
    parsed = urlparse(uri)
    return url2pathname(parsed.path) if parsed.scheme == "file" else uri


def _read_message(blocks: list[Any]) -> str:
    """Get the text of a message, with the files that it mentions."""
    text = ""
    for block in blocks:
        if isinstance(block, TextContentBlock):
            text += block.text
        elif isinstance(block, ResourceContentBlock):
            text += _to_path(block.uri)
        elif isinstance(block, EmbeddedResourceContentBlock):
            file = block.resource
            text += _to_path(file.uri)
            if isinstance(file, TextResourceContents):
                text += f":\n{_fence(file.text)}\n"
    return text.strip()


def _as_stopped(text: str) -> str:
    """Quote what the user has asked for since the last stop, if any.

    If it still reads like something to do, small models do it.
    """
    note = "Then I stopped you. So leave that, unless I ask you to go on with it.)"
    ends = "|".join(map(re.escape, (note, STOPPED_HERE)))
    before = re.match(rf".*(?:{ends})\n\n", text, re.DOTALL)
    start = before.end() if before else 0
    return f'{text[:start]}(I had asked you: "{text[start:]}"\n{note}'


def _show_question(tool: AssistantFunctionCall) -> str:
    choices = tool.arguments.get("choices") or []
    lines = [f"{i}. {choice}" for i, choice in enumerate(choices, 1)]
    return "\n".join([str(tool.arguments.get("question", "")), *lines])


def _answer_questions(proposal: ActionProposal, answer: str) -> ActionResult:
    """Get the result of a proposal that asks the user something."""
    tools = proposal.get_tools()
    return combine_results(
        tools,
        [
            (
                ActionSuccessResult(outputs=f"The user's answer: '{answer}'")
                if tool.name in QUESTION_COMMANDS
                else ActionErrorResult(
                    reason="Not executed, because the user had to answer a question "
                    "first"
                )
            )
            for tool in tools
        ],
    )


def get_data_dir(workspace: Path) -> Path:
    workspace = workspace.resolve()
    key = hashlib.sha256(str(workspace).encode()).hexdigest()[:12]
    return DATA / f"{workspace.name}-{key}"


def _get_denied(workspace: Path) -> list[str]:
    """Get what the settings of `autogpt run`, which are in the folder itself, forbid.

    They can't allow anything here.
    """
    settings = workspace / ".autogpt" / "autogpt.yaml"
    if not settings.exists():
        return []
    try:
        return WorkspaceSettings.load_or_create(workspace).permissions.deny
    except (OSError, ValueError, yaml.YAMLError) as e:
        # The user has to know that it can't be followed
        raise acp.RequestError(
            -32603, f"AutoGPT can't read {settings}. Please fix or remove it. {e}"
        ) from e


def _find_sessions(workspace: Path) -> Iterator[SessionInfo]:
    for transcript in get_data_dir(workspace).glob(f"agents/*/{TRANSCRIPT}"):
        try:
            with transcript.open(encoding="utf-8") as f:
                task = UserMessageChunk.model_validate_json(f.readline()).content
        except (OSError, ValueError):
            continue  # damaged
        if not isinstance(task, TextContentBlock) or not task.text.strip():
            continue
        changed = datetime.fromtimestamp(transcript.stat().st_mtime, timezone.utc)
        yield SessionInfo(
            session_id=transcript.parent.name,
            cwd=str(workspace),
            title=_get_title(task.text.strip()),
            updated_at=changed.isoformat(),
        )


def _fence(text: str) -> str:
    """Show text as it is. Nothing in it can end the fence."""
    longest = max(map(len, re.findall("`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text}\n{fence}"


def _get_title(task: str) -> str:
    first_line = task.splitlines()[0]
    return first_line if len(first_line) <= 80 else f"{first_line[:79]}…"


def _select(
    id: str,
    name: str,
    current: str,
    choices: Mapping[str, tuple[str, Optional[str]]],
    category: Optional[str] = None,
) -> SessionConfigOptionSelect:
    return SessionConfigOptionSelect(
        id=id,
        name=name,
        category=category,
        current_value=current,
        options=[
            SessionConfigSelectOption(value=value, name=label, description=description)
            for value, (label, description) in choices.items()
        ],
    )


@dataclass
class _Call:
    """A command that the agent wants to use"""

    id: str
    tool: AssistantFunctionCall
    details: dict[str, Any]
    started: bool = False
    result: Optional[ActionSuccessResult | ActionErrorResult] = None
    reported: bool = False

    @property
    def shows_diff(self) -> bool:
        return isinstance(self.details["content"][0], FileEditToolCallContent)


class Session:
    """A conversation with an agent, and the thread in which that agent works.

    Many commands block, and so does asking for permission. In a thread of its own, that
    keeps neither the server from answering nor other sessions from working.
    """

    def __init__(
        self,
        id: str,
        config: AppConfig,
        models: list[ModelName],
        workspace_settings: WorkspaceSettings,
        client: Client,
    ):
        self.id = id
        self.workspace = config.workspace
        self.turn: Optional[asyncio.Future[bool]] = None
        """What the agent is doing about the last message, seen from the server"""

        self._config = config
        """Has what the user has chosen. The agent works with a copy of its own."""
        self._models = models
        self._client = client
        self._client_loop = asyncio.get_running_loop()
        self._storage = get_storage(
            FileStorageBackendName.LOCAL,
            root_path=self.workspace,
            restrict_to_root=config.restrict_to_workspace,
        )
        self._data_dir = get_data_dir(self.workspace)
        self._folder = self._data_dir / "agents" / id
        self._permissions = CommandPermissionManager(
            workspace=self.workspace,
            agent_dir=self._folder,
            workspace_settings=workspace_settings,
            agent_permissions=AgentPermissions.load_or_create(self._folder),
            prompt_fn=self._ask_permission,
            settings_dir=self._data_dir,
            also_deny=_get_denied(self.workspace),
        )

        self._agent: Optional[Agent] = None
        self._calls: list[_Call] = []
        self._call_count = 0
        self._plan: list[PlanEntry] = []

        self._options_changed = False
        self._stopped = False
        self._work: Optional[asyncio.Task[None]] = None
        self._question: Optional[concurrent.futures.Future[Any]] = None

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, name=id, daemon=True)
        self._thread.start()

    #########################################
    # For the server, called in its thread #
    #########################################

    def start_turn(self, message: str) -> asyncio.Future[bool]:
        """Let the agent work on a message until it has an answer or a question.

        The result says whether it got that far, or was stopped.
        """
        self._stopped = False
        self.turn = asyncio.ensure_future(self._run(self._take_turn(message)))
        # If the client has gone, nobody else looks at what went wrong
        self.turn.add_done_callback(lambda turn: turn.cancelled() or turn.exception())
        return self.turn

    def stop(self) -> None:
        """Stop the current turn. A command that blocks still gets to its end."""
        self._stopped = True
        if question := self._question:
            question.cancel()
        self._loop.call_soon_threadsafe(lambda: self._work and self._work.cancel())

    @property
    def options(self) -> list[Any]:
        """What the user can choose for this session."""
        config = self._config
        model = CHAT_MODELS[config.smart_llm]
        models: dict[str, tuple[str, None]] = {n: (n, None) for n in self._models}
        options = [_select("model", "Model", model.name, models, "model")]
        if model.supports_reasoning_effort:
            effort = config.reasoning_effort or "default"
            options.append(
                _select("effort", "Reasoning effort", effort, EFFORTS, "thought_level")
            )
        options.append(
            _select("strategy", "Prompt strategy", config.prompt_strategy, STRATEGIES)
        )
        return options

    async def choose(self, option_id: str, value: Any) -> None:
        """Change an option, from the next reply of the model on."""
        option = next((o for o in self.options if o.id == option_id), None)
        if not option or value not in [choice.value for choice in option.options]:
            raise ValueError(f"There is no option {option_id} with the value {value}")
        if value == option.current_value:
            return
        if option_id == "effort":
            self._config.reasoning_effort = None if value == "default" else value
        elif option_id == "model":
            self._config.smart_llm = CHAT_MODELS[value].name
        else:
            self._config.prompt_strategy = value
        self._options_changed = True
        if not self.turn or self.turn.done():
            await self._run(self._save())

    @property
    def is_new(self) -> bool:
        return not (self._folder / TRANSCRIPT).exists()

    async def restore(self) -> None:
        """Get the agent back that this session had before."""
        await self._run(self._load_agent())

    async def replay(self) -> None:
        """Show the client everything that has happened in this session."""
        transcript = (self._folder / TRANSCRIPT).read_text(encoding="utf-8")
        # Not splitlines, because it also splits at some characters within a message
        for line in transcript.split("\n"):
            try:
                notification = SessionNotification.model_validate(
                    {"sessionId": self.id, "update": json.loads(line)}
                )
            except ValueError:
                continue  # damaged, or the end
            await self._client.session_update(self.id, notification.update)

    async def close(self, timeout: Optional[float] = None) -> None:
        """Stop the agent, and end the thread of this session.

        If a command still blocks it after the timeout, it ends with the program.
        """
        if self.turn and not self.turn.done():
            self.stop()
            await asyncio.wait({self.turn}, timeout=timeout)
            if not self.turn.done():
                return
        try:
            await self._run(self._clean_up())
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            await asyncio.to_thread(self._thread.join)

    def _run_loop(self) -> None:
        self._loop.run_forever()
        self._loop.close()

    async def _run(self, work: Coroutine[Any, Any, T]) -> T:
        """Do something in the thread of this session."""
        return await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(work, self._loop)
        )

    ########################################
    # The agent, in the session's thread #
    ########################################

    async def _take_turn(self, message: str) -> bool:
        self._permissions.forget_denials()
        self._permissions.workspace_settings.reload(self._data_dir)
        self._permissions.also_deny = _get_denied(self.workspace)
        self._work = asyncio.create_task(self._answer(message))
        await asyncio.wait({self._work})
        if self._work.cancelled():
            await self._note_stop()
        await self._save()
        if self._work.cancelled():
            return False
        self._work.result()  # raises what went wrong, if anything did
        return True

    async def _answer(self, message: str) -> None:
        self._record(UserMessageChunk(content=_text(message)))
        if self._agent:
            await self._continue(self._agent, message)
        else:
            self._tell(SessionInfoUpdate(title=_get_title(message)))
            self._agent = self._create_agent(message)
        await self._agent.file_manager.save_state()

        answer, unusable_replies = None, 0
        while answer is None:
            if self._stopped:
                raise asyncio.CancelledError
            self._use_options(self._agent)
            try:
                proposal = await self._agent.propose_action()
            except InvalidAgentResponseError as e:
                logger.warning(f"The model gave no usable reply: {e}")
                unusable_replies += 1
                if unusable_replies == MAX_UNUSABLE_REPLIES:
                    raise
                continue
            unusable_replies = 0
            answer = await self._carry_out(self._agent, proposal)
        # First, because the next message can be the answer to a question
        await self._agent.file_manager.save_state()
        self._tell(AgentMessageChunk(content=_text(answer)))

    def _create_agent(self, task: str) -> Agent:
        return self._configure(
            create_agent(
                agent_id=self.id,
                task=task,
                app_config=self._config.model_copy(),
                file_storage=self._storage,
                llm_provider=MultiProvider(),
                permission_manager=self._permissions,
            )
        )

    async def _load_agent(self) -> None:
        transcript = (self._folder / TRANSCRIPT).read_text(encoding="utf-8")
        ids = re.findall(r'"toolCallId":"call-(\d+)"', transcript)
        self._call_count = max(map(int, ids), default=0)

        manager = AgentManager(
            get_storage(FileStorageBackendName.LOCAL, self._data_dir)
        )
        try:
            state = manager.load_agent_state(self.id)
        except FileNotFoundError:
            return  # AutoGPT has ended right after the first message
        config, chosen = self._config, state.config
        if chosen.smart_llm in self._models:
            config.smart_llm = chosen.smart_llm
        chosen.smart_llm = config.smart_llm
        if chosen.prompt_strategy in STRATEGIES:
            config.prompt_strategy = cast(PromptStrategyName, chosen.prompt_strategy)
        if (effort := chosen.reasoning_effort) in EFFORTS:
            config.reasoning_effort = cast(Any, None if effort == "default" else effort)
        self._agent = self._configure(
            configure_agent_with_state(
                state=state,
                app_config=self._config.model_copy(),
                file_storage=self._storage,
                llm_provider=MultiProvider(),
                permission_manager=self._permissions,
            )
        )

    def _configure(self, agent: Agent) -> Agent:
        if component_config := self._config.component_config_file:
            agent.load_component_configs(component_config.read_text())
        agent.on_command_start = self._note_start
        agent.on_command_end = self._note_result
        return agent

    async def _clean_up(self) -> None:
        try:
            await self._save()
        finally:
            if self._agent:
                await self._agent.web_browser.close()

    async def _save(self) -> None:
        if self._agent:
            # The agent only works with this from its next step on, but it is also for
            # when the session is loaded again
            chosen = cast(AgentSettings, self._agent.state).config
            chosen.smart_llm = self._config.smart_llm
            chosen.reasoning_effort = self._config.reasoning_effort or "default"
            chosen.prompt_strategy = self._config.prompt_strategy
            await self._agent.file_manager.save_state()

    def _use_options(self, agent: Agent) -> None:
        """Let the agent work with what the user has chosen since the last step."""
        if not self._options_changed:
            return
        self._options_changed = False
        config = agent.app_config
        config.smart_llm = self._config.smart_llm
        config.reasoning_effort = self._config.reasoning_effort
        config.prompt_strategy = self._config.prompt_strategy
        agent.apply_config()

    async def _continue(self, agent: Agent, message: str) -> None:
        """Take a message that follows on earlier work."""
        history = agent.event_history
        episode = history.current_episode
        proposal = episode.action if episode and not episode.result else None

        if get_finish_reason(history) is not None and not history[-1].user_message:
            agent.start_next_task(message)
        elif not proposal:
            self._add_message(agent, message)
        elif any(tool.name in QUESTION_COMMANDS for tool in proposal.get_tools()):
            await agent.register_result(proposal, _answer_questions(proposal, message))
        else:
            await agent.do_not_execute(proposal, message)

    @staticmethod
    def _add_message(agent: Agent, message: str) -> None:
        """Add something to the current task.

        The history has it, too, because that shows when it was said.
        """
        agent.state.task += f"\n\n{message}"
        if agent.event_history:
            agent.event_history.append_user_message(message)

    async def _carry_out(self, agent: Agent, proposal: ActionProposal) -> Optional[str]:
        """Do what the agent proposes.

        Returns:
            What to tell the user if this ends the turn: an answer or a question
        """
        if proposal.explanation:
            self._tell(AgentThoughtChunk(content=_text(proposal.explanation)))
        self._tell_plan(agent)

        self._calls = []
        tools = proposal.get_tools()
        questions = [tool for tool in tools if tool.name in QUESTION_COMMANDS]
        if questions:
            return "\n\n".join(map(_show_question, questions))

        self._calls = [self._describe(agent, tool) for tool in tools]
        for call in self._calls:
            if call.tool.name != FINISH_COMMAND:
                self._tell(
                    ToolCallStart(
                        tool_call_id=call.id, status="pending", **call.details
                    )
                )

        finished = None
        try:
            result = await agent.execute(proposal)
        except AgentFinished as e:
            finished = e.message
            # Commands that were called along with it have a result
            result = agent.event_history[-1].result
        # First, so that the agent knows at least what the client knows
        await agent.file_manager.save_state()
        if result:
            for call, (_, outcome) in zip(self._calls, proposal.match_results(result)):
                self._report_result(call, call.result or outcome)

        self._tell_plan(agent)
        return finished

    def _note_start(self, tool: AssistantFunctionCall) -> None:
        call = self._get_call(tool.arguments)
        finishes = tool.name == FINISH_COMMAND
        if not finishes and not self._stopped:
            self._tell(ToolCallProgress(tool_call_id=call.id, status="in_progress"))
        if self._stopped:  # maybe while the client was told
            raise asyncio.CancelledError
        # If the user stops commands next to it, the agent hasn't finished
        call.started = not finishes

    def _note_result(
        self,
        tool: AssistantFunctionCall,
        result: ActionSuccessResult | ActionErrorResult,
    ) -> None:
        self._get_call(tool.arguments).result = result

    async def _note_stop(self) -> None:
        """Tell the agent and the client what the user has stopped, and what not."""
        if not (agent := self._agent):
            return
        interrupted = ActionErrorResult(
            reason="The user stopped this. It may already have been carried out, "
            "completely or in part."
        )
        not_started = ActionErrorResult(
            reason="Not carried out, because the user stopped you before that."
        )
        results = {
            call.id: call.result or (interrupted if call.started else not_started)
            for call in self._calls
            if not call.reported
        }
        episode = agent.event_history.current_episode
        if episode and not episode.result:
            tools = episode.action.get_tools()
            outcomes = [*results.values()] or [not_started] * len(tools)
            await agent.register_result(
                episode.action, agent.combine_for_prompt(tools, outcomes)
            )
        for call in self._calls:
            if call.id in results:
                # The client may have gone. Then this is only for the transcript.
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    self._report_result(call, results[call.id])
        agent.state.task = _as_stopped(agent.state.task)
        if history := agent.event_history:
            request = history[-1].user_message  # if nothing has been done about it yet
            history[-1].user_message = _as_stopped(request) if request else STOPPED_HERE

    ##################################
    # What the client gets to see #
    ##################################

    def _describe(self, agent: Agent, tool: AssistantFunctionCall) -> _Call:
        files = agent.file_manager.workspace
        arguments = tool.arguments
        paths = []
        for name, value in arguments.items():
            values = value if isinstance(value, list) else [value]
            for path in values if name in PATH_ARGUMENTS else []:
                try:
                    paths.append(str(files.get_path(path).resolve()))
                except (TypeError, ValueError):
                    pass  # not a path, or outside of the workspace

        writes = tool.name == "write_file"
        content = self._make_diff(files, arguments) if writes else None
        if content:
            raw_input = {"filename": arguments["filename"]}  # the diff has the rest
        else:
            raw_input = arguments
            # In full, because the title of a long command doesn't have all of it
            rest = dict(arguments)
            code = rest.pop("command_line", None) or rest.pop("code", None)
            parts = [str(code)] if code else []
            if rest or not code:
                parts.append(json.dumps(rest, indent=2, ensure_ascii=False))
            content = ContentToolCallContent(
                content=_text("\n\n".join(map(_fence, parts)))
            )

        title = " ".join(str(tool).split())
        self._call_count += 1
        return _Call(
            id=f"call-{self._call_count}",
            tool=tool,
            details={
                "title": title if len(title) <= 100 else f"{title[:99]}…",
                "name": tool.name,
                "kind": KINDS.get(tool.name, "other"),
                "raw_input": raw_input,
                "locations": [ToolCallLocation(path=path) for path in paths],
                "content": [content],
            },
        )

    def _make_diff(
        self, files: FileStorage, arguments: dict[str, Any]
    ) -> Optional[Any]:
        """Show what changes in a file, if that is possible."""
        old_text = None
        try:
            file = files.get_path(arguments["filename"]).resolve()
            if file.exists():
                # The agent could read this in the transcript
                if not self._permissions.is_allowed(
                    "read_file", {"filename": str(file)}
                ):
                    return None
                if file.stat().st_size > MAX_SHOWN:
                    return None
                old_text = file.read_text(encoding="utf-8")
        except (KeyError, OSError, TypeError, ValueError):
            return None  # There is no such file, or it isn't text
        new_text = str(arguments.get("contents", ""))
        return FileEditToolCallContent(
            path=str(file), old_text=old_text, new_text=new_text
        )

    def _ask_permission(
        self, command: str, args: str, arguments: dict[str, Any]
    ) -> tuple[ApprovalScope, Optional[str]]:
        call = self._get_call(arguments)
        options = [
            PermissionOption(
                option_id=ApprovalScope.ONCE, name="Allow once", kind="allow_once"
            ),
            PermissionOption(
                option_id=ApprovalScope.DENY, name="Deny", kind="reject_once"
            ),
        ]
        if pattern := self._permissions.get_pattern(command, arguments):
            pattern = pattern.replace("{workspace}/", "").removesuffix("(**)")
            options[1:1] = [
                PermissionOption(
                    option_id=scope,
                    name=f"Always allow {pattern} in this {where}",
                    kind="allow_always",
                )
                for scope, where in (
                    (ApprovalScope.AGENT, "session"),
                    (ApprovalScope.WORKSPACE, "folder"),
                )
            ]
        self._question = asyncio.run_coroutine_threadsafe(
            self._client.request_permission(
                session_id=self.id,
                tool_call=ToolCallUpdate(tool_call_id=call.id, **call.details),
                options=options,
            ),
            self._client_loop,
        )
        if self._stopped:
            self._question.cancel()
        try:
            outcome = self._question.result().outcome
        except (concurrent.futures.CancelledError, ConnectionError):
            raise asyncio.CancelledError from None  # Stopped, or the client has gone
        finally:
            self._question = None
        if outcome.outcome == "cancelled":
            raise asyncio.CancelledError

        scopes = {scope.value: scope for scope in ApprovalScope}
        return scopes.get(outcome.option_id, ApprovalScope.DENY), None

    def _get_call(self, arguments: dict[str, Any]) -> _Call:
        """Find a call by its arguments, because the permission manager has no IDs"""
        for call in self._calls:
            if call.tool.arguments is arguments:
                return call
        raise LookupError("This is not one of the commands that the agent proposed")

    def _report_result(self, call: _Call, result: ActionResult) -> None:
        call.reported = True
        if call.tool.name == FINISH_COMMAND:
            return
        if result.status == "success":
            text = str(result.outputs)
        else:
            text = result.reason if result.status == "error" else result.feedback
        done = result.status == "success"
        update = ToolCallProgress(
            tool_call_id=call.id, status="completed" if done else "failed"
        )
        if not (done and call.shows_diff):  # A diff says more than "written"
            update.content = [ContentToolCallContent(content=_text(_shorten(text)))]
        self._tell(update)

    def _tell_plan(self, agent: Agent) -> None:
        """Show the plan of the strategy, or else the agent's own to-do list."""
        if plan := getattr(agent.prompt_strategy, "current_plan", None):
            items = [(step.thought, step.status) for step in plan.steps]
        else:
            todos = agent.todo.todo_read()["items"]
            items = [(todo["content"], todo["status"]) for todo in todos]
        entries = [
            PlanEntry(
                content=content,
                priority="medium",
                status="pending" if status == "failed" else status,
            )
            for content, status in items
        ]
        if entries != self._plan:
            self._plan = entries
            self._tell(AgentPlanUpdate(entries=entries))

    def _tell(self, update: Any) -> None:
        self._record(update)
        sending = asyncio.run_coroutine_threadsafe(
            self._client.session_update(self.id, update), self._client_loop
        )
        try:
            sending.result()  # Waiting for it keeps everything in order
        except ConnectionError:
            raise asyncio.CancelledError from None  # The client has gone

    def _record(self, update: Any) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        with (self._folder / TRANSCRIPT).open("a", encoding="utf-8") as f:
            f.write(update.model_dump_json(by_alias=True, exclude_none=True) + "\n")


class ACPServer:
    """Answers the requests of one client.

    This leaves out the optional parts of the protocol that AutoGPT doesn't support. The
    SDK then says so if a client uses them.
    """

    def __init__(self) -> None:
        self._client: Optional[Client] = None
        self._sessions: dict[str, Session] = {}
        self._models: list[ModelName] = []
        # The models that the settings ask for, and the available ones to use for them
        self._checked: dict[tuple[str, str], tuple[ModelName, ModelName]] = {}
        self._settings: dict[Path, WorkspaceSettings] = {}
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        """Keep a session from being opened twice, or before the old one is closed"""
        self._initialized = False
        self._disconnected = False

    def on_connect(self, conn: Client) -> None:
        self._client = conn

    def disconnect(self) -> None:
        """Take note that the client has gone, so nothing waits for it any more."""
        self._disconnected = True
        for session in self._sessions.values():
            session.stop()

    async def close(self) -> None:
        closing = [s.close(timeout=2) for s in self._sessions.values()]
        for error in await asyncio.gather(*closing, return_exceptions=True):
            if error:
                logger.error("Could not close a session", exc_info=error)

    async def initialize(
        self, protocol_version: int, **kwargs: Any
    ) -> InitializeResponse:
        self._initialized = True
        try:
            version = importlib.metadata.version("autogpt-classic")
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
        return InitializeResponse(
            protocol_version=acp.PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                prompt_capabilities=PromptCapabilities(embedded_context=True),
                session_capabilities=SessionCapabilities(
                    list=SessionListCapabilities(),
                    resume=SessionResumeCapabilities(),
                    close=SessionCloseCapabilities(),
                ),
            ),
            agent_info=Implementation(
                name="autogpt-classic", title="AutoGPT Classic", version=version
            ),
        )

    async def new_session(
        self, cwd: str, mcp_servers: Optional[list[Any]] = None, **kwargs: Any
    ) -> NewSessionResponse:
        session = await self._open(
            AgentManager.generate_id(AIProfile().ai_name), cwd, mcp_servers
        )
        return NewSessionResponse(session_id=session.id, config_options=session.options)

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: Optional[list[Any]] = None,
        **kwargs: Any,
    ) -> LoadSessionResponse:
        session = await self._reopen(session_id, cwd, mcp_servers)
        if not session.is_new:
            await session.replay()
        return LoadSessionResponse(config_options=session.options)

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        mcp_servers: Optional[list[Any]] = None,
        **kwargs: Any,
    ) -> ResumeSessionResponse:
        session = await self._reopen(session_id, cwd, mcp_servers)
        return ResumeSessionResponse(config_options=session.options)

    async def list_sessions(
        self, cwd: Optional[str] = None, cursor: Optional[str] = None, **kwargs: Any
    ) -> ListSessionsResponse:
        self._check_initialized()
        if cursor:
            raise acp.RequestError.invalid_params({"cursor": "There is only one page"})
        if cwd and not Path(cwd).is_absolute():
            raise acp.RequestError.invalid_params({"cwd": "This has to be absolute"})
        folders = (
            [Path(cwd)]
            if cwd
            else [Path(f.read_text("utf-8")) for f in DATA.glob(f"*/{WORKSPACE_FILE}")]
        )
        sessions = [
            session
            for folder in folders
            if folder.is_dir()
            for session in _find_sessions(folder)
        ]
        sessions.sort(key=lambda info: info.updated_at or "", reverse=True)
        return ListSessionsResponse(sessions=sessions)

    async def close_session(
        self, session_id: str, **kwargs: Any
    ) -> CloseSessionResponse:
        self._check_initialized()
        async with self._locks[session_id]:
            await self._close(session_id)
        return CloseSessionResponse()

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> SetSessionConfigOptionResponse:
        session = self._get_session(session_id)
        try:
            await session.choose(config_id, value)
        except ValueError as e:
            raise acp.RequestError.invalid_params({"details": str(e)}) from e
        return SetSessionConfigOptionResponse(config_options=session.options)

    async def prompt(
        self, session_id: str, prompt: list[Any], **kwargs: Any
    ) -> PromptResponse:
        session = self._get_session(session_id)
        if session.turn and not session.turn.done():
            raise acp.RequestError.invalid_request(
                {"details": "AutoGPT is still working on the last message"}
            )
        if not (message := _read_message(prompt)):
            raise acp.RequestError.invalid_params({"prompt": "There is no text in it"})

        turn = session.start_turn(message)
        try:
            try:
                got_through = await asyncio.shield(turn)
            except asyncio.CancelledError:  # The client has cancelled the request
                session.stop()
                if self._disconnected:
                    raise
                got_through = await asyncio.shield(turn)
        except Exception as e:
            logger.exception("AutoGPT could not go on")
            # After several attempts, only the last error says what the problem is
            cause = e.last_attempt.exception() if isinstance(e, RetryError) else e
            reason = str(cause) or type(cause).__name__
            raise acp.RequestError(-32603, f"AutoGPT could not go on: {reason}") from e
        return PromptResponse(stop_reason="end_turn" if got_through else "cancelled")

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        if session := self._sessions.get(session_id):
            session.stop()

    def _get_session(self, session_id: str) -> Session:
        self._check_initialized()
        if not (session := self._sessions.get(session_id)):
            raise _unknown_session(session_id)
        return session

    def _check_initialized(self) -> None:
        if not self._initialized:
            raise acp.RequestError.invalid_request({"details": "Call initialize first"})

    async def _open(
        self, session_id: str, cwd: str, mcp_servers: Optional[list[Any]]
    ) -> Session:
        self._check_initialized()
        assert self._client
        workspace = Path(cwd)
        if not workspace.is_absolute() or not workspace.is_dir():
            raise acp.RequestError.invalid_params({"cwd": "This has to be a folder"})
        if mcp_servers:
            names = ", ".join(server.name for server in mcp_servers)
            logger.warning(f"AutoGPT can't use MCP servers, so it ignores {names}.")

        # The agent compares this with other paths, in which links are resolved
        workspace = workspace.resolve()
        # Nobody else on this computer needs to read the conversations
        DATA.mkdir(mode=0o700, parents=True, exist_ok=True)
        with contextlib.suppress(OSError):  # Not every file system can change this
            DATA.chmod(0o700)
        get_data_dir(workspace).mkdir(exist_ok=True)
        (get_data_dir(workspace) / WORKSPACE_FILE).write_text(str(workspace), "utf-8")
        try:
            # It would also look for settings in the workspace
            config = ConfigBuilder.build_config_from_env(workspace=DATA.parent)
        except ValidationError as e:
            wrong = {str(error["loc"][0]): error["input"] for error in e.errors()}
            details = ", ".join(f"{name.upper()}={wrong[name]}" for name in wrong)
            raise acp.RequestError(
                -32603, f"AutoGPT can't use these settings: {details}"
            ) from e
        config.workspace = workspace
        config.state_dir = get_data_dir(workspace) / "agents"
        config.noninteractive_mode = False  # The client can always ask the user
        if config.file_storage_backend != FileStorageBackendName.LOCAL:
            logger.warning("AutoGPT works in the client's folder, not in a bucket.")
        await self._check_models(config)
        settings = self._get_settings(workspace)
        session = Session(session_id, config, self._models, settings, self._client)
        self._sessions[session_id] = session
        return session

    async def _check_models(self, config: AppConfig) -> None:
        """Make sure that there are API keys, and only use models that are available."""
        wanted = (config.smart_llm, config.fast_llm)
        if wanted not in self._checked:
            try:
                await assert_config_has_required_llm_api_keys(config)
            except ValueError as e:
                raise acp.RequestError(
                    -32000,
                    f"{e}. Set the API key in ~/.autogpt/.env, or in the settings with "
                    "which AutoGPT is started.",
                ) from e
            await apply_overrides_to_config(config)
            self._checked[wanted] = (config.smart_llm, config.fast_llm)
        config.smart_llm, config.fast_llm = self._checked[wanted]
        if not self._models:
            models = await MultiProvider().get_available_chat_models()
            # The newest ones are at the end
            self._models = [m.name for m in reversed(models) if m.has_function_call_api]

    def _get_settings(self, workspace: Path) -> WorkspaceSettings:
        """Get the settings for a folder.

        All sessions there share them, so what the user allows in one goes for all.
        """
        folder = get_data_dir(workspace)
        if settings := self._settings.get(workspace):
            settings.reload(folder)
        else:
            settings = WorkspaceSettings.load_or_create(folder)
            self._settings[workspace] = settings
        return settings

    async def _reopen(
        self, session_id: str, cwd: str, mcp_servers: Optional[list[Any]]
    ) -> Session:
        self._check_initialized()
        async with self._locks[session_id]:
            session = self._sessions.get(session_id)
            if session and session.is_new:
                return session  # There is nothing to load yet
            known = {info.session_id for info in _find_sessions(Path(cwd))}
            if session_id not in known:
                raise _unknown_session(session_id)
            await self._close(session_id)
            session = await self._open(session_id, cwd, mcp_servers)
            try:
                await session.restore()
            except Exception:
                # The next message would start anew, and overwrite what is there
                await self._close(session_id)
                raise
            return session

    async def _close(self, session_id: str) -> None:
        if session := self._sessions.pop(session_id, None):
            await session.close()


def _unknown_session(session_id: str) -> acp.RequestError:
    return acp.RequestError(-32002, "Resource not found", {"sessionId": session_id})


class _Output(asyncio.WriteTransport):
    def __init__(self, file: BinaryIO):
        super().__init__()
        self._file = file

    def write(self, data: Any) -> None:
        self._file.write(data)
        self._file.flush()

    def is_closing(self) -> bool:
        return self._file.closed

    def close(self) -> None:
        self._file.close()


def open_streams(
    source: BinaryIO, target: BinaryIO, on_end: Callable[[], None] = lambda: None
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Use two files for a connection. This works for all kinds of files and systems."""
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=MAX_MESSAGE_SIZE)

    def read() -> None:
        with contextlib.suppress(RuntimeError):  # The loop may have ended before
            for line in iter(source.readline, b""):
                loop.call_soon_threadsafe(reader.feed_data, line)
            loop.call_soon_threadsafe(on_end)
            loop.call_soon_threadsafe(reader.feed_eof)

    threading.Thread(target=read, daemon=True).start()
    protocol = asyncio.StreamReaderProtocol(asyncio.StreamReader())
    return reader, asyncio.StreamWriter(_Output(target), protocol, None, loop)


def claim_stdio() -> tuple[BinaryIO, BinaryIO]:
    """Keep stdin and stdout for the connection.

    Whatever else prints something then does so to stderr. That includes programs that a
    command starts.
    """
    source, target = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)
    os.dup2(2, 1)
    return source, target


async def serve_acp(source: BinaryIO, target: BinaryIO) -> None:
    """Work for a client until it closes the connection."""
    server = ACPServer()
    reader, writer = open_streams(source, target, on_end=server.disconnect)
    try:
        await acp.run_agent(cast(acp.Agent, server), writer, reader)
    finally:
        await server.close()

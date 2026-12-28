from __future__ import annotations

import asyncio
import inspect
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Optional

import sentry_sdk
from pydantic import Field

from forge.agent.base import BaseAgent, BaseAgentConfiguration, BaseAgentSettings
from forge.agent.execution_context import ExecutionContext
from forge.agent.protocols import (
    AfterExecute,
    AfterParse,
    CommandProvider,
    DirectiveProvider,
    MessageProvider,
)
from forge.command.command import Command
from forge.components.action_history import (
    ActionHistoryComponent,
    EpisodicActionHistory,
)
from forge.components.action_history.action_history import ActionHistoryConfiguration
from forge.components.archive_handler import ArchiveHandlerComponent
from forge.components.clipboard import ClipboardComponent
from forge.components.code_executor.code_executor import (
    CodeExecutorComponent,
    CodeExecutorConfiguration,
)
from forge.components.context.context import AgentContext, ContextComponent
from forge.components.data_processor import DataProcessorComponent
from forge.components.file_manager import FileManagerComponent
from forge.components.git_operations import GitOperationsComponent
from forge.components.http_client import HTTPClientComponent
from forge.components.image_gen import ImageGeneratorComponent
from forge.components.math_utils import MathUtilsComponent
from forge.components.platform_blocks import PlatformBlocksComponent
from forge.components.skills import SkillComponent, SkillConfiguration
from forge.components.system import SystemComponent
from forge.components.text_utils import TextUtilsComponent
from forge.components.todo import TodoComponent
from forge.components.user_interaction import UserInteractionComponent
from forge.components.watchdog import WatchdogComponent
from forge.components.web import WebPlaywrightComponent, WebSearchComponent
from forge.components.web.playwright_browser import WebPlaywrightConfiguration
from forge.file_storage import FileStorage, FileStorageBackendName, get_storage
from forge.llm.prompting.schema import ChatPrompt
from forge.llm.prompting.utils import dump_prompt
from forge.llm.providers import (
    AssistantFunctionCall,
    ChatMessage,
    ChatModelResponse,
    MultiProvider,
)
from forge.llm.providers.utils import function_specs_from_commands
from forge.models.action import (
    ActionErrorResult,
    ActionInterruptedByHuman,
    ActionProposal,
    ActionResult,
    ActionSuccessResult,
    combine_results,
)
from forge.models.config import Configurable
from forge.permissions import CommandPermissionManager
from forge.utils.const import FINISH_COMMAND
from forge.utils.exceptions import (
    AgentException,
    AgentFinished,
    AgentTerminated,
    CommandExecutionError,
    UnknownCommandError,
)

from .prompt_strategies.lats import LATSActionProposal, LATSPromptStrategy
from .prompt_strategies.multi_agent_debate import (
    DebateActionProposal,
    MultiAgentDebateStrategy,
)
from .prompt_strategies.one_shot import (
    OneShotAgentActionProposal,
    OneShotAgentPromptStrategy,
)
from .prompt_strategies.plan_execute import (
    PlanExecuteActionProposal,
    PlanExecutePromptStrategy,
)
from .prompt_strategies.reflexion import (
    ReflexionActionProposal,
    ReflexionPromptStrategy,
)
from .prompt_strategies.rewoo import (
    ReWOOActionProposal,
    ReWOOPhase,
    ReWOOPromptStrategy,
    UseCachedActionException,
)
from .prompt_strategies.tree_of_thoughts import (
    ToTActionProposal,
    TreeOfThoughtsPromptStrategy,
)

# Union of all action proposal types from different prompt strategies
AnyActionProposal = (
    OneShotAgentActionProposal
    | PlanExecuteActionProposal
    | ReWOOActionProposal
    | ReflexionActionProposal
    | ToTActionProposal
    | LATSActionProposal
    | DebateActionProposal
)

AnyPromptStrategy = (
    OneShotAgentPromptStrategy
    | PlanExecutePromptStrategy
    | ReWOOPromptStrategy
    | ReflexionPromptStrategy
    | TreeOfThoughtsPromptStrategy
    | LATSPromptStrategy
    | MultiAgentDebateStrategy
)

if TYPE_CHECKING:
    from autogpt.app.config import AppConfig

logger = logging.getLogger(__name__)


class AgentConfiguration(BaseAgentConfiguration):
    prompt_strategy: Optional[str] = None
    reasoning_effort: Optional[str] = None
    """What the user chose for this agent, if it is not what the app config says"""


class AgentSettings(BaseAgentSettings):
    config: AgentConfiguration = Field(  # type: ignore
        default_factory=AgentConfiguration
    )

    history: EpisodicActionHistory[AnyActionProposal] = Field(
        default_factory=EpisodicActionHistory[AnyActionProposal]
    )
    """(STATE) The action history of the agent."""

    context: AgentContext = Field(default_factory=AgentContext)


def _ignore(*_: Any) -> None:
    pass


class Agent(BaseAgent[AnyActionProposal], Configurable[AgentSettings]):
    default_settings: ClassVar[AgentSettings] = AgentSettings(
        name="Agent",
        description=__doc__ if __doc__ else "",
    )

    def __init__(
        self,
        settings: AgentSettings,
        llm_provider: MultiProvider,
        file_storage: FileStorage,
        app_config: AppConfig,
        permission_manager: Optional[CommandPermissionManager] = None,
        execution_context: Optional[ExecutionContext] = None,
    ):
        super().__init__(settings, permission_manager=permission_manager)

        self.llm_provider = llm_provider
        self.app_config = app_config
        self.on_command_start: Callable[[AssistantFunctionCall], None] = _ignore
        """Hears about each command of a reply. CancelledError keeps it from starting"""
        self.on_command_end: Callable[
            [AssistantFunctionCall, ActionSuccessResult | ActionErrorResult], None
        ] = _ignore
        """Hears about each result, even if the user stops the agent after that. This
        includes commands that were denied, which never start. `finish` has none."""

        # Create or use provided execution context
        if execution_context:
            self.execution_context = execution_context
        else:
            # Root agent - create new context
            self.execution_context = self._create_root_execution_context(
                llm_provider, file_storage, app_config
            )

        self.use_prompt_strategy(self._create_prompt_strategy(app_config))

        self.commands: list[Command] = []

        # Components
        self.system = SystemComponent()
        self.history = (
            ActionHistoryComponent(
                settings.history,
                lambda x: self.llm_provider.count_tokens(x, self.llm.name),
                llm_provider,
                ActionHistoryConfiguration(
                    llm_name=app_config.fast_llm, max_tokens=self.send_token_limit
                ),
            )
            .run_after(WatchdogComponent)
            .run_after(SystemComponent)
        )
        if not app_config.noninteractive_mode:
            self.user_interaction = UserInteractionComponent()
        # CLI mode: file storage rooted at workspace (not .autogpt)
        # Agents work directly in cwd; in server mode, they're sandboxed
        cli_mode = file_storage.root == app_config.workspace
        state_storage = None
        if app_config.state_dir:
            state_storage = get_storage(
                FileStorageBackendName.LOCAL, app_config.state_dir / settings.agent_id
            )
        self.file_manager = FileManagerComponent(
            file_storage,
            settings,
            workspace_root=app_config.workspace if cli_mode else None,
            state_storage=state_storage,
        )
        self.code_executor = CodeExecutorComponent(
            self.file_manager.workspace,
            CodeExecutorConfiguration(
                docker_container_name=f"{settings.agent_id}_sandbox"
            ),
        )
        self.git_ops = GitOperationsComponent(
            self.file_manager.workspace, search_parents=cli_mode
        )
        self.image_gen = ImageGeneratorComponent(self.file_manager.workspace)
        self.web_search = WebSearchComponent()
        self.web_browser = WebPlaywrightComponent(
            llm_provider,
            self.file_manager.workspace,
            WebPlaywrightConfiguration(llm_name=app_config.fast_llm),
        )
        self.context = ContextComponent(self.file_manager.workspace, settings.context)
        self.todo = TodoComponent(
            llm_provider=llm_provider,
            smart_llm=str(app_config.smart_llm),
        )
        self.archive_handler = ArchiveHandlerComponent(self.file_manager.workspace)
        self.clipboard = ClipboardComponent()
        self.data_processor = DataProcessorComponent()
        self.http_client = HTTPClientComponent()
        self.math_utils = MathUtilsComponent()
        self.text_utils = TextUtilsComponent()
        self.watchdog = WatchdogComponent(settings.config, settings.history).run_after(
            ContextComponent
        )
        # Platform blocks (enabled only if PLATFORM_API_KEY is set)
        self.platform_blocks = PlatformBlocksComponent()

        # Skills (SKILL.md support)
        self.skills = SkillComponent(
            SkillConfiguration(
                skill_directories=[
                    app_config.workspace / ".autogpt/skills",
                    Path.home() / ".autogpt/skills",
                ]
            )
        )

        self.event_history = settings.history

    def use_prompt_strategy(self, strategy: AnyPromptStrategy) -> None:
        """Use this strategy, and inject the execution context into it."""
        self.prompt_strategy = strategy
        # Multi-step strategies have set_execution_context; one_shot doesn't
        set_ctx = getattr(strategy, "set_execution_context", None)
        if set_ctx is not None:
            set_ctx(self.execution_context)

    def apply_config(self) -> None:
        """Use the model and the prompt strategy that the app config has now."""
        self.config.smart_llm = self.app_config.smart_llm
        self.history.config.max_tokens = self.send_token_limit
        strategy = self._create_prompt_strategy(self.app_config)
        if type(strategy) is type(self.prompt_strategy):
            # Keep its plan. Only this depends on the model.
            self.prompt_strategy.config.use_prefill = strategy.config.use_prefill
        else:
            self.use_prompt_strategy(strategy)

    def _create_root_execution_context(
        self,
        llm_provider: MultiProvider,
        file_storage: FileStorage,
        app_config: AppConfig,
    ) -> ExecutionContext:
        """Create execution context for a root (top-level) agent.

        Root agents create their own execution context with:
        - Full access to shared resources
        - Default resource budget
        - An agent factory for spawning sub-agents

        Args:
            llm_provider: The LLM provider instance.
            file_storage: The file storage instance.
            app_config: The application configuration.

        Returns:
            A new ExecutionContext for this root agent.
        """
        from autogpt.agent_factory.default_factory import DefaultAgentFactory

        factory = DefaultAgentFactory(app_config)

        return ExecutionContext(
            llm_provider=llm_provider,
            file_storage=file_storage,
            agent_factory=factory,
            parent_agent_id=None,  # Root agent has no parent
            depth=0,
            _app_config=app_config,
        )

    async def propose_action(self) -> AnyActionProposal:
        """Proposes the next action to execute, based on the task and current state.

        Returns:
            The command name and arguments, if any, and the agent's thoughts.
        """
        self.reset_trace()

        # Get directives
        resources = await self.run_pipeline(DirectiveProvider.get_resources)
        constraints = await self.run_pipeline(DirectiveProvider.get_constraints)
        best_practices = await self.run_pipeline(DirectiveProvider.get_best_practices)

        directives = self.state.directives.model_copy(deep=True)
        directives.resources += resources
        directives.constraints += constraints
        directives.best_practices += best_practices

        # Get commands
        self.commands = await self.run_pipeline(CommandProvider.get_commands)
        self._remove_disabled_commands()

        # ReWOO EXECUTING phase uses cached actions, so it doesn't need messages. Don't
        # compress the history for it, and leave user feedback for the next prompt.
        # (`is`, because phases of other strategies with the same name are equal to it)
        messages: list[ChatMessage] = []
        user_feedback = [*self.event_history.pending_user_feedback]
        current_phase = getattr(self.prompt_strategy, "current_phase", None)
        if current_phase is not ReWOOPhase.EXECUTING:
            if hasattr(self, "history"):
                await self.history.prepare_messages()  # lazy compression
            messages = await self.run_pipeline(MessageProvider.get_messages)

        include_os_info = (
            self.code_executor.config.execute_local_commands
            if hasattr(self, "code_executor")
            else False
        )

        self.prompt_strategy.config.asks_for_thoughts = (
            not self.llm.keeps_reasoning_private
        )

        output: Optional[AnyActionProposal] = None
        # Replies can be for the strategy, like a plan, and not have an action yet
        while output is None:
            # Try to build prompt - some strategies (like ReWOO in EXECUTING phase)
            # may raise UseCachedActionException to skip LLM calls
            try:
                prompt: ChatPrompt = self.prompt_strategy.build_prompt(
                    messages=messages,
                    task=self.state.task,
                    ai_profile=self.state.ai_profile,
                    ai_directives=directives,
                    commands=function_specs_from_commands(self.commands),
                    include_os_info=include_os_info,
                )
            except UseCachedActionException as e:
                # ReWOO EXECUTING phase - use pre-planned action, skip LLM call
                logger.debug("Using cached action from ReWOO plan (no LLM call)")
                output = e.action_proposal
                # Register the action with history (same as complete_and_parse does)
                # This is required so execute() can later register the result
                await self.run_pipeline(AfterParse.after_parse, output)
            else:
                logger.debug(f"Executing prompt:\n{dump_prompt(prompt)}")
                try:
                    output = await self.complete_and_parse(prompt)
                except BaseException:  # also if this is cancelled
                    # The model gets it again in the next prompt
                    self.event_history.pending_user_feedback = user_feedback
                    raise

        self.config.cycle_count += 1
        return output

    async def complete_and_parse(
        self, prompt: ChatPrompt, exception: Optional[Exception] = None
    ) -> Optional[AnyActionProposal]:
        if exception:
            prompt.messages.append(ChatMessage.user(f"Error: {exception}"))

        # Build thinking/reasoning kwargs from app config
        thinking_kwargs: dict[str, Any] = {}
        if hasattr(self, "app_config") and self.app_config:
            if (
                self.app_config.thinking_budget_tokens
                and self.llm.supports_extended_thinking
            ):
                thinking_kwargs["thinking_budget_tokens"] = (
                    self.app_config.thinking_budget_tokens
                )
            if self.app_config.reasoning_effort:
                thinking_kwargs["reasoning_effort"] = self.app_config.reasoning_effort

        response: ChatModelResponse[Optional[AnyActionProposal]] = (
            await self.llm_provider.create_chat_completion(
                prompt.messages,
                model_name=self.llm.name,
                completion_parser=self.prompt_strategy.parse_response_content,
                functions=prompt.functions,
                prefill_response=prompt.prefill_response,
                **thinking_kwargs,
            )
        )
        result = response.parsed_result

        if result is not None:
            await self.run_pipeline(AfterParse.after_parse, result)

        return result

    async def execute(
        self,
        proposal: ActionProposal,
        user_feedback: str = "",
    ) -> ActionResult:
        # Get all tools to execute (supports parallel execution)
        tools = proposal.get_tools()

        # Get commands
        self.commands = await self.run_pipeline(CommandProvider.get_commands)
        self._remove_disabled_commands()

        # Check permissions for all tools before execution
        denials: dict[int, str] = {}
        feedback_to_append: list[str] = []
        if self.permission_manager:
            for i, tool in enumerate(tools):
                perm_result = self.permission_manager.check_command(
                    tool.name, tool.arguments
                )
                if perm_result.allowed:
                    # Permission granted - save feedback if any
                    if perm_result.feedback:
                        feedback_to_append.append(perm_result.feedback)
                elif perm_result.feedback:
                    # The user wants the agent to do something else instead
                    feedback = "\n".join([*feedback_to_append, perm_result.feedback])
                    return await self.do_not_execute(proposal, feedback)
                else:
                    # Permission denied - tell the agent, so it tries a different
                    # approach instead of looping
                    allowed = ", ".join(self.permission_manager.get_allowed_commands())
                    denials[i] = (
                        f"Permission denied for command '{tool.name}'. "
                        "Try a different approach. These commands are on the allow "
                        f"list: {allowed or 'none'}."
                    )
                    self.on_command_end(tool, ActionErrorResult(reason=denials[i]))
            if len(denials) == len(tools):
                reasons = "\n".join(dict.fromkeys(denials.values()))
                return await self.do_not_execute(proposal, reasons)

        result, finished = await self._execute_tools(tools, denials)

        await self.register_result(proposal, result)

        # If user provided feedback along with approval, append it to history
        # so the agent sees it in the next iteration
        for feedback in feedback_to_append:
            self.event_history.append_user_feedback(feedback)

        logger.debug("\n".join(self.trace))

        if finished:
            raise finished
        return result

    async def do_not_execute(
        self, denied_proposal: ActionProposal, user_feedback: str
    ) -> ActionResult:
        result = ActionInterruptedByHuman(feedback=user_feedback)

        await self.register_result(denied_proposal, result)

        # Store feedback so it also appears as a prominent user message
        # in the next prompt (in addition to the tool result)
        if user_feedback:
            self.event_history.append_user_feedback(user_feedback)

        logger.debug("\n".join(self.trace))

        return result

    async def register_result(
        self, proposal: ActionProposal, result: ActionResult
    ) -> None:
        """Take note of what came of a proposal. `execute` does this by itself."""
        # Strategies need to know, so that they can adjust their plan
        record_execution = getattr(self.prompt_strategy, "record_execution", None)
        if record_execution is not None:
            record_execution(proposal, result)

        await self.run_pipeline(AfterExecute.after_execute, result)

    def start_next_task(self, task: str) -> None:
        """Take on another task of the user, after finishing the last one.

        The history keeps what the user has asked for and when. Otherwise it would look
        like the agent had done all of it without being asked.
        """
        history = self.event_history
        if not history[-1].result:  # finish was the only command
            history.register_result(
                ActionSuccessResult(outputs="The user has read it.")
            )
        history.first_task = history.first_task or self.state.task
        history.append_user_message(task)

        self.state.task = task
        # A plan for the last task would be misleading. one_shot has no plan.
        if reset_strategy := getattr(self.prompt_strategy, "reset", None):
            reset_strategy()

    async def _execute_tool(self, tool_call: AssistantFunctionCall) -> Any:
        """Execute the command and return the result

        Args:
            tool_call (AssistantFunctionCall): The tool call to execute

        Returns:
            str: The execution result
        """
        # Execute a native command with the same name or alias, if it exists
        command = self._get_command(tool_call.name)
        try:
            result = command(**tool_call.arguments)
            if inspect.isawaitable(result):
                return await result
            return result
        except AgentException:
            raise
        except Exception as e:
            raise CommandExecutionError(str(e))

    async def _execute_tools(
        self, tools: list[AssistantFunctionCall], denials: dict[int, str]
    ) -> tuple[ActionResult, Optional[AgentFinished]]:
        """Execute the tools that were called at once, and combine their results.

        Args:
            tools: The tools to execute
            denials: Why some of them must not be executed, by their index

        Returns:
            The result, and AgentFinished if one of several tools has ended the run

        Raises:
            AgentFinished: If the only tool has ended the run
        """

        async def execute_single(
            i: int, tool: AssistantFunctionCall
        ) -> ActionSuccessResult | ActionErrorResult | AgentFinished:
            if i in denials:
                return ActionErrorResult(reason=denials[i])
            self.on_command_start(tool)
            result: ActionSuccessResult | ActionErrorResult
            try:
                result = ActionSuccessResult(outputs=await self._execute_tool(tool))
            except AgentFinished as e:
                return e
            except AgentTerminated:
                raise
            except AgentException as e:
                logger.warning(f"{tool} raised an error: {e}")
                sentry_sdk.capture_exception(e)
                result = ActionErrorResult.from_exception(e)
            self.on_command_end(tool, result)
            return result

        if len(tools) > 1:
            logger.info(f"Executing {len(tools)} tools in parallel")
        outcomes = await asyncio.gather(
            *(execute_single(i, tool) for i, tool in enumerate(tools))
        )

        finished = next((o for o in outcomes if isinstance(o, AgentFinished)), None)
        if finished and len(tools) == 1:
            raise finished

        # The agent can't have known that a tool would fail when it decided to finish
        failed = any(isinstance(outcome, ActionErrorResult) for outcome in outcomes)
        results: list[ActionSuccessResult | ActionErrorResult] = []
        for outcome in outcomes:
            if not isinstance(outcome, AgentFinished):
                results.append(outcome)
            elif failed:
                reason = "Not finished, because another command failed"
                results.append(ActionErrorResult(reason=reason))
            else:
                results.append(ActionSuccessResult(outputs=outcome.message))

        return self.combine_for_prompt(tools, results), None if failed else finished

    def combine_for_prompt(
        self,
        tools: list[AssistantFunctionCall],
        results: list[ActionSuccessResult | ActionErrorResult],
    ) -> ActionSuccessResult | ActionErrorResult:
        """Combine what came of tools that were called at once.

        This leaves out the longest outputs if there is too much for the prompt.
        """
        results = results.copy()
        limit = self.send_token_limit // 3
        texts = [
            # The reason to finish is not for the prompt, but for the user
            "" if tool.name == FINISH_COMMAND else str(result)
            for tool, result in zip(tools, results, strict=True)
        ]
        # Each token has at least one byte. So this mostly doesn't need the tokenizer,
        # which first has to be downloaded.
        sizes = [len(text.encode(errors="surrogatepass")) for text in texts]
        if sum(sizes) > limit:
            count_tokens = self.llm_provider.count_tokens
            try:
                sizes = [count_tokens(text, self.llm.name) for text in texts]
            except Exception as e:
                # The agent has to know what it has done, so this leaves out more
                logger.warning(f"Could not count the tokens of the results: {e}")
        while sum(sizes) > limit:
            longest = sizes.index(max(sizes))
            sizes[longest] = 0
            results[longest] = ActionErrorResult(
                reason="Command returned too much output. "
                "Do not execute this command again with the same arguments."
            )
        return combine_results(tools, results)

    def _get_command(self, command_name: str) -> Command:
        for command in reversed(self.commands):
            if command_name in command.names:
                return command

        raise UnknownCommandError(
            f"Cannot execute command '{command_name}': unknown command."
        )

    def _remove_disabled_commands(self) -> None:
        self.commands = [
            command
            for command in self.commands
            if not any(
                name in self.app_config.disabled_commands for name in command.names
            )
        ]

    def find_obscured_commands(self) -> list[Command]:
        seen_names = set()
        obscured_commands = []
        for command in reversed(self.commands):
            # If all of the command's names have been seen, it's obscured
            if seen_names.issuperset(command.names):
                obscured_commands.append(command)
            else:
                seen_names.update(command.names)
        return list(reversed(obscured_commands))

    def _create_prompt_strategy(self, app_config: AppConfig) -> AnyPromptStrategy:
        """Create the appropriate prompt strategy based on configuration.

        Args:
            app_config: The application configuration containing the
                prompt_strategy setting.

        Returns:
            An instance of the selected prompt strategy.
        """
        strategy_name = app_config.prompt_strategy
        use_prefill = self.llm.provider_name != "anthropic"

        if strategy_name == "rewoo":
            config = ReWOOPromptStrategy.default_configuration.model_copy(deep=True)
            config.use_prefill = use_prefill
            return ReWOOPromptStrategy(config, logger)

        elif strategy_name == "plan_execute":
            pe_config = PlanExecutePromptStrategy.default_configuration.model_copy(
                deep=True
            )
            pe_config.use_prefill = use_prefill
            return PlanExecutePromptStrategy(pe_config, logger)

        elif strategy_name == "reflexion":
            ref_config = ReflexionPromptStrategy.default_configuration.model_copy(
                deep=True
            )
            ref_config.use_prefill = use_prefill
            return ReflexionPromptStrategy(ref_config, logger)

        elif strategy_name == "tree_of_thoughts":
            tot_config = TreeOfThoughtsPromptStrategy.default_configuration.model_copy(
                deep=True
            )
            tot_config.use_prefill = use_prefill
            return TreeOfThoughtsPromptStrategy(tot_config, logger)

        elif strategy_name == "lats":
            lats_config = LATSPromptStrategy.default_configuration.model_copy(deep=True)
            lats_config.use_prefill = use_prefill
            return LATSPromptStrategy(lats_config, logger)

        elif strategy_name == "multi_agent_debate":
            debate_config = MultiAgentDebateStrategy.default_configuration.model_copy(
                deep=True
            )
            debate_config.use_prefill = use_prefill
            return MultiAgentDebateStrategy(debate_config, logger)

        else:  # Default to one_shot
            os_config = OneShotAgentPromptStrategy.default_configuration.model_copy(
                deep=True
            )
            os_config.use_prefill = use_prefill
            return OneShotAgentPromptStrategy(os_config, logger)

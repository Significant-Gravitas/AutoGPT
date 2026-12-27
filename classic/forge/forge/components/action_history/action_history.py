from __future__ import annotations

import logging
from typing import Callable, Iterator, Optional

from pydantic import BaseModel

from forge.agent.components import ConfigurableComponent
from forge.agent.protocols import AfterExecute, AfterParse, MessageProvider
from forge.llm.prompting.utils import indent
from forge.llm.providers import ChatMessage, MultiProvider
from forge.llm.providers.multi import ModelName
from forge.llm.providers.openai import OpenAIModelName
from forge.llm.providers.schema import AssistantFunctionCall, ToolResultMessage
from forge.models.action import ActionErrorResult

from .model import ActionResult, AnyProposal, Episode, EpisodicActionHistory

logger = logging.getLogger(__name__)


class ActionHistoryConfiguration(BaseModel):
    llm_name: ModelName = OpenAIModelName.GPT6_LUNA
    """Name of the llm model used to compress the history"""
    max_tokens: int = 1024
    """Maximum number of tokens to use up with generated history messages"""
    spacy_language_model: str = "en_core_web_sm"
    """Language model used for summary chunking using spacy"""
    full_message_count: int = 4
    """Number of latest non-summarized messages to include in the history"""
    enable_compression: bool = True
    """Enable LLM-based compression of action history. Disable for ReWOO/benchmarks."""


class ActionHistoryComponent(
    MessageProvider,
    AfterParse[AnyProposal],
    AfterExecute,
    ConfigurableComponent[ActionHistoryConfiguration],
):
    """Keeps track of the event history and provides a summary of the steps."""

    config_class = ActionHistoryConfiguration

    def __init__(
        self,
        event_history: EpisodicActionHistory[AnyProposal],
        count_tokens: Callable[[str], int],
        llm_provider: MultiProvider,
        config: Optional[ActionHistoryConfiguration] = None,
    ) -> None:
        ConfigurableComponent.__init__(self, config)
        self.event_history = event_history
        self.count_tokens = count_tokens
        self.llm_provider = llm_provider

    def get_messages(self) -> Iterator[ChatMessage]:
        messages: list[ChatMessage] = []
        step_summaries: list[str] = []
        tokens: int = 0
        n_episodes = len(self.event_history.episodes)

        # Include a summary for all except a few latest steps
        for i, episode in enumerate(reversed(self.event_history.episodes)):
            # Use full format for a few steps, summary or format for older steps
            if i < self.config.full_message_count:
                messages.insert(0, episode.action.raw_message)
                tokens += self.count_tokens(str(messages[0]))  # HACK
                if episode.result:
                    # Create result messages for ALL tool calls
                    # (required by Anthropic API)
                    result_messages = self._make_result_messages(
                        episode, episode.result
                    )
                    # Insert in reverse order so they appear in correct order
                    if episode.user_message:
                        result_messages.append(ChatMessage.user(episode.user_message))
                    for j, result_message in enumerate(result_messages):
                        messages.insert(1 + j, result_message)
                        tokens += self.count_tokens(str(result_message))  # HACK
                continue
            elif episode.summary is None:
                step_content = indent(episode.format(), 2).strip()
            else:
                step_content = episode.summary

            step = f"* Step {n_episodes - i}: {step_content}"
            if episode.user_message:
                step += f"\n\n* The user then said: {episode.user_message}"

            if self.config.max_tokens and self.count_tokens:
                step_tokens = self.count_tokens(step)
                if tokens + step_tokens > self.config.max_tokens:
                    break
                tokens += step_tokens

            step_summaries.insert(0, step)

        if first_task := self.event_history.first_task:
            yield ChatMessage.user(f"## The first task\n{first_task}")

        if step_summaries:
            step_summaries_fmt = "\n\n".join(step_summaries)
            yield ChatMessage.user(
                f"## Progress on your Task so far\n"
                "Here is a summary of the steps that you have executed so far, "
                "use this as your consideration for determining the next action!\n"
                f"{step_summaries_fmt}"
            )

        yield from messages

        # Include any pending user feedback as a prominent user message.
        # This ensures the agent pays attention to what the user said,
        # whether they approved a command with feedback or denied it.
        pending_feedback = self.event_history.pop_pending_feedback()
        if pending_feedback:
            feedback_text = "\n".join(f"- {feedback}" for feedback in pending_feedback)
            yield ChatMessage.user(
                f"[USER FEEDBACK] The user provided the following feedback. "
                f"Read it carefully and adjust your approach accordingly:\n"
                f"{feedback_text}"
            )

    def after_parse(self, result: AnyProposal) -> None:
        self.event_history.register_action(result)

    async def after_execute(self, result: ActionResult) -> None:
        self.event_history.register_result(result)
        # Note: Compression is now lazy - happens in prepare_messages() when needed

    async def prepare_messages(self) -> None:
        """Prepare messages by compressing older episodes if needed.

        Call this before get_messages() when building prompts. This enables
        lazy compression - only compress when we actually need the history.

        For strategies like ReWOO EXECUTING phase that skip prompt building,
        this won't be called, avoiding unnecessary LLM calls.
        """
        if self.config.enable_compression:
            await self.event_history.handle_compression(
                self.llm_provider,
                self.config.llm_name,
                self.config.spacy_language_model,
                self.config.full_message_count,
            )

    @staticmethod
    def _make_result_messages(
        episode: Episode, result: ActionResult
    ) -> list[ChatMessage]:
        """Create a result message for each command in an episode.

        Anthropic and OpenAI both require that every tool call gets a result.
        """
        commands = episode.action.match_results(result)
        if not (tool_calls := episode.action.raw_message.tool_calls):
            return [_describe_command(tool, res) for tool, res in commands]

        results = [res for _, res in commands]
        # Older versions carried out only the first call with most prompt strategies
        left_out = ActionErrorResult(reason="Not executed")
        results += [left_out] * (len(tool_calls) - len(results))
        return [
            ToolResultMessage(
                content=_describe_result(res),
                is_error=res.status != "success",
                tool_call_id=tool_call.id,
            )
            for tool_call, res in zip(tool_calls, results)
        ]

    def _compile_progress(
        self,
        episode_history: list[Episode[AnyProposal]],
        max_tokens: Optional[int] = None,
        count_tokens: Optional[Callable[[str], int]] = None,
    ) -> str:
        if max_tokens and not count_tokens:
            raise ValueError("count_tokens is required if max_tokens is set")

        steps: list[str] = []
        tokens: int = 0
        n_episodes = len(episode_history)

        for i, episode in enumerate(reversed(episode_history)):
            # Use full format for a few latest steps, summary or format for older steps
            if i < self.config.full_message_count or episode.summary is None:
                step_content = indent(episode.format(), 2).strip()
            else:
                step_content = episode.summary

            step = f"* Step {n_episodes - i}: {step_content}"

            if max_tokens and count_tokens:
                step_tokens = count_tokens(step)
                if tokens + step_tokens > max_tokens:
                    break
                tokens += step_tokens

            steps.insert(0, step)

        return "\n\n".join(steps)


def _describe_result(result: ActionResult) -> str:
    """Tell the model what came of a command."""
    if result.status == "success":
        return str(result.outputs)
    if result.status == "error":
        return f"{result.reason}\n\n{result.error or ''}".strip()
    return f"Command not executed. User provided feedback: {result.feedback}"


def _describe_command(
    command: AssistantFunctionCall, result: ActionResult
) -> ChatMessage:
    """Tell the model what came of a command that it didn't call as a tool."""
    if result.status == "success":
        output = str(result.outputs)
        output = f"```\n{output}\n```" if "\n" in output else f"`{output}`"
        return ChatMessage.user(f"{command.name} returned: {output}")
    if result.status == "error":
        return ChatMessage.user(
            f"{command.name} raised an error: ```\n{result.reason}\n```"
        )
    return ChatMessage.user(_describe_result(result))

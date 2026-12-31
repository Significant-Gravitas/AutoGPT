from __future__ import annotations

import enum
import logging
import re
from typing import TYPE_CHECKING, Any, Callable, Optional, ParamSpec, Sequence, TypeVar

import sentry_sdk
import tenacity
import tiktoken
from anthropic import APIConnectionError, APIStatusError
from pydantic import SecretStr, model_validator
from pydantic_core import PydanticCustomError

from forge.models.config import UserConfigurable
from forge.utils.exceptions import InvalidAgentResponseError

from .schema import (
    AssistantChatMessage,
    AssistantFunctionCall,
    AssistantToolCall,
    BaseChatModelProvider,
    ChatMessage,
    ChatModelInfo,
    ChatModelResponse,
    CompletionModelFunction,
    ModelProviderBudget,
    ModelProviderConfiguration,
    ModelProviderCredentials,
    ModelProviderName,
    ModelProviderSettings,
    ModelTokenizer,
    ToolResultMessage,
)
from .utils import CUT_OFF_ERROR, validate_tool_calls

if TYPE_CHECKING:
    from anthropic.types import (
        CacheControlEphemeralParam,
        Message,
        MessageParam,
        ToolResultBlockParam,
    )
    from anthropic.types.message_create_params import MessageCreateParams

_T = TypeVar("_T")
_P = ParamSpec("_P")

logger = logging.getLogger(__name__)


class AnthropicModelName(str, enum.Enum):
    # Older models
    CLAUDE4_5_HAIKU_v1 = "claude-haiku-4-5-20251001"
    CLAUDE4_6_SONNET_v1 = "claude-sonnet-4-6"
    CLAUDE4_6_OPUS_v1 = "claude-opus-4-6"

    # Claude 5 models (current)
    CLAUDE5_5_HAIKU_v1 = "claude-haiku-5-5"
    CLAUDE5_6_SONNET_v1 = "claude-sonnet-5-6"
    CLAUDE5_6_OPUS_v1 = "claude-opus-5-6"
    CLAUDE5_2_FABLE_v1 = "claude-fable-5-2"

    # Rolling aliases (point to latest)
    CLAUDE_SONNET = "claude-sonnet-5-6"
    CLAUDE_OPUS = "claude-opus-5-6"
    CLAUDE_HAIKU = "claude-haiku-5-5"

    @classmethod
    def _missing_(cls, value: object) -> Optional[AnthropicModelName]:
        """Keep configurations and agents working that use a retired model."""
        if replacement := RETIRED_MODELS.get(str(value)):
            logger.warning(
                f"{value} is no longer supported. Using {replacement.value} instead."
            )
        return replacement


RETIRED_MODELS = {
    "claude-3-haiku-20240307": AnthropicModelName.CLAUDE_HAIKU,
    "claude-3-sonnet-20240229": AnthropicModelName.CLAUDE_SONNET,
    "claude-3-opus-20240229": AnthropicModelName.CLAUDE_OPUS,
    "claude-3-5-sonnet-20240620": AnthropicModelName.CLAUDE_SONNET,
    "claude-3-5-sonnet-20241022": AnthropicModelName.CLAUDE_SONNET,
    "claude-sonnet-4-20250514": AnthropicModelName.CLAUDE_SONNET,
    "claude-opus-4-20250514": AnthropicModelName.CLAUDE_OPUS,
    "claude-opus-4-1-20250805": AnthropicModelName.CLAUDE_OPUS,
    "claude-sonnet-4-5-20250929": AnthropicModelName.CLAUDE_SONNET,
    "claude-opus-4-5-20251101": AnthropicModelName.CLAUDE_OPUS,  # until 2027-01-22
}
"""Models that Anthropic has shut down or is about to, and what to use instead"""


THINKING_ALLOWANCE = 16_000
"""Tokens to add to an output limit, because thinking counts towards it"""

CACHE: CacheControlEphemeralParam = {"type": "ephemeral"}
"""Lets the API reuse the prompt up to here, if it gets the same again within 5 minutes.
Reusing it costs much less, but storing it costs a bit more."""
CACHE_WRITE_RATE = 1.25
"""What a token that is stored in the cache costs, relative to other input"""


def _always_thinks(model: str) -> bool:
    """Whether a model decides for itself how much to think, like all of Claude 5.

    Such models reject a thinking budget and a temperature.
    """
    return re.match(r"claude-[a-z]+-5", model) is not None


def _supports_prefill(model: str) -> bool:
    """Whether a model accepts the start of its own answer as part of the prompt"""
    return not _always_thinks(model) and "-4-6" not in model


ANTHROPIC_CHAT_MODELS = {
    info.name: info
    for info in [
        ChatModelInfo(
            name=AnthropicModelName.CLAUDE4_5_HAIKU_v1,
            provider_name=ModelProviderName.ANTHROPIC,
            prompt_token_cost=1 / 1e6,
            completion_token_cost=5 / 1e6,
            max_tokens=200000,
            has_function_call_api=True,
            supports_extended_thinking=True,
        ),
        # Claude 4.6 models (1M context)
        ChatModelInfo(
            name=AnthropicModelName.CLAUDE4_6_OPUS_v1,
            provider_name=ModelProviderName.ANTHROPIC,
            prompt_token_cost=5 / 1e6,
            completion_token_cost=25 / 1e6,
            max_tokens=1000000,
            has_function_call_api=True,
            supports_extended_thinking=True,
            supports_reasoning_effort=True,
        ),
        ChatModelInfo(
            name=AnthropicModelName.CLAUDE4_6_SONNET_v1,
            provider_name=ModelProviderName.ANTHROPIC,
            prompt_token_cost=3 / 1e6,
            completion_token_cost=15 / 1e6,
            max_tokens=1000000,
            has_function_call_api=True,
            supports_extended_thinking=True,
            supports_reasoning_effort=True,
        ),
        # Claude 5 models (1M context). They count about 40% more tokens than
        # count_tokens does. Haiku costs 5 times as much for prompts over 100K tokens.
        ChatModelInfo(
            name=AnthropicModelName.CLAUDE5_5_HAIKU_v1,
            provider_name=ModelProviderName.ANTHROPIC,
            prompt_token_cost=0.10 / 1e6,
            completion_token_cost=0.50 / 1e6,
            max_tokens=70000,
            has_function_call_api=True,
            supports_reasoning_effort=True,
            keeps_reasoning_private=True,
        ),
        ChatModelInfo(
            name=AnthropicModelName.CLAUDE5_6_SONNET_v1,
            provider_name=ModelProviderName.ANTHROPIC,
            prompt_token_cost=2 / 1e6,
            completion_token_cost=10 / 1e6,
            max_tokens=700000,
            has_function_call_api=True,
            supports_reasoning_effort=True,
            keeps_reasoning_private=True,
            cached_token_rate=0.05,
        ),
        ChatModelInfo(
            name=AnthropicModelName.CLAUDE5_6_OPUS_v1,
            provider_name=ModelProviderName.ANTHROPIC,
            prompt_token_cost=4 / 1e6,
            completion_token_cost=20 / 1e6,
            max_tokens=700000,
            has_function_call_api=True,
            supports_reasoning_effort=True,
            keeps_reasoning_private=True,
            cached_token_rate=0.05,
        ),
        ChatModelInfo(
            name=AnthropicModelName.CLAUDE5_2_FABLE_v1,
            provider_name=ModelProviderName.ANTHROPIC,
            prompt_token_cost=8 / 1e6,
            completion_token_cost=40 / 1e6,
            max_tokens=700000,
            has_function_call_api=True,
            supports_reasoning_effort=True,
            keeps_reasoning_private=True,
            cached_token_rate=0.025,
        ),
    ]
}
# Copy entries for aliased models
chat_model_mapping = {
    AnthropicModelName.CLAUDE5_6_SONNET_v1: [AnthropicModelName.CLAUDE_SONNET],
    AnthropicModelName.CLAUDE5_6_OPUS_v1: [AnthropicModelName.CLAUDE_OPUS],
    AnthropicModelName.CLAUDE5_5_HAIKU_v1: [AnthropicModelName.CLAUDE_HAIKU],
}
for base, copies in chat_model_mapping.items():
    for copy in copies:
        copy_info = ANTHROPIC_CHAT_MODELS[base].model_copy()
        ANTHROPIC_CHAT_MODELS[copy] = copy_info.__class__(
            **{**copy_info.model_dump(), "name": copy}
        )


class AnthropicCredentials(ModelProviderCredentials):
    """Credentials for Anthropic: an API key, or an OAuth access token such as the
    short-lived one CI gets through workload identity federation."""

    api_key: Optional[SecretStr] = UserConfigurable(
        default=None, from_env="ANTHROPIC_API_KEY"
    )
    auth_token: Optional[SecretStr] = UserConfigurable(
        default=None, from_env="ANTHROPIC_AUTH_TOKEN"
    )
    api_base: Optional[SecretStr] = UserConfigurable(
        default=None, from_env="ANTHROPIC_API_BASE_URL"
    )

    @model_validator(mode="after")
    def _require_a_credential(self) -> AnthropicCredentials:
        # An empty variable counts as unset: CI passes "" when it has no token.
        if not _secret_value(self.api_key) and not _secret_value(self.auth_token):
            # Typed "missing" like an absent required field, so callers that skip
            # a provider without credentials keep doing so.
            raise PydanticCustomError(
                "missing", "Set ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN"
            )
        return self

    def get_api_access_kwargs(self) -> dict[str, str]:
        # The SDK sends an API key as X-Api-Key and a token as a bearer token. Send
        # one of them: the key when both are set, like the SDK's own lookup.
        kwargs = (
            {"api_key": _secret_value(self.api_key)}
            if _secret_value(self.api_key)
            else {"auth_token": _secret_value(self.auth_token)}
        )
        if self.api_base is not None:
            kwargs["base_url"] = self.api_base.get_secret_value()
        return kwargs


def _get_last_thought(message: Message) -> str:
    """Get what Claude says about its thinking right before it answers.

    That can be a summary of its thinking, or a note to the user about the next step.
    """
    thoughts = [
        getattr(
            block, "thinking", ""
        )  # Classic's version of the SDK has no type for it
        for block in message.content
        if block.type == "thinking"
    ]
    return next(filter(str.strip, reversed(thoughts)), "")


def _secret_value(secret: Optional[SecretStr]) -> str:
    return secret.get_secret_value() if secret is not None else ""


class AnthropicSettings(ModelProviderSettings):
    credentials: Optional[AnthropicCredentials]  # type: ignore
    budget: ModelProviderBudget  # type: ignore


class AnthropicProvider(BaseChatModelProvider[AnthropicModelName, AnthropicSettings]):
    default_settings = AnthropicSettings(
        name="anthropic_provider",
        description="Provides access to Anthropic's API.",
        configuration=ModelProviderConfiguration(),
        credentials=None,
        budget=ModelProviderBudget(),
    )

    _settings: AnthropicSettings
    _credentials: AnthropicCredentials
    _budget: ModelProviderBudget

    def __init__(
        self,
        settings: Optional[AnthropicSettings] = None,
        logger: Optional[logging.Logger] = None,
    ):
        if not settings:
            settings = self.default_settings.model_copy(deep=True)
        if not settings.credentials:
            settings.credentials = AnthropicCredentials.from_env()

        super(AnthropicProvider, self).__init__(settings=settings, logger=logger)

        from anthropic import AsyncAnthropic

        access = self._credentials.get_api_access_kwargs()
        self._client = AsyncAnthropic(**access)  # type: ignore
        if "api_key" not in access:
            # Given no key, the SDK reads ANTHROPIC_API_KEY itself, and any key it
            # finds, even an empty one, replaces the bearer token in its requests.
            self._client.api_key = None

    async def get_available_models(self) -> Sequence[ChatModelInfo[AnthropicModelName]]:
        return await self.get_available_chat_models()

    async def get_available_chat_models(
        self,
    ) -> Sequence[ChatModelInfo[AnthropicModelName]]:
        return list(ANTHROPIC_CHAT_MODELS.values())

    def get_token_limit(self, model_name: AnthropicModelName) -> int:
        """Get the token limit for a given model."""
        return ANTHROPIC_CHAT_MODELS[model_name].max_tokens

    def get_tokenizer(self, model_name: AnthropicModelName) -> ModelTokenizer[Any]:
        # No official tokenizer is available for Claude 3 and later, and tiktoken only
        # knows OpenAI's model names. Use the same approximation as count_tokens.
        return tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str, model_name: AnthropicModelName) -> int:
        # Approximate using tiktoken's cl100k_base (~90% accuracy for Claude)
        return len(tiktoken.get_encoding("cl100k_base").encode(text))

    def count_message_tokens(
        self,
        messages: ChatMessage | list[ChatMessage],
        model_name: AnthropicModelName,
    ) -> int:
        if isinstance(messages, ChatMessage):
            messages = [messages]
        return self.count_tokens(
            "\n\n".join(f"{m.role.upper()}: {m.content}" for m in messages),
            model_name,
        )

    async def create_chat_completion(
        self,
        model_prompt: list[ChatMessage],
        model_name: AnthropicModelName,
        completion_parser: Callable[[AssistantChatMessage], _T] = lambda _: None,
        functions: Optional[list[CompletionModelFunction]] = None,
        max_output_tokens: Optional[int] = None,
        prefill_response: str = "",
        **kwargs,
    ) -> ChatModelResponse[_T]:
        """Create a completion using the Anthropic API."""
        if not _supports_prefill(model_name) or kwargs.get("thinking_budget_tokens"):
            prefill_response = ""
        # For settings that Classic's version of the SDK doesn't know
        extra_body: dict[str, Any] = {}
        if _always_thinks(model_name):
            max_output_tokens = (max_output_tokens or 4096) + THINKING_ALLOWANCE
            extra_body["thinking"] = {"type": "adaptive", "display": "summarized"}
            kwargs.pop("thinking_budget_tokens", None)
            kwargs.pop("temperature", None)
        if effort := kwargs.pop("reasoning_effort", None):
            if ANTHROPIC_CHAT_MODELS[model_name].supports_reasoning_effort:
                extra_body["output_config"] = {"effort": effort}
        if extra_body:
            kwargs["extra_body"] = extra_body

        anthropic_messages, completion_kwargs = self._get_chat_completion_args(
            prompt_messages=model_prompt,
            functions=functions,
            max_output_tokens=max_output_tokens,
            **kwargs,
        )

        total_cost = 0.0
        attempts = 0
        while True:
            completion_kwargs["messages"] = anthropic_messages.copy()
            if prefill_response:
                completion_kwargs["messages"].append(
                    {"role": "assistant", "content": prefill_response}
                )

            (
                _assistant_msg,
                cost,
                t_input,
                t_output,
            ) = await self._create_chat_completion(model_name, completion_kwargs)
            total_cost += cost
            if _assistant_msg.stop_reason == "refusal":
                details = _assistant_msg.model_dump().get("stop_details") or {}
                raise InvalidAgentResponseError(
                    "Claude declined to answer: "
                    + (details.get("explanation") or "no reason given")
                )
            self._logger.debug(
                f"Completion usage: {t_input} input, {t_output} output "
                f"- ${round(cost, 5)}"
            )

            # Merge prefill into generated response
            if prefill_response:
                first_text_block = next(
                    b for b in _assistant_msg.content if b.type == "text"
                )
                first_text_block.text = prefill_response + first_text_block.text

            assistant_msg = AssistantChatMessage(
                content="\n\n".join(
                    b.text for b in _assistant_msg.content if b.type == "text"
                ),
                tool_calls=self._parse_assistant_tool_calls(_assistant_msg),
                thinking=_get_last_thought(_assistant_msg),
            )

            # If parsing the response fails, append the error to the prompt, and let the
            # LLM fix its mistake(s).
            attempts += 1
            tool_call_errors = []
            try:
                if _assistant_msg.stop_reason == "max_tokens" and (
                    functions or not assistant_msg.content
                ):
                    raise InvalidAgentResponseError(CUT_OFF_ERROR)

                # Validate tool calls
                if assistant_msg.tool_calls and functions:
                    tool_call_errors = validate_tool_calls(
                        assistant_msg.tool_calls, functions
                    )
                    if tool_call_errors:
                        raise ValueError(
                            "Invalid tool use(s):\n"
                            + "\n".join(str(e) for e in tool_call_errors)
                        )

                parsed_result = completion_parser(assistant_msg)
                break
            except Exception as e:
                self._logger.debug(
                    f"Parsing failed on response: '''{_assistant_msg}'''"
                )
                self._logger.warning(f"Parsing attempt #{attempts} failed: {e}")
                sentry_sdk.capture_exception(
                    error=e,
                    extras={"assistant_msg": _assistant_msg, "i_attempt": attempts},
                )
                if attempts < self._configuration.fix_failed_parse_tries:
                    # Leave out thinking blocks: they are optional, and Classic's
                    # version of the SDK would send them back in a form the API rejects
                    failed_msg = _assistant_msg.model_dump(include={"role", "content"})
                    failed_msg["content"] = [
                        block
                        for block in failed_msg["content"]
                        if block["type"] == "tool_use"
                        or (block["type"] == "text" and block["text"].strip())
                    ]
                    if failed_msg["content"]:
                        anthropic_messages.append(failed_msg)  # type: ignore

                    # Build tool_result blocks for each tool call
                    # (required if last assistant message had tool_use blocks)
                    tool_results = []
                    for tc in assistant_msg.tool_calls or []:
                        error_msg = self._get_tool_error_message(
                            tc, tool_call_errors, functions
                        )
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "is_error": True,
                                "content": [{"type": "text", "text": error_msg}],
                            }
                        )

                    anthropic_messages.append(
                        {
                            "role": "user",
                            "content": [
                                *tool_results,
                                {
                                    "type": "text",
                                    "text": (
                                        f"ERROR PARSING YOUR RESPONSE:\n\n"
                                        f"{e.__class__.__name__}: {e}"
                                    ),
                                },
                            ],
                        }
                    )
                else:
                    raise InvalidAgentResponseError(
                        f"No usable response in {attempts} attempts: {e}"
                    ) from e

        if attempts > 1:
            self._logger.debug(
                f"Total cost for {attempts} attempts: ${round(total_cost, 5)}"
            )

        return ChatModelResponse(
            response=assistant_msg,
            parsed_result=parsed_result,
            llm_info=ANTHROPIC_CHAT_MODELS[model_name],
            prompt_tokens_used=t_input,
            completion_tokens_used=t_output,
        )

    def _get_chat_completion_args(
        self,
        prompt_messages: list[ChatMessage],
        functions: Optional[list[CompletionModelFunction]] = None,
        max_output_tokens: Optional[int] = None,
        thinking_budget_tokens: Optional[int] = None,
        **kwargs,
    ) -> tuple[list[MessageParam], MessageCreateParams]:
        """Prepare arguments for message completion API call.

        Args:
            prompt_messages: List of ChatMessages.
            functions: Optional list of functions available to the LLM.
            max_output_tokens: Maximum number of output tokens.
            thinking_budget_tokens: Token budget for extended thinking (min 1024).
            kwargs: Additional keyword arguments.

        Returns:
            list[MessageParam]: Prompt messages for the Anthropic call
            dict[str, Any]: Any other kwargs for the Anthropic call
        """
        if functions:
            kwargs["tools"] = [
                {
                    "name": f.name,
                    "description": f.description,
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            name: param.to_dict()
                            for name, param in f.parameters.items()
                        },
                        "required": [
                            name
                            for name, param in f.parameters.items()
                            if param.required
                        ],
                    },
                }
                for f in functions
            ]
            # Every step of an agent has the same tools, and they are most of its prompt
            kwargs["tools"][-1]["cache_control"] = CACHE

        kwargs["max_tokens"] = max_output_tokens or 4096

        # Handle extended thinking if enabled
        if thinking_budget_tokens is not None and thinking_budget_tokens > 0:
            # Minimum budget is 1024 tokens per Anthropic's API requirements
            budget = max(thinking_budget_tokens, 1024)
            # In extra_body because Classic's version of the SDK doesn't know it
            kwargs["extra_body"] = kwargs.get("extra_body", {}) | {
                "thinking": {"type": "enabled", "budget_tokens": budget}
            }
            kwargs["max_tokens"] += budget
            kwargs.pop("temperature", None)
            # Add beta header for interleaved thinking with tool use
            if functions:
                kwargs["extra_headers"] = kwargs.get("extra_headers", {})
                kwargs["extra_headers"][
                    "anthropic-beta"
                ] = "interleaved-thinking-2025-05-14"

        if extra_headers := self._configuration.extra_request_headers:
            kwargs["extra_headers"] = kwargs.get("extra_headers", {})
            kwargs["extra_headers"].update(extra_headers.copy())

        system_messages = [
            m for m in prompt_messages if m.role == ChatMessage.Role.SYSTEM
        ]
        if (_n := len(system_messages)) > 1:
            self._logger.warning(
                f"Prompt has {_n} system messages; Anthropic supports only 1. "
                "They will be merged, and removed from the rest of the prompt."
            )
        if functions and system_messages and system_messages[0].content.strip():
            # Prompts with tools are for the steps of an agent. The first system message
            # hardly changes between steps, but others can.
            system_prompt, *others = (sm.content for sm in system_messages)
            kwargs["system"] = [
                {"type": "text", "text": system_prompt, "cache_control": CACHE},
                *({"type": "text", "text": other} for other in others if other.strip()),
            ]
        else:
            kwargs["system"] = "\n\n".join(sm.content for sm in system_messages)

        messages: list[MessageParam] = []
        for message in prompt_messages:
            if message.role == ChatMessage.Role.SYSTEM:
                continue
            elif message.role == ChatMessage.Role.USER:
                # Merge subsequent user messages
                if messages and (prev_msg := messages[-1])["role"] == "user":
                    if isinstance(prev_msg["content"], str):
                        prev_msg["content"] += f"\n\n{message.content}"
                    else:
                        assert isinstance(prev_msg["content"], list)
                        prev_msg["content"].append(
                            {"type": "text", "text": message.content}
                        )
                else:
                    messages.append({"role": "user", "content": message.content})
                # TODO: add support for image blocks
            elif message.role == ChatMessage.Role.ASSISTANT:
                if isinstance(message, AssistantChatMessage) and message.tool_calls:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": [
                                *(
                                    [{"type": "text", "text": message.content}]
                                    if message.content.strip()
                                    else []
                                ),
                                *(
                                    {
                                        "type": "tool_use",
                                        "id": tc.id,
                                        "name": tc.function.name,
                                        "input": tc.function.arguments,
                                    }
                                    for tc in message.tool_calls
                                ),
                            ],
                        }
                    )
                elif message.content.strip():
                    messages.append(
                        {
                            "role": "assistant",
                            "content": message.content,
                        }
                    )
            elif isinstance(message, ToolResultMessage):
                tool_result: ToolResultBlockParam = {
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id,
                    "is_error": message.is_error,
                }
                # The API rejects blank text, for example from an empty file
                if message.content.strip():
                    tool_result["content"] = [{"type": "text", "text": message.content}]
                # All results of a reply go into one message. Separate messages would
                # teach Claude to call one tool at a time.
                last = messages[-1] if messages else None
                if (
                    last
                    and last["role"] == "user"
                    and isinstance(last["content"], list)
                ):
                    last["content"].append(tool_result)
                else:
                    messages.append({"role": "user", "content": [tool_result]})

        return messages, kwargs  # type: ignore

    async def _create_chat_completion(
        self, model: AnthropicModelName, completion_kwargs: MessageCreateParams
    ) -> tuple[Message, float, int, int]:
        """
        Create a chat completion using the Anthropic API with retry handling.

        Params:
            completion_kwargs: Keyword arguments for an Anthropic Messages API call

        Returns:
            Message: The message completion object
            float: The cost ($) of this completion
            int: Number of input tokens used
            int: Number of output tokens used
        """

        @self._retry_api_request
        async def _create_chat_completion_with_retry() -> Message:
            return await self._client.messages.create(
                model=model, **completion_kwargs  # type: ignore
            )

        response = await _create_chat_completion_with_retry()

        model_info = ANTHROPIC_CHAT_MODELS[model]
        usage = response.usage
        stored = usage.cache_creation_input_tokens or 0
        reused = usage.cache_read_input_tokens or 0
        input_tokens = usage.input_tokens + stored + reused
        cost = self._budget.update_usage_and_cost(
            model_info=model_info,
            input_tokens_used=input_tokens,
            output_tokens_used=usage.output_tokens,
            billed_input_tokens=(
                usage.input_tokens
                + stored * CACHE_WRITE_RATE
                + reused * model_info.cached_token_rate
            ),
        )
        self._logger.debug(
            f"{model} completion usage: {input_tokens} input ({reused} from cache, "
            f"{stored} stored), {usage.output_tokens} output - ${round(cost, 5)}"
        )
        return response, cost, input_tokens, usage.output_tokens

    def _get_tool_error_message(
        self,
        tool_call: AssistantToolCall,
        tool_call_errors: list,
        functions: Optional[list[CompletionModelFunction]] = None,
    ) -> str:
        """Get the error message for a failed tool call.

        Args:
            tool_call: The tool call that failed.
            tool_call_errors: List of validation errors for tool calls.
            functions: List of available functions for schema lookup.

        Returns:
            An appropriate error message for the tool result.
        """
        if not tool_call_errors:
            return "Not executed because parsing of your last message failed"

        # Find matching error for this specific tool call
        matching_error = next(
            (err for err in tool_call_errors if err.name == tool_call.function.name),
            None,
        )
        if not matching_error:
            return "Not executed: validation failed"

        # Build informative error message with context
        error_parts = [str(matching_error)]

        # Show what arguments were provided
        provided_args = tool_call.function.arguments
        if provided_args:
            args_str = ", ".join(f'"{k}": {repr(v)}' for k, v in provided_args.items())
            error_parts.append(f"\nYou provided: {{{args_str}}}")
        else:
            error_parts.append("\nYou provided: (no arguments)")

        # Show expected schema if we have the function definition
        if functions:
            func = next(
                (f for f in functions if f.name == tool_call.function.name),
                None,
            )
            if func and func.parameters:
                params_info = []
                for name, param in func.parameters.items():
                    req = "required" if param.required else "optional"
                    type_str = param.type.value if param.type else "any"
                    params_info.append(f'"{name}": {type_str} ({req})')
                error_parts.append(
                    f"\nExpected parameters: {{{', '.join(params_info)}}}"
                )

        return "".join(error_parts)

    def _parse_assistant_tool_calls(
        self, assistant_message: Message
    ) -> list[AssistantToolCall]:
        return [
            AssistantToolCall(
                id=c.id,
                type="function",
                function=AssistantFunctionCall(
                    name=c.name,
                    arguments=c.input,  # type: ignore
                ),
            )
            for c in assistant_message.content
            if c.type == "tool_use"
        ]

    def _retry_api_request(self, func: Callable[_P, _T]) -> Callable[_P, _T]:
        return tenacity.retry(
            retry=(
                tenacity.retry_if_exception_type(APIConnectionError)
                | tenacity.retry_if_exception(
                    lambda e: isinstance(e, APIStatusError) and e.status_code >= 500
                )
            ),
            wait=tenacity.wait_exponential(),
            stop=tenacity.stop_after_attempt(self._configuration.retries_per_request),
            after=tenacity.after_log(self._logger, logging.DEBUG),
        )(func)

    def __repr__(self):
        return "AnthropicProvider()"

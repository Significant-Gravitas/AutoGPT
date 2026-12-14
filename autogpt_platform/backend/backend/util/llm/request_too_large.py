"""An LLM request bigger than the provider accepts in one call.

OpenAI answers a request larger than the account's tokens-per-minute limit
with a 429 that shares its code (``rate_limit_exceeded``) and type with an
ordinary rate limit, so only its message tells the two apart. Anthropic and
Groq answer an oversized request with a 413. The same request is refused every
time, so it is not retried and the user is told to make it smaller.
"""

import re
import sys

# OpenAI's and Groq's wording for one request over a per-minute token limit.
_TOO_LARGE_PHRASE = "request too large"

# The sizes the provider reported, e.g. "Limit 400000, Requested 520131".
_REPORTED_SIZES_RE = re.compile(r"limit (\d+), requested (\d+)", re.IGNORECASE)


class RequestTooLargeError(ValueError):
    """The provider refused the request for its size; retrying cannot help.

    ``str()`` is the user-facing sentence. It never quotes the provider's
    text, which names the platform's own account; that error is on
    ``__cause__``.
    """

    def __init__(self, provider_name: str, provider_message: str = "") -> None:
        sizes = _REPORTED_SIZES_RE.search(provider_message)
        reported = (
            f" It was {int(sizes.group(2)):,} tokens; the limit is "
            f"{int(sizes.group(1)):,}."
            if sizes
            else ""
        )
        super().__init__(
            f"This request is larger than {provider_name} accepts in one call, "
            f"so trying again won't help.{reported} Shorten the input (less "
            "text, or fewer or smaller files), or choose a model with a higher "
            "limit."
        )


class PromptOverWindowError(RequestTooLargeError):
    """A prompt over the most a block sends to the model in one call, so it
    is never sent. That limit can sit below the provider's own window (where
    the provider's price for longer prompts rises), so the sentence names
    the model rather than blaming the provider."""

    def __init__(
        self, model_name: str, prompt_tokens: int, limit: int, *, compressed: bool
    ) -> None:
        if compressed:
            message = (
                f"This prompt is longer than {model_name} takes in one call, "
                f"even after it was shortened to fit. It was still about "
                f"{prompt_tokens:,} tokens; the limit is {limit:,}. Shorten the "
                "input, or choose a model with a higher limit."
            )
        else:
            message = (
                f"This prompt is longer than {model_name} takes in one call. It "
                f"was about {prompt_tokens:,} tokens; the limit is {limit:,}. "
                'Shorten the input, turn on the block\'s "Compress Prompt To Fit" '
                'or "Context window auto-compaction" setting, or choose a model '
                "with a higher limit."
            )
        ValueError.__init__(self, message)


class ToolSchemasOverWindowError(RequestTooLargeError):
    """The tool schemas alone fill the most a block sends to the model in
    one call, so no prompt fits beside them and shortening it can't help."""

    def __init__(
        self, model_name: str, tool_names: list[str], tool_tokens: int, limit: int
    ) -> None:
        largest = f" The largest are {', '.join(tool_names)}." if tool_names else ""
        ValueError.__init__(
            self,
            f"The tools connected to this block are longer than {model_name} "
            f"takes in one call, before any prompt. They come to about "
            f"{tool_tokens:,} tokens; the limit is {limit:,}.{largest} Connect "
            "fewer tools, or choose a model with a higher limit.",
        )


def _api_status_error_types() -> tuple[type[BaseException], ...]:
    types: list[type[BaseException]] = []
    for name in ("openai", "anthropic", "groq"):
        mod = sys.modules.get(name)
        err_cls = getattr(mod, "APIStatusError", None) if mod is not None else None
        if isinstance(err_cls, type) and issubclass(err_cls, BaseException):
            types.append(err_cls)
    return tuple(types)


def is_request_too_large(error: BaseException) -> bool:
    """True when the provider refused the request for its size."""
    error_types = _api_status_error_types()
    if not error_types or not isinstance(error, error_types):
        return False
    status_code = getattr(error, "status_code", None)
    if status_code == 413:
        return True
    return status_code == 429 and is_request_too_large_text(str(error))


def is_request_too_large_text(text: str) -> bool:
    """The same check for a failure that only reaches us as text."""
    return _TOO_LARGE_PHRASE in text.lower()

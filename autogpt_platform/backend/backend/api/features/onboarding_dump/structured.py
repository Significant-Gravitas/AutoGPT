"""The brain-dump pipeline's one way of asking a model for a JSON answer."""

import asyncio

from openai import AsyncOpenAI, omit
from pydantic import BaseModel

from backend.api.features.onboarding_dump.parsing import parse_response_json

# Claude 5 models think adaptively, and the thinking counts against max_tokens:
# on a real brain dump Haiku spent the whole cap and the JSON came back cut off.
# The greeting's Haiku backup sends it too (``intro``); Sonnet 5.5 refuses it.
NO_REASONING = {"reasoning": {"enabled": False}}


class StructuredReply(BaseModel):
    """The parsed answer, or ``None``, and enough to log why it is missing."""

    data: dict | None
    finish_reason: str | None
    chars: int

    def describe(self) -> str:
        """Why a reply failed to parse, without any of its content."""
        return f"finish_reason={self.finish_reason}, {self.chars} chars"


async def request_json(
    client: AsyncOpenAI,
    *,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    schema: dict[str, object] | None = None,
) -> StructuredReply:
    """One JSON-only completion, with reasoning off.

    Given a ``schema``, the provider holds the reply to it, so the model
    can't answer in prose; OpenRouter then routes only to providers that
    enforce one.

    Raises whatever the client or the timeout raises, so each caller keeps
    its own degradation.
    """
    response = await asyncio.wait_for(
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=NO_REASONING,
            response_format=(
                {
                    "type": "json_schema",
                    "json_schema": {"name": "reply", "strict": True, "schema": schema},
                }
                if schema is not None
                else omit
            ),
        ),
        timeout=timeout,
    )
    if not response.choices:
        return StructuredReply(data=None, finish_reason=None, chars=0)
    choice = response.choices[0]
    content = choice.message.content or ""
    return StructuredReply(
        data=parse_response_json(content),
        finish_reason=str(choice.finish_reason),
        chars=len(content),
    )

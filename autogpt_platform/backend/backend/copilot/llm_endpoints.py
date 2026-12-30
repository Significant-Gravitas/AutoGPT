"""Operator-registered OpenAI-compatible endpoints a chat can run on.

``CHAT_LLM_ENDPOINTS`` holds a JSON list; each entry is one endpoint (a local
server such as Ollama or Muse Glimmer, or a hosted OpenAI-compatible API) with
its own base URL, key and model list. A chat picks one entry and one of its
models, and the choice is saved on the chat (``llm_endpoint_id`` and
``llm_endpoint_model`` in the session metadata).

Keys stay server-side: the only projection that leaves the backend is
``PublicLlmEndpoint``, which has no key and no URL.

With nothing registered, or no endpoint chosen, chats keep using the global
``CHAT_*`` transport exactly as before.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from backend.util.per_loop_cache import per_loop_cached, same_loop_hooks

# Cost-log label for turns on a registered endpoint. It matches the label the
# self-hosted (local) transport already writes, so the admin dashboard groups
# both together.
ENDPOINT_COST_LOG_PROVIDER = "ollama"

_ENDPOINT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_MAX_ERROR_CHARS = 300
_MIN_REDACTED_KEY_CHARS = 8


class LlmEndpoint(BaseModel):
    """One registered endpoint. Never sent to a browser; see ``PublicLlmEndpoint``."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str = Field(min_length=1, max_length=64)
    base_url: str
    # Many local servers ignore the key, but the OpenAI client needs one.
    api_key: SecretStr = SecretStr("local")
    models: tuple[str, ...] = Field(min_length=1)
    # ``None`` keeps the client default.
    request_timeout_s: float | None = Field(default=None, ge=1)
    # Cap on the reply length a Local PC chat asks for. The SDK engine's CLI
    # asks for tens of thousands of tokens, which servers with a small context
    # window reject outright. ``None`` passes the CLI's number through.
    max_output_tokens: int | None = Field(default=8192, ge=1)
    # What the operator pays per million tokens, when it pays anything (a
    # hosted API). Set both and each turn's cost counts toward the user's plan
    # and is logged. Left unset the endpoint is unmetered: its tokens are
    # logged at no cost, which suits a self-hosted server and nothing billed.
    input_usd_per_mtok: float | None = Field(default=None, ge=0)
    output_usd_per_mtok: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _prices_come_together(self) -> "LlmEndpoint":
        if (self.input_usd_per_mtok is None) != (self.output_usd_per_mtok is None):
            raise ValueError(
                "set both input_usd_per_mtok and output_usd_per_mtok, or neither"
            )
        return self

    def turn_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float | None:
        """What a turn cost at this endpoint's own prices; ``None`` when the
        endpoint is unmetered."""
        if self.input_usd_per_mtok is None or self.output_usd_per_mtok is None:
            return None
        return (
            max(0, prompt_tokens) * self.input_usd_per_mtok
            + max(0, completion_tokens) * self.output_usd_per_mtok
        ) / 1_000_000

    def redact(self, text: str) -> str:
        """Hide the key if the server echoed it. A short or empty key (a local
        server's placeholder) would also match ordinary words, so it is left."""
        # Held as ``api_key``, a name Sentry masks in frame variables.
        api_key = self.api_key.get_secret_value()
        if len(api_key) < _MIN_REDACTED_KEY_CHARS:
            return text
        return text.replace(api_key, "[REDACTED]")

    def describe_refusal(self, status_code: int, detail: str) -> str:
        """What a user reads when this endpoint answers with an error status.
        Its own text is kept, as it names the problem, without the key."""
        if status_code in (401, 403):
            return f"{self.name} rejected the API key set for it ({status_code})."
        return (
            f"{self.name} answered {status_code}: "
            f"{self.redact(detail)[:_MAX_ERROR_CHARS]}"
        )

    @field_validator("id")
    @classmethod
    def _valid_id(cls, value: str) -> str:
        if not _ENDPOINT_ID_RE.match(value):
            raise ValueError(
                "endpoint id must be 1 to 32 characters of a-z, 0-9, '-' or '_', "
                "starting with a letter or digit"
            )
        return value

    @field_validator("base_url")
    @classmethod
    def _valid_base_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("base_url must be an http(s) URL")
        return value.rstrip("/")

    @field_validator("models")
    @classmethod
    def _valid_models(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not m.strip() for m in value):
            raise ValueError("model names must not be empty")
        if len(set(value)) != len(value):
            raise ValueError("model names must be unique")
        return value


class PublicLlmEndpoint(BaseModel):
    """What the browser may see: a label and the models on offer."""

    id: str
    name: str
    models: list[str]

    @classmethod
    def from_endpoint(cls, endpoint: LlmEndpoint) -> "PublicLlmEndpoint":
        return cls(id=endpoint.id, name=endpoint.name, models=list(endpoint.models))


def validate_endpoint_list(endpoints: list[LlmEndpoint]) -> list[LlmEndpoint]:
    ids = [e.id for e in endpoints]
    if len(set(ids)) != len(ids):
        raise ValueError("CHAT_LLM_ENDPOINTS has a duplicate endpoint id")
    return endpoints


def _registered() -> list[LlmEndpoint]:
    # Lazy: ``copilot.config`` imports this module for the model above.
    from backend.copilot.config import ChatConfig

    return ChatConfig().llm_endpoints


def list_llm_endpoints() -> list[LlmEndpoint]:
    return list(_registered())


def get_llm_endpoint(endpoint_id: str | None) -> LlmEndpoint | None:
    if not endpoint_id:
        return None
    return next((e for e in _registered() if e.id == endpoint_id), None)


class LlmEndpointChoiceError(ValueError):
    """The requested endpoint or model is not one the operator registered."""


def resolve_llm_endpoint_choice(
    endpoint_id: str, model: str | None
) -> tuple[LlmEndpoint, str]:
    """Check a pick against the registry; the model defaults to the first one."""
    endpoint = get_llm_endpoint(endpoint_id)
    if endpoint is None:
        raise LlmEndpointChoiceError("llm_endpoint_not_found")
    chosen = model or endpoint.models[0]
    if chosen not in endpoint.models:
        raise LlmEndpointChoiceError("llm_endpoint_model_not_found")
    return endpoint, chosen


@per_loop_cached
def _client_for(
    endpoint_id: str, base_url: str, api_key: str, timeout: float | None
) -> AsyncOpenAI:
    kwargs: dict = {
        "api_key": api_key,
        "base_url": base_url,
        "http_client": DefaultAsyncHttpxClient(
            event_hooks=same_loop_hooks(f"llm_endpoint[{endpoint_id}]")
        ),
    }
    if timeout is not None:
        kwargs["timeout"] = timeout
    return AsyncOpenAI(**kwargs)


def get_llm_endpoint_client(endpoint: LlmEndpoint) -> AsyncOpenAI:
    """The endpoint's client, cached per event loop and per endpoint settings."""
    return _client_for(
        endpoint.id,
        endpoint.base_url,
        endpoint.api_key.get_secret_value(),
        endpoint.request_timeout_s,
    )

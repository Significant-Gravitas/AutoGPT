import httpx
import openai
import pytest

import backend.blocks.llm as llm
from backend.blocks.llm_errors import format_llm_error_message, is_invalid_model_error


def _make_openai_status_error(message: str, code: str | None = None, status: int = 400):
    response = httpx.Response(
        status, request=httpx.Request("POST", "https://api.openai.com/v1/chat")
    )
    body = {"code": code, "message": message} if code else None
    return openai.APIStatusError(message, response=response, body=body)


@pytest.mark.parametrize(
    "message",
    [
        "400 invalid model ID: claude-haiku-4-5-20251001",
        "Unknown model: gpt-imaginary",
        "The model `gpt-4o-mini-old` does not exist",
        "model gpt-4o-old not found",
        "This model is no longer available",
        "deprecated model: text-davinci-003",
        "unsupported model requested",
        "model gpt-4o-old is not available",
        "The model `gpt-4-turbo` has been deprecated",
        "Model claude-1.2 was retired on 2025-01-01",
        "model text-davinci-003 is deprecated",
        "No such model: gpt-5-imaginary",
        "'fake-model' is not a valid model",
    ],
)
def test_is_invalid_model_error_matches_known_patterns(message: str):
    assert is_invalid_model_error(_make_openai_status_error(message)) is True


def test_is_invalid_model_error_matches_structured_code():
    error = _make_openai_status_error(
        "Error code: 404 - resource missing", code="model_not_found"
    )

    assert is_invalid_model_error(error) is True


@pytest.mark.parametrize(
    "message",
    [
        "400 prompt rejected by moderation",
        "The model rate limit does not exist for this plan",
        "The model config does not exist",
        "The model's tool does not exist",
        "The model response is not available",
        "Invalid model response format",
        "Unsupported model parameter: temperature",
        "The dataset does not exist",
        "User profile no longer available",
        "model latency is high, please retry",
        "This model's maximum context length is 8192 tokens",
        "Request exceeded the token limit for model gpt-4o",
    ],
)
def test_is_invalid_model_error_ignores_non_model_errors(message: str):
    assert is_invalid_model_error(_make_openai_status_error(message)) is False


def test_is_invalid_model_error_ignores_server_errors_mentioning_models():
    error = _make_openai_status_error(
        "The model gpt-4o is not available right now", status=503
    )

    assert is_invalid_model_error(error) is False


def test_is_invalid_model_error_accepts_client_error_statuses():
    error = _make_openai_status_error(
        "The model `gpt-4-turbo` has been deprecated", status=404
    )

    assert is_invalid_model_error(error) is True


def test_is_invalid_model_error_excludes_context_length_api_errors():
    error = _make_openai_status_error(
        "This model's maximum context length is 8192 tokens", status=400
    )

    assert is_invalid_model_error(error) is False


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503])
def test_structured_model_code_does_not_override_status(status: int):
    error = _make_openai_status_error("Missing model", "model_not_found", status)

    assert not is_invalid_model_error(error)


@pytest.mark.parametrize(
    "body",
    [
        [],
        ["invalid model"],
        42,
        True,
        {"error": []},
        {"error": "invalid model"},
        {"message": ["invalid model"]},
        {"message": {"text": "invalid model"}},
        {"code": ["model_not_found"]},
        {"code": {"value": "model_not_found"}},
        {"code": True},
        {"debug": "invalid model", "message": "Bad input"},
    ],
)
def test_malformed_provider_fields_do_not_crash_or_match(body: object):
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://api.openai.com/v1/responses")
    )
    error = openai.BadRequestError("Bad request", response=response, body=body)

    assert not is_invalid_model_error(error)


def test_generic_exception_does_not_imply_a_provider_model_error():
    assert not is_invalid_model_error(ValueError("invalid model"))


def test_structured_code_does_not_override_context_recovery():
    error = _make_openai_status_error(
        "This model's maximum context length was exceeded", "model_not_found"
    )

    assert not is_invalid_model_error(error)


def test_format_llm_error_message_appends_guidance_for_invalid_model():
    error = _make_openai_status_error("invalid model ID: claude-haiku-4-5-20251001")

    message = format_llm_error_message(error, llm.LLMModel.CLAUDE_4_5_HAIKU)

    assert "invalid or no longer available" in message
    assert "Check Anthropic's current model list" in message
    assert "update the block's model configuration" in message


def test_format_llm_error_message_interpolates_openai_provider():
    error = _make_openai_status_error("invalid model ID: gpt-imaginary")

    message = format_llm_error_message(error, llm.LLMModel.GPT4O)

    assert "Check OpenAI's current model list" in message


def test_format_llm_error_message_links_the_xai_model_list():
    error = _make_openai_status_error("invalid model ID: grok-imaginary")

    message = format_llm_error_message(error, llm.LLMModel.XAI_GROK_4_7)

    assert "Check xAI's current model list" in message
    assert "https://docs.grok.com/developers/models" in message


def test_format_llm_error_message_uses_precomputed_flag():
    error = ValueError("prompt rejected by moderation")

    message = format_llm_error_message(
        error, llm.LLMModel.CLAUDE_4_5_HAIKU, is_invalid_model=True
    )

    assert "Check Anthropic's current model list" in message


def test_format_llm_error_message_preserves_generic_errors():
    error = ValueError("prompt rejected by moderation")

    message = format_llm_error_message(error, llm.LLMModel.CLAUDE_4_5_HAIKU)

    assert message == "Error calling LLM: prompt rejected by moderation"

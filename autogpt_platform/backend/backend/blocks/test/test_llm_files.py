"""Files sent with the AI Text Generator's prompt, from the block's input to
the provider request and the bill (OPEN-2502)."""

import base64
import io
import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image
from pydantic import SecretStr

import backend.blocks.llm as llm
from backend.api.features.workspace import preview_render
from backend.data.execution import ExecutionContext
from backend.data.graph import Graph, make_graph_model
from backend.data.model import APIKeyCredentials, NodeExecutionStats
from backend.executor.utils import block_usage_cost
from backend.integrations.credentials_store import (
    open_router_credentials,
)
from backend.util.file import MediaFileType
from backend.util.llm import attachments
from backend.util.llm.attachments import user_message


def png_data_uri(size: tuple[int, int] = (32, 32)) -> str:
    out = io.BytesIO()
    Image.new("RGB", size, "blue").save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


PNG_URI = png_data_uri()
PNG_B64 = PNG_URI.split(",", 1)[1]
PDF_URI = (
    "data:application/pdf;base64,"
    + base64.b64encode(b"%PDF-1.4\n3 0 obj<</Type/Page>>endobj\n%%EOF").decode()
)


def credentials(provider: str) -> APIKeyCredentials:
    return APIKeyCredentials(
        id=f"test-{provider}",
        provider=provider,
        api_key=SecretStr("mock-key"),
        title="Mock key",
        expires_at=None,
    )


def context() -> ExecutionContext:
    return ExecutionContext(user_id="user-1", graph_exec_id="exec-1")


def stored_as_is() -> AsyncMock:
    """store_media_file for a data URI: the same data URI back."""
    return AsyncMock(side_effect=lambda file, *_, **__: file)


async def run_text_block(
    model: llm.LLMModel, files: list[str], provider: str, prompt: str = "What is it?"
) -> tuple[dict[str, Any], llm.AITextGeneratorBlock]:
    block = llm.AITextGeneratorBlock()
    input_data = llm.AITextGeneratorBlock.Input(
        prompt=prompt,
        model=model,
        files=[MediaFileType(f) for f in files],
        credentials=cast(llm.AICredentials, llm.TEST_CREDENTIALS_INPUT),
    )
    outputs: dict[str, Any] = {}
    async for name, data in block.run(
        input_data,
        credentials=credentials(provider),
        execution_context=context(),
    ):
        outputs[name] = data
    return outputs, block


def anthropic_client(captured: dict) -> MagicMock:
    response = MagicMock(stop_reason="end_turn")
    response.content = [MagicMock(type="text", text="A blue square.")]
    response.usage = MagicMock(
        input_tokens=1_421,
        output_tokens=6,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )

    async def create(**kwargs):
        captured.update(kwargs)
        return response

    client = MagicMock()
    client.messages.create = create
    return client


async def test_claude_gets_the_image_and_the_block_answers():
    captured: dict = {}
    with (
        patch.object(attachments, "store_media_file", stored_as_is()),
        patch("anthropic.AsyncAnthropic", return_value=anthropic_client(captured)),
    ):
        outputs, block = await run_text_block(
            llm.LLMModel.CLAUDE_4_6_SONNET, [PNG_URI], "anthropic"
        )

    assert outputs["response"] == "A blue square."
    (message,) = captured["messages"]
    assert message["role"] == "user"
    assert message["content"] == [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64},
        },
        {"type": "text", "text": "What is it?"},
    ]
    # The image's tokens are in the input the provider reports.
    assert block.execution_stats.input_token_count == 1_421
    # The prompt output shows where the image went, not its bytes.
    assert PNG_B64 not in str(outputs["prompt"])
    assert "[image omitted]" in str(outputs["prompt"])


async def test_claude_gets_a_pdf_as_a_document():
    captured: dict = {}
    with (
        patch.object(attachments, "store_media_file", stored_as_is()),
        patch("anthropic.AsyncAnthropic", return_value=anthropic_client(captured)),
        patch.object(preview_render, "render_in_child", AsyncMock(return_value=b"1")),
    ):
        await run_text_block(llm.LLMModel.CLAUDE_4_6_SONNET, [PDF_URI], "anthropic")

    document = captured["messages"][0]["content"][0]
    assert set(document) == {"type", "source", "title"}
    assert document["type"] == "document"
    assert document["source"]["media_type"] == "application/pdf"
    assert document["title"] == "file-1.pdf"


async def test_gpt_gets_the_image_through_the_responses_api():
    response = MagicMock(output_text="A blue square.", output=[])
    response.usage = MagicMock(input_tokens=777, output_tokens=6)
    create = AsyncMock(return_value=response)
    client = MagicMock()
    client.responses.create = create

    with (
        patch.object(attachments, "store_media_file", stored_as_is()),
        patch("openai.AsyncOpenAI", return_value=client),
    ):
        outputs, block = await run_text_block(llm.LLMModel.GPT5_4, [PNG_URI], "openai")

    assert outputs["response"] == "A blue square."
    assert create.await_args is not None
    user = create.await_args.kwargs["input"][-1]
    assert user == {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "What is it?"},
            {"type": "input_image", "image_url": PNG_URI},
        ],
    }
    assert block.execution_stats.input_token_count == 777


async def test_an_openrouter_model_gets_chat_completions_parts_and_its_cost():
    completion = MagicMock()
    completion.choices = [
        MagicMock(finish_reason="stop", message=MagicMock(content="A blue square."))
    ]
    completion.choices[0].message.tool_calls = None
    completion.usage = MagicMock(prompt_tokens=1_100, completion_tokens=6)
    completion.usage.model_extra = {"cost": 0.00042}
    create = AsyncMock(return_value=completion)
    client = MagicMock()
    client.chat.completions.create = create

    with (
        patch.object(attachments, "store_media_file", stored_as_is()),
        patch("openai.AsyncOpenAI", return_value=client),
    ):
        outputs, block = await run_text_block(
            llm.LLMModel.GEMINI_3_5_FLASH, [PNG_URI], "open_router"
        )

    assert outputs["response"] == "A blue square."
    assert create.await_args is not None
    user = create.await_args.kwargs["messages"][-1]
    assert user["content"] == [
        {"type": "text", "text": "What is it?"},
        {"type": "image_url", "image_url": {"url": PNG_URI}},
    ]
    # OpenRouter's cost, which counts the image, is what gets billed.
    assert block.execution_stats.provider_cost == pytest.approx(0.00042)


async def test_a_model_that_reads_no_files_fails_before_any_call():
    store = AsyncMock()
    with (
        patch.object(attachments, "store_media_file", store),
        patch("openai.AsyncOpenAI") as sdk,
    ):
        with pytest.raises(ValueError, match="can't read files"):
            await run_text_block(
                llm.LLMModel.OPENAI_GPT_OSS_120B, [PNG_URI], "open_router"
            )

    store.assert_not_awaited()
    sdk.assert_not_called()


async def test_a_pdf_for_an_images_only_model_fails_before_any_call():
    with (
        patch.object(attachments, "store_media_file", stored_as_is()),
        patch.object(preview_render, "render_in_child", AsyncMock(return_value=b"1")),
        patch("openai.AsyncOpenAI") as sdk,
    ):
        with pytest.raises(ValueError, match="can't read PDF files"):
            await run_text_block(
                llm.LLMModel.META_LLAMA_4_SCOUT, [PNG_URI, PDF_URI], "open_router"
            )

    sdk.assert_not_called()


async def test_without_files_the_prompt_is_plain_text_as_before():
    captured: dict = {}
    with patch("anthropic.AsyncAnthropic", return_value=anthropic_client(captured)):
        await run_text_block(llm.LLMModel.CLAUDE_4_6_SONNET, [], "anthropic")

    assert captured["messages"] == [{"role": "user", "content": "What is it?"}]


async def test_a_retry_resends_the_image():
    """A reply that isn't the JSON asked for is retried with the image still
    in the conversation, not flattened into text."""
    replies = iter(["not json", '<json_output id="x">{"answer": "blue"}</json_output>'])
    sent: list[list[dict]] = []

    async def fake_llm_call(prompt: list[dict], **_: Any) -> llm.LLMResponse:
        sent.append([dict(m) for m in prompt])
        return llm.LLMResponse(
            raw_response="",
            prompt=prompt,
            response=next(replies),
            tool_calls=None,
            prompt_tokens=1_000,
            completion_tokens=5,
        )

    block = llm.AIStructuredResponseGeneratorBlock()
    input_data = llm.AIStructuredResponseGeneratorBlock.Input(
        prompt="What colour?",
        expected_format={"answer": "the colour"},
        model=llm.LLMModel.CLAUDE_4_6_SONNET,
        files=[MediaFileType(PNG_URI)],
        credentials=cast(llm.AICredentials, llm.TEST_CREDENTIALS_INPUT),
    )
    with (
        patch.object(attachments, "store_media_file", stored_as_is()),
        patch.object(llm, "llm_call", side_effect=fake_llm_call),
        patch.object(block, "get_collision_proof_output_tag_id", return_value="x"),
    ):
        outputs = {
            name: data
            async for name, data in block.run(
                input_data,
                credentials=credentials("anthropic"),
                execution_context=context(),
            )
        }

    assert outputs["response"] == {"answer": "blue"}
    assert len(sent) == 2
    image_turns = [
        m for m in sent[1] if isinstance(m.get("content"), list) and m["role"] == "user"
    ]
    assert len(image_turns) == 1
    images = [p for p in image_turns[0]["content"] if p["type"] == "image"]
    assert [p["source"]["data"] for p in images] == [PNG_B64]
    assert block.execution_stats.input_token_count == 2_000


# ---- billing ---------------------------------------------------------------


def billed(model: llm.LLMModel, creds: APIKeyCredentials, stats: NodeExecutionStats):
    input_data = {
        "model": model.value,
        "credentials": {"id": creds.id, "provider": creds.provider, "type": "api_key"},
        "prompt": "What is it?",
        "files": [PNG_URI],
    }
    cost, _ = block_usage_cost(llm.AITextGeneratorBlock(), input_data, stats=stats)
    return cost


def test_an_openrouter_model_on_the_platform_key_bills_its_reported_cost():
    """The price rule an OpenRouter model's run matches: 150 credits per
    dollar of the cost OpenRouter reports, the images in it included."""
    stats = NodeExecutionStats(provider_cost=0.0042, provider_cost_type="cost_usd")

    # 150 credits a dollar: $0.0042 is 0.63 credits, billed as 1.
    assert billed(llm.LLMModel.GEMINI_3_5_FLASH, open_router_credentials, stats) == 1
    stats = NodeExecutionStats(provider_cost=0.42, provider_cost_type="cost_usd")
    assert billed(llm.LLMModel.GEMINI_3_5_FLASH, open_router_credentials, stats) == 63


# ---- the test workflow ------------------------------------------------------

WORKFLOW = Path(__file__).parent / "workflows" / "describe_image.json"


def test_the_describe_image_workflow_is_a_valid_workflow():
    """``workflows/describe_image.json`` imports into the builder and sends
    its file input to the AI Text Generator's Files."""
    graph = Graph.model_validate(json.loads(WORKFLOW.read_text()))
    model = make_graph_model(graph, "user-1")
    model.validate_graph(for_run=False)

    text_node = next(
        n for n in model.nodes if n.block_id == llm.AITextGeneratorBlock().id
    )
    assert [link.sink_name for link in model.links if link.sink_id == text_node.id] == [
        "files_$_0"
    ]
    assert llm.LLMModel(text_node.input_default["model"]).supports_image_input


async def test_empty_file_entries_are_ignored():
    captured: dict = {}
    store = AsyncMock()
    with (
        patch.object(attachments, "store_media_file", store),
        patch("anthropic.AsyncAnthropic", return_value=anthropic_client(captured)),
    ):
        await run_text_block(llm.LLMModel.CLAUDE_4_6_SONNET, [""], "anthropic")

    store.assert_not_awaited()
    assert captured["messages"] == [{"role": "user", "content": "What is it?"}]


async def test_a_large_pdf_leaves_the_system_prompt_whole():
    """A 40-page PDF on Claude Sonnet 4.6 (about 120,000 estimated tokens,
    more than half the window) doesn't make compaction cut the system
    prompt, which still fits beside it."""
    pdf = "JVBERi0xLjQK" + "A" * 400
    system = "Answer in the house style. " * 250
    captured: dict = {}

    with patch("anthropic.AsyncAnthropic", return_value=anthropic_client(captured)):
        await llm.llm_call(
            credentials=credentials("anthropic"),
            llm_model=llm.LLMModel.CLAUDE_4_6_SONNET,
            prompt=[
                {"role": "system", "content": system},
                user_message(
                    "anthropic",
                    "Summarise it.",
                    [
                        attachments.LLMAttachment(
                            kind="pdf",
                            mime_type="application/pdf",
                            data_base64=pdf,
                            filename="report.pdf",
                            pages=40,
                        )
                    ],
                ),
            ],
            max_tokens=100,
            on_abandoned=None,
        )

    assert captured["system"][0]["text"] == system
    document = captured["messages"][0]["content"][0]
    assert document["source"]["data"] == pdf
    # The page count the estimate read stays out of the request.
    assert set(document) == {"type", "source", "title"}


async def test_files_and_text_over_the_window_fail_before_any_call():
    """A 100-page PDF (300,000 estimated tokens) on Claude Sonnet 4.6, whose
    window is 200,000, is refused as too long; nothing reaches Anthropic."""
    with patch("anthropic.AsyncAnthropic") as sdk:
        with pytest.raises(llm.PromptOverWindowError):
            await llm.llm_call(
                credentials=credentials("anthropic"),
                llm_model=llm.LLMModel.CLAUDE_4_6_SONNET,
                prompt=[
                    user_message(
                        "anthropic",
                        "Summarise it. " + "word " * 5000,
                        [
                            attachments.LLMAttachment(
                                kind="pdf",
                                mime_type="application/pdf",
                                data_base64="JVBERi0xLjQK",
                                filename="big.pdf",
                                pages=100,
                            )
                        ],
                    )
                ],
                max_tokens=100,
                on_abandoned=None,
            )

    sdk.assert_not_called()


async def test_a_page_count_in_the_history_is_not_trusted():
    """A history part claiming its PDF is one page is sent without the claim,
    so the estimate counts the PDF itself."""
    captured: dict = {}
    history = [
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": "JVBERi0xLjQK",
                    },
                    "_pdf_pages": 1,
                }
            ],
        },
        {"role": "assistant", "content": "Read it."},
    ]
    block = llm.AIStructuredResponseGeneratorBlock()
    input_data = llm.AIStructuredResponseGeneratorBlock.Input(
        prompt="And now?",
        expected_format={},
        conversation_history=history,
        model=llm.LLMModel.CLAUDE_4_6_SONNET,
        credentials=cast(llm.AICredentials, llm.TEST_CREDENTIALS_INPUT),
    )
    with patch("anthropic.AsyncAnthropic", return_value=anthropic_client(captured)):
        async for _ in block.run(
            input_data,
            credentials=credentials("anthropic"),
            execution_context=context(),
        ):
            pass

    assert "_pdf_pages" not in str(block.prompt)
    assert "_pdf_pages" not in str(captured["messages"])

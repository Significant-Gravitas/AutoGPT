"""The scripted model, spoken to through the clients the platform itself uses.

The Anthropic client parses a Messages stream as the Claude Agent SDK's CLI
does, and the OpenAI client is the baseline engine's own. A script that round
trips through both is one the copilot can follow.
"""

import asyncio
import hashlib
import json
import logging
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Literal

import anthropic
import openai
import pytest
from graphiti_core.embedder import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.embedder.client import EMBEDDING_DIM
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.prompts.extract_edges import ExtractedEdges
from graphiti_core.prompts.extract_nodes import ExtractedEntities
from graphiti_core.prompts.models import Message
from pydantic import BaseModel, Field
from scripted_model import messages as messages_dialect
from scripted_model import server as scripted_server
from scripted_model.journal import MAX_RESULT_CHARS, fingerprint
from scripted_model.planner import Reply
from scripted_model.responses import ResponseError
from scripted_model.responses import response as structured_response
from scripted_model.scripts import ScriptError, Usage, parse_script, typed_marker

from backend.copilot.graphiti.llm_client import GraphitiOpenAIClient

JOURNEY_SCRIPTS = (
    Path(__file__).resolve().parents[2]
    / "frontend/src/playwright/journeys/model-scripts"
)
SONNET = "anthropic/claude-sonnet-5-6"

LOOKUP = {
    "title": "Haiku lookup",
    "turns": [
        {
            "text": "Let me check your library first.",
            "tool_calls": [{"name": "find_library_agent", "input": {"query": "haiku"}}],
            "usage": {
                "input_tokens": 3000,
                "output_tokens": 40,
                "cache_read_input_tokens": 20000,
                "cache_creation_input_tokens": 1000,
            },
        },
        {
            "expect_tool_results": [
                {"tool": "find_library_agent", "contains": "No agents"}
            ],
            "text": "You have none yet.",
            "usage": {"input_tokens": 3100, "output_tokens": 8},
        },
    ],
}
SDK_TOOLS = [
    {
        "name": "mcp__copilot__find_library_agent",
        "description": "Search the user's library.",
        "input_schema": {"type": "object"},
    }
]
CHAT_TOOLS = [
    {
        "type": "function",
        "function": {"name": "find_library_agent", "parameters": {"type": "object"}},
    }
]
HELD_TEXT = "One two three four five six"
HELD = {
    "turns": [
        {
            "text": HELD_TEXT,
            "usage": {"input_tokens": 100, "output_tokens": 6},
            "stream": {"chunk_words": 1, "delay_ms": 0, "hold_after_words": 2},
        }
    ]
}


class StructuredSummary(BaseModel):
    label: str
    count: int = Field(ge=1)


class StructuredExtraction(BaseModel):
    entities: list[str]
    summary: StructuredSummary
    accepted: bool


class ConstrainedExtraction(BaseModel):
    kind: Literal["fixed"]
    status: Literal["ready", "waiting"]
    labels: list[str] = Field(min_length=1)
    code: str = Field(min_length=2)
    score: int | None
    ratio: float = Field(ge=0.25)


class MaximumConstrainedExtraction(BaseModel):
    integer: int = Field(le=-1, multiple_of=2)
    number: float = Field(le=-0.25, multiple_of=0.5)


class ExclusiveConstrainedExtraction(BaseModel):
    integer: int = Field(gt=0, lt=3, multiple_of=2)
    number: float = Field(gt=0.25, lt=0.75, multiple_of=0.25)
    negative: int = Field(lt=-1, multiple_of=2)


def test_messages_follow_the_script_through_a_tool_round(scripted_model):
    scripted_model.add_script("lookup", LOOKUP)
    client = _anthropic(scripted_model)
    # The CLI marks its cached prefix; an hour-long one prices writes higher.
    system = [
        {
            "type": "text",
            "text": "You are AutoPilot.",
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }
    ]
    messages = [
        {"role": "user", "content": "Any haiku agent? [[script:lookup#sdk-run]]"}
    ]

    first = _stream(client, messages, system)
    call = first.content[1]
    assert first.content[0].text == "Let me check your library first."
    assert (call.name, call.input) == (
        "mcp__copilot__find_library_agent",
        {"query": "haiku"},
    )
    assert first.stop_reason == "tool_use"
    assert (
        first.usage.input_tokens,
        first.usage.output_tokens,
        first.usage.cache_read_input_tokens,
        first.usage.cache_creation.ephemeral_1h_input_tokens,
    ) == (3000, 40, 20000, 1000)

    messages += [
        {"role": "assistant", "content": [b.model_dump() for b in first.content]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": "No agents match 'haiku'.",
                }
            ],
        },
    ]
    second = _stream(client, messages, system)
    assert [b.text for b in second.content] == ["You have none yet."]
    assert second.stop_reason == "end_turn"

    first_entry, second_entry = scripted_model.journal(nonce="sdk-run")
    assert first_entry["cost_usd"] == pytest.approx(
        (3000 * 2 + 40 * 10 + 20000 * 0.1 + 1000 * 4.0) / 1_000_000
    )
    assert second_entry["checks"] == [
        {"what": "find_library_agent result", "ok": True, "detail": "matched"}
    ]
    assert first_entry["completed"] and second_entry["completed"]


def test_the_journal_keeps_a_long_tool_results_start_and_its_whole_length(
    scripted_model,
):
    scripted_model.add_script("lookup", LOOKUP)
    client = _anthropic(scripted_model)
    messages = [
        {"role": "user", "content": "Any haiku agent? [[script:lookup#long-result]]"}
    ]
    first = _stream(client, messages)
    result = "No agents match 'haiku'. " * 2000
    messages += [
        {"role": "assistant", "content": [b.model_dump() for b in first.content]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": first.content[1].id,
                    "content": result,
                }
            ],
        },
    ]
    _stream(client, messages)

    [journaled] = scripted_model.journal(nonce="long-result")[1]["tool_results"]
    assert journaled["chars"] == len(result) > MAX_RESULT_CHARS
    assert journaled["content"] == result[:MAX_RESULT_CHARS]


def test_chat_completions_follow_the_script_and_bill_like_openrouter(
    scripted_model,
):
    scripted_model.add_script("lookup", LOOKUP)
    client = _openai(scripted_model)
    messages: list[dict] = [
        {"role": "user", "content": "Any haiku agent? [[script:lookup#chat-run]]"}
    ]

    text, calls, usage = _stream_chat(client, messages)
    assert text == "Let me check your library first."
    assert [(c["name"], json.loads(c["arguments"])) for c in calls] == [
        ("find_library_agent", {"query": "haiku"})
    ]
    assert (usage.prompt_tokens, usage.completion_tokens) == (24000, 40)
    # No cache marker asked for an hour, so the write is a five-minute one.
    assert usage.model_extra["cost"] == pytest.approx(
        (3000 * 2 + 40 * 10 + 20000 * 0.1 + 1000 * 2.5) / 1_000_000
    )

    messages += [
        {
            "role": "assistant",
            "content": text,
            "tool_calls": [
                {
                    "id": calls[0]["id"],
                    "type": "function",
                    "function": {
                        "name": calls[0]["name"],
                        "arguments": calls[0]["arguments"],
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": calls[0]["id"],
            "content": "No agents match 'haiku'.",
        },
    ]
    text, calls, _ = _stream_chat(client, messages)
    assert (text, calls) == ("You have none yet.", [])
    assert scripted_model.journal(nonce="chat-run")[-1]["checks"][0]["ok"]


def test_responses_parse_returns_schema_valid_structured_output(scripted_model, caplog):
    caplog.set_level(logging.INFO, logger="scripted_model")
    response = _openai(scripted_model).responses.parse(
        model="gpt-6-luna",
        input=[
            {
                "role": "user",
                "content": "Extract entities. [[script:lookup#memory-side-call]]",
            }
        ],
        text_format=StructuredExtraction,
        reasoning={"effort": "none"},
    )

    content = response.output[0].content[0]
    assert content.parsed == StructuredExtraction(
        entities=[],
        summary=StructuredSummary(label="", count=1),
        accepted=False,
    )
    assert json.loads(response.output_text) == content.parsed.model_dump()
    assert response.usage is not None
    assert response.usage.total_tokens > 0

    (entry,) = scripted_model.journal()
    assert entry["kind"] == "side_call"
    assert entry["dialect"] == "openai-responses"
    assert entry["completed"]
    assert scripted_model.journal(nonce="memory-side-call") == []
    assert "openai-responses side call (gpt-6-luna)" in caplog.messages


def test_responses_parse_honors_supported_schema_constraints(scripted_model):
    response = _openai(scripted_model).responses.parse(
        model="gpt-6-luna",
        input="Extract constrained values.",
        text_format=ConstrainedExtraction,
    )

    assert response.output_parsed == ConstrainedExtraction(
        kind="fixed",
        status="ready",
        labels=[""],
        code="xx",
        score=0,
        ratio=0.25,
    )


def test_responses_parse_honors_numeric_constraints(scripted_model):
    response = _openai(scripted_model).responses.parse(
        model="gpt-6-luna",
        input="Extract upper-bounded values.",
        text_format=MaximumConstrainedExtraction,
    )

    assert response.output_parsed == MaximumConstrainedExtraction(
        integer=-2,
        number=-0.5,
    )


def test_responses_parse_honors_exclusive_numeric_constraints(scripted_model):
    response = _openai(scripted_model).responses.parse(
        model="gpt-6-luna",
        input="Extract exclusively bounded values.",
        text_format=ExclusiveConstrainedExtraction,
    )

    assert response.output_parsed == ExclusiveConstrainedExtraction(
        integer=2,
        number=0.5,
        negative=-2,
    )


def test_responses_rejects_unsatisfiable_numeric_constraints():
    with pytest.raises(ResponseError, match="no value satisfying its constraints"):
        structured_response(
            {
                "model": "gpt-6-luna",
                "text": {
                    "format": {
                        "schema": {
                            "type": "object",
                            "properties": {
                                "value": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": 1,
                                    "multipleOf": 2,
                                }
                            },
                            "required": ["value"],
                        }
                    }
                },
            }
        )


def test_responses_rejects_unsatisfiable_exclusive_numeric_constraints():
    with pytest.raises(ResponseError, match="no value"):
        structured_response(
            {
                "model": "gpt-6-luna",
                "text": {
                    "format": {
                        "schema": {
                            "type": "object",
                            "properties": {
                                "value": {
                                    "type": "integer",
                                    "exclusiveMinimum": 0,
                                    "exclusiveMaximum": 1,
                                }
                            },
                            "required": ["value"],
                        }
                    }
                },
            }
        )


def test_responses_rejects_a_non_object_body(scripted_model):
    request = urllib.request.Request(
        f"{scripted_model.url}/api/v1/responses",
        data=b"[]",
        headers={"Content-Type": "application/json"},
    )

    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request, timeout=5)

    assert refused.value.code == 400
    assert "body is not a JSON object" in refused.value.read().decode()


def test_responses_rejects_a_non_string_required_key(scripted_model):
    request = urllib.request.Request(
        f"{scripted_model.url}/api/v1/responses",
        data=json.dumps(
            {
                "model": "gpt-6-luna",
                "text": {
                    "format": {
                        "schema": {
                            "type": "object",
                            "properties": {},
                            "required": [[]],
                        }
                    }
                },
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )

    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request, timeout=5)

    assert refused.value.code == 400
    assert "required property [] has no schema" in refused.value.read().decode()


def test_responses_preserve_large_numeric_minimums():
    minimum = 10**400
    _, output_text = structured_response(
        {
            "model": "gpt-6-luna",
            "text": {
                "format": {
                    "schema": {
                        "type": "object",
                        "properties": {"value": {"type": "number", "minimum": minimum}},
                        "required": ["value"],
                    }
                }
            },
        }
    )

    assert json.loads(output_text) == {"value": minimum}


def test_graphiti_client_parses_its_real_extraction_schemas(scripted_model):
    nodes, edges = asyncio.run(_graphiti_extract(scripted_model.url))

    assert nodes == {"extracted_entities": []}
    assert edges == {"edges": []}
    assert [entry["dialect"] for entry in scripted_model.journal()] == [
        "openai-responses",
        "openai-responses",
    ]


def test_embeddings_return_graphiti_sized_vectors(scripted_model, caplog):
    caplog.set_level(logging.INFO, logger="scripted_model")
    response = _openai(scripted_model).embeddings.create(
        model="text-embedding-3-small",
        input=["today", "tomorrow"],
    )

    assert [item.index for item in response.data] == [0, 1]
    assert all(len(item.embedding) == 1536 for item in response.data)
    assert all(any(value != 0 for value in item.embedding) for item in response.data)

    graphiti_embedding = asyncio.run(_graphiti_embedding(scripted_model.url))
    assert len(graphiti_embedding) == EMBEDDING_DIM

    entries = scripted_model.journal()
    assert [entry["dialect"] for entry in entries] == [
        "openai-embeddings",
        "openai-embeddings",
    ]
    assert all(entry["kind"] == "side_call" for entry in entries)
    assert all(entry["completed"] for entry in entries)
    assert (
        caplog.messages.count("openai-embeddings side call (text-embedding-3-small)")
        == 2
    )


def test_a_failed_expectation_is_recorded_with_what_the_tool_said(scripted_model):
    scripted_model.add_script("lookup", LOOKUP)
    messages = [
        {"role": "user", "content": "[[script:lookup#failed-check]]"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "x__find_library_agent"}
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": "Search is down.",
                    "is_error": True,
                }
            ],
        },
    ]
    _stream(_anthropic(scripted_model), messages)
    (entry,) = scripted_model.journal(nonce="failed-check")
    assert entry["checks"] == [
        {
            "what": "find_library_agent result",
            "ok": False,
            "detail": "'find_library_agent' returned is_error=True: Search is down.",
        }
    ]


def test_a_follow_up_message_gets_the_next_turn(scripted_model):
    """A message the user queued while a turn ran arrives after that turn's
    answer, and the script's next turn answers it."""
    scripted_model.add_script(
        "follow-up",
        {
            "turns": [
                {
                    "text": "First answer.",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
                {
                    "expect_user_text": "one more thing",
                    "text": "Second answer.",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            ]
        },
    )
    client = _anthropic(scripted_model)
    for nonce, follow_up in (("asked", "And one more thing?"), ("forgot", "Thanks!")):
        messages = [
            {"role": "user", "content": f"[[script:follow-up#{nonce}]]"},
            {"role": "assistant", "content": "First answer."},
            {"role": "user", "content": follow_up},
        ]
        assert [b.text for b in _stream(client, messages).content] == ["Second answer."]

    (asked,) = scripted_model.journal(nonce="asked")
    (forgot,) = scripted_model.journal(nonce="forgot")
    assert asked["checks"] == [
        {"what": "user message", "ok": True, "detail": "matched"}
    ]
    assert forgot["checks"] == [
        {"what": "user message", "ok": False, "detail": "the user said: 'Thanks!'"}
    ]


def test_a_message_with_its_own_marker_starts_that_script(scripted_model):
    """After a stopped turn the platform either resumes the conversation or
    passes it on as text inside the next message. A message with a marker of
    its own starts that script's first turn either way, and the script's tool
    rounds count from that message."""
    scripted_model.add_script(
        "stopped",
        {
            "turns": [
                {
                    "text": "A long answer that was stopped.",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            ]
        },
    )
    scripted_model.add_script(
        "lookup",
        {
            **LOOKUP,
            "turns": [
                {**LOOKUP["turns"][0], "expect_user_text": "Shorter"},
                LOOKUP["turns"][1],
            ],
        },
    )
    client = _anthropic(scripted_model)
    first_message = "[[script:stopped#first]] Tell me everything."
    resumed = [
        {"role": "user", "content": first_message},
        {"role": "assistant", "content": "A long answer"},
        {
            "role": "user",
            "content": "[[script:lookup#resumed]] Shorter, please."
            + _recalled(first_message),
        },
    ]
    as_text = [
        {
            "role": "user",
            "content": (
                "<conversation_history>\n"
                f"User: {first_message}\n"
                "You responded: A long answer\n"
                "</conversation_history>\n\n"
                "Now, the user says:\n[[script:lookup#as-text]] Shorter, please."
                + _recalled(first_message)
            ),
        }
    ]

    first = _stream(client, resumed)
    assert first.content[0].text == "Let me check your library first."
    assert _stream(client, as_text).content[0].text == (
        "Let me check your library first."
    )
    text, calls, _ = _stream_chat(
        _openai(scripted_model),
        [{**as_text[0], "content": as_text[0]["content"].replace("as-text", "chat")}],
    )
    assert (text, [c["name"] for c in calls]) == (
        "Let me check your library first.",
        ["find_library_agent"],
    )
    tool_round = [
        {"role": "assistant", "content": [b.model_dump() for b in first.content]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": first.content[1].id,
                    "content": "No agents match 'haiku'.",
                }
            ],
        },
    ]
    assert [b.text for b in _stream(client, resumed + tool_round).content] == [
        "You have none yet."
    ]

    assert [
        (e["script"], e["turn"], [c["ok"] for c in e["checks"]])
        for nonce in ("resumed", "as-text", "chat")
        for e in scripted_model.journal(nonce=nonce)
    ] == [
        ("lookup", 1, [True]),
        ("lookup", 2, [True]),
        ("lookup", 1, [True]),
        ("lookup", 1, [True]),
    ]
    assert scripted_model.journal(nonce="first") == []


def test_a_marker_the_platform_quotes_into_a_message_does_not_count(scripted_model):
    """The platform appends recalled memories to a user message in a
    <memory_context> block. They can quote an earlier message, of this chat
    or another, marker and all; only the user's own words pick the script."""
    scripted_model.add_script(
        "follow-up",
        {
            "turns": [
                {
                    "text": "First answer.",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
                {
                    "text": "Second answer.",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            ]
        },
    )
    scripted_model.add_script(
        "quick",
        {
            "turns": [
                {"text": "Hello.", "usage": {"input_tokens": 1, "output_tokens": 1}}
            ]
        },
    )
    client = _anthropic(scripted_model)
    first_message = "[[script:follow-up#own]] Tell me about today."
    follow_up = [
        {"role": "user", "content": first_message},
        {"role": "assistant", "content": "First answer."},
        {"role": "user", "content": "And tomorrow?" + _recalled(first_message)},
    ]
    other_chat = [
        {
            "role": "user",
            "content": "[[script:quick#mine]] Hi"
            + _recalled("[[script:follow-up#other]] Tell me about today."),
        }
    ]

    assert [b.text for b in _stream(client, follow_up).content] == ["Second answer."]
    assert [b.text for b in _stream(client, other_chat).content] == ["Hello."]
    assert [(e["script"], e["turn"]) for e in scripted_model.journal(nonce="own")] == [
        ("follow-up", 2)
    ]
    assert [(e["script"], e["turn"]) for e in scripted_model.journal(nonce="mine")] == [
        ("quick", 1)
    ]
    assert scripted_model.journal(nonce="other") == []


@pytest.mark.parametrize(
    "text, expected",
    [
        # A recalled message holding the very tag that recalls it.
        (
            "[[script:quick]] <memory_context><memory_context>quoted"
            "</memory_context> [[script:other]]</memory_context>",
            "quick",
        ),
        # Blocks side by side, and one inside a block of another name.
        (
            "[[script:quick]] <memory_context>[[script:a]]</memory_context> "
            "<session_context><memory_context>[[script:b]]</memory_context> "
            "[[script:c]]</session_context>",
            "quick",
        ),
        # Typed after a block, the user's marker is still the newest.
        ("<memory_context>[[script:a]]</memory_context> [[script:quick]]", "quick"),
        # A tag that never closes is text, and so is a stray closing tag.
        ("[[script:a]] <memory_context> [[script:quick]]", "quick"),
        ("[[script:a]] </memory_context> [[script:quick]]", "quick"),
        ("<memory_context>[[script:a]]</memory_context>", None),
    ],
)
def test_a_marker_counts_only_outside_the_platform_s_tagged_blocks(text, expected):
    marker = typed_marker(text)
    assert (marker.script if marker else None) == expected


def test_a_request_the_script_cannot_answer_fails_with_the_reason(scripted_model):
    scripted_model.add_script("lookup", LOOKUP)
    client = _anthropic(scripted_model)
    one_round = [
        {"role": "user", "content": "[[script:lookup]]"},
        {"role": "assistant", "content": "Looking."},
        {"role": "user", "content": "And?"},
        {"role": "assistant", "content": "None."},
        {"role": "user", "content": "Once more?"},
    ]
    cases = [
        ("hello", SDK_TOOLS, "no [[script:<name>]] marker"),
        (
            "[[script:nope]]",
            SDK_TOOLS,
            "no script named 'nope'; known scripts: ['lookup']",
        ),
        (
            "[[script:lookup]]",
            [{**SDK_TOOLS[0], "name": "mcp__copilot__other"}],
            "did not offer",
        ),
        (one_round, SDK_TOOLS, "has 2 turn(s), but the platform asked for turn 3"),
    ]
    for content, tools, reason in cases:
        messages = (
            content
            if isinstance(content, list)
            else [{"role": "user", "content": content}]
        )
        with pytest.raises(anthropic.BadRequestError, match=re.escape(reason)):
            client.messages.create(
                model=SONNET, max_tokens=64, messages=messages, tools=tools
            )

    malformed = urllib.request.Request(
        f"{scripted_model.url}/api/v1/messages",
        data=json.dumps({"messages": ["not an object"]}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(malformed, timeout=5)
    assert refused.value.code == 400
    assert "malformed request" in refused.value.read().decode()

    with pytest.raises(openai.BadRequestError, match="no script named 'nope'"):
        _openai(scripted_model).chat.completions.create(
            model=SONNET,
            messages=[{"role": "user", "content": "[[script:nope]]"}],
            tools=CHAT_TOOLS,
        )
    assert [e["kind"] for e in scripted_model.journal()] == ["error"] * 5


def test_a_side_call_gets_the_script_title(scripted_model):
    scripted_model.add_script("lookup", LOOKUP)
    client = _openai(scripted_model)

    titled = client.chat.completions.create(
        model="anthropic/claude-haiku-4-5",
        messages=[{"role": "user", "content": "Title: [[script:lookup#side]]"}],
    )
    untitled = client.chat.completions.create(
        model="anthropic/claude-haiku-4-5",
        messages=[{"role": "user", "content": "Title this chat."}],
    )
    # The platform's title request quotes the chat's first message in a tag.
    quoted = client.chat.completions.create(
        model="anthropic/claude-haiku-4-5",
        messages=[
            {
                "role": "user",
                "content": "Here is the conversation that you need to generate a "
                "title for. \n\n<conversation>\n[[script:lookup#quoted]] Any haiku "
                "agent?\n</conversation>\n\nRespond only with a 1-4 word title.",
            }
        ],
    )

    assert titled.choices[0].message.content == "Haiku lookup"
    assert untitled.choices[0].message.content == "Scripted reply"
    assert quoted.choices[0].message.content == "Haiku lookup"
    assert titled.usage.model_extra["cost"] == pytest.approx((200 * 1 + 10 * 5) / 1e6)
    assert scripted_model.journal(nonce="side")[0]["kind"] == "side_call"
    assert scripted_model.journal(nonce="quoted")[0]["kind"] == "side_call"


def test_the_journal_names_the_key_a_request_used_but_never_keeps_it(
    scripted_model,
):
    """A journey finds the calls made with a key its user saved, e.g. an AI
    block run with the user's own Anthropic key, by the key's fingerprint."""
    users_key = "sk-ant-journey-key-0123456789"  # pragma: allowlist secret
    block_client = anthropic.Anthropic(
        base_url=f"{scripted_model.url}/api", api_key=users_key, max_retries=0
    )
    answer = block_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=64,
        messages=[{"role": "user", "content": "One line about the sea."}],
    )
    _openai(scripted_model).chat.completions.create(
        model="anthropic/claude-haiku-4-5",
        messages=[{"role": "user", "content": "Title this chat."}],
    )
    _openai(scripted_model).embeddings.create(
        model="text-embedding-3-small", input=["the sea"]
    )

    assert [b.text for b in answer.content] == ["Scripted reply"]
    query = urllib.parse.urlencode({"credential": fingerprint(users_key)})
    with urllib.request.urlopen(
        f"{scripted_model.url}/__scripted__/journal?{query}", timeout=5
    ) as response:
        (entry,) = json.load(response)["entries"]
    assert (entry["dialect"], entry["kind"]) == ("anthropic", "side_call")
    assert entry["credential"] == hashlib.sha256(users_key.encode()).hexdigest()[:16]
    bearer = scripted_model.journal(credential=fingerprint("any"))
    assert [e["dialect"] for e in bearer] == ["openai", "openai-embeddings"]
    assert users_key not in json.dumps(scripted_model.journal())


def test_concurrent_runs_of_one_script_each_get_their_own_turns(scripted_model):
    """Every request carries its whole conversation, so runs sharing a script
    land on their own turns however their requests interleave."""
    scripted_model.add_script("lookup", LOOKUP)
    runs = 8
    # Every run's first turn happens before any run's second turn.
    between_turns = threading.Barrier(runs)
    failures: list[BaseException] = []

    def run(nonce: str) -> None:
        try:
            client = _anthropic(scripted_model)
            messages = [{"role": "user", "content": f"[[script:lookup#{nonce}]]"}]
            first = _stream(client, messages)
            between_turns.wait(timeout=10)
            call = first.content[1]
            messages += [
                {
                    "role": "assistant",
                    "content": [b.model_dump() for b in first.content],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": call.id,
                            "content": f"No agents for {nonce}.",
                        }
                    ],
                },
            ]
            _stream(client, messages)
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=run, args=(f"run-{i}",)) for i in range(runs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert failures == []
    for i in range(runs):
        entries = scripted_model.journal(nonce=f"run-{i}")
        assert [e["turn"] for e in entries] == [1, 2]
        assert entries[1]["tool_results"][0]["content"] == f"No agents for run-{i}."


@pytest.mark.parametrize("dialect", ["anthropic", "openai"])
def test_a_held_reply_waits_until_the_journey_releases_it(scripted_model, dialect):
    scripted_model.add_script("held", HELD)
    nonce = f"held-{dialect}"
    assert _held_then_released(scripted_model, dialect, nonce) == HELD_TEXT
    (entry,) = scripted_model.journal(nonce=nonce)
    assert entry["checks"] == [{"what": "held reply", "ok": True, "detail": "released"}]


def test_each_release_lets_one_held_reply_through(scripted_model):
    """A release sent before the hold lets the reply straight through, and a
    second held reply in the same run waits for a release of its own."""
    scripted_model.add_script("held", HELD)
    _release(scripted_model, "twice")
    messages = [{"role": "user", "content": "[[script:held#twice]]"}]
    assert _stream(_anthropic(scripted_model), messages).content[0].text == HELD_TEXT
    assert _held_then_released(scripted_model, "anthropic", "twice") == HELD_TEXT


def test_a_reply_nobody_releases_finishes_and_fails_its_check(
    scripted_model, monkeypatch
):
    monkeypatch.setattr(scripted_server, "HOLD_TIMEOUT_S", 0.2)
    scripted_model.add_script("held", HELD)
    messages = [{"role": "user", "content": "[[script:held#forgotten]]"}]
    assert _stream(_anthropic(scripted_model), messages).content[0].text == HELD_TEXT
    (entry,) = scripted_model.journal(nonce="forgotten")
    assert entry["checks"] == [
        {"what": "held reply", "ok": False, "detail": "not released in 0.2s"}
    ]


def test_a_hold_lets_out_the_whole_chunk_its_words_end_in():
    """With 3 words a chunk, a hold after 2 words still sends the first chunk
    whole, then waits before the next."""
    reply = Reply(
        text=HELD_TEXT,
        tool_calls=(),
        usage=Usage(input_tokens=1, output_tokens=1),
        chunk_words=3,
        hold_after_words=2,
    )
    deltas = [
        (event.data["delta"]["text"], event.hold)
        for event in messages_dialect.events(reply, SONNET)
        if event.name == "content_block_delta"
    ]
    assert deltas == [("One two three", False), (" four five six", True)]


def test_a_held_reply_needs_a_nonce_and_text_to_hold(scripted_model):
    scripted_model.add_script("held", HELD)
    with pytest.raises(anthropic.BadRequestError, match="names by nonce"):
        _stream(
            _anthropic(scripted_model), [{"role": "user", "content": "[[script:held]]"}]
        )
    too_short = {**HELD["turns"][0], "text": "One two"}
    with pytest.raises(ScriptError, match="would never hold"):
        parse_script("held", {"turns": [too_short]})


def test_a_turn_the_platform_sends_finds_its_script_in_the_system_prompt(
    scripted_model,
):
    """An expert's kickoff is a message the platform writes, so no marker can
    be typed into it. The journey puts one in the expert's writing sample,
    which the system prompt carries, and a marker the user typed still wins."""
    scripted_model.add_script("lookup", LOOKUP)
    scripted_model.add_script("held", HELD)
    kickoff = [{"role": "user", "content": "You were just hired."}]
    system = [
        {"type": "text", "text": "You are AutoPilot."},
        {"type": "text", "text": "Voice sample: > tidy [[script:lookup#in-soul]]"},
    ]

    reply = _stream(_anthropic(scripted_model), kickoff, system)
    assert reply.content[0].text == "Let me check your library first."
    text, calls, _ = _stream_chat(
        _openai(scripted_model),
        [
            {"role": "system", "content": "Voice: [[script:lookup#in-system]]"},
            *kickoff,
        ],
    )
    assert (text, [c["name"] for c in calls]) == (
        "Let me check your library first.",
        ["find_library_agent"],
    )
    typed = [{"role": "user", "content": "[[script:quick#typed]] Hi"}]
    scripted_model.add_script(
        "quick",
        {
            "turns": [
                {"text": "Hello.", "usage": {"input_tokens": 1, "output_tokens": 1}}
            ]
        },
    )
    assert _stream(_anthropic(scripted_model), typed, system).content[0].text == (
        "Hello."
    )

    assert [e["turn"] for e in scripted_model.journal(nonce="in-soul")] == [1]
    assert [e["turn"] for e in scripted_model.journal(nonce="in-system")] == [1]
    assert scripted_model.journal(nonce="typed")[0]["script"] == "quick"
    with pytest.raises(anthropic.BadRequestError, match="no \\[\\[script:<name>\\]\\]"):
        _stream(
            _anthropic(scripted_model),
            kickoff,
            [{"type": "text", "text": "No marker here."}],
        )


def test_a_tool_call_reads_its_argument_from_an_earlier_result(scripted_model):
    """A model reads an id out of what a tool returned and passes it on; a
    script does it with a pattern over that result."""
    scripted_model.add_script(
        "pause",
        {
            "turns": [
                {
                    "tool_calls": [
                        {"name": "find_library_agent", "input": {"query": "news"}}
                    ],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
                {
                    "tool_calls": [
                        {
                            "name": "find_library_agent",
                            "input": {
                                "query": {
                                    "$from_tool_result": {
                                        "tool": "find_library_agent",
                                        # Optional, so a match can leave the
                                        # group out.
                                        "pattern": '"schedule_id": "([^"]+)?"',
                                    }
                                },
                                "keep": ["as", "written"],
                            },
                        }
                    ],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            ]
        },
    )
    client = _anthropic(scripted_model)
    for nonce, result, expected in (
        ("found", '{"schedule_id": "sched-42", "name": "News"}', "sched-42"),
        # A match that leaves the group out reads nothing; a later one can.
        (
            "later",
            '{"schedule_id": "", "next": {"schedule_id": "sched-7"}}',
            "sched-7",
        ),
        ("empty", '{"schedule_id": "", "name": "News"}', None),
        ("missing", "No schedules.", None),
    ):
        messages = [{"role": "user", "content": f"[[script:pause#{nonce}]]"}]
        first = _stream(client, messages)
        messages += [
            {"role": "assistant", "content": [b.model_dump() for b in first.content]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": first.content[0].id,
                        "content": result,
                    }
                ],
            },
        ]
        if expected is None:
            with pytest.raises(anthropic.BadRequestError, match="none in this request"):
                _stream(client, messages)
            continue
        second = _stream(client, messages)
        assert second.content[0].input == {"query": expected, "keep": ["as", "written"]}

    for bad, reason in (
        ({"tool": "x", "pattern": "("}, "not a regular expression"),
        ({"tool": "x", "pattern": "no group"}, "needs a group"),
        ({"tool": "x"}, "missing \\['pattern'\\]"),
    ):
        turn = {
            "tool_calls": [{"name": "x", "input": {"id": {"$from_tool_result": bad}}}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        with pytest.raises(ScriptError, match=reason):
            parse_script("bad", {"turns": [turn]})


def test_a_capture_never_reads_an_earlier_turns_result(scripted_model):
    """A model reads the id out of what the tool just returned, never out of
    what an earlier turn's call to it returned, whose id may be stale."""
    usage = {"input_tokens": 1, "output_tokens": 1}
    find = {"name": "find_library_agent", "input": {"query": "news"}}
    capture = {
        "$from_tool_result": {
            "tool": "find_library_agent",
            "pattern": '"schedule_id": "([^"]+)"',
        }
    }
    scripted_model.add_script(
        "newest",
        {
            "turns": [
                {"tool_calls": [find], "usage": usage},
                {"tool_calls": [find], "usage": usage},
                {
                    "tool_calls": [
                        {"name": "find_library_agent", "input": {"query": capture}}
                    ],
                    "usage": usage,
                },
            ]
        },
    )
    client = _anthropic(scripted_model)
    for nonce, older, newer, expected in (
        ("newer", '{"schedule_id": "old"}', '{"schedule_id": "new"}', "new"),
        ("stale", '{"schedule_id": "old"}', "No schedules.", None),
    ):
        messages = [{"role": "user", "content": f"[[script:newest#{nonce}]]"}]
        for result in (older, newer):
            reply = _stream(client, messages)
            messages += [
                {
                    "role": "assistant",
                    "content": [b.model_dump() for b in reply.content],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": reply.content[0].id,
                            "content": result,
                        }
                    ],
                },
            ]
        if expected is None:
            with pytest.raises(anthropic.BadRequestError, match="none in this request"):
                _stream(client, messages)
            continue
        assert _stream(client, messages).content[0].input == {"query": expected}


@pytest.mark.parametrize(
    "path", sorted(JOURNEY_SCRIPTS.glob("*.json")), ids=lambda path: path.stem
)
def test_every_journey_script_is_valid(path: Path):
    parse_script(path.stem, json.loads(path.read_text(encoding="utf-8")))


def _recalled(earlier_message: str) -> str:
    """A <memory_context> block, as the platform appends recalled memories to
    a user message, quoting an earlier message."""
    return (
        "\n\n<memory_context>\n<temporal_context>\n"
        f"Earlier, the user said: {earlier_message}\n"
        "</temporal_context>\n</memory_context>"
    )


def _anthropic(server) -> anthropic.Anthropic:
    # Like the CLI: CHAT_BASE_URL without its /v1.
    return anthropic.Anthropic(
        base_url=f"{server.url}/api", api_key="any", max_retries=0
    )


def _openai(server) -> openai.OpenAI:
    return openai.OpenAI(base_url=f"{server.url}/api/v1", api_key="any", max_retries=0)


async def _graphiti_extract(base_url: str):
    client = GraphitiOpenAIClient(
        config=LLMConfig(
            api_key="any",
            model="gpt-6-luna",
            base_url=f"{base_url}/api/v1",
        )
    )
    try:
        nodes = await client.generate_response(
            [Message(role="user", content="Remember nothing from this turn.")],
            response_model=ExtractedEntities,
            prompt_name="extract_nodes.extract_message",
        )
        edges = await client.generate_response(
            [Message(role="user", content="Relate nothing from this turn.")],
            response_model=ExtractedEdges,
            prompt_name="extract_edges.edge",
        )
        return nodes, edges
    finally:
        await client.client.close()


async def _graphiti_embedding(base_url: str):
    embedder = OpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            api_key="any",
            embedding_model="text-embedding-3-small",
            base_url=f"{base_url}/api/v1",
        )
    )
    try:
        return await embedder.create("today")
    finally:
        await embedder.client.close()


def _stream(client: anthropic.Anthropic, messages: list[dict], system=None):
    extra = {"system": system} if system else {}
    with client.messages.stream(
        model=SONNET, max_tokens=1024, messages=messages, tools=SDK_TOOLS, **extra
    ) as stream:
        return stream.get_final_message()


def _texts_as_streamed(server, dialect: str, content: str):
    """The reply's text pieces, each as soon as it arrives."""
    messages = [{"role": "user", "content": content}]
    if dialect == "anthropic":
        with _anthropic(server).messages.stream(
            model=SONNET, max_tokens=1024, messages=messages, tools=SDK_TOOLS
        ) as stream:
            yield from stream.text_stream
        return
    chunks = _openai(server).chat.completions.create(
        model=SONNET, messages=messages, tools=CHAT_TOOLS, stream=True
    )
    for chunk in chunks:
        for choice in chunk.choices:
            if choice.delta.content:
                yield choice.delta.content


def _held_then_released(server, dialect: str, nonce: str) -> str:
    """Streams the run's reply, checks it stops at its hold until released,
    then releases it and returns the whole text. A failed check still
    releases the run, so no handler is left held open."""
    received: list[str] = []
    two_words = threading.Event()
    finished = threading.Event()

    def read() -> None:
        for piece in _texts_as_streamed(server, dialect, f"[[script:held#{nonce}]]"):
            received.append(piece)
            if len(received) == 2:
                two_words.set()
        finished.set()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    released = False
    try:
        assert two_words.wait(timeout=10)
        assert not finished.wait(timeout=0.5), "the reply should wait for its release"
        assert received == ["One", " two"]
        _release(server, nonce)
        released = True
        assert finished.wait(timeout=10)
    finally:
        if not released:
            _release(server, nonce)
        reader.join(timeout=10)
    return "".join(received)


def _release(server, nonce: str) -> None:
    release = urllib.request.Request(
        f"{server.url}/__scripted__/release?nonce={nonce}", data=b"", method="POST"
    )
    with urllib.request.urlopen(release, timeout=5) as response:
        assert json.loads(response.read()) == {"released": nonce}


def _stream_chat(client: openai.OpenAI, messages: list[dict]):
    stream = client.chat.completions.create(
        model=SONNET,
        messages=messages,
        tools=CHAT_TOOLS,
        stream=True,
        stream_options={"include_usage": True},
    )
    text, calls, usage = "", {}, None
    for chunk in stream:
        usage = chunk.usage or usage
        for choice in chunk.choices:
            text += choice.delta.content or ""
            for call in choice.delta.tool_calls or []:
                entry = calls.setdefault(
                    call.index, {"id": "", "name": "", "arguments": ""}
                )
                entry["id"] = call.id or entry["id"]
                if call.function:
                    entry["name"] += call.function.name or ""
                    entry["arguments"] += call.function.arguments or ""
    return text, [calls[i] for i in sorted(calls)], usage

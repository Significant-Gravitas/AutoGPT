from __future__ import annotations

import base64
import binascii
import logging
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tiktoken import encoding_for_model, encoding_name_for_model

from backend.data.llm_registry.llm_models import (
    CLAUDE_5_TOKENIZER_GENERATION_PREFIXES,
    strip_anthropic_vendor_prefix,
)
from backend.util import json
from backend.util.tokenizer import load_encoding

if TYPE_CHECKING:
    from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------#
#  CONSTANTS                                                                 #
# ---------------------------------------------------------------------------#

# Message prefixes for important system messages that should be protected during compression
MAIN_OBJECTIVE_PREFIX = "[Main Objective Prompt]: "
_IMAGE_TOKEN_ESTIMATE = 4096

# A PDF's input tokens per page: Anthropic and OpenAI read each page as its
# text and an image of the page (Anthropic: 1,500-3,000 text tokens a page,
# plus the image). A page count read from the file's bytes, not by parsing it.
_PDF_PAGE_TOKEN_ESTIMATE = 3000
_PDF_PAGE_OBJECT = re.compile(rb"/Type\s*/Page(?![a-zA-Z])")

# A PDF part may carry its page count under this key, set by whoever counted
# the pages properly (``backend.util.llm.attachments``). Without it, the
# estimate counts the page objects it can see in the bytes, which misses
# pages kept in compressed object streams. ``call_provider`` takes the key
# off before a request leaves (``without_estimate_keys``).
PDF_PAGES_KEY = "_pdf_pages"

# Content part types that carry a file's bytes (images and PDFs), in the
# Anthropic, OpenAI Responses and Chat Completions shapes. Compaction keeps
# these parts whole: cutting the text of the parts would corrupt them.
_IMAGE_PART_TYPES = frozenset({"image_url", "image", "input_image"})
_PDF_PART_TYPES = frozenset({"document", "input_file", "file"})
_FILE_PART_TYPES = _IMAGE_PART_TYPES | _PDF_PART_TYPES

# Characters of a Responses API reasoning item's ``encrypted_content`` per
# token OpenAI bills when the item is sent back as input. The blob is an
# opaque encrypted envelope, so tiktoken can't count it. Measured once on
# gpt-5.6-luna (Dec 2026): 266 reasoning tokens came back as a 5,196-char
# blob, about 19.5 chars per token, most of it a fixed envelope. Readable
# text inside base64 runs above 5 chars per token, so 4 stays on the safe
# side: it overcounts short items and should not undercount long ones.
_REASONING_BLOB_CHARS_PER_TOKEN = 4

# Extra tokens a fit-to-budget trim cuts, for the ellipsis it inserts and for
# the cut text re-encoding a token or two longer.
_TRIM_SLACK_TOKENS = 8

# ---------------------------------------------------------------------------#
#  INTERNAL UTILITIES                                                         #
# ---------------------------------------------------------------------------#


def _tok_len(text: str, enc) -> int:
    """True token length of *text* in tokenizer *enc* (no wrapper cost).

    Text that spells a special token, such as ``<|endoftext|>``, is counted as
    plain text: tiktoken raises on it by default, and users or tool output can
    write it.
    """
    return len(enc.encode(str(text), disallowed_special=()))


def _msg_tokens(msg: dict, enc) -> int:
    """
    OpenAI counts ≈3 wrapper tokens per chat message, plus 1 if "name"
    is present, plus the tokenised content length.
    For tool calls, we need to count tokens in tool_calls and content fields.
    Supports Chat Completions, Anthropic, and Responses API formats.
    """
    WRAPPER = 3 + (1 if "name" in msg else 0)

    # Responses API: function_call items have arguments + name
    if msg.get("type") == "function_call":
        return (
            WRAPPER
            + _tok_len(msg.get("name", ""), enc)
            + _tok_len(msg.get("arguments", ""), enc)
            + _tok_len(msg.get("call_id", ""), enc)
        )

    # Responses API: function_call_output items have output
    if msg.get("type") == "function_call_output":
        return (
            WRAPPER
            + _content_tokens(msg.get("output", ""), enc)
            + _tok_len(msg.get("call_id", ""), enc)
        )

    # Responses API: a reasoning item an orchestrator loop sends back. OpenAI
    # bills the reasoning inside the encrypted blob as input.
    if msg.get("type") == "reasoning":
        return WRAPPER + _reasoning_tokens(msg, enc)

    # Count content tokens
    content_tokens = _content_tokens(msg.get("content") or "", enc)

    # Count tool call tokens for both OpenAI and Anthropic formats
    tool_call_tokens = 0

    # OpenAI Chat Completions format: tool_calls array at message level
    if "tool_calls" in msg and isinstance(msg["tool_calls"], list):
        for tool_call in msg["tool_calls"]:
            # Count the tool call structure tokens
            tool_call_tokens += _tok_len(tool_call.get("id", ""), enc)
            tool_call_tokens += _tok_len(tool_call.get("type", ""), enc)
            if "function" in tool_call:
                tool_call_tokens += _tok_len(tool_call["function"].get("name", ""), enc)
                tool_call_tokens += _tok_len(
                    tool_call["function"].get("arguments", ""), enc
                )

    return WRAPPER + content_tokens + tool_call_tokens


def _reasoning_tokens(msg: dict, enc) -> int:
    blob = msg.get("encrypted_content") or ""
    tokens = -(-len(blob) // _REASONING_BLOB_CHARS_PER_TOKEN)
    for field in ("summary", "content"):
        parts = msg.get(field) or []
        for part in parts if isinstance(parts, list) else [parts]:
            text = part.get("text", "") if isinstance(part, dict) else part
            tokens += _tok_len(text, enc)
    return tokens


def _content_tokens(content: Any, enc) -> int:
    if not isinstance(content, list):
        return _tok_len(content, enc)

    tokens = 0
    for item in content:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "tool_use":
            tokens += _tok_len(item.get("id", ""), enc)
            tokens += _tok_len(item.get("name", ""), enc)
            tokens += _tok_len(json.dumps(item.get("input", {})), enc)
        elif item_type == "tool_result":
            tokens += _tok_len(item.get("tool_use_id", ""), enc)
            tokens += _content_tokens(item.get("content", ""), enc)
        elif item_type in ("text", "input_text", "output_text"):
            tokens += _tok_len(item.get("text") or item.get("content", ""), enc)
        elif item_type in _IMAGE_PART_TYPES:
            tokens += _IMAGE_TOKEN_ESTIMATE
        elif item_type in _PDF_PART_TYPES:
            tokens += _pdf_part_tokens(item)
        elif "content" in item:
            tokens += _tok_len(item.get("content", ""), enc)
    return tokens


def without_estimate_keys(messages: list[dict]) -> list[dict]:
    """*messages* with ``PDF_PAGES_KEY`` taken off their parts, copying only
    the messages that carry it; *messages* itself is left as it was."""
    if not any(_has_estimate_key(m) for m in messages):
        return messages
    return [
        (
            {
                **m,
                "content": [
                    (
                        {k: v for k, v in part.items() if k != PDF_PAGES_KEY}
                        if isinstance(part, dict)
                        else part
                    )
                    for part in m["content"]
                ],
            }
            if _has_estimate_key(m)
            else m
        )
        for m in messages
    ]


def _has_estimate_key(message: dict) -> bool:
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(part, dict) and PDF_PAGES_KEY in part for part in content
    )


def _pdf_part_tokens(item: dict) -> int:
    """Estimated input tokens of a PDF content part, from its page count."""
    pages = item.get(PDF_PAGES_KEY)
    if isinstance(pages, int) and pages > 0:
        return pages * _PDF_PAGE_TOKEN_ESTIMATE
    file = item.get("file")
    source = item.get("source")
    data = (
        item.get("file_data")
        or (file.get("file_data") if isinstance(file, dict) else None)
        or (source.get("data") if isinstance(source, dict) else None)
    )
    if not isinstance(data, str):
        return _IMAGE_TOKEN_ESTIMATE
    _, _, payload = data.rpartition(",")
    try:
        raw = base64.b64decode(payload)
    except (binascii.Error, ValueError):
        return _IMAGE_TOKEN_ESTIMATE
    # Pages kept in compressed object streams don't show; count one at least.
    return max(len(_PDF_PAGE_OBJECT.findall(raw)), 1) * _PDF_PAGE_TOKEN_ESTIMATE


def _has_file_parts(msg: dict) -> bool:
    """Whether the message carries an image or a PDF as a content part."""
    content = msg.get("content")
    return isinstance(content, list) and any(
        isinstance(item, dict) and item.get("type") in _FILE_PART_TYPES
        for item in content
    )


def _is_reasoning_item(msg: dict) -> bool:
    return msg.get("type") == "reasoning"


def _is_reply_item(msg: dict) -> bool:
    """An output item a reasoning item can produce on the Responses API."""
    if msg.get("type") == "function_call":
        return True
    return msg.get("type") == "message" and msg.get("role") == "assistant"


def _is_tool_message(msg: dict) -> bool:
    """Check if a message contains tool calls or results that should be protected."""
    # Responses API: standalone function_call / function_call_output items,
    # and the reasoning item before a function_call (OpenAI refuses a
    # function_call sent without the reasoning item that produced it).
    if msg.get("type") in ("function_call", "function_call_output", "reasoning"):
        return True

    content = msg.get("content")

    # Check for Anthropic-style tool messages
    if isinstance(content, list) and any(
        isinstance(item, dict) and item.get("type") in ("tool_use", "tool_result")
        for item in content
    ):
        return True

    # Check for OpenAI Chat Completions-style tool calls in the message
    if "tool_calls" in msg or msg.get("role") == "tool":
        return True

    return False


def _is_objective_message(msg: dict) -> bool:
    """Check if a message contains objective/system prompts that should be absolutely protected."""
    content = msg.get("content", "")
    if isinstance(content, str):
        # Protect any message with the main objective prefix
        return content.startswith(MAIN_OBJECTIVE_PREFIX)
    return False


def _truncate_tool_message_content(msg: dict, enc, max_tokens: int) -> None:
    """
    Carefully truncate tool message content while preserving tool structure.
    Handles Anthropic, Chat Completions, and Responses API tool messages.
    """
    # Responses API: function_call_output has "output" field
    if msg.get("type") == "function_call_output":
        output = msg.get("output", "")
        if isinstance(output, str) and _tok_len(output, enc) > max_tokens:
            msg["output"] = _truncate_middle_tokens(output, enc, max_tokens)
        return

    content = msg.get("content")

    # OpenAI Chat Completions tool message: role="tool" with string content
    if msg.get("role") == "tool" and isinstance(content, str):
        if _tok_len(content, enc) > max_tokens:
            msg["content"] = _truncate_middle_tokens(content, enc, max_tokens)
        return

    # Anthropic-style: list content with tool_result items
    if not isinstance(content, list):
        return

    for item in content:
        # Only process tool_result items, leave tool_use blocks completely intact
        if not (isinstance(item, dict) and item.get("type") == "tool_result"):
            continue

        result_content = item.get("content", "")
        if (
            isinstance(result_content, str)
            and _tok_len(result_content, enc) > max_tokens
        ):
            item["content"] = _truncate_middle_tokens(result_content, enc, max_tokens)


def _shorten_message_by(msg: dict, enc, tokens: int) -> bool:
    """Cut *tokens* from the middle of a message's text, a tool output's
    included. Returns False when it has no text to cut."""
    key = "output" if msg.get("type") == "function_call_output" else "content"
    text = msg.get(key)
    if not isinstance(text, str) or not text:
        return False
    msg[key] = _truncate_middle_tokens(text, enc, max(_tok_len(text, enc) - tokens, 0))
    return True


def _truncate_middle_tokens(text: str, enc, max_tok: int) -> str:
    """
    Return *text* shortened to ≈max_tok tokens by keeping the head & tail
    and inserting an ellipsis token in the middle.
    """
    ids = enc.encode(str(text), disallowed_special=())
    if len(ids) <= max_tok:
        return text  # nothing to do

    # Need at least 3 tokens (head + ellipsis + tail) for meaningful truncation
    if max_tok < 1:
        return ""
    mid = enc.encode(" … ")
    if max_tok < 3:
        return enc.decode(ids[:max_tok])

    # Split the allowance between the two ends:
    head = max_tok // 2 - 1  # -1 for the ellipsis
    tail = max_tok - head - 1
    return enc.decode(ids[:head] + mid + ids[-tail:])


# ---------------------------------------------------------------------------#
#  PUBLIC API                                                                 #
# ---------------------------------------------------------------------------#


async def load_tokenizer(model: str) -> None:
    """Get *model*'s tokenizer ready off the event loop, so that the first
    estimate in a process never waits for a download on it."""
    await load_encoding(encoding_name_for_model(_normalize_model_for_tokenizer(model)))


def estimate_token_count(
    messages: list[dict],
    *,
    model: str = "gpt-4o",
) -> int:
    """
    Count text tokens for *model*, with a bounded estimate per image block.

    Parameters
    ----------
    messages    Complete chat history.
    model       Model name; passed to tiktoken to pick the right
                tokenizer (gpt-4o → 'o200k_base', others fallback).

    Returns
    -------
    int  – Token count.
    """
    token_model = _normalize_model_for_tokenizer(model)
    enc = encoding_for_model(token_model)
    raw = sum(_msg_tokens(m, enc) for m in messages)
    return int(raw * _token_estimate_factor(model))


def estimate_file_tokens(messages: list[dict], *, model: str = "gpt-4o") -> int:
    """The part of ``estimate_token_count`` that is images and PDFs, which
    compaction can't shorten, in tool results too."""
    raw = sum(_file_tokens(message.get("content")) for message in messages)
    return int(raw * _token_estimate_factor(model))


def _file_tokens(content: Any) -> int:
    if not isinstance(content, list):
        return 0
    tokens = 0
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") in _IMAGE_PART_TYPES:
            tokens += _IMAGE_TOKEN_ESTIMATE
        elif item.get("type") in _PDF_PART_TYPES:
            tokens += _pdf_part_tokens(item)
        elif item.get("type") == "tool_result":
            tokens += _file_tokens(item.get("content"))
    return tokens


def estimate_token_count_str(
    text: Any,
    *,
    model: str = "gpt-4o",
) -> int:
    """
    Return the true token count of *text* when encoded for *model*.

    Parameters
    ----------
    text    Input text.
    model   Model name; passed to tiktoken to pick the right
            tokenizer (gpt-4o → 'o200k_base', others fallback).

    Returns
    -------
    int  – Token count.
    """
    token_model = _normalize_model_for_tokenizer(model)
    enc = encoding_for_model(token_model)
    text = json.dumps(text) if not isinstance(text, str) else text
    return int(_tok_len(text, enc) * _token_estimate_factor(model))


# ---------------------------------------------------------------------------#
#  UNIFIED CONTEXT COMPRESSION                                               #
# ---------------------------------------------------------------------------#

# Default thresholds
DEFAULT_TOKEN_THRESHOLD = 120_000
DEFAULT_KEEP_RECENT = 15

# Response headroom subtracted from the compression target.  Named (rather than
# inlined in ``compress_context``'s signature) because the copilot's pre-query
# predictor mirrors the early-return condition below and must read the same
# value — a silent desync there opens compaction rows for work that never runs.
DEFAULT_COMPRESSION_RESERVE = 2_048

# Reserve tokens for system prompt, tool definitions, and per-turn overhead.
# The actual model context limit minus this reserve = compression target.
_CONTEXT_OVERHEAD_RESERVE = 60_000


def get_context_window(model: str) -> int | None:
    """Return the context window size for a model, or None if unknown.

    Looks up the model in the :class:`LLMModel` enum (which already
    carries ``context_window`` via ``MODEL_METADATA``).  Handles
    provider-prefixed names (``anthropic/claude-opus-4-6``) and
    case-insensitive input automatically.
    """
    from backend.blocks.llm import LLMModel  # lazy to avoid circular import

    try:
        llm_model = LLMModel(model)
        return llm_model.context_window
    except (ValueError, KeyError):
        pass

    # Retry with lowercase for case-insensitive lookup
    try:
        llm_model = LLMModel(model.lower())
        return llm_model.context_window
    except (ValueError, KeyError):
        return None


def get_compression_target(model: str) -> int:
    """Compute a model-aware compression target for conversation history.

    Returns ``context_window - overhead_reserve``, floored at 10K.
    Falls back to ``DEFAULT_TOKEN_THRESHOLD`` for unknown models or
    models whose context window is too small for the overhead reserve.
    """
    window = get_context_window(model)
    if window is None:
        return DEFAULT_TOKEN_THRESHOLD
    target = window - _CONTEXT_OVERHEAD_RESERVE
    if target < 10_000:
        return DEFAULT_TOKEN_THRESHOLD
    return target


@dataclass
class CompressResult:
    """Result of context compression."""

    messages: list[dict]
    token_count: int
    was_compacted: bool
    error: str | None = None
    original_token_count: int = 0
    messages_summarized: int = 0
    messages_dropped: int = 0


# Estimation correction for the Claude 5 family (sonnet-5/fable-5/
# mythos-5, plus the shared 4.7/4.8 tokenizer generation): Anthropic ships
# no local tokenizer, so estimates ride tiktoken o200k_base, which already
# undercounts Claude 4.x by ~15-20%; the Claude 5 tokenizer additionally
# counts ~30% MORE tokens for the same text (Anthropic migration guide).
# 1.5 ≈ 1.175 x 1.3 — deliberately on the high side: overestimating
# shrinks compaction targets and max_tokens headroom (safe), while
# underestimating overflows the context window (a 400 at serve time).
CLAUDE_5_TOKEN_FACTOR = 1.5


def _token_estimate_factor(model: str) -> float:
    if strip_anthropic_vendor_prefix(model).startswith(
        CLAUDE_5_TOKENIZER_GENERATION_PREFIXES
    ):
        return CLAUDE_5_TOKEN_FACTOR
    return 1.0


def _normalize_model_for_tokenizer(model: str) -> str:
    """Normalize model name for tiktoken tokenizer selection."""
    if "/" in model:
        model = model.split("/")[-1]
    if "claude" in model.lower() or not any(
        known in model.lower() for known in ["gpt", "o1", "chatgpt", "text-"]
    ):
        return "gpt-4o"
    try:
        encoding_name_for_model(model)
    except KeyError:
        # GPT-named model newer than the pinned tiktoken's mapping table
        # (e.g. gpt-5.6-*) — estimates must degrade to the default
        # encoding, not crash the LLM call.
        return "gpt-4o"
    return model


def _extract_tool_call_ids_from_message(msg: dict) -> set[str]:
    """
    Extract tool_call IDs from an assistant message.

    Supports all formats:
    - OpenAI Chat Completions: {"role": "assistant", "tool_calls": [{"id": "..."}]}
    - Anthropic: {"role": "assistant", "content": [{"type": "tool_use", "id": "..."}]}
    - OpenAI Responses API: {"type": "function_call", "call_id": "..."}

    Returns:
        Set of tool_call IDs found in the message.
    """
    ids: set[str] = set()

    # Responses API: standalone function_call item
    if msg.get("type") == "function_call":
        if call_id := msg.get("call_id"):
            ids.add(call_id)
        return ids

    if msg.get("role") != "assistant":
        return ids

    # OpenAI Chat Completions format: tool_calls array
    if msg.get("tool_calls"):
        for tc in msg["tool_calls"]:
            tc_id = tc.get("id")
            if tc_id:
                ids.add(tc_id)

    # Anthropic format: content list with tool_use blocks
    content = msg.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                tc_id = block.get("id")
                if tc_id:
                    ids.add(tc_id)

    return ids


def _extract_tool_response_ids_from_message(msg: dict) -> set[str]:
    """
    Extract tool_call IDs that this message is responding to.

    Supports all formats:
    - OpenAI Chat Completions: {"role": "tool", "tool_call_id": "..."}
    - Anthropic: {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "..."}]}
    - OpenAI Responses API: {"type": "function_call_output", "call_id": "..."}

    Returns:
        Set of tool_call IDs this message responds to.
    """
    ids: set[str] = set()

    # Responses API: standalone function_call_output item
    if msg.get("type") == "function_call_output":
        if call_id := msg.get("call_id"):
            ids.add(call_id)
        return ids

    # OpenAI Chat Completions format: role=tool with tool_call_id
    if msg.get("role") == "tool":
        tc_id = msg.get("tool_call_id")
        if tc_id:
            ids.add(tc_id)

    # Anthropic format: content list with tool_result blocks
    content = msg.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                tc_id = block.get("tool_use_id")
                if tc_id:
                    ids.add(tc_id)

    return ids


def _is_tool_response_message(msg: dict) -> bool:
    """Check if message is a tool response (Chat Completions, Anthropic, or Responses API)."""
    # Responses API format
    if msg.get("type") == "function_call_output":
        return True
    # OpenAI Chat Completions format
    if msg.get("role") == "tool":
        return True
    # Anthropic format
    content = msg.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                return True
    return False


def _remove_orphan_tool_responses(
    messages: list[dict], orphan_ids: set[str]
) -> list[dict]:
    """
    Remove tool response messages/blocks that reference orphan tool_call IDs.

    Supports OpenAI Chat Completions, Anthropic, and Responses API formats.
    For Anthropic messages with mixed valid/orphan tool_result blocks,
    filters out only the orphan blocks instead of dropping the entire message.
    """
    result = []
    for msg in messages:
        # Responses API: function_call_output - drop if orphan
        if msg.get("type") == "function_call_output":
            if msg.get("call_id") in orphan_ids:
                continue
            result.append(msg)
            continue

        # OpenAI Chat Completions: role=tool - drop entire message if orphan
        if msg.get("role") == "tool":
            tc_id = msg.get("tool_call_id")
            if tc_id and tc_id in orphan_ids:
                continue
            result.append(msg)
            continue

        # Anthropic format: content list may have mixed tool_result blocks
        content = msg.get("content")
        if isinstance(content, list):
            has_tool_results = any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content
            )
            if has_tool_results:
                # Filter out orphan tool_result blocks, keep valid ones
                filtered_content = [
                    block
                    for block in content
                    if not (
                        isinstance(block, dict)
                        and block.get("type") == "tool_result"
                        and block.get("tool_use_id") in orphan_ids
                    )
                ]
                # Only keep message if it has remaining content
                if filtered_content:
                    msg = msg.copy()
                    msg["content"] = filtered_content
                    result.append(msg)
                continue

        result.append(msg)
    return result


def validate_and_remove_orphan_tool_responses(
    messages: list[dict],
    log_warning: bool = True,
) -> list[dict]:
    """
    Validate tool_call/tool_response pairs and remove orphaned responses.

    Scans messages in order, tracking all tool_call IDs. Any tool response
    referencing an ID not seen in a preceding message is considered orphaned
    and removed. This prevents API errors like Anthropic's "unexpected tool_use_id".

    Args:
        messages: List of messages to validate (OpenAI or Anthropic format)
        log_warning: Whether to log a warning when orphans are found

    Returns:
        A new list with orphaned tool responses removed
    """
    available_ids: set[str] = set()
    orphan_ids: set[str] = set()

    for msg in messages:
        available_ids |= _extract_tool_call_ids_from_message(msg)
        for resp_id in _extract_tool_response_ids_from_message(msg):
            if resp_id not in available_ids:
                orphan_ids.add(resp_id)

    if not orphan_ids:
        return messages

    if log_warning:
        logger.warning(
            f"Removing {len(orphan_ids)} orphan tool response(s): {orphan_ids}"
        )

    return _remove_orphan_tool_responses(messages, orphan_ids)


def _ensure_tool_pairs_intact(
    recent_messages: list[dict],
    all_messages: list[dict],
    start_index: int,
) -> list[dict]:
    """
    Ensure tool_call/tool_response pairs stay together after slicing.

    When slicing messages for context compaction, a naive slice can separate
    an assistant message containing tool_calls from its corresponding tool
    response messages. This causes API validation errors (e.g., Anthropic's
    "unexpected tool_use_id found in tool_result blocks").

    This function checks for orphan tool responses in the slice and extends
    backwards to include their corresponding assistant messages.

    Supports both formats:
    - OpenAI: tool_calls array + role="tool" responses
    - Anthropic: tool_use blocks + tool_result blocks

    Args:
        recent_messages: The sliced messages to validate
        all_messages: The complete message list (for looking up missing assistants)
        start_index: The index in all_messages where recent_messages begins

    Returns:
        A potentially extended list of messages with tool pairs intact
    """
    if not recent_messages:
        return recent_messages

    # Collect all tool_call_ids from assistant messages in the slice
    available_tool_call_ids: set[str] = set()
    for msg in recent_messages:
        available_tool_call_ids |= _extract_tool_call_ids_from_message(msg)

    # Find orphan tool responses (responses whose tool_call_id is missing)
    orphan_tool_call_ids: set[str] = set()
    for msg in recent_messages:
        response_ids = _extract_tool_response_ids_from_message(msg)
        for tc_id in response_ids:
            if tc_id not in available_tool_call_ids:
                orphan_tool_call_ids.add(tc_id)

    if not orphan_tool_call_ids:
        # No orphans, slice is valid
        return recent_messages

    # Find the assistant messages that contain the orphan tool_call_ids
    # Search backwards from start_index in all_messages
    messages_to_prepend: list[dict] = []
    for i in range(start_index - 1, -1, -1):
        msg = all_messages[i]
        msg_tool_ids = _extract_tool_call_ids_from_message(msg)
        if msg_tool_ids & orphan_tool_call_ids:
            # This assistant message has tool_calls we need
            # Also collect its contiguous tool responses that follow it
            assistant_and_responses: list[dict] = [msg]

            # Scan forward from this assistant to collect tool responses
            for j in range(i + 1, start_index):
                following_msg = all_messages[j]
                following_response_ids = _extract_tool_response_ids_from_message(
                    following_msg
                )
                if following_response_ids and following_response_ids & msg_tool_ids:
                    assistant_and_responses.append(following_msg)
                elif not _is_tool_response_message(following_msg):
                    # Stop at first non-tool-response message
                    break

            # Prepend the assistant and its tool responses (maintain order)
            messages_to_prepend = assistant_and_responses + messages_to_prepend
            # Mark these as found
            orphan_tool_call_ids -= msg_tool_ids
            # Also add this assistant's tool_call_ids to available set
            available_tool_call_ids |= msg_tool_ids

        if not orphan_tool_call_ids:
            # Found all missing assistants
            break

    if orphan_tool_call_ids:
        # Some tool_call_ids couldn't be resolved - remove those tool responses
        # This shouldn't happen in normal operation but handles edge cases
        logger.warning(
            f"Could not find assistant messages for tool_call_ids: {orphan_tool_call_ids}. "
            "Removing orphan tool responses."
        )
        recent_messages = _remove_orphan_tool_responses(
            recent_messages, orphan_tool_call_ids
        )

    if messages_to_prepend:
        logger.info(
            f"Extended recent messages by {len(messages_to_prepend)} to preserve "
            f"tool_call/tool_response pairs"
        )
        return messages_to_prepend + recent_messages

    return recent_messages


async def _summarize_messages_llm(
    messages: list[dict],
    client: AsyncOpenAI,
    model: str,
    timeout: float = 30.0,
) -> str:
    """Summarize messages using an LLM."""
    conversation = []
    for msg in messages:
        # Responses API: function_call items
        if msg.get("type") == "function_call":
            name = msg.get("name", "unknown_tool")
            args = msg.get("arguments", "")
            conversation.append(f"TOOL CALL ({name}): {args}")
            continue
        # Responses API: function_call_output items
        if msg.get("type") == "function_call_output":
            output = msg.get("output", "")
            conversation.append(f"TOOL OUTPUT: {output}")
            continue

        role = msg.get("role", "")
        content = msg.get("content", "")
        if content and role in ("user", "assistant", "tool"):
            conversation.append(f"{role.upper()}: {content}")

    conversation_text = "\n\n".join(conversation)

    if not conversation_text:
        return "No conversation history available."

    # Limit to ~100k chars for safety
    MAX_CHARS = 100_000
    if len(conversation_text) > MAX_CHARS:
        conversation_text = conversation_text[:MAX_CHARS] + "\n\n[truncated]"

    response = await client.with_options(timeout=timeout).chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Create a factual summary of the conversation so far. "
                    "This summary will be used as context when continuing the conversation.\n\n"
                    "CRITICAL: Only include information that is EXPLICITLY present in the "
                    "conversation. Do NOT fabricate, infer, or invent any details. "
                    "If a section has no relevant content in the conversation, skip it entirely.\n\n"
                    "Before writing the summary, analyze each message chronologically to identify:\n"
                    "- User requests and their explicit goals\n"
                    "- Actions taken and key decisions made\n"
                    "- Technical specifics (file names, tool outputs, function signatures)\n"
                    "- Errors encountered and resolutions applied\n\n"
                    "IMPORTANT: Preserve all concrete references verbatim — these are small but "
                    "critical for continuing the conversation:\n"
                    "- File paths and directory paths (e.g. /src/app/page.tsx, ./output/result.csv)\n"
                    "- Image/media file paths from tool outputs\n"
                    "- URLs, API endpoints, and webhook addresses\n"
                    "- Resource IDs, session IDs, and identifiers\n"
                    "- Tool names that were called and their key parameters\n"
                    "- Environment variables, config keys, and credentials names (not values)\n\n"
                    "Include ONLY the sections below that have relevant content "
                    "(skip sections with nothing to report):\n\n"
                    "## 1. Primary Request and Intent\n"
                    "The user's explicit goals and what they are trying to accomplish.\n\n"
                    "## 2. Key Technical Concepts\n"
                    "Technologies, frameworks, tools, and patterns being used or discussed.\n\n"
                    "## 3. Files and Resources Involved\n"
                    "Specific files examined or modified, with relevant snippets and identifiers. "
                    "Include exact file paths, image paths from tool outputs, and resource URLs.\n\n"
                    "## 4. Errors and Fixes\n"
                    "Problems encountered, error messages, and their resolutions.\n\n"
                    "## 5. All User Messages\n"
                    "A complete list of all user inputs (excluding tool outputs) "
                    "to preserve their exact requests.\n\n"
                    "## 6. Pending Tasks\n"
                    "Work items the user explicitly requested that have not yet been completed.\n\n"
                    "## 7. Current State\n"
                    "What was happening most recently in the conversation."
                ),
            },
            {"role": "user", "content": f"Summarize:\n\n{conversation_text}"},
        ],
        max_tokens=2000,
        temperature=0.3,
    )

    return response.choices[0].message.content or "No summary available."


async def compress_context(
    messages: list[dict],
    target_tokens: int | None = None,
    *,
    model: str = "gpt-4o",
    client: AsyncOpenAI | None = None,
    keep_recent: int = DEFAULT_KEEP_RECENT,
    reserve: int = DEFAULT_COMPRESSION_RESERVE,
    start_cap: int = 8_192,
    floor_cap: int = 128,
    hard_limit_tokens: int | None = None,
    trim_to_fit: bool = False,
    keep_file_messages: bool = False,
) -> CompressResult:
    """
    Unified context compression that combines summarization and truncation strategies.

    When ``target_tokens`` is None (the default), it is computed from the
    model's context window via ``get_compression_target(model)``.  This
    ensures large-context models (e.g. Opus 200K) retain more history
    while smaller models compress more aggressively.

    Strategy (in order):
    1. **LLM summarization** – If client provided, summarize old messages into a
       single context message while keeping recent messages intact. This is the
       primary strategy for chat service.
    2. **Content truncation** – Progressively halve a per-message cap and truncate
       bloated message content (tool outputs, large pastes). Preserves all messages
       but shortens their content. Primary strategy when client=None (LLM blocks).
    3. **Middle-out deletion** – Delete whole messages one at a time from the center
       outward, skipping tool messages and objective messages.
    4. **First/last trim** – Truncate first and last message content as last resort.

    Parameters
    ----------
    messages        Complete chat history (will be deep-copied).
    target_tokens   Hard ceiling for prompt size, not counting Responses API
                    reasoning items, which compaction keeps whole.
    model           Model name for tokenization and summarization.
    client          AsyncOpenAI client. If provided, enables LLM summarization
                    as the first strategy. If None, skips to truncation strategies.
    keep_recent     Number of recent messages to preserve during summarization.
    reserve         Tokens to reserve for model response.
    start_cap       Initial per-message truncation ceiling (tokens).
    floor_cap       Lowest cap before moving to deletions.
    hard_limit_tokens  Ceiling for the whole prompt, reasoning items included.
                    Compaction goes on past ``target_tokens`` until the
                    prompt fits under it too.
    trim_to_fit     Before the last-resort trim halves the first and last
                    messages down from ``start_cap``, cut the larger one by
                    just what is over the budget, so a single long prompt
                    keeps as much as fits.
    keep_file_messages  Never delete a message that carries images or PDFs.
                    The LLM blocks send the question and its files in one
                    message; on a retry it sits mid-conversation, and
                    deleting it would send the retry without them.

    Returns
    -------
    CompressResult with compressed messages and metadata.
    """
    # Resolve model-aware target when caller doesn't specify an explicit limit.
    if target_tokens is None:
        target_tokens = get_compression_target(model)

    # Guard clause for empty messages
    if not messages:
        return CompressResult(
            messages=[],
            token_count=0,
            was_compacted=False,
            original_token_count=0,
        )

    await load_tokenizer(model)
    token_model = _normalize_model_for_tokenizer(model)
    enc = encoding_for_model(token_model)
    msgs = deepcopy(messages)

    # Compaction must measure in the same (corrected) space as estimation:
    # for the Claude-5 tokenizer generation, raw tiktoken sums undercount
    # by ~30-50%, so an uncorrected total can sit under the nominal target
    # while exceeding the model's real budget.
    factor = _token_estimate_factor(model)

    def _scaled_msg_tokens(m: dict) -> int:
        return int(_msg_tokens(m, enc) * factor)

    def total_tokens() -> int:
        return sum(_scaled_msg_tokens(m) for m in msgs)

    # Replayed reasoning items can't shrink, so only the rest is measured
    # against the target; the LLM block's window guard still counts them.
    # Otherwise a long GPT-5.x loop whose reasoning alone passes the target
    # would cut every other message to the floor and still miss it.
    def reasoning_tokens(items: list[dict]) -> int:
        return sum(_scaled_msg_tokens(m) for m in items if _is_reasoning_item(m))

    original_count = total_tokens()

    # Already under limit
    if original_count - reasoning_tokens(msgs) + reserve <= target_tokens and (
        hard_limit_tokens is None or original_count + reserve <= hard_limit_tokens
    ):
        return CompressResult(
            messages=msgs,
            token_count=original_count,
            was_compacted=False,
            original_token_count=original_count,
        )

    messages_summarized = 0
    messages_dropped = 0

    # ---- STEP 1: LLM summarization (if client provided) -------------------
    # This is the primary compression strategy for chat service.
    # Summarize old messages while keeping recent ones intact.
    if client is not None:
        has_system = len(msgs) > 0 and msgs[0].get("role") == "system"
        system_msg = msgs[0] if has_system else None

        # Calculate old vs recent messages
        if has_system:
            if len(msgs) > keep_recent + 1:
                old_msgs = msgs[1:-keep_recent]
                recent_msgs = msgs[-keep_recent:]
            else:
                old_msgs = []
                recent_msgs = msgs[1:] if len(msgs) > 1 else []
        else:
            if len(msgs) > keep_recent:
                old_msgs = msgs[:-keep_recent]
                recent_msgs = msgs[-keep_recent:]
            else:
                old_msgs = []
                recent_msgs = msgs

        # Ensure tool pairs stay intact
        slice_start = max(0, len(msgs) - keep_recent)
        recent_msgs = _ensure_tool_pairs_intact(recent_msgs, msgs, slice_start)

        if old_msgs:
            try:
                summary_text = await _summarize_messages_llm(old_msgs, client, model)
                summary_msg = {
                    "role": "assistant",
                    "content": f"[Previous conversation summary — for context only]: {summary_text}",
                }
                messages_summarized = len(old_msgs)

                if has_system:
                    msgs = [system_msg, summary_msg] + recent_msgs
                else:
                    msgs = [summary_msg] + recent_msgs

                logger.info(
                    "Context summarized: %d -> %d tokens, summarized %d messages",
                    original_count,
                    total_tokens(),
                    messages_summarized,
                )
            except Exception as e:
                logger.warning(
                    "Summarization failed, continuing with truncation: %s", e
                )
                # Fall through to content truncation

    # ---- STEP 2: Normalize content ----------------------------------------
    # Convert non-string payloads to strings so token counting is coherent.
    # Always run this before truncation to ensure consistent token counting.
    for i, m in enumerate(msgs):
        if not isinstance(m.get("content"), str) and m.get("content") is not None:
            if _is_tool_message(m) or _has_file_parts(m):
                continue
            if i == 0 or i == len(msgs) - 1:
                continue
            content_str = json.dumps(m["content"], separators=(",", ":"))
            if len(content_str) > 20_000:
                content_str = _truncate_middle_tokens(content_str, enc, 20_000)
            m["content"] = content_str

    # Steps 3-5 repeatedly check the total size while mutating or deleting one
    # message at a time. Re-summing all messages there re-tokenizes the whole
    # history on each iteration, which is quadratic on long transcripts.
    counts = [_scaled_msg_tokens(m) for m in msgs]
    total = sum(counts)
    fixed = reasoning_tokens(msgs)

    def overshoot() -> int:
        excess = total - fixed + reserve - target_tokens
        if hard_limit_tokens is not None:
            excess = max(excess, total + reserve - hard_limit_tokens)
        return excess

    def over_budget() -> bool:
        return overshoot() > 0

    def _recount(i: int) -> None:
        nonlocal total
        new = _scaled_msg_tokens(msgs[i])
        total += new - counts[i]
        counts[i] = new

    # ---- STEP 3: Token-aware content truncation ---------------------------
    # Progressively halve per-message cap and truncate bloated content.
    # This preserves all messages but shortens their content.
    cap = start_cap
    while over_budget() and cap >= floor_cap:
        for i in range(1, len(msgs) - 1):
            m = msgs[i]
            if _is_tool_message(m):
                _truncate_tool_message_content(m, enc, cap)
                _recount(i)
                continue
            if _is_objective_message(m) or _has_file_parts(m):
                continue
            content = m.get("content") or ""
            if _tok_len(content, enc) > cap:
                m["content"] = _truncate_middle_tokens(content, enc, cap)
                _recount(i)
        cap //= 2

    # ---- STEP 4: Middle-out deletion --------------------------------------
    # Delete messages one at a time from the center outward.
    # This is more granular than dropping all old messages at once.
    while over_budget() and len(msgs) > 2:
        deletable: list[int] = []
        for i in range(1, len(msgs) - 1):
            msg = msgs[i]
            if (
                msg is not None
                and not _is_tool_message(msg)
                and not _is_objective_message(msg)
                and not (keep_file_messages and _has_file_parts(msg))
            ):
                deletable.append(i)
        if not deletable:
            break
        centre = len(msgs) // 2
        to_delete = min(deletable, key=lambda i: abs(i - centre))
        del msgs[to_delete]
        total -= counts.pop(to_delete)
        messages_dropped += 1
        # OpenAI refuses a reasoning item sent without the item it produced,
        # so one left with no function_call or assistant message after it
        # goes too. ``to_delete`` was never the last index, so both exist.
        before = to_delete - 1
        if _is_reasoning_item(msgs[before]) and not _is_reply_item(msgs[to_delete]):
            del msgs[before]
            fixed -= counts[before]
            total -= counts.pop(before)
            messages_dropped += 1

    # ---- STEP 5: Final trim on first/last ---------------------------------
    if trim_to_fit and msgs:
        ends = sorted({0, len(msgs) - 1}, key=lambda i: counts[i], reverse=True)
        for idx in ends:
            if msgs[idx] is None:
                continue
            # Cut until it fits: re-encoding the cut text can land a few
            # tokens off the count it was cut to, and any overshoot left here
            # sends the cap loop below, which halves the message.
            while (excess := overshoot()) > 0:
                before = counts[idx]
                if not _shorten_message_by(
                    msgs[idx], enc, math.ceil(excess / factor) + _TRIM_SLACK_TOKENS
                ):
                    break
                _recount(idx)
                if counts[idx] >= before:
                    break
    cap = start_cap
    while over_budget() and cap >= floor_cap:
        for idx in (0, -1):
            msg = msgs[idx]
            if msg is None or _has_file_parts(msg):
                continue
            if _is_tool_message(msg):
                _truncate_tool_message_content(msg, enc, cap)
                _recount(idx)
                continue
            text = msg.get("content") or ""
            if _tok_len(text, enc) > cap:
                msg["content"] = _truncate_middle_tokens(text, enc, cap)
                _recount(idx)
        cap //= 2

    # Filter out any None values that may have been introduced
    final_msgs: list[dict] = [m for m in msgs if m is not None]

    # ---- STEP 6: Final tool-pair validation ---------------------------------
    # After all compression steps, verify that every tool response has a
    # matching tool_call in a preceding assistant message. Remove orphans
    # to prevent API errors (e.g., Anthropic's "unexpected tool_use_id").
    final_msgs = validate_and_remove_orphan_tool_responses(final_msgs)

    final_count = sum(_scaled_msg_tokens(m) for m in final_msgs)
    final_shrinkable = final_count - reasoning_tokens(final_msgs)
    error = None
    if final_shrinkable + reserve > target_tokens:
        error = f"Could not compress below target ({final_shrinkable + reserve} > {target_tokens})"
    elif hard_limit_tokens is not None and final_count + reserve > hard_limit_tokens:
        error = f"Could not compress below limit ({final_count + reserve} > {hard_limit_tokens})"
    if error:
        logger.warning(error)

    return CompressResult(
        messages=final_msgs,
        token_count=final_count,
        was_compacted=True,
        error=error,
        original_token_count=original_count,
        messages_summarized=messages_summarized,
        messages_dropped=messages_dropped,
    )

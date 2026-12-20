"""A sentence about rows turned into a collection's filter: one small model call
whose answer is checked against the collection before anyone sees it."""

import asyncio
import json
import logging
import time
from datetime import date
from typing import Any, get_args

import anthropic
from pydantic import BaseModel, Field, ValidationError

from backend.api.utils.rate_limit import RateLimiter
from backend.copilot.price_card import compute_cost_usd, price_for
from backend.data.collections.fields import FieldSet
from backend.data.collections.model import (
    MAX_CONDITIONS,
    WRITTEN_BY,
    CollectionError,
    CollectionInfo,
    Condition,
    ConditionOp,
    FieldType,
    Sort,
)
from backend.data.collections.views import ViewSpec, check_view
from backend.data.platform_cost import (
    PlatformCostEntry,
    log_platform_cost_safe,
    usd_to_microdollars,
)
from backend.util.clients import get_anthropic_client
from backend.util.exceptions import MissingConfigError
from backend.util.service import UnhealthyServiceError

logger = logging.getLogger(__name__)

MODEL = "claude-haiku-5-5"
MAX_TEXT_CHARS = 300
# A filter is a few short objects; thinking is off, so this is all answer.
MAX_OUTPUT_TOKENS = 1024
CALL_TIMEOUT_SECONDS = 20
MAX_UNMET, MAX_UNMET_CHARS = 3, 120
WRITER_KINDS = ("user", "import", "otto", "expert", "workflow", "rule")

limiter = RateLimiter("collections:filter-text", max_requests=60, window_seconds=3600)

SYSTEM = (
    "You turn a person's description of the rows they want into filter "
    "conditions on their table. Use only the fields, operators and options "
    "listed. Conditions all hold at once (AND), so an either-or on one text "
    "field can't be expressed. Leave out anything the table cannot express "
    "rather than guessing, and put each part you left out in unmet, in the "
    "person's own words and at most eight of them."
)


class FilterFromText(BaseModel):
    conditions: list[Condition] = Field(default_factory=list)
    sort: Sort | None = None
    left_out: list[str] = Field(
        default_factory=list, description="Parts of the answer the table can't use."
    )


async def filter_from_text(
    user_id: str, info: CollectionInfo, text: str, today: date
) -> FilterFromText:
    client = get_anthropic_client()
    if client is None:
        raise MissingConfigError("Filling filters from a sentence is off here")
    started = time.monotonic()
    try:
        response = await asyncio.wait_for(
            client.messages.create(
                model=MODEL,
                max_tokens=MAX_OUTPUT_TOKENS,
                thinking={"type": "disabled"},
                output_config={
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": _schema(info)},
                },
                system=SYSTEM,
                messages=[{"role": "user", "content": _prompt(info, text, today)}],
            ),
            timeout=CALL_TIMEOUT_SECONDS,
        )
    except (asyncio.TimeoutError, anthropic.APIError) as e:
        logger.warning(f"Filter from text failed for user {user_id}: {e!r}")
        raise UnhealthyServiceError("Otto couldn't read that just now") from e
    await _log_cost(user_id, response.usage, time.monotonic() - started)
    if response.stop_reason != "end_turn":
        logger.warning(f"Filter from text stopped on {response.stop_reason}")
        raise UnhealthyServiceError("Otto couldn't read that just now")
    answer = next((b.text for b in response.content if b.type == "text"), "{}")
    return checked_answer(answer, info)


def checked_answer(answer: str, info: CollectionInfo) -> FilterFromText:
    """The model's answer kept only where the collection can run it."""
    try:
        raw: dict[str, Any] = json.loads(answer)
    except json.JSONDecodeError:
        return FilterFromText(left_out=["the whole answer"])
    fields = FieldSet(info.fields)
    kept: list[Condition] = []
    left_out: list[str] = []
    for item in raw.get("conditions") or []:
        condition = _checked(item, fields)
        if condition is None or len(kept) >= MAX_CONDITIONS:
            left_out.append(_described(item))
        else:
            kept.append(condition)
    sort = _checked_sort(raw.get("sort"), fields)
    if raw.get("sort") and sort is None:
        left_out.append(f"sort by {raw['sort'].get('field')}")
    unmet = [_clipped(str(u)) for u in raw.get("unmet") or []]
    left_out += unmet[:MAX_UNMET]
    return FilterFromText(conditions=kept, sort=sort, left_out=left_out)


def _clipped(text: str) -> str:
    if len(text) <= MAX_UNMET_CHARS:
        return text
    return text[:MAX_UNMET_CHARS].rsplit(" ", 1)[0] + "…"


def _checked(item: Any, fields: FieldSet) -> Condition | None:
    try:
        condition = Condition.model_validate(item)
        view = check_view(ViewSpec(name="check", conditions=[condition]), fields)
    except (ValidationError, CollectionError):
        return None
    if condition.field == WRITTEN_BY and condition.value not in WRITER_KINDS:
        return None
    return view.conditions[0]


def _checked_sort(item: Any, fields: FieldSet) -> Sort | None:
    if not item:
        return None
    try:
        sort = Sort.model_validate(item)
        return check_view(ViewSpec(name="check", sort=sort), fields).sort
    except (ValidationError, CollectionError):
        return None


def _described(item: Any) -> str:
    if not isinstance(item, dict):
        return "a condition"
    # A 0 or a False is the condition's value, so only a missing part is skipped.
    parts = (item.get(k) for k in ("field", "op", "value"))
    return " ".join(str(part) for part in parts if part is not None)


def _prompt(info: CollectionInfo, text: str, today: date) -> str:
    lines = [f"Today is {today.isoformat()}.", f'The table "{info.name}" has:']
    for field in info.fields:
        line = f"- {field.name} ({field.type.value})"
        if field.options:
            line += f", options: {', '.join(field.options)}"
        lines.append(line)
    lines += [
        f"- {WRITTEN_BY}: who last wrote the row; is or is_not one of "
        f"{', '.join(WRITER_KINDS)} (user is the person themself)",
        "Operators: is, is_not, contains (text), gt, lt, gte, lte (numbers and "
        "dates), empty, not_empty (no value), today, before_today, this_month "
        "(dates, no value), last_days, next_days (dates, value is a day count).",
        "Dates are YYYY-MM-DD. A select field takes one of its options.",
        f"The person wants: {text}",
    ]
    return "\n".join(lines)


def _schema(info: CollectionInfo) -> dict[str, Any]:
    names = [f.name for f in info.fields if f.type is not FieldType.FILE]
    value = {"anyOf": [{"type": t} for t in ("string", "number", "boolean", "null")]}
    condition = {
        "type": "object",
        "properties": {
            "field": {"type": "string", "enum": [*names, WRITTEN_BY]},
            "op": {"type": "string", "enum": list(get_args(ConditionOp))},
            "value": value,
        },
        "required": ["field", "op", "value"],
        "additionalProperties": False,
    }
    sort = {
        "type": "object",
        "properties": {
            "field": {"type": "string", "enum": names},
            "direction": {"type": "string", "enum": ["asc", "desc"]},
        },
        "required": ["field", "direction"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "conditions": {"type": "array", "items": condition},
            "sort": {"anyOf": [sort, {"type": "null"}]},
            "unmet": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["conditions", "sort", "unmet"],
        "additionalProperties": False,
    }


async def _log_cost(user_id: str, usage: Any, seconds: float) -> None:
    price = price_for(MODEL)
    cost = (
        compute_cost_usd(
            price=price,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )
        if price
        else None
    )
    await log_platform_cost_safe(
        PlatformCostEntry(
            user_id=user_id,
            block_name="collection_filter_from_text",
            provider="anthropic",
            model=MODEL,
            cost_microdollars=usd_to_microdollars(cost),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            duration=seconds,
            metadata={"source": "collection_filter_from_text"},
        )
    )

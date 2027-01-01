"""Shared LLM-output parsing for the brain-dump pipeline."""

import json
import re

# A brace that starts an object, rather than one in prose ("the {name} field").
_OPENS_AN_OBJECT_RE = re.compile(r'\{\s*["}]')


def parse_response_json(content: str) -> dict | None:
    """Parse the model's JSON, tolerating markdown fences, preamble and a
    second answer.

    Anthropic models have no OpenAI-style JSON mode, so the contract is
    prompt-level ("return ONLY valid JSON") and the parser forgives the
    three ways that commonly bends: a ```json fence around the object,
    stray prose before/after it, or an answer the model then corrects by
    writing the whole object again, where the last one counts.
    """
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return _last_object(text, start)
    return data if isinstance(data, dict) else None


def _last_object(text: str, start: int) -> dict | None:
    """The last of the JSON objects in *text* from the brace at *start* on,
    or ``None`` when one is cut off or malformed: it may be the correction."""
    decoder = json.JSONDecoder()
    answer = None
    while start != -1:
        try:
            answer, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            if _OPENS_AN_OBJECT_RE.match(text, start):
                return None
            end = start + 1
        start = text.find("{", end)
    return answer

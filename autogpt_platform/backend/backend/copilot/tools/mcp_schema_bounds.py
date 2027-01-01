"""Bounded text for an MCP tool's input schema: a one-line argument summary,
and the schema itself cut to a size as valid JSON."""

import json
from typing import Any

from pydantic import BaseModel

ERROR_SCHEMA_MAX_CHARS = 4000
PARAMS_SUMMARY_MAX_CHARS = 400
# Longer names are left out: a cut name can't be passed.
_PROPERTY_NAME_MAX_CHARS = 128
_TYPE_MAX_CHARS = 100
_PROPERTY_DESCRIPTION_MAX_CHARS = 120
_TRUNCATED = "nested structure omitted to bound context size"
_PROPERTIES_LEFT_OUT = (
    "nested structure omitted; {n} of {m} properties left out to bound context size"
)


class BoundedSchema(BaseModel):
    text: str
    shortened: bool


def summarize_params(schema: dict | None) -> str | None:
    """Compact one-line argument summary for a tool's input schema.

    Returns ``"query*, limit, filter"`` style output — top-level property
    names with required ones marked ``*`` — or ``None`` when the schema has
    no usable properties. Nested structure is intentionally dropped; one
    tool's full schema comes from describe_capability(tool=...), or with
    the hint an argument error returns.
    """
    if not isinstance(schema, dict):
        return None
    properties = schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        return None
    required = schema.get("required")
    required_names = (
        {name for name in required if isinstance(name, str)}
        if isinstance(required, list)
        else set()
    )
    summary = ", ".join(
        f"{name}*" if name in required_names else name for name in properties
    )
    if len(summary) > PARAMS_SUMMARY_MAX_CHARS:
        summary = summary[:PARAMS_SUMMARY_MAX_CHARS] + "…"
    return summary


def bounded_schema_hint(schema: dict | None, max_chars: int) -> str:
    """Serialize *schema* as valid JSON of at most *max_chars*."""
    return bounded_schema(schema, max_chars).text


def bounded_schema(schema: dict | None, max_chars: int) -> BoundedSchema:
    """*schema* as valid JSON of at most *max_chars*, and whether it had to
    be shortened.

    Small schemas pass through verbatim. Oversized ones are reduced
    structurally: top-level properties keep only their ``type`` and a
    shortened ``description``, plus the ``required`` list and a
    ``$truncated`` marker; then descriptions go; then properties, required
    ones kept first, with the marker saying how many were left out.
    """
    full = json.dumps(schema)
    if len(full) <= max_chars:
        return BoundedSchema(text=full, shortened=False)
    return BoundedSchema(text=_shortened(schema, max_chars), shortened=True)


def _shortened(schema: dict | None, max_chars: int) -> str:
    """*schema* reduced to fit *max_chars*. The result is at most three
    levels deep, so the reply can always write it."""
    if not isinstance(schema, dict):
        return json.dumps({"$truncated": "schema omitted: not an object"})
    properties = _reduced_properties(schema.get("properties"))
    required = schema.get("required")
    reduced = {
        "type": _kept_type(schema.get("type")) or "object",
        "properties": properties,
        "required": [
            name
            for name in (required if isinstance(required, list) else [])
            if isinstance(name, str) and name in properties
        ],
        "$truncated": _TRUNCATED,
    }
    text = json.dumps(reduced)
    if len(text) <= max_chars:
        return text
    for entry in properties.values():
        entry.pop("description", None)
    text = json.dumps(reduced)
    if len(text) <= max_chars:
        return text
    return _fit_properties(reduced, max_chars)


def _reduced_properties(properties: Any) -> dict[str, dict[str, Any]]:
    reduced: dict[str, dict[str, Any]] = {}
    if not isinstance(properties, dict):
        return reduced
    for name, prop in properties.items():
        if len(name) > _PROPERTY_NAME_MAX_CHARS:
            continue
        entry: dict[str, Any] = {}
        if isinstance(prop, dict):
            if (kept := _kept_type(prop.get("type"))) is not None:
                entry["type"] = kept
            if isinstance(prop.get("description"), str):
                entry["description"] = prop["description"][
                    :_PROPERTY_DESCRIPTION_MAX_CHARS
                ]
        reduced[name] = entry
    return reduced


def _kept_type(value: Any) -> str | list[str] | None:
    """A ``type`` worth keeping: a string, or a list of strings, whose JSON
    is short."""
    if isinstance(value, str) or (
        isinstance(value, list) and all(isinstance(item, str) for item in value)
    ):
        return value if len(json.dumps(value)) <= _TYPE_MAX_CHARS else None
    return None


def _fit_properties(reduced: dict[str, Any], max_chars: int) -> str:
    """Add properties, required ones first, while the JSON stays within
    *max_chars*: its size is counted as each one goes in, not re-serialised."""
    properties: dict[str, dict[str, Any]] = reduced["properties"]
    required = set(reduced["required"])
    order = [name for name in properties if name in required]
    order += [name for name in properties if name not in required]
    total = len(properties)
    # The marker as long as it can get, so the real one never overruns.
    longest_marker = _PROPERTIES_LEFT_OUT.format(n=total, m=total)
    skeleton = {**reduced, "properties": {}, "required": [], "$truncated": ""}
    size = len(json.dumps({**skeleton, "$truncated": longest_marker}))
    kept: dict[str, dict[str, Any]] = {}
    kept_required: list[str] = []
    for name in order:
        key = json.dumps(name)
        cost = len(key) + 2 + len(json.dumps(properties[name])) + (2 if kept else 0)
        if name in required:
            cost += len(key) + (2 if kept_required else 0)
        if size + cost > max_chars:
            break
        size += cost
        kept[name] = properties[name]
        if name in required:
            kept_required.append(name)
    marker = _PROPERTIES_LEFT_OUT.format(n=total - len(kept), m=total)
    return json.dumps(
        {
            **skeleton,
            "properties": kept,
            "required": kept_required,
            "$truncated": marker,
        }
    )

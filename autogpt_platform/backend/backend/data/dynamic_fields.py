"""
Utilities for handling dynamic field names with special delimiters.

Dynamic fields allow graphs to connect complex data structures using special delimiters:
- _#_ for dictionary keys (e.g., "values_#_name" → values["name"])
- _$_ for list indices (e.g., "items_$_0" → items[0])
- _@_ for object attributes (e.g., "obj_@_attr" → obj.attr)
"""

import copy
import json
from typing import Any

from backend.util.mock import MockObject

# Dynamic field delimiters
LIST_SPLIT = "_$_"
DICT_SPLIT = "_#_"
OBJC_SPLIT = "_@_"

DYNAMIC_DELIMITERS = (LIST_SPLIT, DICT_SPLIT, OBJC_SPLIT)


def extract_base_field_name(field_name: str) -> str:
    """
    Extract the base field name from a dynamic field name by removing all dynamic suffixes.

    Examples:
        extract_base_field_name("values_#_name") → "values"
        extract_base_field_name("items_$_0") → "items"
        extract_base_field_name("obj_@_attr") → "obj"
        extract_base_field_name("regular_field") → "regular_field"

    Args:
        field_name: The field name that may contain dynamic delimiters

    Returns:
        The base field name without any dynamic suffixes
    """
    base_name = field_name
    for delimiter in DYNAMIC_DELIMITERS:
        if delimiter in base_name:
            base_name = base_name.split(delimiter)[0]
    return base_name


def is_dynamic_field(field_name: str) -> bool:
    """
    Check if a field name contains dynamic delimiters.

    Args:
        field_name: The field name to check

    Returns:
        True if the field contains any dynamic delimiters, False otherwise
    """
    return any(delimiter in field_name for delimiter in DYNAMIC_DELIMITERS)


def get_dynamic_field_description(field_name: str) -> str:
    """
    Generate a description for a dynamic field based on its structure.

    Args:
        field_name: The full dynamic field name (e.g., "values_#_name")

    Returns:
        A descriptive string explaining what this dynamic field represents
    """
    try:
        parsed = parse_dynamic_field(field_name)
    except ValueError:
        parsed = None
    if not parsed or not parsed[1]:
        return f"Value for {field_name}"

    base_name, tokens = parsed
    path = base_name
    for delim, ident in tokens:
        if delim == DICT_SPLIT:
            path += f"['{ident}']"
        elif delim == LIST_SPLIT:
            path += f"[{ident}]"
        else:
            path += f".{ident}"

    delim, ident = tokens[-1]
    if delim == DICT_SPLIT:
        return f"Dictionary field '{ident}' for base field '{base_name}' ({path})"
    if delim == LIST_SPLIT:
        return f"List item {ident} for base field '{base_name}' ({path})"
    return f"Object attribute '{ident}' for base field '{base_name}' ({path})"


# Keys that make a JSON schema say something about the value it accepts.
_SCHEMA_TYPE_KEYS = frozenset(
    {"type", "anyOf", "oneOf", "allOf", "enum", "const", "properties", "items"}
)


def get_dynamic_field_schema(
    base_field_schema: dict[str, Any], field_name: str
) -> dict[str, Any] | None:
    """
    Find the JSON schema of the value a dynamic pin writes into its base field,
    e.g. the `duration_minutes` schema for "timing_#_duration_minutes" when
    `timing` is a union of models. A key found in several `anyOf`/`oneOf`
    variants with different schemas gets an `anyOf` of them; one constrained by
    several `allOf` members gets an `allOf`.

    `base_field_schema` must have its `$ref`s resolved, as
    `BlockSchema.jsonschema()` does; a `$ref` leaf counts as unconstrained.

    Returns None when the path is invalid or leads to a value the base schema
    leaves unconstrained (e.g. a `dict[str, Any]` value, or a union with an
    untyped variant).
    """
    try:
        parsed = parse_dynamic_field(field_name)
    except ValueError:
        return None
    if not parsed or not parsed[1]:
        return None

    current: dict[str, Any] | None = base_field_schema
    for delim, ident in parsed[1]:
        current = _leaf_schema(current, delim, ident)
        if current is None:
            return None
    if _is_unconstrained(current):
        return None
    return copy.deepcopy(current)


def _leaf_schema(
    schema: dict[str, Any], delim: str, ident: str
) -> dict[str, Any] | None:
    """The schema of `schema`'s child at one path step, or None if it has none."""
    parts: list[dict[str, Any]] = []
    if (own := _child_schema(schema, delim, ident)) is not None:
        parts.append(own)
    for member in schema.get("allOf") or []:
        if isinstance(member, dict):
            if (child := _leaf_schema(member, delim, ident)) is not None:
                parts.append(child)
    for key in ("anyOf", "oneOf"):
        alternatives = [
            child
            for member in schema.get(key) or []
            if isinstance(member, dict)
            and (child := _leaf_schema(member, delim, ident)) is not None
        ]
        if alternatives:
            parts.append(_combine("anyOf", alternatives))
    if not parts:
        return None
    return _combine("allOf", parts)


def _combine(keyword: str, schemas: list[dict[str, Any]]) -> dict[str, Any]:
    """
    One schema for `schemas` joined by `anyOf` (any may match: an unconstrained
    one makes the whole unconstrained) or `allOf` (all must match: unconstrained
    ones add nothing).
    """
    if keyword == "anyOf" and any(_is_unconstrained(s) for s in schemas):
        return {}
    unique: dict[str, dict[str, Any]] = {}
    for schema in schemas:
        if not _is_unconstrained(schema):
            unique.setdefault(json.dumps(schema, sort_keys=True, default=str), schema)
    if not unique:
        return {}
    if len(unique) == 1:
        return next(iter(unique.values()))
    return {keyword: list(unique.values())}


def _is_unconstrained(schema: dict[str, Any]) -> bool:
    return not (_SCHEMA_TYPE_KEYS & schema.keys())


def _child_schema(
    schema: dict[str, Any], delim: str, ident: str
) -> dict[str, Any] | None:
    if delim == LIST_SPLIT:
        try:
            index = _parse_list_index(ident)
        except ValueError:
            return None  # the executor can't merge this pin either
        prefix_items = schema.get("prefixItems")
        if isinstance(prefix_items, list) and index < len(prefix_items):
            return _subschema(prefix_items[index])
        return _subschema(schema.get("items"))

    properties = schema.get("properties")
    if isinstance(properties, dict) and isinstance(properties.get(ident), dict):
        return properties[ident]
    if delim == DICT_SPLIT:
        return _subschema(schema.get("additionalProperties"))
    return None


def _subschema(value: Any) -> dict[str, Any] | None:
    """`items`/`additionalProperties` as a schema: `true` accepts anything."""
    if value is True:
        return {}
    return value if isinstance(value, dict) else None


def is_tool_pin(name: str) -> bool:
    """Check if a pin name represents a tool connection."""
    return name.startswith("tools_^_") or name == "tools"


def sanitize_pin_name(name: str) -> str:
    sanitized_name = extract_base_field_name(name)
    if is_tool_pin(sanitized_name):
        return "tools"
    return sanitized_name


# --------------------------------------------------------------------------- #
#  Dynamic field parsing and merging utilities
# --------------------------------------------------------------------------- #


def parse_dynamic_field(field_name: str) -> tuple[str, list[tuple[str, str]]] | None:
    """
    Split a field name into its base name and its `(delimiter, identifier)` path,
    e.g. "items_$_0_#_name" → ("items", [("_$_", "0"), ("_#_", "name")]).

    A plain name has an empty path; malformed syntax returns None, and a
    path over the size caps raises ValueError.
    """
    delim, pos = _next_delim(field_name)
    if delim is None:
        return field_name, []
    tokens = _tokenise_bounded(field_name[pos:])
    if tokens is None:
        return None
    return field_name[:pos], tokens


def assert_safe_pin_name(name: str, *, is_output: bool = False) -> None:
    """
    Raise ValueError if a (possibly flattened) pin name encodes an unsafe
    dynamic path. Called where a pin name is stored so one never persists, and
    a backstop for the use-site guards in `_assign`/`parse_execution_output`.
    At save time the padding budget covers this input pin alone. At execution
    the merge counts list growth across the node's whole input. Output
    selectors read existing slots.
    """
    delim, pos = _next_delim(name)
    if delim is None:
        return  # plain field name, nothing dynamic to check
    tokens = _tokenise_bounded(name[pos:])
    if tokens is None:
        return  # not a valid dynamic path; stored/handled as a raw scalar key
    padding = None if is_output else _PaddingBudget()
    for d, ident in tokens:
        if d == OBJC_SPLIT and not is_safe_object_attribute(ident):
            raise ValueError(f"unsafe object attribute in pin name {name!r}")
        if d == LIST_SPLIT:
            index = _parse_list_index(ident)
            if padding is not None:
                try:
                    padding.spend(index + 1)
                except ValueError as exc:
                    raise ValueError(f"{exc} in pin name {name!r}") from exc


def _next_delim(s: str) -> tuple[str | None, int]:
    """
    Return the *earliest* delimiter appearing in `s` and its index.

    If none present → (None, -1).
    """
    first: str | None = None
    pos = len(s)  # sentinel: larger than any real index
    for d in DYNAMIC_DELIMITERS:
        i = s.find(d)
        if 0 <= i < pos:
            first, pos = d, i
    return first, (pos if first else -1)


def _tokenise(path: str) -> list[tuple[str, str]] | None:
    """
    Convert the raw path string (starting with a delimiter) into
    [ (delimiter, identifier), … ] or None if the syntax is malformed.
    """
    tokens: list[tuple[str, str]] = []
    while path:
        # 1. Which delimiter starts this chunk?
        delim = next((d for d in DYNAMIC_DELIMITERS if path.startswith(d)), None)
        if delim is None:
            return None  # invalid syntax

        # 2. Slice off the delimiter, then up to the next delimiter (or EOS)
        path = path[len(delim) :]
        nxt_delim, pos = _next_delim(path)
        token, path = (
            path[: pos if pos != -1 else len(path)],
            path[pos if pos != -1 else len(path) :],
        )
        if token == "":
            return None  # empty identifier is invalid
        tokens.append((delim, token))
    return tokens


def parse_execution_output(
    output_item: tuple[str, Any],
    link_output_selector: str,
    sink_node_id: str | None = None,
    sink_pin_name: str | None = None,
) -> Any:
    """
    Retrieve a nested value out of `output` using the flattened `link_output_selector`.

    On any failure (wrong name, wrong type, out-of-range, bad path) returns **None**.

    ### Special Case: Tool pins
    For regular output pins, the `output_item`'s name will simply be the field name, and
    `link_output_selector` (= the `source_name` of the link) may provide a "selector"
    used to extract part of the output value and route it through the link
    to the next node.

    However, for tool pins, it is the other way around: the `output_item`'s name
    provides the routing information (`tools_^_{sink_node_id}_~_{field_name}`),
    and the `link_output_selector` is simply `"tools"`
    (or `"tools_^_{tool_name}_~_{field_name}"` for backward compatibility).

    Args:
        output_item: Tuple of (base_name, data) representing a block output entry.
        link_output_selector: The flattened field name to extract from the output data.
        sink_node_id: Sink node ID, used for tool use routing.
        sink_pin_name: Sink pin name, used for tool use routing.

    Returns:
        The value at the specified path, or `None` if not found/invalid.
    """
    output_pin_name, data = output_item

    # Special handling for tool pins
    if is_tool_pin(link_output_selector) and (  # "tools" or "tools_^_…"
        output_pin_name.startswith("tools_^_") and "_~_" in output_pin_name
    ):
        if not (sink_node_id and sink_pin_name):
            raise ValueError(
                "sink_node_id and sink_pin_name must be provided for tool pin routing"
            )

        # Extract routing information from emit key: tools_^_{node_id}_~_{field}
        selector = output_pin_name[8:]  # Remove "tools_^_" prefix
        target_node_id, target_input_pin = selector.split("_~_", 1)
        if target_node_id == sink_node_id and target_input_pin == sink_pin_name:
            return data
        else:
            return None

    # Exact match → whole object
    if link_output_selector == output_pin_name:
        return data

    # Must start with the expected name
    if not link_output_selector.startswith(output_pin_name):
        return None
    path = link_output_selector[len(output_pin_name) :]
    if not path:
        return None  # nothing left to parse

    try:
        tokens = _tokenise_bounded(path)
    except ValueError:
        return None
    if tokens is None:
        return None

    cur: Any = data
    for delim, ident in tokens:
        if delim == LIST_SPLIT:
            # list[index]
            try:
                idx = int(ident)
            except ValueError:
                return None
            if idx < 0 or not isinstance(cur, list) or idx >= len(cur):
                return None
            cur = cur[idx]

        elif delim == DICT_SPLIT:
            if not isinstance(cur, dict) or ident not in cur:
                return None
            cur = cur[ident]

        elif delim == OBJC_SPLIT:
            # Instance data only: public names like `gi_frame` lead off the value.
            attrs = getattr(cur, "__dict__", {})
            if not is_safe_object_attribute(ident) or ident not in attrs:
                return None
            cur = attrs[ident]

        else:
            return None  # unreachable

    return cur


def _assign(
    container: Any,
    tokens: list[tuple[str, str]],
    value: Any,
    padding: "_PaddingBudget",
) -> Any:
    """
    Recursive helper that *returns* the (possibly new) container with
    `value` assigned along the remaining `tokens` path.
    """
    if not tokens:
        return value  # leaf reached

    delim, ident = tokens[0]
    rest = tokens[1:]

    # ---------- list ----------
    if delim == LIST_SPLIT:
        idx = _parse_list_index(ident)

        if not isinstance(container, list):
            container = []

        padding.spend(idx + 1 - len(container))
        while len(container) <= idx:
            container.append(None)
        container[idx] = _assign(container[idx], rest, value, padding)
        return container

    # ---------- dict ----------
    if delim == DICT_SPLIT:
        if not isinstance(container, dict):
            container = {}
        container[ident] = _assign(container.get(ident), rest, value, padding)
        return container

    # ---------- object ----------
    if delim == OBJC_SPLIT:
        if not is_safe_object_attribute(ident):
            raise ValueError(f"unsafe object attribute {ident!r}")
        if not hasattr(container, "__dict__"):
            container = MockObject()
        setattr(
            container,
            ident,
            _assign(getattr(container, ident, None), rest, value, padding),
        )
        return container

    return value  # unreachable


def apply_input_defaults(
    data: dict[str, Any], defaults: dict[str, Any]
) -> dict[str, Any]:
    """Keep supplied inputs in their original order after all remaining defaults."""
    result = {key: value for key, value in defaults.items() if key not in data}
    result.update(data)
    return result


def merge_execution_input(data: dict[str, Any]) -> dict[str, Any]:
    """
    Reconstruct nested objects from a *flattened* dict of key → value.

    Pins are assigned in input order. A later pin replaces the value at its
    path, including any incompatible container needed to reach that path.
    Sibling entries in compatible containers are preserved.
    Callers combining defaults with supplied inputs must use
    `apply_input_defaults` to place all supplied inputs after the defaults.

    Raises ValueError on an unsafe or oversized dynamic path.

    Args:
        data: Dictionary with potentially flattened dynamic field keys

    Returns:
        Dictionary with nested objects reconstructed from flattened keys
    """
    merged: dict[str, Any] = {}
    padding = _PaddingBudget()

    for key, value in data.items():
        parsed = parse_dynamic_field(key)
        if parsed is None or not parsed[1]:
            # A plain key, or an invalid one kept as a scalar under the raw name
            merged[key] = value
            continue

        base, tokens = parsed
        merged[base] = _assign(merged.get(base), tokens, value, padding)

    data.update(merged)
    return data


# Block ID → the node field holding the schema of the inputs its nodes define for
# themselves: a sub-agent's workflow inputs and an MCP tool's arguments.
NODE_INPUT_SCHEMA_FIELDS = {
    "e189baac-8c20-45a1-94a7-55177ea42565": "input_schema",  # AgentExecutorBlock
    "a0a4b1c2-d3e4-4f56-a7b8-c9d0e1f2a3b4": "tool_input_schema",  # MCPToolBlock
}


def node_input_schema(
    block_id: str, block_input_schema: dict[str, Any], input_default: dict[str, Any]
) -> dict[str, Any]:
    """
    The schema of a node's inputs: its block's, with the fields a sub-agent or MCP
    tool node defines for itself, and their `$defs`, on top.
    """
    field = NODE_INPUT_SCHEMA_FIELDS.get(block_id)
    own = input_default.get(field) if field else None
    if not isinstance(own, dict):
        return block_input_schema
    return {
        **own,
        "properties": {**_properties(block_input_schema), **_properties(own)},
    }


def object_attributes_as_keys(
    data: dict[str, Any], input_schema: dict[str, Any]
) -> dict[str, Any]:
    """
    Rewrite each `_@_` step into an object-typed value as `_#_`, since the run
    passes an object as a dict and `_@_` would replace it with a bare object.
    `input_schema` is the node's input schema; its local `$defs` refs are followed.
    """
    if not any(OBJC_SPLIT in key for key in data):
        return data
    properties = _properties(input_schema)
    targets = {
        f"#/{section}/{name}": schema
        for section in ("$defs", "definitions")
        if isinstance(defs := input_schema.get(section), dict)
        for name, schema in defs.items()
    }
    return {
        _as_dict_key(key, properties, targets): value for key, value in data.items()
    }


def _properties(schema: dict[str, Any]) -> dict[str, Any]:
    properties = schema.get("properties")
    return properties if isinstance(properties, dict) else {}


def _as_dict_key(pin: str, properties: dict[str, Any], targets: dict[str, Any]) -> str:
    if OBJC_SPLIT not in pin:
        return pin
    try:
        parsed = parse_dynamic_field(pin)
    except ValueError:
        return pin  # the merge raises on it
    if not parsed or not parsed[1]:
        return pin

    base, tokens = parsed
    schema = properties.get(base)
    path = base
    for delim, ident in tokens:
        schema = _with_refs_followed(schema, targets)
        if delim == OBJC_SPLIT and schema is not None and _is_object_valued(schema):
            delim = DICT_SPLIT
        path += delim + ident
        schema = _leaf_schema(schema, delim, ident) if schema is not None else None
    return path


# Refs are followed one level below the step the walk is on, so nested and recursive
# models are followed as deep as the pin goes; a remote ref is never fetched.
def _with_refs_followed(schema: Any, targets: dict[str, Any]) -> dict[str, Any] | None:
    schema = _children_followed(schema, targets)
    if not isinstance(schema, dict):
        return None  # JSON Schema allows `true` and `false`; neither types the value
    for key in ("anyOf", "oneOf", "allOf"):
        if isinstance(members := schema.get(key), list):
            schema[key] = [_children_followed(m, targets) for m in members]
    return schema


def _children_followed(schema: Any, targets: dict[str, Any]) -> Any:
    schema = _followed(schema, targets)
    if not isinstance(schema, dict):
        return schema
    schema = dict(schema)
    if isinstance(properties := schema.get("properties"), dict):
        schema["properties"] = {k: _followed(v, targets) for k, v in properties.items()}
    for key in ("items", "additionalProperties"):
        if key in schema:
            schema[key] = _followed(schema[key], targets)
    if isinstance(prefix_items := schema.get("prefixItems"), list):
        schema["prefixItems"] = [_followed(item, targets) for item in prefix_items]
    return schema


def _followed(schema: Any, targets: dict[str, Any]) -> Any:
    ref = schema.get("$ref") if isinstance(schema, dict) else None
    return targets.get(ref, schema) if isinstance(ref, str) else schema


def _is_object_valued(schema: dict[str, Any]) -> bool:
    if schema.get("type") == "object":
        return True
    return any(
        isinstance(member, dict) and _is_object_valued(member)
        for key in ("anyOf", "oneOf", "allOf")
        for member in schema.get(key) or []
    )


# An _@_ token is used directly as a setattr/getattr target, so it must be a
# plain public identifier; a dunder or leading-underscore name would let a
# flattened pin walk into an object's internals.
def is_safe_object_attribute(ident: str) -> bool:
    return ident.isidentifier() and not ident.startswith("_")


# A _$_ token pads a list up to its index, so both one index and all the padding
# one merge does are capped; no builder produces a legitimate pin near either.
MAX_DYNAMIC_LIST_INDEX = 10_000
MAX_DYNAMIC_LIST_PADDING = MAX_DYNAMIC_LIST_INDEX + 1

# Tokenising is quadratic in the path's length and each token is a level of
# recursion in _assign, so a path's size is capped before it is parsed.
MAX_DYNAMIC_PATH_LENGTH = 1024
MAX_DYNAMIC_PATH_TOKENS = 32


def _parse_list_index(ident: str) -> int:
    try:
        idx = int(ident)
    except ValueError:
        raise ValueError("index must be an integer")
    if idx < 0 or idx > MAX_DYNAMIC_LIST_INDEX:
        raise ValueError(f"list index out of range (0..{MAX_DYNAMIC_LIST_INDEX})")
    return idx


def _tokenise_bounded(path: str) -> list[tuple[str, str]] | None:
    if len(path) > MAX_DYNAMIC_PATH_LENGTH:
        raise ValueError(
            f"dynamic pin path longer than {MAX_DYNAMIC_PATH_LENGTH} characters"
        )
    tokens = _tokenise(path)
    if tokens is not None and len(tokens) > MAX_DYNAMIC_PATH_TOKENS:
        raise ValueError(
            f"dynamic pin path deeper than {MAX_DYNAMIC_PATH_TOKENS} levels"
        )
    return tokens


class _PaddingBudget:
    """List slots one merge_execution_input call may still pad, across all keys."""

    def __init__(self) -> None:
        self.left = MAX_DYNAMIC_LIST_PADDING

    def spend(self, slots: int) -> None:
        if slots <= 0:
            return
        if slots > self.left:
            raise ValueError(
                f"dynamic list padding exceeds {MAX_DYNAMIC_LIST_PADDING} slots"
            )
        self.left -= slots

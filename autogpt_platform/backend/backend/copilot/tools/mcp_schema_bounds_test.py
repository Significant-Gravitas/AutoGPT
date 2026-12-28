"""Tests for the bounding helpers for MCP tool schemas.

MCP servers control tool counts, descriptions, and schemas — every
dimension surfaced to the model must stay bounded or a large catalog can
context-bomb the session.
"""

import json

import pytest

from backend.copilot.tools.mcp_schema_bounds import (
    ERROR_SCHEMA_MAX_CHARS,
    PARAMS_SUMMARY_MAX_CHARS,
    bounded_schema_hint,
    summarize_params,
)

HOSTILE_SCHEMAS = {
    "5,000 properties": {
        "type": "object",
        "properties": {
            f"p{i}": {"type": "string", "description": "d" * 200} for i in range(5000)
        },
        "required": [f"p{i}" for i in range(0, 5000, 7)],
    },
    "a 100 KB type": {"type": "object", "properties": {"a": {"type": "t" * 100_000}}},
    "a 100 KB top-level type": {"type": "t" * 100_000, "properties": {}},
    "10 KB property names": {
        "type": "object",
        "properties": {"n" * 10_000 + str(i): {"type": "string"} for i in range(20)},
    },
    "400 properties": {
        "type": "object",
        "properties": {
            f"setting_{i}": {"type": "string", "description": "One setting. " * 9}
            for i in range(400)
        },
    },
    "a long required list": {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"] * 100_000,
    },
    "not an object": ["x"] * 50_000,
}


class TestBoundedSchemaHint:
    def test_small_schema_passes_through_verbatim(self):
        schema = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }
        assert json.loads(bounded_schema_hint(schema, ERROR_SCHEMA_MAX_CHARS)) == schema

    def test_oversized_schema_reduces_to_valid_marked_json(self):
        schema = {
            "type": "object",
            "properties": {
                f"field_{i}": {
                    "type": "object",
                    "description": "x" * 300,
                    "properties": {"nested": {"type": "string", "enum": ["v"] * 50}},
                }
                for i in range(20)
            },
            "required": ["field_0"],
        }
        assert len(json.dumps(schema)) > ERROR_SCHEMA_MAX_CHARS

        hint = bounded_schema_hint(schema, ERROR_SCHEMA_MAX_CHARS)
        payload = json.loads(hint)  # must be valid JSON, not a sliced string
        assert "$truncated" in payload
        assert payload["required"] == ["field_0"]
        assert set(payload["properties"]) == set(schema["properties"])
        # Nested structure is dropped; per-property entries keep type +
        # shortened description only.
        assert "properties" not in payload["properties"]["field_0"]
        assert len(payload["properties"]["field_0"]["description"]) <= 120
        assert len(hint) < len(json.dumps(schema))

    @pytest.mark.parametrize("max_chars", [ERROR_SCHEMA_MAX_CHARS, 8000, 60_000])
    @pytest.mark.parametrize("shape", HOSTILE_SCHEMAS)
    def test_a_hostile_schema_comes_back_as_json_within_its_cap(
        self, shape: str, max_chars: int
    ):
        hint = bounded_schema_hint(HOSTILE_SCHEMAS[shape], max_chars)

        assert len(hint) <= max_chars
        assert isinstance(json.loads(hint), dict)

    def test_properties_are_cut_required_ones_first_and_counted(self):
        names = [f"p{i:04d}" for i in range(1000)]
        required = names[::-100]
        schema = {
            "type": "object",
            "properties": {name: {"type": "string"} for name in names},
            "required": required,
        }

        payload = json.loads(bounded_schema_hint(schema, ERROR_SCHEMA_MAX_CHARS))

        kept = list(payload["properties"])
        assert kept[: len(required)] == sorted(required)
        assert (
            kept[len(required) :]
            == [n for n in names if n not in required][: len(kept) - len(required)]
        )
        assert payload["required"] == sorted(required)
        assert payload["$truncated"] == (
            f"nested structure omitted; {1000 - len(kept)} of 1000 properties "
            "left out to bound context size"
        )


class TestSummarizeParams:
    def test_marks_required_and_caps_length(self):
        schema = {
            "properties": {f"param_{i:03d}": {"type": "string"} for i in range(100)},
            "required": ["param_000"],
        }
        summary = summarize_params(schema)
        assert summary is not None
        assert summary.startswith("param_000*")
        assert len(summary) <= PARAMS_SUMMARY_MAX_CHARS + 1  # +ellipsis

    def test_no_properties_returns_none(self):
        assert summarize_params({}) is None
        assert summarize_params(None) is None

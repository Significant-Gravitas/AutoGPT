"""Offline response contract for the Stripe API version used by the journeys."""

import gzip
import json
import re
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft4Validator

SPEC = Path(__file__).parent / "fixtures" / "stripe" / "spec3.json.gz"


def _as_json_schema(value: Any) -> Any:
    if isinstance(value, list):
        return [_as_json_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    schema = {key: _as_json_schema(item) for key, item in value.items()}
    # Stripe describes fixed resource fields with properties and dictionaries
    # (e.g. metadata) with additionalProperties. Catch typos in fixed fields.
    if schema.get("type") == "object" and schema.get("properties"):
        schema.setdefault("additionalProperties", False)
    if schema.get("nullable") is True:
        del schema["nullable"]
        return {"anyOf": [schema, {"type": "null"}]}
    return schema


@cache
def spec() -> dict[str, Any]:
    with gzip.open(SPEC, "rt", encoding="utf-8") as source:
        return json.load(source)


@cache
def components() -> dict[str, Any]:
    return {"schemas": _as_json_schema(spec()["components"]["schemas"])}


def validate(schema: dict[str, Any], payload: Any) -> None:
    Draft4Validator({"components": components(), "allOf": [schema]}).validate(payload)


def validate_resource(name: str, body: Any) -> None:
    validate({"$ref": f"#/components/schemas/{name}"}, body)


def validate_response(method: str, path: str, status: int, payload: Any) -> None:
    if status >= 400:
        validate_resource("error", payload)
        return
    paths = spec()["paths"]
    operations = paths.get(path)
    if operations is None:
        for template, candidate in paths.items():
            if "{" in template and re.fullmatch(
                re.sub(r"\{[^}]+\}", "[^/]+", template), path
            ):
                operations = candidate
                break
    assert (
        operations and method.lower() in operations
    ), f"No Stripe operation for {method} {path}"
    response = operations[method.lower()]["responses"][str(status)]
    validate(
        _as_json_schema(response["content"]["application/json"]["schema"]), payload
    )


def validate_event(event: dict[str, Any]) -> None:
    validate_resource("event", event)
    resource = event["type"].rsplit(".", 1)[0]
    if resource == "customer.subscription":
        resource = "subscription"
    validate_resource(resource, event["data"]["object"])

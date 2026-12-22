"""A request for a route of the web app, as its pages would send it: its path
parameters, required query parameters and body from its OpenAPI operation,
with each parameter or field the caller's world has a value for given that
value, and anything else the plainest valid value of its type."""

import json
import re
from collections.abc import Mapping
from typing import Any

from backend.api.rest_api import app

# What a parameter gets when the world holds nothing it could name: a
# well-formed id no row has.
NO_SUCH_ID = "5ee5c0de-0000-4000-8000-000000000000"
# The key in a world's values for the text a string field gets, so that a
# name or slug unique across the app can't collide between two worlds.
TEXT = "<text>"
# A key ending in this holds a route's whole request body...
BODY = ":<body>"
# ...and one ending in this, query parameters a page adds to the required ones.
QUERY = ":<query>"
_PARAMETER = re.compile(r"\{(\w+)(?::\w+)?\}")


def request_for(method: str, path: str, values: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments for ``httpx.AsyncClient.request`` that call the route
    *method* *path* with *values*: a parameter or body field name, or
    ``METHOD path:name`` for one route's, to its value."""
    key = f"{method} {path}"
    operation = _operation(method, path)
    url = _PARAMETER.sub(
        lambda match: str(_named(key, match.group(1), values) or NO_SUCH_ID), path
    )
    params = {
        parameter["name"]: _example(
            parameter.get("schema", {}), parameter["name"], key, values
        )
        for parameter in operation.get("parameters", [])
        if parameter["in"] == "query" and parameter.get("required")
    }
    params.update(values.get(f"{key}{QUERY}", {}))
    return {
        "method": method,
        "url": url,
        "params": params,
        **_body(operation.get("requestBody"), key, values),
    }


def _operation(method: str, path: str) -> dict:
    path = _PARAMETER.sub(lambda match: "{" + match.group(1) + "}", path)
    return app.openapi()["paths"].get(path, {}).get(method.lower(), {})


def _named(key: str, name: str, values: Mapping[str, Any]) -> Any:
    return values.get(f"{key}:{name}", values.get(name))


def _body(request_body: dict | None, key: str, values: Mapping[str, Any]) -> dict:
    whole = values.get(f"{key}{BODY}")
    if whole is not None:
        return {"json": whole}
    if not request_body:
        return {}
    content = request_body.get("content", {})
    if "application/json" in content:
        schema = content["application/json"].get("schema", {})
        return {"json": _example(schema, "", key, values)}
    for form_type in ("multipart/form-data", "application/x-www-form-urlencoded"):
        if form_type not in content:
            continue
        schema = content[form_type].get("schema", {})
        files = {
            name: ("sweep.txt", b"sweep", "text/plain")
            for name, field in _resolve(schema).get("properties", {}).items()
            if _is_file(field)
        }
        data = {
            name: value if isinstance(value, str) else json.dumps(value)
            for name, value in (_example(schema, "", key, values) or {}).items()
            if name not in files
        }
        return {"data": data, "files": files} if files else {"data": data}
    return {}


def _is_file(schema: dict) -> bool:
    schema = _resolve(schema)
    if schema.get("type") == "array":
        return _is_file(schema.get("items", {}))
    return (
        schema.get("format") == "binary"
        or schema.get("contentMediaType") == "application/octet-stream"
    )


def _resolve(schema: dict) -> dict:
    while "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        schema = app.openapi()["components"]["schemas"][name]
    return schema


def _example(schema: dict, name: str, key: str, values: Mapping[str, Any]) -> Any:
    """A value of *schema* for the parameter or field *name*: the world's
    value under that name when it has one, else the plainest valid one."""
    named = _named(key, name, values) if name else None
    if named is not None:
        return named
    schema = _resolve(schema)
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    for union in ("anyOf", "oneOf"):
        if union in schema:
            options = [s for s in schema[union] if _resolve(s).get("type") != "null"]
            return _example(options[0], name, key, values) if options else None
    if "allOf" in schema:
        return _example(schema["allOf"][0], name, key, values)
    kind = schema.get("type")
    if kind == "object" or "properties" in schema:
        # A field with one possible value is a union's tag: sent, as a page
        # sends it, even where a default would fill it in.
        return {
            field: _example(field_schema, field, key, values)
            for field, field_schema in schema.get("properties", {}).items()
            if field in schema.get("required", []) or "const" in _resolve(field_schema)
        }
    if kind == "array":
        return [
            _example(schema.get("items", {}), name, key, values)
            for _ in range(schema.get("minItems", 0))
        ]
    if kind in ("integer", "number"):
        return _number(schema)
    if kind == "boolean":
        return False
    if kind == "string":
        return _string(schema, name, values)
    return None


def _number(schema: dict) -> int | float:
    low = schema.get("minimum")
    if low is None and "exclusiveMinimum" in schema:
        low = schema["exclusiveMinimum"] + 1
    low = 1 if low is None else low
    high = schema.get("maximum")
    return low if high is None else min(low, high)


def _string(schema: dict, name: str, values: Mapping[str, Any]) -> str:
    text = str(values.get(TEXT, "sweep"))
    form = schema.get("format")
    if form == "uuid":
        return NO_SUCH_ID
    if form == "date-time":
        return "2026-01-01T09:00:00Z"
    if form == "email":
        return f"{text}@example.com"
    if form in ("uri", "url") or name.endswith("url"):
        return "https://sweep.invalid/"
    return text.ljust(schema.get("minLength", 0), "x")[: schema.get("maxLength")]

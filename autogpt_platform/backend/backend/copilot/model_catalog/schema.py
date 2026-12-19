"""Read one model's local OpenAPI schemas. Never resolve arbitrary remote refs."""

import json
from functools import lru_cache
from time import monotonic
from typing import Any

import regex
from jsonschema import Draft7Validator, ValidationError, validators
from pydantic import BaseModel, Field

from backend.util.user_regex import compile_user_regex

Schema = dict[str, Any]
MAX_SCHEMA_CHARS = 48_000


def _input_validator(schema: Schema):
    # Validation runs on a worker thread. Share a deadline across all nested
    # matches so a list of strings cannot multiply the pattern time budget.
    deadline = monotonic() + 1.0
    compile_pattern = lru_cache(maxsize=64)(compile_user_regex)

    def pattern(_validator: Any, expression: str, value: Any, _schema: Schema):
        if not isinstance(value, str):
            return
        try:
            compiled = compile_pattern(expression)
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            if not compiled.search(
                value, timeout=min(0.05, remaining), concurrent=True
            ):
                yield ValidationError("Input does not match the model's pattern.")
        except (regex.error, TimeoutError, ValueError, TypeError) as exc:
            raise ValueError("This model's pattern cannot be checked safely.") from exc

    return validators.extend(Draft7Validator, {"pattern": pattern})(schema)


class ModelSpec(BaseModel):
    model: str
    version: str | None = None
    inputs: Schema
    outputs: Schema
    definitions: dict[str, Schema] = Field(exclude=True)

    def describe(self) -> Schema:
        return {
            **self.model_dump(exclude={"inputs", "outputs"}),
            "inputs": self.resolve(self.inputs),
            "outputs": self.resolve(self.outputs),
        }

    def resolve(self, schema: Schema) -> Schema:
        budget = 1200

        def expand(
            value: Any, depth: int, *, property_map: bool = False, literal: bool = False
        ) -> Any:
            nonlocal budget
            budget -= 1
            if depth > 32 or budget < 0:
                raise ValueError(
                    "This model's schema is too complex to validate safely."
                )
            if isinstance(value, list):
                return [expand(v, depth + 1, literal=literal) for v in value]
            if not isinstance(value, dict):
                return value
            if property_map or literal:
                return {
                    k: expand(v, depth + 1, literal=literal) for k, v in value.items()
                }
            # Draft 7 also evaluates patternProperties inside additionalProperties
            # with Python re. Reject it and prevent nested dialect switches.
            if "patternProperties" in value:
                raise ValueError("This model uses unsupported pattern properties.")
            # Draft 7 falls back to pairwise comparisons for unhashable items.
            if value.get("uniqueItems"):
                raise ValueError("This model uses unsupported uniqueItems validation.")
            for keyword in ("anyOf", "oneOf", "allOf"):
                if keyword in value and (
                    not isinstance(value[keyword], list) or len(value[keyword]) > 32
                ):
                    raise ValueError("This model has unsupported schema alternatives.")
            if "$ref" in value:
                ref = value["$ref"]
                name = ref.removeprefix("#/components/schemas/")
                if name == ref or name not in self.definitions:
                    raise ValueError("Unsupported model schema reference.")
                return expand(self.definitions[name], depth + 1)
            expanded = {
                k: expand(
                    v,
                    depth + 1,
                    literal=k in ("const", "enum", "default"),
                    property_map=k
                    in ("properties", "definitions", "$defs", "dependencies"),
                )
                for k, v in value.items()
                if k not in ("$schema", "example", "examples", "x-fal-order-properties")
            }
            if expanded.get("nullable") is True and isinstance(
                expanded.get("type"), str
            ):
                expanded["type"] = [expanded["type"], "null"]
            return expanded

        result = expand(schema, 0)
        if len(json.dumps(result)) > MAX_SCHEMA_CHARS:
            raise ValueError("The model schema is too large to inspect safely.")
        return result

    def input_fields(self, schema: Schema) -> Schema:
        """Include fields declared only by composed branches, without inferring their defaults."""
        fields = dict(schema.get("properties", {}))
        for keyword in ("allOf", "oneOf", "anyOf"):
            for branch in schema.get(keyword, []):
                if isinstance(branch, dict):
                    for name in self.input_fields(branch):
                        fields.setdefault(name, {})
        return fields

    def validate_inputs(self, inputs: Schema) -> None:
        schema = self.resolve(self.inputs)
        fields = self.input_fields(schema)
        if not fields:
            raise ValueError("This model does not publish a usable input schema.")
        if schema.get("additionalProperties", True) is True:
            schema["properties"] = fields
            schema["additionalProperties"] = False
        error = next(_input_validator(schema).iter_errors(inputs), None)
        if error:
            path = ".".join(map(str, error.path)) or "inputs"
            detail = (
                error.message[:220]
                if error.validator in ("required", "additionalProperties")
                else f"expected {error.validator} {str(error.validator_value)[:160]}"
            )
            raise ValueError(
                f"Invalid {path}: {detail}. Describe the model and correct the inputs."
            )


def fal_spec(model: str, document: Schema) -> ModelSpec:
    paths = document.get("paths", {})
    post = paths.get("/" + model, {}).get("post")
    if not post:
        operations = [item["post"] for item in paths.values() if "post" in item]
        if len(operations) != 1:
            raise ValueError("This endpoint has no unambiguous model operation.")
        post = operations[0]
    result = paths.get(f"/{model}/requests/{{request_id}}", {}).get("get", post)
    return ModelSpec(
        model=model,
        inputs=post["requestBody"]["content"]["application/json"]["schema"],
        outputs=result["responses"]["200"]["content"]["application/json"]["schema"],
        definitions=document.get("components", {}).get("schemas", {}),
    )


def replicate_spec(model: str, data: Schema) -> ModelSpec:
    if data.get("visibility") != "public" or f"{data['owner']}/{data['name']}" != model:
        raise ValueError("Choose a public Replicate model.")
    version = data.get("latest_version") or {}
    schemas = version.get("openapi_schema", {}).get("components", {}).get("schemas", {})
    if not version.get("id"):
        raise ValueError("Replicate did not publish a model version.")
    if "Input" not in schemas or "Output" not in schemas:
        raise ValueError("Replicate has no published schema for this version.")
    return ModelSpec(
        model=model,
        version=version.get("id"),
        inputs=schemas["Input"],
        outputs=schemas["Output"],
        definitions=schemas,
    )

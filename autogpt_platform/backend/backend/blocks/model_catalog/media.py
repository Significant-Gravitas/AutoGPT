from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

from jsonschema import Draft7Validator

from backend.data.execution import ExecutionContext
from backend.util.file import MediaFileType, check_total_file_size, store_media_file

from .schema import Schema


def _media_format(field: Schema, formats: tuple[str, ...]) -> bool:
    return field.get("format") in formats or any(
        _media_format(branch, formats)
        for keyword in ("allOf", "anyOf", "oneOf")
        for branch in field.get(keyword, [])
        if isinstance(branch, dict)
    )


def _child_schema(
    field: Schema, container: dict | list, name: str | None = None
) -> Schema:
    direct = (
        field.get("items") if name is None else field.get("properties", {}).get(name)
    )
    parts = [direct] if isinstance(direct, dict) else []
    for keyword in ("allOf", "anyOf", "oneOf"):
        for branch in field.get(keyword, []):
            if isinstance(branch, dict) and Draft7Validator(branch).is_valid(container):
                child = _child_schema(branch, container, name)
                if child:
                    parts.append(child)
    if len(parts) == 1:
        return parts[0]
    return {"allOf": parts} if parts else {}


async def resolve_inputs(
    inputs: Schema, context: ExecutionContext, schema: Schema
) -> Schema:
    total = 0

    async def resolve(value: Any, field: Schema, name: str) -> Any:
        nonlocal total
        if isinstance(value, dict):
            return {
                k: await resolve(v, _child_schema(field, value, k), k)
                for k, v in value.items()
            }
        if isinstance(value, list):
            item = _child_schema(field, value)
            return [await resolve(v, item, name) for v in value]
        if isinstance(value, str) and value.startswith("workspace://"):
            if (
                not _media_format(field, ("uri", "url", "binary", "data-uri"))
                and not name.endswith(("_url", "_urls"))
                and name
                not in {"image", "images", "audio", "video", "file", "files", "mask"}
            ):
                raise ValueError(
                    "Use a workspace file only in a media input declared by the model."
                )
            value = await store_media_file(
                file=MediaFileType(value),
                execution_context=context,
                return_format="for_external_api",
            )
        if isinstance(value, str):
            total += len(value.encode())
            check_total_file_size(total)
        return value

    return await resolve(inputs, schema, "")


async def save_output(url: str, context: ExecutionContext, output_key: str) -> str:
    return str(
        await store_media_file(
            file=MediaFileType(url),
            execution_context=context,
            return_format="for_block_output",
            output_key=output_key,
        )
    )


async def normalize_output(
    output: Any, schema: Schema, save: Callable[[str], Awaitable[str]]
) -> Schema:
    saved: dict[str, str] = {}

    async def visit(value: Any, field: Schema) -> Any:
        if isinstance(value, dict):
            return {
                key: await visit(item, _child_schema(field, value, key))
                for key, item in value.items()
            }
        if isinstance(value, list):
            item_schema = _child_schema(field, value)
            return [await visit(item, item_schema) for item in value]
        if not isinstance(value, str):
            return value
        inline = (
            value.startswith(
                (
                    "data:image/",
                    "data:audio/",
                    "data:video/",
                    "data:application/octet-stream;",
                )
            )
            and ";base64," in value[:128]
        )
        if not inline and not value.startswith("https://"):
            return value
        host = "" if inline else urlsplit(value).hostname or ""
        if (
            not inline
            and not _media_format(field, ("uri", "url"))
            and not any(
                host == domain or host.endswith("." + domain)
                for domain in ("replicate.delivery", "fal.media")
            )
        ):
            return value
        if value not in saved:
            saved[value] = await save(value)
        return saved[value]

    data = await visit(output, schema)
    result: Schema = {"data": data, "files": list(saved.values())}
    if isinstance(data, str) and not saved:
        result["text"] = data
    elif isinstance(data, dict) and isinstance(data.get("text"), str):
        result["text"] = data["text"]
    return result

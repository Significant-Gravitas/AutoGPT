from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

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


async def resolve_inputs(
    inputs: Schema, context: ExecutionContext, schema: Schema
) -> Schema:
    total = 0

    async def resolve(value: Any, field: Schema, name: str) -> Any:
        nonlocal total
        if isinstance(value, dict):
            return {
                k: await resolve(v, field.get("properties", {}).get(k, {}), k)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [await resolve(v, field.get("items", {}), name) for v in value]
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


async def save_output(url: str, context: ExecutionContext) -> str:
    return str(
        await store_media_file(
            file=MediaFileType(url),
            execution_context=context,
            return_format="for_block_output",
        )
    )


async def normalize_output(
    output: Any, schema: Schema, save: Callable[[str], Awaitable[str]]
) -> Schema:
    saved: dict[str, str] = {}

    async def visit(value: Any, field: Schema) -> Any:
        if isinstance(value, dict):
            properties = field.get("properties", {})
            return {
                key: await visit(item, properties.get(key, {}))
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [await visit(item, field.get("items", {})) for item in value]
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

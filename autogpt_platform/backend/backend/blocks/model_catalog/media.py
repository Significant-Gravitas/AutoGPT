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


def _children(field: Schema, container: dict | list) -> dict[str, Schema]:
    """Select branches by shape before media references become data URIs."""
    parts: dict[str, list[Schema]] = {}
    kind = "array" if isinstance(container, list) else "object"

    def matching_fields(branch: Schema | bool) -> list[Schema] | None:
        if isinstance(branch, bool):
            return [] if branch else None
        types = branch.get("type", kind)
        if kind != types and not (isinstance(types, list) and kind in types):
            return None
        if isinstance(container, dict):
            if any(name not in container for name in branch.get("required", [])):
                return None
            fields = branch.get("properties", {})
            for name, child in fields.items():
                if name in container and isinstance(child, dict):
                    if "const" in child and child["const"] != container[name]:
                        return None
                    if "enum" in child and container[name] not in child["enum"]:
                        return None
        else:
            fields = {"items": branch.get("items")}
        # Only publish a branch's fields after its nested constraints match.
        matches = [fields]
        for keyword in ("allOf", "anyOf", "oneOf"):
            alternatives = branch.get(keyword, [])
            accepted = False
            for nested in alternatives:
                group = matching_fields(nested)
                if group is not None:
                    matches.extend(group)
                    accepted = True
                elif keyword == "allOf":
                    return None
            if alternatives and not accepted:
                return None
        return matches

    for fields in matching_fields(field) or []:
        for name, child in fields.items():
            if isinstance(child, dict):
                parts.setdefault(name, []).append(child)
    return {
        name: group[0] if len(group) == 1 else {"allOf": group}
        for name, group in parts.items()
    }


async def resolve_inputs(
    inputs: Schema,
    context: ExecutionContext,
    schema: Schema,
    *,
    require_file_ids: bool = False
) -> Schema:
    total = 0

    async def resolve(value: Any, field: Schema, name: str) -> Any:
        nonlocal total
        if isinstance(value, dict):
            children = _children(field, value)
            return {
                k: await resolve(v, children.get(k, {}), k) for k, v in value.items()
            }
        if isinstance(value, list):
            item = _children(field, value).get("items", {})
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
            if require_file_ids and value.startswith("workspace:///"):
                raise ValueError(
                    "Choose a workspace file by ID and prepare a new quote."
                )
            try:
                value = await store_media_file(
                    file=MediaFileType(value),
                    execution_context=context,
                    return_format="for_external_api",
                )
            except FileNotFoundError as exc:
                raise ValueError(
                    "The workspace file is no longer available. Choose it again and prepare a new quote."
                ) from exc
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
            children = _children(field, value)
            return {
                key: await visit(item, children.get(key, {}))
                for key, item in value.items()
            }
        if isinstance(value, list):
            item_schema = _children(field, value).get("items", {})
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

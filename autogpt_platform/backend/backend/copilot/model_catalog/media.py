from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

from backend.data.execution import ExecutionContext
from backend.util.file import (
    MAX_FILE_SIZE_BYTES,
    MediaFileType,
    check_total_file_size,
    store_media_file,
)
from backend.util.request import ResponseTooLargeError

from .schema import Schema


class WorkspaceMedia(str):
    """A data URI loaded by the workspace, never a caller-supplied string."""


class ModelDataTooComplex(ValueError):
    """The payload exceeds the work budget even before resolving files."""


def _check_structure(data: Any) -> None:
    # Each container can trigger a full walk of the applicable schema branches.
    containers, entries = 512, 8192

    def check(value: Any, depth: int) -> None:
        nonlocal containers, entries
        if not isinstance(value, (dict, list)):
            return
        containers -= 1
        entries -= len(value)
        if containers < 0 or entries < 0 or depth > 32:
            raise ModelDataTooComplex(
                "The model data is too complex to process safely."
            )
        for child in value.values() if isinstance(value, dict) else value:
            check(child, depth + 1)

    check(data, 0)


def _media_format(field: Schema, formats: tuple[str, ...]) -> bool:
    return field.get("format") in formats or any(
        _media_format(branch, formats)
        for keyword in ("allOf", "anyOf", "oneOf")
        for branch in field.get(keyword, [])
        if isinstance(branch, dict)
    )


def _children(field: Schema, container: dict | list) -> dict[str, Schema]:
    """Select branches by shape before media references become data URIs."""

    def merge(groups: list[Schema], keyword: str) -> Schema:
        parts: dict[str, list[Schema]] = {}
        for fields in groups:
            for name, child in fields.items():
                if isinstance(child, dict):
                    parts.setdefault(name, []).append(child)
        return {
            name: group[0] if len(group) == 1 else {keyword: group}
            for name, group in parts.items()
        }

    kind = "array" if isinstance(container, list) else "object"

    def matching_fields(branch: Schema | bool) -> Schema | None:
        if isinstance(branch, bool):
            return {} if branch else None
        types = branch.get("type", kind)
        if kind != types and not (isinstance(types, list) and kind in types):
            return None
        if isinstance(container, dict):
            if any(name not in container for name in branch.get("required", [])):
                return None
            fields = branch.get("properties", {})
            extra = branch.get("additionalProperties")
            if isinstance(extra, dict):
                fields = {name: fields.get(name, extra) for name in container}
            for name, child in fields.items():
                if name in container and isinstance(child, dict):
                    if "const" in child and child["const"] != container[name]:
                        return None
                    if "enum" in child and container[name] not in child["enum"]:
                        return None
        else:
            fields = {"items": branch.get("items")}
        # An array's shape cannot distinguish its item alternatives. Keep
        # their composition until we can check each item's discriminator.
        matches = [fields]
        for keyword in ("allOf", "anyOf", "oneOf"):
            if keyword not in branch:
                continue
            alternatives = []
            for nested in branch[keyword]:
                group = matching_fields(nested)
                if group is not None:
                    alternatives.append(group)
                elif keyword == "allOf":
                    return None
            if not alternatives:
                return None
            matches.append(merge(alternatives, keyword))
        return merge(matches, "allOf")

    return matching_fields(field) or {}


async def resolve_inputs(
    inputs: Schema,
    context: ExecutionContext,
    schema: Schema,
    *,
    require_file_ids: bool = False
) -> Schema:
    _check_structure(inputs)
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
                value = WorkspaceMedia(
                    await store_media_file(
                        file=MediaFileType(value),
                        execution_context=context,
                        return_format="for_external_api",
                    )
                )
            except FileNotFoundError as exc:
                raise ValueError(
                    "The workspace file is no longer available. Choose it again and prepare a new quote."
                ) from exc
        if isinstance(value, str):
            total += len(value) if value.isascii() else len(value.encode())
            check_total_file_size(total)
            # The provider requires one inline JSON payload for all inputs.
            if total > MAX_FILE_SIZE_BYTES:
                raise ValueError(
                    "The combined model inputs are too large. Use smaller files."
                )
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
    _check_structure(output)
    saved: dict[str, str] = {}
    oversized: set[str] = set()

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
        if not inline:
            if not value.startswith("https://") or value in oversized:
                return value
            try:
                host = urlsplit(value).hostname
            except ValueError:
                return value
            if not host:
                return value
            if not _media_format(field, ("uri", "url")) and not any(
                host == domain or host.endswith("." + domain)
                for domain in ("replicate.delivery", "fal.media")
            ):
                return value
        if value not in saved:
            try:
                saved[value] = await save(value)
            except ResponseTooLargeError:
                if inline:
                    raise
                oversized.add(value)
                return value
        return saved[value]

    data = await visit(output, schema)
    result: Schema = {"data": data, "files": list(saved.values())}
    if oversized:
        result["delivery_warning"] = (
            "Some files exceeded the workspace size limit and were not saved. "
            "Their original links are in the result and may expire."
        )
    if isinstance(data, str) and not saved and not oversized:
        result["text"] = data
    elif isinstance(data, dict) and isinstance(data.get("text"), str):
        result["text"] = data["text"]
    return result

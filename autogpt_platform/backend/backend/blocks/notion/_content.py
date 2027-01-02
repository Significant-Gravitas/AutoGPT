import json

MAX_REQUEST_BYTES = 500_000
MAX_ARRAY_LENGTH = 100
# Notion counts rich-text length in UTF-16 units.
MAX_TEXT_LENGTH = 2000
APPEND_OVERHEAD = len(json.dumps({"children": []}))


def block_batches(blocks: list[dict], page: dict | None = None) -> list[list[dict]]:
    """Validate before writing. A page always gets a first batch, even if empty."""
    # aiohttp uses json.dumps with ASCII escaping, so each character is one byte.
    if page is not None and len(json.dumps(page)) > MAX_REQUEST_BYTES:
        raise ValueError("Notion page metadata exceeds the 500 KB request limit.")

    batches: list[list[dict]] = []
    batch: list[dict] = []
    size = len(json.dumps({**(page or {}), "children": []}))
    for block in blocks:
        _split_rich_text(block)
        block_size = len(json.dumps(block))
        if APPEND_OVERHEAD + block_size > MAX_REQUEST_BYTES:
            raise ValueError("A single Notion block exceeds the 500 KB request limit.")

        if len(batch) == MAX_ARRAY_LENGTH or size + block_size > MAX_REQUEST_BYTES:
            batches.append(batch)
            batch = []
            size = APPEND_OVERHEAD
        batch.append(block)
        size += block_size + len(", ")  # Include the separator for the next block.

    if batch or page is not None:
        batches.append(batch)
    return batches


def _split_rich_text(block: dict) -> None:
    body = block[block["type"]]
    if "rich_text" not in body:
        return
    body["rich_text"] = [
        {**segment, "text": {**segment["text"], "content": piece}}
        for segment in body["rich_text"]
        for piece in _split_text(segment["text"]["content"])
    ]
    if len(body["rich_text"]) > MAX_ARRAY_LENGTH:
        raise ValueError(
            f"A Notion block cannot contain more than {MAX_ARRAY_LENGTH} rich-text segments."
        )


def _split_text(text: str) -> list[str]:
    pieces: list[str] = []
    piece: list[str] = []
    size = 0
    for char in text:
        width = 2 if ord(char) > 0xFFFF else 1
        if size + width > MAX_TEXT_LENGTH:
            pieces.append("".join(piece))
            piece, size = [], 0
        piece.append(char)
        size += width
    return [*pieces, "".join(piece)]

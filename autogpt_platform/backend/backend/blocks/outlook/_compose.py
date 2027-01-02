"""Writing and sending Outlook messages.

Every message starts as a draft that is then filled in, given its files and,
for the blocks that send, sent. Microsoft's one-call send returns no ID, holds
no file over 3 MB and says nothing about the message it made; a draft keeps its
ID when it is sent, so a workflow can follow the conversation afterwards.

Sending: https://learn.microsoft.com/graph/outlook-things-to-know-about-send-mail
Large files: https://learn.microsoft.com/graph/outlook-large-attachments
"""

import base64
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.data.execution import ExecutionContext
from backend.util.file import (
    MediaFileType,
    check_total_file_size,
    get_exec_file_path,
    get_mime_type,
    store_media_file,
)
from backend.util.request import HTTPServerError

from ._api import GraphAPI, GraphModel, item_path, parse
from ._errors import OutlookError, OutlookUnavailableError
from ._messages import GraphBody, GraphMessage

logger = logging.getLogger(__name__)

# Exchange Online's limit on a subject.
MAX_SUBJECT_LENGTH = 255
# Microsoft takes a file in one call below this and only through an upload
# session from here up to MAX_FILE_BYTES.
UPLOAD_SESSION_BYTES = 3 * 1024 * 1024
MAX_FILE_BYTES = 150 * 1024 * 1024
# Each range of an upload has to stay under 4 MB.
_CHUNK_BYTES = 3 * 1024 * 1024

_NOT_SENT = "Nothing was sent. Try again in a few minutes."
_MAYBE_DRAFTED = (
    "Nothing was sent, but an unfinished draft may be in your Drafts folder."
)
_MAYBE_SENT = (
    "The message may or may not have been sent. Check Sent Items and Drafts in "
    "Outlook before sending it again."
)
_LEFT_DRAFT = "An unfinished draft was left in your Drafts folder."

# RFC 5321's limit on an address; checked before the pattern runs.
_MAX_ADDRESS_LENGTH = 254
_ADDRESS = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


class LoadedFile(BaseModel):
    name: str
    content_type: str
    path: Path
    size: int


class _UploadSession(GraphModel):
    upload_url: str


def check_addresses(**fields: list[str]) -> None:
    """Raises if any address in these inputs can't be one, naming them all."""
    wrong = [
        f"'{address}' in {field}"
        for field, field_addresses in fields.items()
        for address in field_addresses
        if len(address) > _MAX_ADDRESS_LENGTH or not _ADDRESS.fullmatch(address.strip())
    ]
    if wrong:
        raise ValueError(
            f"Not a valid email address: {', '.join(wrong)}. Each one should look "
            "like name@example.com."
        )


def recipients(emails: list[str]) -> list[dict[str, Any]]:
    """Addresses as Graph takes them, without repeats."""
    unique: dict[str, str] = {}
    for email in emails:
        unique.setdefault(email.strip().lower(), email.strip())
    return [{"emailAddress": {"address": address}} for address in unique.values()]


def body_field(body: GraphBody) -> dict[str, str]:
    return {
        "contentType": "HTML" if body.is_html else "Text",
        "content": body.content,
    }


async def load_files(
    files: list[MediaFileType], execution_context: ExecutionContext
) -> list[LoadedFile]:
    """Fetches and checks every file before anything is written to Outlook."""
    loaded: list[LoadedFile] = []
    for file in files:
        local_path = await store_media_file(
            file=file,
            execution_context=execution_context,
            return_format="for_local_processing",
        )
        path = Path(
            get_exec_file_path(execution_context.graph_exec_id or "", local_path)
        )
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ValueError(
                f'"{path.name}" is over 150 MB, the most Outlook can attach. '
                "Send a link to it instead."
            )
        loaded.append(
            LoadedFile(
                name=path.name,
                content_type=get_mime_type(path.name),
                path=path,
                size=size,
            )
        )
        check_total_file_size(sum(file.size for file in loaded))
    return loaded


async def start_draft(
    api: GraphAPI, path: str, body: dict[str, Any], *, prefer: str = ""
) -> GraphMessage:
    reply = await api.post(path, body, prefer=prefer, unknown=_MAYBE_DRAFTED)
    return parse(GraphMessage, reply, unknown=_MAYBE_DRAFTED)


async def change_draft(
    api: GraphAPI, draft: GraphMessage, changes: dict[str, Any]
) -> GraphMessage:
    reply = await api.patch(
        item_path("me/messages", draft.id), changes, unknown=_NOT_SENT
    )
    return parse(GraphMessage, reply, unknown=_NOT_SENT)


async def attach_files(
    api: GraphAPI, draft: GraphMessage, files: list[LoadedFile]
) -> None:
    attachments = f"{item_path('me/messages', draft.id)}/attachments"
    for file in files:
        if file.size < UPLOAD_SESSION_BYTES:
            content = base64.b64encode(file.path.read_bytes()).decode()
            await api.post(
                attachments,
                {
                    "@odata.type": "#microsoft.graph.fileAttachment",
                    "name": file.name,
                    "contentType": file.content_type,
                    "contentBytes": content,
                },
                unknown=_NOT_SENT,
            )
        else:
            await _upload(api, attachments, file)


async def remove_file(api: GraphAPI, draft: GraphMessage, attachment_id: str) -> None:
    attachments = f"{item_path('me/messages', draft.id)}/attachments"
    await api.delete(item_path(attachments, attachment_id), unknown=_NOT_SENT)


async def send_draft(api: GraphAPI, draft: GraphMessage) -> None:
    """Hands a finished draft to Microsoft to deliver. Only a refusal clears the
    draft, so this belongs outside `discarded_on_failure`."""
    try:
        await api.post(
            f"{item_path('me/messages', draft.id)}/send", unknown=_MAYBE_SENT
        )
    except OutlookError as error:
        # Refused, so it was not sent. After any other failure it may have been.
        await _discard(api, draft, error)
        raise


@asynccontextmanager
async def discarded_on_failure(
    api: GraphAPI, draft: GraphMessage
) -> AsyncIterator[None]:
    """Removes a draft that could not be finished, so trying again doesn't
    pile up half-written messages."""
    try:
        yield
    except Exception as error:
        await _discard(api, draft, error)
        raise


async def _discard(api: GraphAPI, draft: GraphMessage, error: Exception) -> None:
    """Deletes the draft, or adds to the error's message that it's still there."""
    path = item_path("me/messages", draft.id)
    try:
        # Its owner can send it from Outlook meanwhile, and the sent copy keeps
        # the same ID.
        current = parse(GraphMessage, await api.get(path, {"$select": "id,isDraft"}))
        if current.is_draft:
            await api.delete(path)
    except (OutlookError, OutlookUnavailableError, HTTPServerError) as failure:
        logger.warning(
            f"Could not remove an unfinished Outlook draft: {type(failure).__name__}"
        )
        if isinstance(error, OSError):
            # Its message comes from other attributes than args.
            raise RuntimeError(f"{error} {_LEFT_DRAFT}") from error
        error.args = (f"{error} {_LEFT_DRAFT}",)


async def _upload(api: GraphAPI, attachments: str, file: LoadedFile) -> None:
    session = parse(
        _UploadSession,
        await api.post(
            f"{attachments}/createUploadSession",
            {
                "AttachmentItem": {
                    "attachmentType": "file",
                    "name": file.name,
                    "contentType": file.content_type,
                    "size": file.size,
                }
            },
            unknown=_NOT_SENT,
        ),
        unknown=_NOT_SENT,
    )
    with file.path.open("rb") as content:
        for start in range(0, file.size, _CHUNK_BYTES):
            await api.upload(
                session.upload_url,
                content.read(_CHUNK_BYTES),
                start,
                file.size,
                unknown=_NOT_SENT,
            )

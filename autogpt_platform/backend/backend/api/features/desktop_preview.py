"""Authenticated gateway to desktop streams; never cache the credential redirect."""

from typing import Annotated

from autogpt_libs.auth import get_user_id
from fastapi import APIRouter, HTTPException, Query, Response, Security
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from backend.copilot.chats.sessions import get_chat_for_its_computer
from backend.util.desktop_preview import (
    DesktopPreview,
    resolve_preview_link,
    stream_is_current,
)
from backend.util.exceptions import NotFoundError

router = APIRouter()

# The stream URL carries the desktop's password: no cache or referrer keeps it.
_PRIVATE_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}

# The frontend page a link lands on once its stream has stopped: it says the
# screen is off and how to turn it back on.
SCREEN_OFF_PAGE = "/desktop-screen-off"


class DesktopPreviewStream(BaseModel):
    url: str


@router.get(
    "/desktop-preview",
    response_class=RedirectResponse,
    responses={404: {"description": "Preview unavailable"}},
)
async def open_desktop_preview(
    token: Annotated[str, Query(max_length=8192)],
    user_id: Annotated[str, Security(get_user_id)],
) -> RedirectResponse:
    """Redirect the desktop's owner to its live stream.

    The stream URL carries the desktop's password, so it is only ever
    disclosed here, to the user the token was issued to, and marked
    ``no-store`` so no cache or referrer keeps a copy.  A link whose stream
    has stopped goes to a page saying so instead: its URL would wake the
    paused box with nothing to show.
    """
    preview = await _owned_preview(user_id, token)
    target = preview.url if await stream_is_current(preview) else SCREEN_OFF_PAGE
    return RedirectResponse(target, status_code=307, headers=_PRIVATE_HEADERS)


@router.get(
    "/desktop-preview/stream",
    responses={404: {"description": "Preview unavailable"}},
)
async def get_desktop_preview_stream(
    token: Annotated[str, Query(max_length=8192)],
    user_id: Annotated[str, Security(get_user_id)],
    response: Response,
) -> DesktopPreviewStream:
    """Hand the desktop's owner its live stream URL, for a client that opens it.

    The mobile app shows the stream in a web view. Opening
    ``/desktop-preview`` there would carry the app's bearer through the
    redirect to the stream's host, so the app reads the URL here instead
    and opens it without one.
    """
    preview = await _owned_preview(user_id, token)
    if not await stream_is_current(preview):
        raise HTTPException(status_code=404, detail="Preview unavailable")
    response.headers.update(_PRIVATE_HEADERS)
    return DesktopPreviewStream(url=preview.url)


async def _owned_preview(user_id: str, token: str) -> DesktopPreview:
    preview = resolve_preview_link(user_id, token)
    if preview is None:
        raise HTTPException(status_code=404, detail="Preview unavailable")
    if preview.team_chat:
        try:
            chat = await get_chat_for_its_computer(preview.team_chat, user_id)
        except NotFoundError as gone:
            raise HTTPException(status_code=404, detail="Preview unavailable") from gone
        if chat.expert_id != preview.teams_expert:
            raise HTTPException(status_code=404, detail="Preview unavailable")
    return preview

"""Authenticated gateway to desktop streams; never cache the credential redirect."""

from typing import Annotated

from autogpt_libs.auth import get_user_id
from fastapi import APIRouter, HTTPException, Query, Response, Security
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from backend.util.desktop_preview import (
    DesktopPreview,
    resolve_preview,
    stream_is_served,
)

router = APIRouter()

# The stream URL carries the desktop's password: no cache or referrer keeps it.
_PRIVATE_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}


class DesktopPreviewStream(BaseModel):
    url: str


@router.get(
    "/desktop-preview",
    response_class=RedirectResponse,
    responses={
        404: {"description": "Preview unavailable"},
        410: {"description": "Desktop stream ended"},
    },
)
async def open_desktop_preview(
    token: Annotated[str, Query(max_length=8192)],
    user_id: Annotated[str, Security(get_user_id)],
) -> RedirectResponse:
    """Redirect the desktop's owner to its live stream.

    The stream URL carries the desktop's password, so it is only ever
    disclosed here, to the user the token was issued to, and marked
    ``no-store`` so no cache or referrer keeps a copy.  A stream the box no
    longer serves answers 410, so the page can say so instead of showing a
    dead frame.
    """
    preview = _owned_preview(user_id, token)
    if not await stream_is_served(preview):
        raise HTTPException(status_code=410, detail="Desktop stream ended")
    return RedirectResponse(preview.url, status_code=307, headers=_PRIVATE_HEADERS)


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
    preview = _owned_preview(user_id, token)
    response.headers.update(_PRIVATE_HEADERS)
    return DesktopPreviewStream(url=preview.url)


def _owned_preview(user_id: str, token: str) -> DesktopPreview:
    preview = resolve_preview(user_id, token)
    if not preview:
        raise HTTPException(status_code=404, detail="Preview unavailable")
    return preview

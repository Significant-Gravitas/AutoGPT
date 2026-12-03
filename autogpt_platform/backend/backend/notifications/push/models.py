from typing import Literal

from pydantic import BaseModel


class PushMessage(BaseModel):
    """One notification, written in full by the server so the phone can show it
    while the app is not running."""

    kind: Literal["reply", "approval"]
    title: str
    # Shown when the device has previews on.
    body: str
    # Shown when the device has previews off.
    private_body: str
    # A same-site path, the form Home action links use.
    href: str
    # Also the Android channel id.
    category: Literal["reply", "needs_you"]
    thread_id: str | None = None
    collapse_id: str | None = None
    badge: int | None = None
    time_sensitive: bool = False

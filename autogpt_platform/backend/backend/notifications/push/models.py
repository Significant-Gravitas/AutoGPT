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


class ExpoErrorDetails(BaseModel):
    error: str | None = None


class ExpoResult(BaseModel):
    """A push ticket or a delivery receipt; Expo gives both this shape."""

    status: Literal["ok", "error"]
    # Tickets only: the id to ask for the receipt by.
    id: str | None = None
    details: ExpoErrorDetails | None = None

    @property
    def error(self) -> str | None:
        if self.status != "error":
            return None
        return (self.details.error if self.details else None) or "unknown"


class ExpoTickets(BaseModel):
    """Expo's answer to a send: one ticket per message, in order."""

    data: list[ExpoResult]


class ExpoReceipts(BaseModel):
    """Expo's answer to a receipt check, keyed by ticket id. Receipts Expo has
    not written yet are left out."""

    data: dict[str, ExpoResult]

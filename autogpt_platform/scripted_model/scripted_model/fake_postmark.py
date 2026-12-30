"""The fake Postmark a journeys stack points the platform at.

The platform's Postmark clients (postmarker) call it instead of
api.postmarkapp.com: ``POSTMARK_API_URL=http://scripted_model:4010``. They
join their endpoints onto that root, and ``/email`` replaces any path, so the
fake answers at the server's root. It takes only requests that carry a
Postmark token, which nothing else the scripted model serves does: one with
no token goes on to the scripted model.

- ``POST /email``: sends one email, after the checks Postmark makes first (a
  server token, a sender, a recipient, a body), and answers in Postmark's
  shape.
- ``GET /message-streams/<stream>/suppressions/dump``: no address is
  suppressed.
- ``/__postmark__/messages?to=<address>``: the journeys' inbox. ``GET`` lists
  what was sent to the address (To, Cc or Bcc), oldest first; ``DELETE``
  forgets it.

Anything else that carries a token gets a 404 in Postmark's error shape, so
the platform's client raises its own error naming the call.
"""

import json
import logging
import re
import threading
import uuid
from collections import deque
from collections.abc import Mapping
from datetime import datetime, timezone
from email.utils import getaddresses
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

logger = logging.getLogger("scripted_model.fake_postmark")

CONTROL_PREFIX = "/__postmark__/"
MESSAGES_PATH = CONTROL_PREFIX + "messages"
TOKEN_HEADERS = ("x-postmark-server-token", "x-postmark-account-token")
SUPPRESSIONS = re.compile(r"^/message-streams/[^/]+/suppressions/dump$")
# Enough for a journeys run; the oldest messages go first.
MESSAGE_LIMIT = 5000

# Postmark's API error codes (postmarkapp.com/developer/api/overview).
INVALID_TOKEN = 10
INVALID_EMAIL_REQUEST = 300
INVALID_JSON = 402

Answer = tuple[HTTPStatus, Any]


def serves(path: str, headers: Mapping[str, str]) -> bool:
    """``headers`` with lower-cased names."""
    return path.startswith(CONTROL_PREFIX) or any(h in headers for h in TOKEN_HEADERS)


class FakePostmark:
    def __init__(self) -> None:
        self._messages: deque[dict[str, Any]] = deque(maxlen=MESSAGE_LIMIT)
        self._lock = threading.Lock()

    def handle(
        self,
        method: str,
        path: str,
        query: str,
        body: bytes,
        headers: Mapping[str, str],
    ) -> Answer:
        """``headers`` with lower-cased names."""
        if path.startswith(CONTROL_PREFIX):
            return self._control(method, path, query)
        if not headers.get("x-postmark-server-token"):
            return _error(
                HTTPStatus.UNAUTHORIZED,
                INVALID_TOKEN,
                "No Server API token was supplied in the X-Postmark-Server-Token header.",
            )
        if method == "POST" and path == "/email":
            return self._send(body)
        if method == "GET" and SUPPRESSIONS.match(path):
            return HTTPStatus.OK, {"Suppressions": []}
        logger.warning("unserved postmark request: %s %s", method, path)
        return _error(
            HTTPStatus.NOT_FOUND,
            HTTPStatus.NOT_FOUND.value,
            f"The fake Postmark doesn't model {method} {path}.",
        )

    def messages(self, address: str | None = None) -> list[dict[str, Any]]:
        """What was sent, oldest first: all of it, or what went to ``address``."""
        with self._lock:
            return [dict(m) for m in self._messages if _sent_to(m, address)]

    def _send(self, body: bytes) -> Answer:
        try:
            request = json.loads(body or b"null")
        except json.JSONDecodeError:
            request = None
        if not isinstance(request, dict):
            return _error(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                INVALID_JSON,
                "The request body is not a JSON object.",
            )
        refusal = _refusal(request)
        if refusal:
            return _error(
                HTTPStatus.UNPROCESSABLE_ENTITY, INVALID_EMAIL_REQUEST, refusal
            )
        message = _message(request)
        with self._lock:
            self._messages.append(message)
        logger.info(
            "postmark email %s to %s: %s",
            message["id"],
            ", ".join(message["to"] + message["cc"] + message["bcc"]),
            message["subject"],
        )
        return HTTPStatus.OK, {
            "To": request.get("To"),
            "SubmittedAt": message["submitted_at"],
            "MessageID": message["id"],
            "ErrorCode": 0,
            "Message": "OK",
        }

    def _control(self, method: str, path: str, query: str) -> Answer:
        if path != MESSAGES_PATH:
            return HTTPStatus.NOT_FOUND, {"error": f"nothing serves {path}"}
        address = parse_qs(query).get("to", [""])[-1].strip() or None
        if method == "GET":
            return HTTPStatus.OK, {"messages": self.messages(address)}
        if method == "DELETE":
            if address is None:
                # Other journeys running at the same time keep their mail.
                return HTTPStatus.BAD_REQUEST, {
                    "error": "name the address to forget: ?to=<address>"
                }
            with self._lock:
                kept = [m for m in self._messages if not _sent_to(m, address)]
                deleted = len(self._messages) - len(kept)
                self._messages = deque(kept, maxlen=MESSAGE_LIMIT)
            return HTTPStatus.OK, {"deleted": deleted}
        return HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"{method} {path}"}


def _refusal(request: dict[str, Any]) -> str | None:
    """Why Postmark would refuse to send this, if it would."""
    if not str(request.get("From") or "").strip():
        return "Error parsing 'From': Value cannot be null or empty."
    if not any(_addresses(request.get(field)) for field in ("To", "Cc", "Bcc")):
        return "Zero recipients specified."
    if not request.get("HtmlBody") and not request.get("TextBody"):
        return "Provide either email TextBody or HtmlBody or both."
    return None


def _message(request: dict[str, Any]) -> dict[str, Any]:
    headers = [h for h in request.get("Headers") or [] if isinstance(h, dict)]
    attachments = [a for a in request.get("Attachments") or [] if isinstance(a, dict)]
    return {
        "id": str(uuid.uuid4()),
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "stream": request.get("MessageStream") or "outbound",
        "from": request.get("From"),
        "to": _addresses(request.get("To")),
        "cc": _addresses(request.get("Cc")),
        "bcc": _addresses(request.get("Bcc")),
        "reply_to": request.get("ReplyTo"),
        "subject": request.get("Subject") or "",
        "tag": request.get("Tag"),
        "html_body": request.get("HtmlBody"),
        "text_body": request.get("TextBody"),
        "headers": {h.get("Name"): h.get("Value") for h in headers},
        "track_opens": request.get("TrackOpens"),
        "track_links": request.get("TrackLinks"),
        "metadata": request.get("Metadata"),
        "attachments": [
            {"name": a.get("Name"), "content_type": a.get("ContentType")}
            for a in attachments
        ],
    }


def _addresses(field: object) -> list[str]:
    """The addresses in a To, Cc or Bcc value: a comma-separated list, each
    maybe with a display name."""
    if not isinstance(field, str):
        return []
    return [address for _, address in getaddresses([field]) if address]


def _sent_to(message: dict[str, Any], address: str | None) -> bool:
    if address is None:
        return True
    wanted = address.lower()
    return any(
        recipient.lower() == wanted
        for recipient in message["to"] + message["cc"] + message["bcc"]
    )


def _error(status: HTTPStatus, code: int, message: str) -> Answer:
    return status, {"ErrorCode": code, "Message": message}

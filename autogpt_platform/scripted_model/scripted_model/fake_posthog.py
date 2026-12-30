"""The fake PostHog a journeys stack points the backend at.

The backend's PostHog client (posthog-python) calls it instead of PostHog's
ingestion host: ``POSTHOG_HOST=http://scripted_model:4010``. It serves what
that client sends:

- ``POST /batch/``: the client's events, gzipped or not. Each is kept, in the
  order received, for the journeys to read. A batch without the project key
  is refused, as PostHog refuses it.
- ``POST /flags/``: a flag read, answered in PostHog's v2 shape with the
  flags a journey set for the person the read names (``distinct_id``, the
  backend's user id), and only those the read asks for. A flag nobody set is
  left out, so its read falls back to its default, as with PostHog off.

and the journeys' controls:

- ``GET /__posthog__/events?distinct_id=<id>``: the events received for that
  person, oldest first; without ``distinct_id``, every event.
- ``DELETE /__posthog__/events?distinct_id=<id>``: forgets them.
- ``PUT /__posthog__/flags?distinct_id=<id>``: sets the person's flags to the
  JSON object sent, ``{flag_key: value}``, replacing what was set before. A
  value is ``true`` or ``false``, a variant key such as ``"enforce"``, or a
  JSON object or array, served as the flag's payload. This is how a journey
  turns a flag on for its own account alone.
- ``GET /__posthog__/flags?distinct_id=<id>``: the person's flags as set.

The browser's PostHog never comes here: a journey that reads it answers its
host in the browser context (``analytics-capture.ts``).
"""

import gzip
import json
import logging
import threading
import uuid
from collections import deque
from collections.abc import Mapping
from datetime import datetime, timezone
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

logger = logging.getLogger("scripted_model.fake_posthog")

CONTROL_PREFIX = "/__posthog__/"
EVENTS_PATH = CONTROL_PREFIX + "events"
FLAG_CONTROL_PATH = CONTROL_PREFIX + "flags"
BATCH_PATHS = ("/batch/", "/batch")
FLAGS_PATHS = ("/flags/", "/flags")
# Every backend event of a journeys run lands here; the oldest go first.
EVENT_LIMIT = 50_000

Answer = tuple[HTTPStatus, Any]
# What a journey may set a flag to: on or off, a variant key, or a payload.
FlagValue = bool | str | dict[str, Any] | list[Any]


def serves(path: str) -> bool:
    return path.startswith(CONTROL_PREFIX) or path in BATCH_PATHS + FLAGS_PATHS


class FakePostHog:
    def __init__(self) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=EVENT_LIMIT)
        self._flags: dict[str, dict[str, FlagValue]] = {}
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
        if path == FLAG_CONTROL_PATH:
            return self._flag_control(method, query, body, headers)
        if path.startswith(CONTROL_PREFIX):
            return self._control(method, path, query)
        if method != "POST":
            return HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"{method} {path}"}
        request = _json_body(body, headers)
        if not isinstance(request, dict):
            return HTTPStatus.BAD_REQUEST, _error("The body is not a JSON object.")
        if path in FLAGS_PATHS:
            return HTTPStatus.OK, self._flag_read(request)
        return self._batch(request)

    def flags(self, distinct_id: str) -> dict[str, FlagValue]:
        """The flags a journey set for the person."""
        with self._lock:
            return dict(self._flags.get(distinct_id, {}))

    def _flag_read(self, request: dict[str, Any]) -> dict[str, Any]:
        stored = self.flags(str(request.get("distinct_id") or ""))
        asked = request.get("flag_keys_to_evaluate")
        if isinstance(asked, list):
            stored = {key: value for key, value in stored.items() if key in asked}
        return {
            "flags": {key: _served_flag(key, value) for key, value in stored.items()},
            "errorsWhileComputingFlags": False,
            "requestId": str(uuid.uuid4()),
        }

    def _flag_control(
        self, method: str, query: str, body: bytes, headers: Mapping[str, str]
    ) -> Answer:
        distinct_id = _distinct_id(query)
        if distinct_id is None:
            return HTTPStatus.BAD_REQUEST, {
                "error": "name the person: ?distinct_id=<id>"
            }
        if method == "GET":
            return HTTPStatus.OK, {"flags": self.flags(distinct_id)}
        if method != "PUT":
            return HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"{method} flags"}
        flags = _json_body(body, headers)
        if not isinstance(flags, dict) or not all(
            _is_flag_value(value) for value in flags.values()
        ):
            return HTTPStatus.BAD_REQUEST, _error(
                "Send {flag_key: value}: true, false, a variant key, or a JSON "
                "object or array as the payload."
            )
        with self._lock:
            self._flags[distinct_id] = dict(flags)
        logger.info("posthog flags for %s: %s", distinct_id, sorted(flags))
        return HTTPStatus.OK, {"flags": self.flags(distinct_id)}

    def events(self, distinct_id: str | None = None) -> list[dict[str, Any]]:
        """What was received, oldest first: all of it, or one person's."""
        with self._lock:
            return [
                dict(e)
                for e in self._events
                if distinct_id is None or e["distinct_id"] == distinct_id
            ]

    def _batch(self, request: dict[str, Any]) -> Answer:
        if not request.get("api_key"):
            return HTTPStatus.UNAUTHORIZED, {
                "type": "authentication_error",
                "code": "invalid_api_key",
                "detail": "Project API key invalid.",
            }
        batch = request.get("batch")
        if not isinstance(batch, list):
            return HTTPStatus.BAD_REQUEST, _error("No batch in the request.")
        received_at = datetime.now(timezone.utc).isoformat()
        kept = [_event(e, received_at) for e in batch if isinstance(e, dict)]
        with self._lock:
            self._events.extend(kept)
        for event in kept:
            logger.info("posthog %s for %s", event["event"], event["distinct_id"])
        return HTTPStatus.OK, {"status": 1}

    def _control(self, method: str, path: str, query: str) -> Answer:
        if path != EVENTS_PATH:
            return HTTPStatus.NOT_FOUND, {"error": f"nothing serves {path}"}
        distinct_id = _distinct_id(query)
        if method == "GET":
            return HTTPStatus.OK, {"events": self.events(distinct_id)}
        if method == "DELETE":
            if distinct_id is None:
                # Other journeys running at the same time keep their events.
                return HTTPStatus.BAD_REQUEST, {
                    "error": "name the person to forget: ?distinct_id=<id>"
                }
            with self._lock:
                kept = [e for e in self._events if e["distinct_id"] != distinct_id]
                deleted = len(self._events) - len(kept)
                self._events = deque(kept, maxlen=EVENT_LIMIT)
            return HTTPStatus.OK, {"deleted": deleted}
        return HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"{method} {path}"}


def _distinct_id(query: str) -> str | None:
    return parse_qs(query).get("distinct_id", [""])[-1].strip() or None


def _is_flag_value(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value)
    return isinstance(value, (bool, dict, list))


def _served_flag(key: str, value: FlagValue) -> dict[str, Any]:
    """One flag as PostHog's v2 ``/flags`` answers it."""
    payload = json.dumps(value) if isinstance(value, (dict, list)) else None
    return {
        "key": key,
        "enabled": value is not False,
        "variant": value if isinstance(value, str) else None,
        "reason": {
            "code": "condition_match" if value is not False else "no_condition_match",
            "condition_index": 0,
            "description": "Set by a journey",
        },
        "metadata": {"id": 0, "version": 1, "payload": payload},
    }


def _event(event: dict[str, Any], received_at: str) -> dict[str, Any]:
    properties = event.get("properties")
    return {
        "event": str(event.get("event") or ""),
        "distinct_id": str(event.get("distinct_id") or ""),
        "properties": properties if isinstance(properties, dict) else {},
        "timestamp": event.get("timestamp"),
        "uuid": event.get("uuid"),
        "received_at": received_at,
    }


def _json_body(body: bytes, headers: Mapping[str, str]) -> Any:
    try:
        if headers.get("content-encoding", "").lower() == "gzip" or body[:2] == (
            b"\x1f\x8b"
        ):
            body = gzip.decompress(body)
        return json.loads(body or b"null")
    except (OSError, ValueError):
        return None


def _error(detail: str) -> dict[str, str]:
    return {"type": "validation_error", "code": "invalid_input", "detail": detail}

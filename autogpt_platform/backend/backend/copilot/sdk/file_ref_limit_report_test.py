"""A tool call that hits a file-reference limit sends Sentry one event: grouped
by limit, naming the user, and carrying no file's name or text."""

from collections.abc import Iterator
from contextlib import suppress
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import sentry_sdk
from sentry_sdk.integrations.asyncio import AsyncioIntegration

from backend.copilot.sdk import file_ref
from backend.copilot.sdk.file_ref import FileRefExpansionError, expand_file_refs_in_args
from backend.util import metrics
from backend.util.logging_test_helpers import CapturingTransport

_USER = "user-7f3a"
# Neither may appear in anything sent to Sentry.
_NAME = "private-notes-k2q"
_TEXT = "BODYMARK"
_PATHS = [f"/{_NAME}-{n}.txt" for n in "abc"]
_A, _B, _C = (f"@@agptfile:workspace://{path}" for path in _PATHS)
_LIST = {"properties": {"files": {"type": "array", "items": {"type": "string"}}}}
_STRING = {"properties": {"file": {"type": "string"}}}
_TEXT_FILES = {path: _TEXT.encode() for path in _PATHS}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limits, files, args, schema, limit, requested, allowed",
    [
        pytest.param(
            {"_MAX_REFS_PER_CALL": 2},
            _TEXT_FILES,
            {"files": [_A, _B, _C]},
            _LIST,
            "refs_per_call",
            3,
            2,
            id="refs_per_call",
        ),
        pytest.param(
            {"_MAX_TOTAL_BARE_REF_SIZE": 15},
            _TEXT_FILES,
            {"files": [_A, _B]},
            _LIST,
            "bare_total_bytes",
            16,
            15,
            id="bare_total_bytes",
        ),
        pytest.param(
            {"_MAX_TOTAL_EXPAND_CHARS": 10},
            _TEXT_FILES,
            {"text": f"{_A} and {_B}"},
            None,
            "inline_total_chars",
            16,
            10,
            id="inline_total_chars-cut",
        ),
        pytest.param(
            {"_MAX_TOTAL_EXPAND_CHARS": 8},
            _TEXT_FILES,
            {"text": f"{_A} and {_B} and {_C}"},
            None,
            "inline_total_chars",
            None,
            8,
            id="inline_total_chars-spent",
        ),
        pytest.param(
            {"_MAX_BARE_REF_BYTES": 7},
            _TEXT_FILES,
            {"file": _A},
            _STRING,
            "file_bytes",
            8,
            7,
            id="file_bytes-read",
        ),
        pytest.param(
            {"_MAX_BARE_REF_BYTES": 10},
            {_PATHS[0]: b"\xff" * 4},  # four bytes, decoded to twelve
            {"file": _A},
            _STRING,
            "file_bytes",
            12,
            10,
            id="file_bytes-decoded",
        ),
        pytest.param(
            {"_MAX_EXPAND_CHARS": 5},
            _TEXT_FILES,
            {"text": f"see {_A}"},
            None,
            "file_chars",
            8,
            5,
            id="file_chars-inline",
        ),
        pytest.param(
            {"_MAX_EXPAND_CHARS": 5},
            _TEXT_FILES,
            {"file": _A},
            None,
            "file_chars",
            8,
            5,
            id="file_chars-bare",
        ),
    ],
)
async def test_a_limit_hit_reaches_sentry_as_its_own_issue(
    sentry, monkeypatch, limits, files, args, schema, limit, requested, allowed
):
    for name, value in limits.items():
        monkeypatch.setattr(file_ref, name, value)
    manager = MagicMock()
    manager.read_file = AsyncMock(side_effect=files.__getitem__)
    manager.get_file_info_by_path = AsyncMock(return_value=None)
    # An earlier failed reference in the turn leaves its name in a breadcrumb.
    file_ref.logger.warning(f"file-ref expansion failed for workspace:///{_NAME}.txt")

    with (
        patch.object(
            file_ref, "get_workspace_manager", AsyncMock(return_value=manager)
        ),
        suppress(FileRefExpansionError),
    ):
        await expand_file_refs_in_args(
            args, user_id=_USER, session=MagicMock(), input_schema=schema
        )

    [event] = sentry.events
    assert event["logentry"]["message"] == f"Copilot file-reference limit hit: {limit}"
    assert event["fingerprint"] == ["copilot-file-ref-limit", limit]
    assert event["user"] == {"id": _USER}
    assert event["extra"]["json_fields"] == {
        "file_ref_limit": limit,
        "requested": requested,
        "allowed": allowed,
        "user_id": _USER,
    }
    assert _NAME not in sentry.payload
    assert _TEXT[:5] not in sentry.payload


@pytest.fixture
def sentry(monkeypatch: pytest.MonkeyPatch) -> Iterator[CapturingTransport]:
    """What production's Sentry client, built from ``sentry_init()``'s options,
    would send while the test runs."""
    calls: list[dict] = []
    with monkeypatch.context() as during_init:
        during_init.setattr(metrics, "_sentry_init", lambda **kw: calls.append(kw))
        during_init.setattr(metrics, "_running_under_pytest", lambda: False)
        metrics.sentry_init()
    [options] = calls
    options["dsn"] = "https://key@o1.ingest.us.sentry.io/1"
    options["profile_session_sample_rate"] = 0.0
    options["integrations"] = [
        i for i in options["integrations"] if not isinstance(i, AsyncioIntegration)
    ]
    transport = CapturingTransport()
    client = sentry_sdk.Client(**options, transport=transport)
    monkeypatch.setattr(sentry_sdk.get_global_scope(), "client", client)
    yield transport
    client.close()

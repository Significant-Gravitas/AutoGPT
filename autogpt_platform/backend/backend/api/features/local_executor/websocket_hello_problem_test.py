"""A hello that says why computer use is left out, at the platform's door
(SECRT-4001).

The app on a person's computer and the platform update apart. A hello with
the reason, one without it, and one whose reason is nothing this platform
knows are all a computer connecting: none is refused for it.
"""

import json
from typing import Any
from unittest.mock import AsyncMock

import pytest

from backend.api.features.local_executor.websocket import _receive_hello

_MAC: dict[str, Any] = {
    "shim_version": "0.14.0",
    "machine_id": "machine-1",
    "display_name": "Nicks-MacBook-Pro",
    "platform": "darwin",
    "arch": "arm64",
    "allowed_root": None,
    "capabilities": ["shell", "files", "directory_browse"],
    "protocol_version": "2.0",
}


def _says(payload: dict[str, Any]) -> AsyncMock:
    websocket = AsyncMock()
    websocket.receive_text.return_value = json.dumps(
        {"type": "HELLO", "id": "hello-1", "ts": 0.0, "payload": payload}
    )
    return websocket


async def _connect(payload: dict[str, Any]) -> tuple[Any, AsyncMock]:
    websocket = _says(payload)
    hello = await _receive_hello(
        None, websocket, allow_null_root=True, connection_id="connection-1"
    )
    return hello, websocket


@pytest.mark.asyncio
async def test_a_mac_that_macos_has_not_allowed_connects_and_says_so():
    hello, websocket = await _connect(
        {**_MAC, "computer_use_problem": "accessibility+screen_recording"}
    )

    assert hello is not None
    assert hello.computer_use_problem == "accessibility+screen_recording"
    websocket.close.assert_not_awaited()
    ack = json.loads(websocket.send_text.await_args.args[0])
    assert ack["type"] == "HELLO_ACK"
    assert ack["payload"]["granted_capabilities"] == [
        "shell",
        "files",
        "directory_browse",
    ]
    # Nothing is sent back for it: an app from before the word would refuse
    # a field it does not know.
    assert "computer_use_problem" not in ack["payload"]


@pytest.mark.asyncio
async def test_an_older_app_that_says_nothing_of_it_connects_as_before():
    hello, websocket = await _connect(_MAC)

    assert hello is not None
    assert hello.computer_use_problem == ""
    websocket.close.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    [None, 7, ["accessibility"], "A Sentence. Of the computer's own", "x" * 500],
)
async def test_a_reason_that_is_no_word_is_dropped_and_the_computer_connects(
    value: Any,
):
    hello, websocket = await _connect({**_MAC, "computer_use_problem": value})

    assert hello is not None
    assert hello.computer_use_problem == ""
    websocket.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_word_is_in_what_the_machines_other_workers_are_handed():
    """The machine's hello is kept for every worker that serves its chats."""
    hello, _ = await _connect({**_MAC, "computer_use_problem": "screen_recording"})

    assert hello is not None
    assert hello.model_dump(mode="json")["computer_use_problem"] == "screen_recording"

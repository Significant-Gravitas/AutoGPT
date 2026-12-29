"""A chat's extra folders open their own data channels, for their chat's own
user and nobody else."""

from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse

from backend.api.features.local_executor.routes_test import (
    _AUTH_HEADERS,
    _FAKE_TOKEN_INFO,
    _envelope,
    _make_app,
)
from backend.copilot.model import (
    ChatSessionInfo,
    ChatSessionMetadata,
    LocalExecutionTargetMetadata,
    LocalFolderGrant,
)
from backend.copilot.tools.local_pc_relay import RedisShimRelay
from backend.copilot.tools.local_pc_relay_test import FakeRedis
from backend.copilot.tools.local_pc_shim import ShimConnectionManager

CHAT_ID = "0b6f2d1e-3c4a-4d5e-8f90-1a2b3c4d5e6f"
OWNER = _FAKE_TOKEN_INFO.user_id


def _chat(*, user_id: str, cloud: bool = False) -> ChatSessionInfo:
    metadata = ChatSessionMetadata()
    if not cloud:
        metadata.execution_target = LocalExecutionTargetMetadata(
            machine_id="chosen-machine",
            allowed_root="/chosen/one",
            directory_ref="dir-1",
            root_fingerprint="a" * 64,
            root_grant="grant-one",
        )
        metadata.local_folders = [
            LocalFolderGrant(
                folder_id="f1",
                directory_ref="dir-2",
                allowed_root="/chosen/two",
                root_fingerprint="b" * 64,
                root_grant="grant-two",
            )
        ]
    return ChatSessionInfo(
        session_id=CHAT_ID,
        user_id=user_id,
        usage=[],
        started_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        metadata=metadata,
    )


def _lookup(*, cloud: bool = False):
    """Rows by (id, user): only the chat's own user finds it, as the real
    lookup filters on the user."""

    async def _get(session_id: str, user_id: str | None = None):
        if session_id == CHAT_ID and user_id == "chat-owner":
            return _chat(user_id="chat-owner", cloud=cloud)
        return None

    return _get


@pytest.fixture
def manager():
    manager = ShimConnectionManager(relay=RedisShimRelay(FakeRedis()))
    with (
        patch(
            "backend.api.features.local_executor.websocket.introspect_token",
            return_value=_FAKE_TOKEN_INFO.model_copy(update={"user_id": "chat-owner"}),
        ),
        patch(
            "backend.api.features.local_executor.websocket.is_local_executor_enabled",
            return_value=True,
        ),
        patch(
            "backend.api.features.local_executor.websocket.get_shim_manager",
            return_value=manager,
        ),
    ):
        yield manager


def _hello(allowed_root: str) -> str:
    return _envelope(
        "HELLO",
        {
            "machine_id": "chosen-machine",
            "allowed_root": allowed_root,
            "platform": "linux",
            "arch": "x86_64",
            "capabilities": ["shell", "files"],
            "protocol_version": "2.0",
        },
    )


def _connect(session_id: str):
    return TestClient(_make_app()).websocket_connect(
        f"/ws/local-executor/{session_id}", headers=_AUTH_HEADERS
    )


def test_an_extra_folder_opens_its_own_channel_on_its_own_root(manager):
    with patch(
        "backend.api.features.local_executor.websocket.get_chat_session_metadata",
        side_effect=_lookup(),
    ):
        with _connect(f"{CHAT_ID}-f1") as websocket:
            websocket.send_text(_hello("/chosen/two"))
            websocket.receive_text()

            hello = manager.get_hello(f"{CHAT_ID}-f1")

    assert hello is not None
    assert hello.allowed_root == "/chosen/two"


def test_a_folder_channel_cannot_claim_another_folders_root(manager):
    from starlette.websockets import WebSocketDisconnect

    with (
        patch(
            "backend.api.features.local_executor.websocket.get_chat_session_metadata",
            side_effect=_lookup(),
        ),
        pytest.raises(WebSocketDisconnect) as rejected,
    ):
        with _connect(f"{CHAT_ID}-f1") as websocket:
            websocket.send_text(_hello("/chosen/one"))
            websocket.receive_text()

    assert rejected.value.code == 4403
    assert manager.get_hello(f"{CHAT_ID}-f1") is None


@pytest.mark.parametrize(
    "session_id",
    [f"{CHAT_ID}-f2", f"{CHAT_ID}-f0", f"{CHAT_ID}-f1x", "nobody-f1"],
)
def test_a_folder_the_chat_does_not_have_is_refused(manager, session_id):
    with (
        patch(
            "backend.api.features.local_executor.websocket.get_chat_session_metadata",
            side_effect=_lookup(),
        ),
        pytest.raises(WebSocketDenialResponse) as rejected,
    ):
        with _connect(session_id):
            pass

    assert rejected.value.status_code == 403


def test_another_users_chat_folder_is_refused(manager):
    """The signed-in user here is not the chat's owner."""
    with (
        patch(
            "backend.api.features.local_executor.websocket.introspect_token",
            return_value=_FAKE_TOKEN_INFO.model_copy(
                update={"user_id": "someone-else"}
            ),
        ),
        patch(
            "backend.api.features.local_executor.websocket.get_chat_session_metadata",
            side_effect=_lookup(),
        ),
        pytest.raises(WebSocketDenialResponse) as rejected,
    ):
        with _connect(f"{CHAT_ID}-f1"):
            pass

    assert rejected.value.status_code == 403
    assert manager.get_hello(f"{CHAT_ID}-f1") is None


def test_a_cloud_chat_has_no_folder_channels(manager):
    with (
        patch(
            "backend.api.features.local_executor.websocket.get_chat_session_metadata",
            side_effect=_lookup(cloud=True),
        ),
        pytest.raises(WebSocketDenialResponse) as rejected,
    ):
        with _connect(f"{CHAT_ID}-f1"):
            pass

    assert rejected.value.status_code == 403

"""A person's connected computer, for tests that drive the real routes and a
turn's real set-up: OFFICE-PC, with two folders on it. It stands at the far end
of the wire, keeps what it was asked and answers as the companion does. All of
the platform's side is real, from the computer's presence in Redis to each
message.
"""

import json
import time
from typing import Any

from backend.copilot.config import ChatConfig
from backend.copilot.sdk.computer_use_harness_test import CATALOG
from backend.copilot.tools.local_pc_relay_presence import (
    clear_presence,
    register_presence,
)
from backend.copilot.tools.local_pc_relay_protocol import (
    RelayPresence,
    machine_scope_id,
)
from backend.copilot.tools.local_pc_relay_test_support import FakeWebSocket
from backend.copilot.tools.local_pc_shim import ShimHello, get_shim_manager
from backend.data.redis_client import get_redis_async

MACHINE = "machine-1"
CONNECTION = "connection-1"
FOLDERS = {
    "projects": "C:\\Users\\Ada\\Projects",
    "invoices": "C:\\Users\\Ada\\Invoices",
}
_HELLO: dict[str, Any] = {
    "machine_id": MACHINE,
    "display_name": "OFFICE-PC",
    "platform": "windows",
    "arch": "x86_64",
    "shim_version": "0.2.0",
    "capabilities": ["files", "shell", "computer_use", "recording"],
    "computer_use_driver": CATALOG["driver"],
    "computer_use_tools": sorted(tool["name"] for tool in CATALOG["tools"]),
    "recording_channels": ["floor"],
    "recording_routes": ["extract_then_cloud"],
}
Reply = tuple[str, dict[str, Any]]


class OfficePC:
    def __init__(self, user_id: str) -> None:
        self.user_id = user_id
        # The type of every message it got, in order.
        self.asked: list[str] = []
        self._client_id = ChatConfig().local_pc_executor_oauth_client_id
        self._presence: RelayPresence | None = None
        # Each open chat's own, for its files, commands and screen.
        self._channels: dict[str, _Channel] = {}

    async def connect(self) -> None:
        self._presence, _ = await register_presence(
            await get_redis_async(),
            machine_scope_id(self.user_id, MACHINE),
            hello={**_HELLO, "connection_kind": "machine"},
            user_id=self.user_id,
            client_id=self._client_id,
            connection_id=CONNECTION,
        )

    async def disconnect(self) -> None:
        for chat in list(self._channels):
            await self._close(chat)
        if self._presence is not None:
            await clear_presence(await get_redis_async(), self._presence)

    async def open_transport(self, presence: RelayPresence) -> FakeWebSocket:
        """The relay's way to it, for what is asked of the computer itself."""
        assert presence.session_id == machine_scope_id(self.user_id, MACHINE)
        return _Channel(self)

    async def answer(self, envelope: str) -> str:
        message = json.loads(envelope)
        self.asked.append(message["type"])
        said = message["payload"]
        kind, payload = (
            await self._about_folders(message["type"], said)
            or _about_recording(message["type"], said)
            or _about_work(message["type"], said)
        )
        return json.dumps(
            {"type": kind, "id": message["id"], "ts": time.time(), "payload": payload}
        )

    async def _about_folders(self, asked: str, said: dict[str, Any]) -> Reply | None:
        if asked == "DIRECTORY_LIST_REQUEST":
            return "DIRECTORY_LIST_RESPONSE", {
                "browse_id": "browse-1",
                "entries": [
                    {"directory_ref": ref, "name": ref, "path": path}
                    for ref, path in FOLDERS.items()
                ],
                "expires_at": time.time() + 300,
            }
        chat = said.get("session_id", "")
        if asked == "ATTACH_SESSION":
            return "SESSION_ATTACHED", _binding(chat, said["directory_ref"])
        if asked == "ACTIVATE_SESSION":
            # A chat's first folder: only that one is activated.
            self._open(chat, "projects")
            return "SESSION_ACTIVATED", _binding(chat, "projects")
        if asked == "RESTORE_SESSION":
            folder = said["root_grant"].rsplit(":", 1)[-1]
            self._open(chat, folder)
            return "SESSION_RESTORED", _binding(chat, folder)
        if asked == "DETACH_SESSION":
            await self._close(chat)
            return "ACK", {"ok": True}
        return None

    def _open(self, chat: str, folder: str) -> None:
        channel = _Channel(self)
        self._channels[chat] = channel
        get_shim_manager().register(
            chat,
            channel,
            ShimHello.from_payload({**_HELLO, "allowed_root": FOLDERS[folder]}),
            user_id=self.user_id,
            client_id=self._client_id,
        )

    async def _close(self, chat: str) -> None:
        channel = self._channels.pop(chat, None)
        if channel is not None:
            get_shim_manager().unregister(chat, websocket=channel)
            await channel.close()


class _Channel(FakeWebSocket):
    def __init__(self, computer: OfficePC) -> None:
        super().__init__()
        self._computer = computer

    async def send_text(self, data: str) -> None:
        await self.inbound.put(await self._computer.answer(data))


def _binding(chat: str, folder: str) -> dict[str, Any]:
    return {
        "session_id": chat,
        "allowed_root": FOLDERS[folder],
        "fingerprint": "a" * 64,
        "revision": 1,
        "root_grant": f"grant:{chat}:{folder}",
    }


def _about_recording(asked: str, said: dict[str, Any]) -> Reply | None:
    if asked == "REQUEST_RECORDING_CONSENT":
        return "RECORDING_CONSENT_RESULT", {
            "approved": True,
            "consent_token": "token",
            "expires_at": time.time() + 300,
            "mode": said["mode"],
            "interpretation_route": said["interpretation_route"],
        }
    recording = said.get("recording_id", "rec-1")
    if asked == "START_RECORDING":
        return "RECORDING_STARTED", {"recording_id": recording}
    if asked == "STOP_RECORDING":
        return "RECORDING_SUMMARY", {"recording_id": recording, "step_count": 1}
    if asked == "RECORDING_FETCH":
        return "RECORDING_DATA", {"recording": {"recording_id": recording}}
    if asked == "APPLY_RECORDING_REVIEW":
        return "RECORDING_REVIEW_APPLIED", {"recording_id": recording, "step_count": 1}
    return None


def _about_work(asked: str, said: dict[str, Any]) -> Reply:
    if asked == "COMPUTER_TOOLS_REQUEST":
        return "COMPUTER_TOOLS_RESPONSE", CATALOG
    if asked == "COMPUTER_TOOL_CALL":
        return "COMPUTER_TOOL_RESULT", {
            "tool": said["tool"],
            "is_error": False,
            "content": [{"type": "text", "text": "Done."}],
        }
    if asked == "EXECUTE_COMMAND":
        return "COMMAND_RESULT", {"stdout": "Done.", "stderr": "", "exit_code": 0}
    raise AssertionError(f"OFFICE-PC does not know {asked}")

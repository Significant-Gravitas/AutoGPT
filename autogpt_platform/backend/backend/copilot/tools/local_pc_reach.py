"""Whether a Local PC chat's computer can take a turn now.

One answer for the two places that ask: the chat service, which refuses an
outside app's message to a chat whose computer isn't connected before
anything is stored, and the turn, which then restores the chat onto that
computer. The same flag, channel and presence decide both, so they can't
disagree. Asking never restores, attaches or closes anything; the turn does
that with what it is told.
"""

from __future__ import annotations

from pydantic import BaseModel, SkipValidation

from backend.copilot.model import LocalExecutionTargetMetadata
from backend.util.feature_flag import Flag, is_feature_enabled

from .local_pc_machine import MachineNotConnectedError, get_machine_presence
from .local_pc_relay_protocol import RelayPresence
from .local_pc_shim import ShimConnectionManager, ShimHello


class ChatComputer(BaseModel):
    """How a Local PC chat's turn would reach its computer."""

    # A live data channel bound to the chat's computer and folder, which
    # the turn uses as it is. Both as the relay gave them, not parsed again.
    channel: SkipValidation[ShimHello | None] = None
    # Else the computer's own connection, which the turn restores the chat
    # onto; None when the computer isn't connected.
    presence: SkipValidation[RelayPresence | None] = None
    # A live data channel bound to another computer or folder, which the
    # turn closes first.
    stale_channel: bool = False

    @property
    def connected(self) -> bool:
        return self.channel is not None or self.presence is not None


async def find_chat_computer(
    session_id: str,
    user_id: str,
    target: LocalExecutionTargetMetadata,
    *,
    manager: ShimConnectionManager,
    client_id: str,
) -> ChatComputer | None:
    """The computer of chat *session_id*, bound to *target*, as a turn would
    find it now: None while the Local PC executor is off for *user_id*.
    *client_id* is the Local PC app a computer signs in with. Raises what
    reading the relay raises."""
    if not await is_feature_enabled(Flag.LOCAL_PC_EXECUTOR, user_id, default=False):
        return None
    hello = await manager.get_hello_async(session_id)
    if hello is not None and _serves(hello, target):
        return ChatComputer(channel=hello)
    try:
        presence = await get_machine_presence(user_id, client_id, target.machine_id)
    except MachineNotConnectedError:
        presence = None
    return ChatComputer(presence=presence, stale_channel=hello is not None)


def _serves(hello: ShimHello, target: LocalExecutionTargetMetadata) -> bool:
    """Whether a data channel is bound to the chat's computer and folder."""
    return (
        hello.machine_id == target.machine_id
        and hello.allowed_root == target.allowed_root
    )

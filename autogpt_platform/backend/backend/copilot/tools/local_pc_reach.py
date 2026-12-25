"""Whether a Local PC chat's computer can take a turn now.

One answer for the two places that ask: the chat service, which refuses an
outside app's message to a chat whose computer isn't connected before
anything is stored, and the turn, which then restores the chat onto that
computer. Both read the same flag (:func:`local_pc_is_on`), the same data
channel (:func:`find_chat_channel`) and the same presence, so they can't
disagree. Asking never restores, attaches or closes anything; the turn does
that with what it is told, in its own order.
"""

from __future__ import annotations

from pydantic import BaseModel, SkipValidation

from backend.copilot.model import LocalExecutionTargetMetadata
from backend.util.feature_flag import Flag, is_feature_enabled

from .local_pc_machine import MachineNotConnectedError, get_machine_presence
from .local_pc_shim import ShimConnectionManager, ShimHello


class ChatChannel(BaseModel):
    """The live data channel the relay holds for a Local PC chat."""

    # Bound to the chat's computer and folder: the turn uses it as it is. As
    # the relay gave it, not parsed again.
    hello: SkipValidation[ShimHello | None] = None
    # Bound to another computer or folder: the turn closes it first.
    stale: bool = False


async def local_pc_is_on(user_id: str) -> bool:
    """Whether the Local PC executor is on for *user_id*. While it is off no
    turn reaches a computer, even one still connected."""
    return await is_feature_enabled(Flag.LOCAL_PC_EXECUTOR, user_id, default=False)


async def find_chat_channel(
    session_id: str,
    target: LocalExecutionTargetMetadata,
    *,
    manager: ShimConnectionManager,
) -> ChatChannel:
    """The data channel open for chat *session_id*, and whether it serves
    *target*, the computer and folder the chat is bound to."""
    hello = await manager.get_hello_async(session_id)
    if hello is None:
        return ChatChannel()
    if _serves(hello, target):
        return ChatChannel(hello=hello)
    return ChatChannel(stale=True)


async def chat_computer_connected(
    session_id: str,
    user_id: str,
    target: LocalExecutionTargetMetadata,
    *,
    manager: ShimConnectionManager,
    client_id: str,
) -> bool:
    """Whether a turn of chat *session_id* would reach its computer now: the
    executor is on for *user_id*, and a data channel serves the chat or the
    computer itself is connected. *client_id* is the Local PC app a computer
    signs in with. Raises what reading the relay raises."""
    if not await local_pc_is_on(user_id):
        return False
    channel = await find_chat_channel(session_id, target, manager=manager)
    if channel.hello is not None:
        return True
    try:
        await get_machine_presence(user_id, client_id, target.machine_id)
    except MachineNotConnectedError:
        return False
    return True


def _serves(hello: ShimHello, target: LocalExecutionTargetMetadata) -> bool:
    """Whether a data channel is bound to the chat's computer and folder."""
    return (
        hello.machine_id == target.machine_id
        and hello.allowed_root == target.allowed_root
    )

"""Deletes a chat's Otto session file from storage once the chat is gone.

After each turn the chat's conversation is saved in the private bucket
(`transcript.upload_transcript`) so the next turn can carry on from any server.
Nothing points to that file once the chat's row is deleted, so whatever deletes
a chat calls this right after: in the background for one chat, and as a step of
its own when a member's part of an organization goes (`org_segment.py`).

It never fails the delete: a file it can't delete, or one a stopped turn uploads
after the delete, is left for the daily sweep (`session_file_sweep.py`).
"""

import asyncio
import logging
from collections.abc import Iterable

from backend.copilot.transcript import delete_transcript

logger = logging.getLogger(__name__)

_CONCURRENT_DELETES = 8


async def delete_session_files(user_id: str, session_ids: Iterable[str]) -> int:
    """Delete these chats' session files, stored under *user_id*. Returns how
    many chats' files went; the others are logged by error type only."""
    semaphore = asyncio.Semaphore(_CONCURRENT_DELETES)

    async def delete(session_id: str) -> str | None:
        async with semaphore:
            try:
                await delete_transcript(user_id, session_id)
            except Exception as e:
                return type(e).__name__
            return None

    outcomes = await asyncio.gather(*(delete(sid) for sid in session_ids))
    failed: dict[str, int] = {}
    for kind in outcomes:
        if kind:
            failed[kind] = failed.get(kind, 0) + 1
    if failed:
        logger.warning(
            f"Could not delete the session files of {sum(failed.values())} deleted "
            f"chats ({failed}); the daily sweep removes them, where it is on"
        )
    return len(outcomes) - sum(failed.values())

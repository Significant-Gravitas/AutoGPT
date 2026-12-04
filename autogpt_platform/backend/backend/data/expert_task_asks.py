"""What a task that needs the person waits on, as an item Otto's task email
tells once (``expert_task_email_sql``), read for level 1 of the keeper.

A question is known by its words and the person's last own message before
it was asked, worked out in SQL (``QUESTION_ITEM``) so that the email, which
checks the chat still asks it, reads the same key. A sign-in, a pause or a
result it cannot confirm is known by its words and the person's last own
message before it, among the rows the keeper read. Level 1 names the item in
each ``needs_you`` entry, and logs one when the item is not the one its
latest entry names, so the same ask made again before the person wrote is
the item already told. Served through ``expert_tasks`` like the email reads.
"""

import hashlib

from pydantic import BaseModel

from backend.data.db import query_raw_with_schema
from backend.data.expert_task_email_sql import ASKS


class TaskAsks(BaseModel):
    """What the task's chat asks now, and what its latest entry named."""

    question: str | None = None
    """The chat's open question as an item; None when none is open."""
    wrote_at: str | None = None
    """When the person last wrote in the chat, among the rows read."""
    logged: str | None = None
    """The item the task's latest ``needs_you`` entry named, if any."""


def wait_item(words: str | None, wrote_at: str | None) -> str:
    """The item a sign-in, a pause or a result it cannot confirm is: its
    words, and when the person last wrote before it."""
    digest = hashlib.sha256(f"{words or ''}|{wrote_at or ''}".encode()).hexdigest()
    return f"wait:{digest[:32]}"


async def read_task_asks(
    task_id: str, user_id: str, *, up_to_sequence: int
) -> TaskAsks | None:
    """The asks of the user's task, read from its chat as it stands and the
    rows up to *up_to_sequence*; None when the task is not theirs."""
    rows = await query_raw_with_schema(
        ASKS, task_id, user_id, up_to_sequence, model=TaskAsks
    )
    return rows[0] if rows else None

"""A note on the to-do list the Expert just wrote, in that same turn, when a
step name uses a short form such as PM (``short_forms``).

The task block (``context.py``) says so only at the start of the next turn,
so a task listed and finished in one turn would keep "Draft the PM brief" on
its Done card, on Home and in the email. This note goes on the to-do tool's
own answer instead: the tool's message on the baseline engine
(``tools/todo_write.py``), and the PostToolUse hook's context on the SDK
engine, where ``TodoWrite`` is the CLI's own tool (``sdk/security_hooks.py``).
The Expert sends the list again with the names written out; the customer
never sees the note.

Only while tasks are on for the user, so with them off the answer is what it
was. The flag is read only for a list that has a short form. Never raises.
"""

import logging
from collections.abc import Mapping

from backend.copilot.tasks.gating import tasks_enabled
from backend.copilot.tasks.short_forms import step_names_note
from backend.copilot.tasks.words import trim_words

logger = logging.getLogger(__name__)

# As long as a step name the task block shows.
_NAME_MAX_CHARS = 80


async def todo_list_note(user_id: str | None, args: object) -> str:
    """The note for the to-do list in *args* (the tool's arguments, with
    ``todos``); "" with no short form, with tasks off, or for anything it
    cannot read."""
    try:
        todos = args.get("todos") if isinstance(args, Mapping) else None
        if not isinstance(todos, list):
            return ""
        names = [
            item["content"]
            for item in todos
            if isinstance(item, Mapping)
            and isinstance(item.get("content"), str)
            and item["content"].strip()
        ]
        note = step_names_note(
            [
                (place, trim_words(name, _NAME_MAX_CHARS))
                for place, name in enumerate(names, start=1)
            ],
            "write each out in full and send the list again.",
        )
        if not note or not await tasks_enabled(user_id):
            return ""
        return note
    except Exception:
        logger.warning("Could not read the to-do list's step names", exc_info=True)
        return ""

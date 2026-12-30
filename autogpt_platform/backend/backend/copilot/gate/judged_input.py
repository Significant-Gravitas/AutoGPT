"""What the judges read of a call beside the chat: its arguments, with the text of the files
it runs, and what the user typed."""

from typing import Any

from backend.copilot.legacy_first_turn_memory import without_stored_first_turn_memory
from backend.copilot.model import ChatSession

from . import held
from .arms.local_pc import CHANGED_KEY
from .executed_files import RunFiles

# Where a judge reads the content of the files a command runs.
RUN_FILES_KEY = "files_this_command_runs"
# Where the gate's own reads what a judged outward block is: the call names only its id.
RUNS_KEY = "capability_this_call_runs"
_OURS = (RUN_FILES_KEY, RUNS_KEY, CHANGED_KEY)


def judged_args(
    args: dict[str, Any], files: RunFiles | None, runs: str | None = None
) -> dict[str, Any]:
    # Dropped first, so a model cannot hand the judge a harmless copy.
    judged = {key: value for key, value in args.items() if key not in _OURS}
    if files and files.shown:
        judged[RUN_FILES_KEY] = files.shown
    if runs:
        judged[RUNS_KEY] = runs
    return judged


def typed_messages(session: ChatSession) -> list[str]:
    """What the user typed, oldest first; an answered card's rows and a row of nothing but
    the server's context are not the user's words."""
    # Deferred: copilot.service imports the tool registry, which imports the gate.
    from backend.copilot.service import strip_injected_context_for_display

    typed = [
        strip_injected_context_for_display(message.content)
        for message in without_stored_first_turn_memory(session.messages)
        if message.role == "user"
        and message.content
        and not held.is_answer_row(message)
    ]
    return [message for message in typed if message.strip()]

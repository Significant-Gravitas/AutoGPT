"""Chat rows the platform writes for the user, which the model never reads back.

A scheduled chat that was skipped or paused gets a card in its chat saying
why, with the fix on a button. Posted as an assistant row, the next turn
would read the card as something the model had said itself, and a stale line
like "Discord still needs to be connected" in a chat's history is what kept an
every-minute monitor repeating it, run after run, without trying again. So a
row whose metadata carries ``hidden_from_model`` is dropped from every list of
messages that becomes model input, the tool that lets an expert read another
chat included. Drop them after any slicing by count or sequence: the
transcript watermark counts every row, hidden ones included. They are the
owner's, so a shared copy of the chat leaves them out as well.

A row can instead keep only part of its text from the model: when its metadata
carries a ``model_content`` string, the model reads that in place of the text
the user sees. The morning briefing names a builder workflow by its graph title,
which can carry private wording, and its model copy names it with the
placeholder, so a reply to the briefing does not send the title to the model
provider.

The marker the page draws an error or "Task stopped" card from (``markers``) is
dropped with them: a model that reads its raw prefix as its own words can write
it too. A shared copy keeps it, and draws the same card.
"""

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from backend.copilot.markers import is_error_marker

if TYPE_CHECKING:
    from backend.copilot.model import ChatMessage

HIDDEN_FROM_MODEL_KEY = "hidden_from_model"
MODEL_CONTENT_KEY = "model_content"


def is_hidden_from_model(metadata: Mapping[str, Any] | None) -> bool:
    return metadata is not None and metadata.get(HIDDEN_FROM_MODEL_KEY) is True


def visible_to_model(messages: "Iterable[ChatMessage]") -> "list[ChatMessage]":
    return [
        _as_the_model_reads_it(m)
        for m in messages
        if not is_hidden_from_model(m.metadata) and not is_error_marker(m)
    ]


def _as_the_model_reads_it(message: "ChatMessage") -> "ChatMessage":
    model_content = (message.metadata or {}).get(MODEL_CONTENT_KEY)
    if not isinstance(model_content, str):
        return message
    return message.model_copy(update={"content": model_content})

"""The server-written blocks that open a session's first user message.

The first-turn builders return them as blocks, and the text is rendered where
it is needed: on the first message's row, ahead of the history a turn that
cannot resume sends instead, and in the re-send after a compaction
(``sdk/after_compaction.py``), which shortens a block by its items rather than
by parsing the rendered text.
"""

import re
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

# What the company says about itself (``company_context.py``).
COMPANY_CONTEXT_TAG = "company_context"


class ContextBlock(BaseModel):
    """One ``<tag>`` block.

    ``items`` are entries a tool lists again (skills, hires, routines,
    installed workflows), so a copy short of room can leave some out.
    ``head`` is the text before them, or the whole body of a block that has
    none; ``tail`` is the text after them.
    """

    model_config = ConfigDict(frozen=True)

    tag: str
    head: str = ""
    items: tuple[str, ...] = ()
    tail: str = ""

    @property
    def body(self) -> str:
        return "\n".join(part for part in (self.head, *self.items, self.tail) if part)

    @property
    def text(self) -> str:
        """The block as a message carries it, followed by a blank line."""
        return f"<{self.tag}>\n{self.body}\n</{self.tag}>\n\n"


# One leading ``<tag>...</tag>`` block plus the exact ``\n\n`` separator the
# injectors write. Non-greedy with a backreference, so a block ends at its own
# closing tag. Unanchored: callers ``match()`` it at a position.
LEADING_BLOCK_RE = re.compile(
    r"<(?P<tag>[A-Za-z_][A-Za-z0-9_]*)>.*?</(?P=tag)>\n\n", re.DOTALL
)


def leading_blocks(message: str) -> tuple[dict[str, str], str]:
    """The whole blocks *message* opens with, each one's text by its tag, and
    what follows them. A block cut short is part of what follows."""
    blocks: dict[str, str] = {}
    position = 0
    while match := LEADING_BLOCK_RE.match(message, position):
        blocks[match["tag"]] = match.group(0)
        position = match.end()
    return blocks, message[position:]


def render_context_blocks(blocks: Iterable[ContextBlock]) -> str:
    return "".join(block.text for block in blocks)

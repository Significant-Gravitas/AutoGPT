"""What the platform can say of the thing an outward call acts on: what a block or a
workflow's steps declare, what somebody checked of an outside server's tool, what a page
calls its button, what a window on the person's computer calls its.

The tuned judge decides such a call only where there is this to tell it
(``deciding.outward_judgement``). Any other asks by a fixed rule, so what nobody taught
the gate to read opens a card.
"""

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.blocks._preview import ChangePreview
from backend.blocks.typesafe._images import JevImage

from .arms.table import Tier

Kind = Literal["block", "web_request", "sql", "workflow", "mcp", "browser", "computer"]
_MOST_CHARS = 8_000
# Each could pass for the end of the quotation that somebody else's words stand in.
_QUOTES = str.maketrans(dict.fromkeys('"“”„‟«»‹›″‶＂〝〞〟❝❞ʺˮ˝״〃⹂', "'"))
_NOT_SHOWN = "More of it is not shown."


class Told(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Kind
    # For the judge, a sentence each. What somebody else wrote is ``quoted`` in them.
    facts: tuple[str, ...] = ()
    # For the person whom a card asks, a line each.
    on_card: tuple[str, ...] = ()
    # The least the judge may make of the call, by what was declared or checked.
    least: Tier = "contained"
    # Part of what it does could not be read, so the judge may not make light of it.
    unread: bool = False
    # Jev's word alone may let it run.
    light: bool = False
    # What the thing looked like last, which the judge is shown beside the facts. Never
    # dumped, so that no event, log or card carries it.
    screenshot: JevImage | None = Field(default=None, exclude=True, repr=False)
    # How a card about this one call is headed, where the subject's own heading is about
    # more than one call (``Subject.for_one_call``).
    call_preview: ChangePreview | None = None

    @property
    def floor(self) -> Tier:
        return "consequential" if self.unread else self.least


def quoted(text: str, most: int) -> str:
    """Somebody else's words, in quotation marks that they can't end."""
    return json.dumps(clipped(text, most), ensure_ascii=False)


def on_card(text: str, most: int) -> str:
    """The same for the person. With no link: a linked channel would show
    "[words](address)" as the words alone."""
    return f"“{clipped(text, most).replace('](', '] (')}”"


def clipped(text: str, most: int) -> str:
    """On one line, with apostrophes for quotation marks, and without the characters that
    turn or hide what stands beside them."""
    line = _on_one_line(text)
    return line if len(line) <= most else line[: most - 1] + "…"


def plain(value: Any) -> Any:
    """The same for every text in it, however deep it stands, and at its full length."""
    if isinstance(value, str):
        return _on_one_line(value)
    if isinstance(value, list):
        return [plain(each) for each in value]
    if isinstance(value, dict):
        return {plain(name): plain(each) for name, each in value.items()}
    return value


def is_cut(text: str, most: int) -> bool:
    """Whether ``clipped`` leaves any of it out."""
    return len(_on_one_line(text)) > most


def _on_one_line(text: str) -> str:
    plain = "".join(c if c.isprintable() else " " for c in text.translate(_QUOTES))
    return " ".join(plain.split())


def fitted(facts: list[str]) -> tuple[tuple[str, ...], bool]:
    """The facts that fit in what a judge is told, and whether any was left out."""
    shown: list[str] = []
    left = _MOST_CHARS
    for fact in facts:
        left -= len(fact)
        if left < 0:
            return (*shown, _NOT_SHOWN), True
        shown.append(fact)
    return tuple(shown), False

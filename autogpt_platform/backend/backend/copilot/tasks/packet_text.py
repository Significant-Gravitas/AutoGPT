"""What every text the keeper sends out goes through (``clean_text``): the
packet's messages, titles, step names and action details, and the task
titles Jev's which-task question reads.

Only a bounded head of a text is read. Code blocks, URL credentials and every
payment card number, withheld where it stands (``card_number.py``), go
first; then every line shaped like a secret (``secret_shape.py``). A text
holding a private key, or a secret split across its lines, is withheld
whole. Each test reads past what a reader does not see (a zero-width space,
a soft hyphen, a mark drawn on a digit), so it hides nothing; the text sent
keeps it, so an emoji, a keycap or a word that needs a joiner goes in as
written.
"""

import re

from backend.copilot.tasks.card_number import withhold_card_numbers
from backend.copilot.tasks.secret_shape import (
    holds_private_key,
    looks_secret,
    looks_secret_across,
    splits_a_named_value,
)
from backend.copilot.tasks.words import trim_words, visible_text
from backend.util.url_redaction import redact_urls_in_text

WITHHELD = "[withheld]"
_CODE_BLOCK = re.compile(r"```.*?(?:```|$)", re.DOTALL)


def clean_text(text: str, max_chars: int) -> str:
    """*text* made safe (``_safe_text``) and trimmed to *max_chars*, as every
    text the keeper sends out is. Only a bounded head of it is read; the word
    the bound cuts through is dropped, and the digits and marks before it,
    so no part of a secret or of a card number is kept unread. Control
    characters and halves of a broken pair are dropped too (``trim_words``),
    so the packet always encodes."""
    bound = max_chars * 4
    if len(text) > bound:
        head = text[:bound].rsplit(None, 1)
        text = (_without_number_at_end(head[0]) if len(head) > 1 else "") or WITHHELD
    return trim_words(_safe_text(text), max_chars)


def _without_number_at_end(head: str) -> str:
    """*head* without the digits and marks it ends with: the first groups of
    a card number the read bound cut through."""
    cut = len(head)
    while cut and not head[cut - 1].isalpha():
        cut -= 1
    return head[:cut] if any(char.isdigit() for char in head[cut:]) else head


def _safe_text(text: str) -> str:
    """*text* on one line, without code blocks, URL credentials, any card
    number, which is withheld where it stands (``card_number.py``), or line
    shaped like a secret (``secret_shape.py``); all of it withheld when it
    holds a private key, or a secret split across its lines. Each line is
    read with its whitespace collapsed, as it is sent out, and without what
    a reader does not see, which the text sent keeps."""
    if holds_private_key(visible_text(text)):
        return WITHHELD
    text = withhold_card_numbers(_CODE_BLOCK.sub("[code]", text), WITHHELD)
    lines = [" ".join(redact_urls_in_text(line).split()) for line in text.splitlines()]
    kept = _kept_lines([line for line in lines if line])
    if looks_secret_across([visible_text(line) for line in kept]):
        return WITHHELD
    return " ".join(kept)


def _kept_lines(lines: list[str]) -> list[str]:
    """Each line, or WITHHELD for one shaped like a secret or one that gives
    the value for a secret's name the line before ends with."""
    seen = [visible_text(line) for line in lines]
    return [
        (
            WITHHELD
            if looks_secret(seen[place])
            or (place > 0 and splits_a_named_value(seen[place - 1], seen[place]))
            else line
        )
        for place, line in enumerate(lines)
    ]

"""Characters that show as nothing, for text one person writes and others are
shown or answered by."""

import re
import unicodedata

# Unicode's control characters (category Cc, tabs and line breaks among them),
# format characters (Cf) and default-ignorable code points
# (Default_Ignorable_Code_Point: the combining grapheme joiner, variation
# selectors, the Hangul fillers and the like), as of Unicode 15.1, and the blank
# Braille pattern, which shows as nothing though Unicode doesn't call it
# ignorable. They are listed, not read from `unicodedata`, whose Unicode version
# follows Python's. SQL reads the same pattern (``orgs/general_team.py``).
INVISIBLE_CHARACTERS = (
    r"[\U00000000-\U0000001F\U0000007F-\U0000009F\U000000AD-\U000000AD"
    r"\U0000034F-\U0000034F\U00000600-\U00000605\U0000061C-\U0000061C"
    r"\U000006DD-\U000006DD\U0000070F-\U0000070F\U00000890-\U00000891"
    r"\U000008E2-\U000008E2\U0000115F-\U00001160\U000017B4-\U000017B5"
    r"\U0000180B-\U0000180F\U0000200B-\U0000200F\U0000202A-\U0000202E"
    r"\U00002060-\U0000206F\U00002800-\U00002800\U00003164-\U00003164"
    r"\U0000FE00-\U0000FE0F\U0000FEFF-\U0000FEFF\U0000FFA0-\U0000FFA0"
    r"\U0000FFF0-\U0000FFFB\U000110BD-\U000110BD\U000110CD-\U000110CD"
    r"\U00013430-\U0001343F\U0001BCA0-\U0001BCA3\U0001D173-\U0001D17A"
    r"\U000E0000-\U000E0FFF]"
)
_INVISIBLE = re.compile(INVISIBLE_CHARACTERS)
# All but the two that hold an emoji's or a word's parts together, or keep
# letters apart (U+200D and U+200C): a family of emojis or a Persian word falls
# to pieces without them.
_INVISIBLE_BUT_JOINERS = re.compile(
    rf"(?![\U0000200C\U0000200D]){INVISIBLE_CHARACTERS}"
)


def as_shown(text: str, *, keep_joiners: bool = False) -> str:
    """*text*, one line of it, as a reader sees it: without the characters that
    show as nothing, then in NFKC, which turns full-width letters and the like
    into plain ones and joins an accent to the letter it now meets. No other
    character's NFKC form has one that shows as nothing in it. *keep_joiners* is
    for a text that people are shown: it would look different without them."""
    invisible = _INVISIBLE_BUT_JOINERS if keep_joiners else _INVISIBLE
    return unicodedata.normalize("NFKC", invisible.sub("", text))

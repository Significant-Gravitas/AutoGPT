"""compile_user_regex, which compiles the patterns users give the text and
GitHub CI blocks.

Properties:
- it raises only ValueError (a pattern too large or too deeply nested) or
  regex.error (an invalid one);
- a pattern it compiles searches text, under a timeout as the blocks do,
  without raising anything but TimeoutError.

Input: the low two bits of byte 0 pick the flags the text blocks pass, the
rest is the pattern.
"""

from fuzz.harness import fuzz, target_imports, text

with target_imports(__name__, "backend.util.user_regex", "regex"):
    import regex

    from backend.util.user_regex import compile_user_regex

FLAGS = (0, regex.IGNORECASE, regex.DOTALL, regex.IGNORECASE | regex.DOTALL)
SUBJECT = (
    "The quick brown fox jumps over the lazy dog 0123456789 "
    "éß漢字 Ⅻ ǅ İ ﬀ \n\t" + "a" * 40 + "!"
)
SEARCH_TIMEOUT = 0.25


def test_one_input(data: bytes) -> None:
    if not data:
        return
    try:
        pattern = compile_user_regex(text(data[1:]), FLAGS[data[0] & 3])
    except (ValueError, regex.error):
        return
    try:
        pattern.search(SUBJECT, timeout=SEARCH_TIMEOUT)
    except TimeoutError:
        pass


if __name__ == "__main__":
    fuzz(test_one_input)

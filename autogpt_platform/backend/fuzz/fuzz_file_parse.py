"""parse_file_content, which reads the text files a user's workflow or chat
hands the platform.

Property: in its default, non-strict mode it never raises, as documented, for
text or bytes in every text format.

Input: byte 0 picks the format (and bit 7 passes the rest as bytes rather
than text), the rest is the file.
"""

from fuzz.harness import fuzz, target_imports, text

with target_imports(
    __name__,
    "backend.util.bounded_yaml",
    "backend.util.csv_delimiter",
    "backend.util.file_content_parser",
    "csv",
    "tomllib",
    "yaml",
):
    from backend.util.file_content_parser import _TEXT_PARSERS, parse_file_content

FORMATS = sorted(_TEXT_PARSERS)


def test_one_input(data: bytes) -> None:
    if not data:
        return
    body = data[1:]
    parse_file_content(
        body if data[0] & 0x80 else text(body), FORMATS[data[0] % len(FORMATS)]
    )


if __name__ == "__main__":
    fuzz(test_one_input)

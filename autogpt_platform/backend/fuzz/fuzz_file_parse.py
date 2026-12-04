"""The default file parser handles text and bytes for each supported text format."""

import sys
from importlib import import_module

from fuzz.network import offline


def test_one_input(data: bytes) -> None:
    from backend.util.file_content_parser import _TEXT_PARSERS, parse_file_content

    if not data:
        return
    formats = sorted(_TEXT_PARSERS)
    fmt = formats[data[0] % len(formats)]
    body = data[1:]
    content = body if data[0] & 0x80 else body.decode("utf-8", "replace")
    parse_file_content(content, fmt)


def main() -> None:
    atheris = import_module("atheris")
    with offline():
        with atheris.instrument_imports(include=["backend", "tomllib", "csv", "yaml"]):
            test_one_input(b"")
        atheris.Setup(sys.argv, atheris.instrument_func(test_one_input))
        atheris.Fuzz()


if __name__ == "__main__":
    main()

"""Read the arguments of calls that models write as text: `tool(a="b", c=[1, #E2])`."""

import ast
import json
import re
from typing import Any

from forge.json.parsing import json_loads

NAME = re.compile(r"[\s,]*[\"']?(\w+)[\"']?\s*[=:]\s*")
OPENING_QUOTE = re.compile("\"\"\"|'''|\"|'")
STRING = r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'"
END_OF_ARGUMENT = re.compile(r"\s*(?:,\s*[\"']?\w+[\"']?\s*[=:]|\)[ `*;.]*(?:\n|$))")
"""What comes after a string: the name of the next argument, or the end of the call"""


def parse_arguments(text: str) -> dict[str, Any]:
    """Read the arguments of a call, from its opening bracket to the closing one.

    Values can be strings, numbers, booleans, references to results (#E1), and lists or
    objects of those. Strings can have brackets and line breaks in them.
    """
    arguments: dict[str, Any] = {}
    position = 0
    while name := NAME.match(text, position):
        arguments[name[1]], position = _parse_value(text, name.end())
    return arguments


def _parse_value(text: str, start: int) -> tuple[Any, int]:
    """Read the value that starts here. Returns it with the position after it."""
    if quote := OPENING_QUOTE.match(text, start):
        end = _find_closing_quote(text, quote.end(), quote[0])
        return _unescape(text[quote.end() : end]), end + len(quote[0])
    if text.startswith(("[", "{"), start):
        end = _find_closing_bracket(text, start)
        return _parse_container(text[start:end]), end
    end = min((i for i in map(text[start:].find, ",)\n") if i >= 0), default=len(text))
    return _parse_literal(text[start : start + end].strip()), start + end


def _find_closing_quote(text: str, start: int, quote: str) -> int:
    """Find the end of a string. Models don't always escape the quotes inside."""
    escapes_and_quotes = re.compile(rf"\\.|{quote}", re.DOTALL).finditer(text, start)
    quotes = [match for match in escapes_and_quotes if match[0] == quote]
    for match in quotes:
        if END_OF_ARGUMENT.match(text, match.end()):
            return match.start()
    return quotes[0].start() if quotes else len(text)


def _unescape(text: str) -> str:
    try:
        return json.loads(f'"{text}"', strict=False)
    except ValueError:
        # For example, there are quotes without a backslash, or a regular expression
        known = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}
        return re.sub(r"\\(.)", lambda match: known.get(match[1], match[0]), text)


def _find_closing_bracket(text: str, start: int) -> int:
    depth = 0
    for match in re.compile(rf"{STRING}|[\[{{]|[\]}}]", re.DOTALL).finditer(
        text, start
    ):
        depth += {"[": 1, "{": 1, "]": -1, "}": -1}.get(match[0], 0)
        if depth == 0:
            return match.end()
    return len(text)


def _parse_container(text: str) -> Any:
    # References are neither JSON nor Python, so make strings of them
    text = re.sub(
        rf"({STRING})|(#E\d+)",
        lambda match: match[1] or f'"{match[2]}"',
        text,
        flags=re.DOTALL,
    )
    for parse in (json.loads, ast.literal_eval, json_loads):
        try:
            return parse(text)
        except (ValueError, SyntaxError, RecursionError, MemoryError):
            continue
    return text


def _parse_literal(text: str) -> Any:
    try:
        return json.loads(
            {"True": "true", "False": "false", "None": "null"}.get(text, text)
        )
    except ValueError:
        return text

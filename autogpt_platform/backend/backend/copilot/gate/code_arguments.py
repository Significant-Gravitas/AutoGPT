"""Which of a call's arguments are code that it runs.

By their names, as ``ApprovalFields`` tells which to draw as code, and by whose they are:
what a video block calls its script is read aloud, and what an outside tool calls a code
can be a coupon's. A query is SQL where it reads as that, whoever's it is, and always
where the SQL block runs it.
"""

import re
from typing import Any

from .policy import Effect
from .subject import Subject

_NAMES = frozenset({"command", "code", "script", "source", "sql"})
# An outside tool's are that whatever they say.
_ALWAYS = frozenset({"command", "sql"})
_READS_AS_CODE = re.compile(r"[;{}=]|\w\(")
# Some tools that run SQL call it a query, as others call what they search for.
_QUERY = "query"
_SQL_BLOCK = "block:4dc35c0f-4fd8-465e-9616-5a216f1ba2bc"
# By the shape of a statement, as a person asks to "create a summary" or to "update me" too.
_READS_AS_SQL = re.compile(
    r"(?:^|\()[^\S\n]*(?:select\b.+?\bfrom\b|(?:insert|merge)\s+into\b|delete\s+from\b"
    r"|update\s+(?:only\s+)?[\w.\"`\[\]]+(?:\s+(?:as\s+)?\w+)?\s+set\b[^=]{1,200}="
    r"|(?:create|alter|drop)\s+(?:(?:or\s+replace|temp(?:orary)?|unique|materialized)\s+)*"
    r"(?:table|view|schema|database|index|function|procedure)\b(?!\s+(?:of|for)\b)"
    r"|create\s+policy\b.+?\bon\b|(?:alter|drop)\s+(?:policy|trigger|role|user)\b"
    r"|truncate\s+table\b|(?:grant|revoke)\s+(?:(?:all|privileges|select|insert|update"
    r"|delete|usage|execute)[\s,]+)+on\b)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
# It is told from its start, as looking for that takes longer the more lines there are.
_START_CHARS = 2_000
_TIME_LIMIT = "timeout"


def code_and_others(
    args: dict[str, Any], subject: Subject | None
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Each code with its name, however deep in the call it is: an outside tool's own
    arguments are within one of an argument of the call. Two of them can have one name.
    """
    code: list[tuple[str, str]] = []
    others: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, dict):
            inner, others[key] = code_and_others(value, subject)
            code += [(f"{key}.{within}", text) for within, text in inner]
        elif _is_code(key, value, subject):
            code.append((key, value))
        else:
            others[key] = value
    return code, others


def names_of_code(args: dict[str, Any], subject: Subject | None) -> list[str]:
    """Those of a card's arguments that are code or hold nothing else, with how long that
    may run. Each of the others says what the call acts on, and an outside tool's are all
    in one."""
    code = [key for key, value in args.items() if _is_all_code(key, value, subject)]
    timed = isinstance(args.get(_TIME_LIMIT), int | float)
    return [*code, _TIME_LIMIT] if code and timed else code


def _is_all_code(key: str, value: Any, subject: Subject | None) -> bool:
    if not isinstance(value, dict):
        return _is_code(key, value, subject)
    return bool(value) and all(_is_all_code(k, v, subject) for k, v in value.items())


def _is_code(key: str, value: Any, subject: Subject | None) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    named = key in _NAMES or key.endswith("_code")
    if subject is None or subject.effect is Effect.SHELL:
        return named
    if key == _QUERY and subject.key == _SQL_BLOCK:
        return True
    start = value[:_START_CHARS]
    is_sql = key == _QUERY and _READS_AS_SQL.search(start) is not None
    if is_sql or not subject.key.startswith("mcp:"):
        return is_sql
    return key in _ALWAYS or (
        (named or key == _QUERY) and _READS_AS_CODE.search(start) is not None
    )

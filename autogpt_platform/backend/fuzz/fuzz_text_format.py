"""The size caps on formatting in templates, from backend.util.text.

Properties, one mode each:
0. %-formatting that _check_percent_format lets through makes output in
   proportion to its fields: none past MAX_FORMAT_FIELD_SIZE characters, plus
   what its values print as;
1. so does str.format through the sandbox's size-checked formatter;
2. a sequence repeat that the sandbox's `*` lets through stays within
   MAX_SEQUENCE_REPEAT items;
3. so does % through the sandbox, on text and on bytes, as mode 0.
A cap that holds refuses with one of the errors a template's render reports.

Input: byte 0 picks the mode; bytes 1-8 pick four values (and byte 1 how many
the format gets) or, in mode 2, the sequence and the count; the rest is the
format string.
"""

from fuzz.harness import fuzz, target_imports, text

with target_imports(__name__, "backend.util.text", "jinja2", "markupsafe"):
    from jinja2.exceptions import SecurityError, TemplateError
    from markupsafe import Markup

    from backend.util.text import (
        MAX_FORMAT_FIELD_SIZE,
        MAX_SEQUENCE_REPEAT,
        _build_environment,
        _check_percent_format,
        _SizeCheckedFormatter,
    )

ENVIRONMENT = _build_environment(False)
# What a template's operators run in; the sandbox's checks don't read it.
CONTEXT = ENVIRONMENT.from_string("").new_context()
FORMATTER = _SizeCheckedFormatter(ENVIRONMENT)
REFUSALS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    OverflowError,
    SecurityError,
    TemplateError,
)
# What a template can make (bytes too, as "a".encode()); not bytearray.
SEQUENCES = ("ab", [1, 2], (1,), b"ab", Markup("a"), "x")


def test_one_input(data: bytes) -> None:
    if len(data) < 9:
        return
    mode = data[0] % 4
    values = tuple(_value(data[1 + 2 * i], data[2 + 2 * i]) for i in range(4))
    count = data[1] % 5
    args = values[0] if count == 1 else values[:count]
    template = text(data[9:])
    if mode == 0:
        _check_percent(template, args)
    elif mode == 1:
        named = {"w": 10 ** (data[2] % 12), "p": data[4] * 4, "k": values[2]}
        _check_str_format(template, args, named)
    elif mode == 2:
        _check_repeat(data)
    else:
        left = template.encode("latin-1", "replace") if data[2] & 1 else template
        try:
            out = ENVIRONMENT.call_binop(CONTEXT, "%", left, args)
        except REFUSALS:
            return
        _check_size(template, args, out)


def _value(kind: int, param: int) -> object:
    match kind % 8:
        case 0:
            return param * 7 - 500
        case 1:
            return 10 ** (param % 20)
        case 2:
            return 10.0 ** (param % 309)
        case 3:
            return "x" * (param % 12)
        case 4:
            return {"k": "v", "w": param * 1000}
        case 5:
            return b"ab"
        case 6:
            return True
        case _:
            return -param


def _check_percent(template: str, args: object) -> None:
    try:
        _check_percent_format(template, args)
    except (OverflowError, ValueError):
        return
    try:
        out = template % args
    except REFUSALS:
        return
    _check_size(template, args, out)


def _check_str_format(template: str, args: object, named: dict[str, object]) -> None:
    positional = args if isinstance(args, tuple) else (args,)
    try:
        out = FORMATTER.vformat(template, positional, named)
    except REFUSALS:
        return
    _check_size(template, (*positional, *named.values()), out)


def _check_repeat(data: bytes) -> None:
    sequence = SEQUENCES[data[3] % len(SEQUENCES)]
    times = int.from_bytes(data[4:8], "big") % 3_000_000
    left, right = (sequence, times) if data[2] & 1 else (times, sequence)
    try:
        out = ENVIRONMENT.call_binop(CONTEXT, "*", left, right)
    except (OverflowError, TypeError):
        return
    if len(out) > MAX_SEQUENCE_REPEAT:
        raise AssertionError(
            f"Repeated {type(sequence).__name__} to {len(out)} items, "
            f"past {MAX_SEQUENCE_REPEAT}"
        )


def _check_size(template: str, args: object, out: str | bytes) -> None:
    """Each field may print up to the field cap, or its value's full text, plus
    a margin for signs, separators and exponents."""
    values = args if isinstance(args, tuple) else (args,)
    longest = max((len(repr(value)) for value in values), default=0)
    fields = template.count("%") + template.count("{") + 1
    bound = len(template) + fields * (MAX_FORMAT_FIELD_SIZE + longest + 400) + 64
    if len(out) > bound:
        raise AssertionError(
            f"Formatted {template[:200]!r} with {args!r} to {len(out)} > {bound}"
        )


if __name__ == "__main__":
    fuzz(test_one_input)

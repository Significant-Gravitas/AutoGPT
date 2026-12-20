"""A formula field's expression read into a tree by a grammar of our own, so no
text a user writes is ever run. It has no loops, powers or functions of the
user's own, so working a tree out takes one step per part."""

import re
from typing import Callable, Literal

from pydantic import BaseModel

from backend.util.json import POSTGRES_CONTROL_CHARS

from .model import MAX_FORMULA_CHARS, CollectionError, FieldType

MAX_FORMULA_PARTS = 50
MAX_BRACKET_DEPTH = 20

ALLOWED = (
    "A formula can use field names ({braces} around a name with spaces), numbers, "
    '"text", true and false; + - * / and brackets; & to join text; '
    "= != < > <= >= with and, or, not; round(x, n), abs(x), min(a, b), max(a, b), "
    "if(condition, a, b) and days_between(date_a, date_b); a field one link away, "
    "like company.employees; and sum, count, average, min or max over the rows "
    "that link here, like sum(Lines.amount) or count(Lines)."
)

ROLLUPS = ("sum", "count", "average", "min", "max")
_FUNCTIONS = {"round": 2, "abs": 1, "min": 2, "max": 2, "if": 3, "days_between": 2}
_NOT_ALLOWED = {
    "today": "today() isn't allowed: a stored value would be wrong the next "
    "morning. Filter on a relative date instead",
    "now": "now() isn't allowed: a stored value would be wrong a moment later. "
    "Filter on a relative date instead",
    "power": "Powers aren't allowed",
    "pow": "Powers aren't allowed",
}
_COMPARISONS = ("=", "!=", "<", ">", "<=", ">=")
_KEYWORDS = ("and", "or", "not", "true", "false")

Op = Literal["number", "text", "bool", "path", "rollup", "neg", "not", "binary", "call"]


class FormulaError(CollectionError):
    """A formula that doesn't parse, with what a formula may use."""

    def __init__(self, problem: str):
        super().__init__(f"{problem}. {ALLOWED}")


class Node(BaseModel):
    op: Op
    # A literal's value, an operator, or a function's name.
    value: str | int | float | bool | None = None
    # A field, link.field, or a roll-up's Collection[.link][.field].
    path: list[str] = []
    args: list["Node"] = []
    # Set once the tree is checked against the collection's fields.
    type: FieldType | None = None

    def parts(self) -> int:
        return 1 + sum(arg.parts() for arg in self.args)


def parse(text: str) -> Node:
    if len(text) > MAX_FORMULA_CHARS:
        raise CollectionError(f"A formula is at most {MAX_FORMULA_CHARS} characters")
    # Stored through SafeJson, which drops these, so the stored text would differ.
    if POSTGRES_CONTROL_CHARS.search(text):
        raise CollectionError(
            "A formula can't hold a control character, such as a form feed"
        )
    if not text.strip():
        raise CollectionError("A formula can't be empty")
    parser = _Parser(_tokens(text))
    tree = parser.expression()
    parser.end()
    if tree.parts() > MAX_FORMULA_PARTS:
        raise CollectionError(f"A formula has at most {MAX_FORMULA_PARTS} parts")
    return tree


_TOKEN = re.compile(
    r"""\s*(?:
      (?P<number>\d+(?:\.\d+)?)
    | (?P<text>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')
    | \{(?P<braced>[^{}]+)\}
    | (?P<name>[^\W\d]\w*)
    | (?P<op><=|>=|!=|\*\*|[-+*/&=<>(),.^!%])
    )""",
    re.VERBOSE,
)
_REFUSED_OPS = {
    "**": "Powers aren't allowed",
    "^": "Powers aren't allowed",
    "!": "'!' isn't allowed; use not, or != to compare",
    "%": "'%' isn't allowed",
}


class _Token(BaseModel):
    kind: Literal["number", "text", "braced", "name", "op", "end"]
    value: str


def _tokens(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    at = 0
    while text[at:].strip():
        match = _TOKEN.match(text, at)
        if match is None:
            raise FormulaError(f"'{text[at:].strip()[0]}' isn't allowed in a formula")
        kind = match.lastgroup
        assert kind is not None
        value = match.group(kind)
        if kind == "op" and value in _REFUSED_OPS:
            raise FormulaError(_REFUSED_OPS[value])
        if kind == "text":
            value = re.sub(r"\\(.)", r"\1", value[1:-1])
        tokens.append(_Token.model_validate({"kind": kind, "value": value}))
        at = match.end()
    tokens.append(_Token(kind="end", value=""))
    return tokens


class _Parser:
    """Recursive descent, lowest precedence first: or, and, not, a comparison,
    &, + and -, * and /, a minus sign, then a value."""

    def __init__(self, tokens: list[_Token]):
        self.tokens = tokens
        self.at = 0
        self.depth = 0

    def expression(self) -> Node:
        return self._joined("or", self._and)

    def end(self) -> None:
        token = self._peek()
        if token.kind != "end":
            raise FormulaError(f"Unexpected '{token.value}'")

    def _and(self) -> Node:
        return self._joined("and", self._not)

    def _joined(self, word: str, operand: Callable[[], Node]) -> Node:
        left = operand()
        while self._keyword(word):
            left = Node(op="binary", value=word, args=[left, operand()])
        return left

    def _not(self) -> Node:
        if self._keyword("not"):
            return Node(op="not", args=[self._not()])
        return self._comparison()

    def _comparison(self) -> Node:
        left = self._concat()
        if self._peek().kind == "op" and self._peek().value in _COMPARISONS:
            op = self._take().value
            node = Node(op="binary", value=op, args=[left, self._concat()])
            if self._peek().kind == "op" and self._peek().value in _COMPARISONS:
                raise FormulaError(
                    "Compare two values at a time, and join comparisons with and"
                )
            return node
        return left

    def _concat(self) -> Node:
        return self._binary(("&",), self._additive)

    def _additive(self) -> Node:
        return self._binary(("+", "-"), self._multiplicative)

    def _multiplicative(self) -> Node:
        return self._binary(("*", "/"), self._unary)

    def _binary(self, ops: tuple[str, ...], operand: Callable[[], Node]) -> Node:
        left = operand()
        while self._peek().kind == "op" and self._peek().value in ops:
            op = self._take().value
            left = Node(op="binary", value=op, args=[left, operand()])
        return left

    def _unary(self) -> Node:
        if self._op("-"):
            return Node(op="neg", args=[self._unary()])
        return self._value()

    def _value(self) -> Node:
        token = self._take()
        if token.kind == "number":
            number = float(token.value)
            value = int(number) if "." not in token.value else number
            return Node(op="number", value=value)
        if token.kind == "text":
            return Node(op="text", value=token.value)
        if token.kind == "op" and token.value == "(":
            return self._bracketed()
        if token.kind == "name" and token.value.casefold() in ("true", "false"):
            return Node(op="bool", value=token.value.casefold() == "true")
        if token.kind == "name" and token.value.casefold() in _KEYWORDS:
            raise FormulaError(f"Unexpected '{token.value}'")
        if token.kind == "name" and self._op("("):
            return self._call(token.value)
        if token.kind in ("name", "braced"):
            return Node(op="path", path=self._path(token.value.strip()))
        if token.kind == "end":
            raise FormulaError("The formula ends too soon")
        raise FormulaError(f"Unexpected '{token.value}'")

    def _bracketed(self) -> Node:
        self.depth += 1
        if self.depth > MAX_BRACKET_DEPTH:
            raise CollectionError(
                f"A formula nests brackets at most {MAX_BRACKET_DEPTH} deep"
            )
        inner = self.expression()
        self._expect(")")
        self.depth -= 1
        return inner

    def _call(self, name: str) -> Node:
        fn = name.casefold()
        if fn in _NOT_ALLOWED:
            raise FormulaError(_NOT_ALLOWED[fn])
        args = [] if self._op(")") else self._arguments()
        if fn in ROLLUPS and len(args) == 1:
            return _rollup(fn, args[0])
        expected = _FUNCTIONS.get(fn)
        if expected is None:
            raise FormulaError(f"There's no function '{name}'")
        if len(args) != expected:
            raise FormulaError(
                f"{fn}() takes {expected} value{'s' if expected > 1 else ''}"
            )
        return Node(op="call", value=fn, args=args)

    def _arguments(self) -> list[Node]:
        self.depth += 1
        if self.depth > MAX_BRACKET_DEPTH:
            raise CollectionError(
                f"A formula nests brackets at most {MAX_BRACKET_DEPTH} deep"
            )
        args = [self.expression()]
        while self._op(","):
            args.append(self.expression())
        self._expect(")")
        self.depth -= 1
        return args

    def _path(self, first: str) -> list[str]:
        path = [first]
        while self._op("."):
            token = self._take()
            if token.kind not in ("name", "braced"):
                raise FormulaError("A field name follows the dot")
            path.append(token.value.strip())
        if len(path) > 3:
            raise CollectionError(
                f"'{'.'.join(path)}' goes more than one link away; a formula "
                "reads one link at most"
            )
        return path

    def _keyword(self, word: str) -> bool:
        token = self._peek()
        if token.kind == "name" and token.value.casefold() == word:
            self.at += 1
            return True
        return False

    def _op(self, op: str) -> bool:
        token = self._peek()
        if token.kind == "op" and token.value == op:
            self.at += 1
            return True
        return False

    def _expect(self, op: str) -> None:
        if not self._op(op):
            found = self._peek()
            raise FormulaError(
                f"Expected '{op}'"
                + (f", found '{found.value}'" if found.kind != "end" else "")
            )

    def _peek(self) -> _Token:
        return self.tokens[self.at]

    def _take(self) -> _Token:
        token = self.tokens[self.at]
        if token.kind != "end":
            self.at += 1
        return token


def _rollup(fn: str, arg: Node) -> Node:
    if arg.op != "path":
        raise FormulaError(
            f"{fn}() over linked rows names their collection and field, like "
            f"{fn}(Lines.amount)"
            if fn != "count"
            else "count() names the collection whose rows link here, like count(Lines)"
        )
    least = 1 if fn == "count" else 2
    most = 2 if fn == "count" else 3
    if not least <= len(arg.path) <= most:
        raise FormulaError(
            "count() names the collection, and the link field when two link here: "
            "count(Lines) or count(Lines.order)"
            if fn == "count"
            else f"{fn}() names the collection and field, and the link field when "
            f"two link here: {fn}(Lines.amount) or {fn}(Lines.order.amount)"
        )
    return Node(op="rollup", value=fn, path=arg.path)

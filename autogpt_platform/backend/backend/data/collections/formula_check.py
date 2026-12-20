"""A collection's formulas checked against the fields they read: every name
resolved to a field, every part given a type, and the formulas put in the
order a row works them out.

A formula may read another row only for a value that row works out from
itself, so a write updates the rows that read it and stops there."""

import json

from pydantic import BaseModel

from .fields import FieldSet
from .formula import Node, parse
from .model import MAX_FORMULAS, CollectionError, CollectionField, FieldType

MAX_FORMULA_DEPTH = 3

_VALUE_TYPES = {
    FieldType.NUMBER: FieldType.NUMBER,
    FieldType.TEXT: FieldType.TEXT,
    FieldType.SELECT: FieldType.TEXT,
    FieldType.DATE: FieldType.DATE,
    FieldType.CHECKBOX: FieldType.CHECKBOX,
}
_TYPE_NAMES = {
    FieldType.NUMBER: "a number",
    FieldType.TEXT: "text",
    FieldType.DATE: "a date",
    FieldType.CHECKBOX: "true or false",
}
_KIND_NAMES = {
    FieldType.NUMBER: "number",
    FieldType.TEXT: "text",
    FieldType.DATE: "date",
    FieldType.CHECKBOX: "checkbox",
}
_ARITHMETIC = ("+", "-", "*", "/")
_COMPARISONS = ("=", "!=", "<", ">", "<=", ">=")


class Rollup(BaseModel):
    fn: str
    source: str
    link: str
    field: str | None
    type: FieldType

    @property
    def key(self) -> str:
        return json.dumps([self.fn, self.source, self.link, self.field or ""])


class Checked(BaseModel):
    field: str
    tree: Node
    type: FieldType
    hops: list[tuple[str, str]]
    rollups: list[Rollup]
    reads: list[str]
    depth: int


class Scope:
    """The collection being checked and the owner's others, by id."""

    def __init__(
        self, collection_id: str, collections: dict[str, tuple[str, FieldSet]]
    ):
        self.id = collection_id
        self.collections = collections

    @property
    def fields(self) -> FieldSet:
        return self.collections[self.id][1]

    def name(self, collection_id: str) -> str:
        return self.collections[collection_id][0]

    def children(self) -> list[tuple[str, str, FieldSet]]:
        return [
            (cid, name, fields)
            for cid, (name, fields) in self.collections.items()
            if any(_links_to(f, self.id) for f in fields.fields)
        ]


def check_formulas(scope: Scope) -> list[Checked]:
    """Every formula of the collection checked, in the order a row works them
    out; each formula field's type and reads are set from its expression."""
    formulas = [f for f in scope.fields.fields if f.formula]
    if len(formulas) > MAX_FORMULAS:
        raise CollectionError(f"A collection has at most {MAX_FORMULAS} formula fields")
    trees = {f.name: _parsed(f) for f in formulas}
    uses = {name: _uses(tree, scope.fields) for name, tree in trees.items()}
    done: dict[str, Checked] = {}
    for name in _order(uses):
        field = scope.fields.require(name)
        try:
            checked = _Checker(scope, done).check(field, trees[name], uses[name])
        except CollectionError as e:
            raise CollectionError(f"Formula '{name}': {e}") from e
        field.type, field.reads = checked.type, checked.reads
        done[name] = checked
    return list(done.values())


def _parsed(field: CollectionField) -> Node:
    assert field.formula is not None
    try:
        return parse(field.formula)
    except CollectionError as e:
        raise CollectionError(f"Formula '{field.name}': {e}") from e


def _uses(tree: Node, fields: FieldSet) -> set[str]:
    """The same-row formula fields *tree* reads."""
    found: set[str] = set()
    if tree.op == "path" and len(tree.path) == 1:
        field = fields.find(tree.path[0])
        if field is not None and field.formula:
            found.add(field.name)
    if tree.op != "rollup":
        for arg in tree.args:
            found |= _uses(arg, fields)
    return found


def _order(uses: dict[str, set[str]]) -> list[str]:
    order: list[str] = []
    state: dict[str, str] = {}

    def visit(name: str, trail: list[str]) -> None:
        if state.get(name) == "done":
            return
        if state.get(name) == "visiting":
            loop = trail[trail.index(name) :]
            raise CollectionError(
                f"'{name}' is worked out from itself"
                if len(loop) == 1
                else f"{', '.join(repr(n) for n in loop)} are worked out from each other"
            )
        state[name] = "visiting"
        for used in sorted(uses.get(name, ())):
            visit(used, [*trail, name])
        state[name] = "done"
        order.append(name)

    for name in uses:
        visit(name, [])
    return order


class _Checker:
    def __init__(self, scope: Scope, done: dict[str, Checked]):
        self.scope = scope
        self.done = done
        self.hops: list[tuple[str, str]] = []
        self.rollups: list[Rollup] = []
        self.reads: set[str] = set()

    def check(self, field: CollectionField, tree: Node, uses: set[str]) -> Checked:
        resolved = self._node(tree)
        assert resolved.type is not None
        depth = 1 + max((self.done[u].depth for u in uses), default=0)
        if depth > MAX_FORMULA_DEPTH:
            raise CollectionError(
                f"A chain of formulas reading formulas is at most {MAX_FORMULA_DEPTH} long"
            )
        reads = self.reads.union(*(self.done[u].reads for u in uses))
        return Checked(
            field=field.name,
            tree=resolved,
            type=resolved.type,
            hops=list(dict.fromkeys(self.hops)),
            rollups=list({r.key: r for r in self.rollups}.values()),
            reads=sorted(reads),
            depth=depth,
        )

    def _node(self, node: Node) -> Node:
        if node.op == "number":
            return node.model_copy(update={"type": FieldType.NUMBER})
        if node.op == "text":
            return node.model_copy(update={"type": FieldType.TEXT})
        if node.op == "bool":
            return node.model_copy(update={"type": FieldType.CHECKBOX})
        if node.op == "path":
            return self._path(node.path)
        if node.op == "rollup":
            assert isinstance(node.value, str)
            return self._rollup(node.value, node.path)
        args = [self._node(arg) for arg in node.args]
        kinds = [arg.type for arg in args]
        result = _result(node, kinds)
        return node.model_copy(update={"args": args, "type": result})

    def _path(self, path: list[str]) -> Node:
        fields = self.scope.fields
        if len(path) == 3:
            raise CollectionError(
                f"'{'.'.join(path)}' goes more than one link away; a formula "
                "reads one link at most"
            )
        first = fields.find(path[0])
        if first is None:
            raise CollectionError(f"There's no field named '{path[0]}'")
        if len(path) == 1:
            if first.formula and first.name not in self.done:
                raise CollectionError(f"'{first.name}' can't be read here")
            return Node(op="path", path=[first.name], type=_value_type(first))
        if first.type is not FieldType.LINK or first.target is None:
            raise CollectionError(
                f"'{first.name}' isn't a link, so '{'.'.join(path)}' reads nothing"
            )
        if first.many:
            raise CollectionError(
                f"'{first.name}' links to several rows; a formula reads through a "
                "link to one row"
            )
        entry = self.scope.collections.get(first.target)
        if entry is None:
            raise CollectionError(
                f"'{first.name}' links to a collection that no longer exists"
            )
        target_name, target = entry
        read = target.find(path[1])
        if read is None:
            raise CollectionError(f"'{target_name}' has no field named '{path[1]}'")
        _refuse_cross_row_formula(read, first.target == self.scope.id, path)
        self.hops.append((first.name, read.name))
        self.reads.add(first.target)
        return Node(op="path", path=[first.name, read.name], type=_value_type(read))

    def _rollup(self, fn: str, path: list[str]) -> Node:
        child = next(
            (c for c in self.scope.children() if c[1].casefold() == path[0].casefold()),
            None,
        )
        if child is None:
            raise CollectionError(f"No collection named '{path[0]}' links here")
        child_id, child_name, child_fields = child
        named_link = len(path) == (2 if fn == "count" else 3)
        link = self._rollup_link(
            fn, child_name, child_fields, path[1] if named_link else None
        )
        field: CollectionField | None = None
        if fn != "count":
            field = child_fields.find(path[-1])
            if field is None:
                raise CollectionError(f"'{child_name}' has no field named '{path[-1]}'")
            _refuse_cross_row_formula(field, child_id == self.scope.id, path)
        summed = _rollup_type(fn, field)
        result = FieldType.NUMBER if fn in ("sum", "count", "average") else summed
        self.reads.add(child_id)
        self.rollups.append(
            Rollup(
                fn=fn,
                source=child_id,
                link=link.name,
                field=field.name if field else None,
                type=summed,
            )
        )
        return Node(
            op="rollup",
            value=fn,
            path=[child_id, link.name, field.name if field else ""],
            type=result,
        )

    def _rollup_link(
        self, fn: str, child: str, fields: FieldSet, named: str | None
    ) -> CollectionField:
        if named is not None:
            link = fields.find(named)
            if link is None or not _links_to(link, self.scope.id):
                raise CollectionError(f"'{child}.{named}' doesn't link here")
            return link
        links = [f for f in fields.fields if _links_to(f, self.scope.id)]
        if len(links) > 1:
            names = " and ".join(f.name for f in links)
            raise CollectionError(
                f"'{child}' links here through {names}; name the one to use, like "
                f"{fn}({child}.{links[0].name}{'' if fn == 'count' else '.<field>'})"
            )
        return links[0]


def _result(node: Node, kinds: list[FieldType | None]) -> FieldType:
    op = node.value
    if node.op == "neg":
        _require(kinds, [FieldType.NUMBER], "A minus sign goes before a number")
        return FieldType.NUMBER
    if node.op == "not":
        _require(kinds, [FieldType.CHECKBOX], "not goes before a true-or-false value")
        return FieldType.CHECKBOX
    if node.op == "call":
        return _call(str(op), kinds)
    if op in ("and", "or"):
        _require(kinds, [FieldType.CHECKBOX] * 2, f"{op} joins true-or-false values")
        return FieldType.CHECKBOX
    if op in _ARITHMETIC:
        if FieldType.DATE in kinds:
            raise CollectionError(
                "Dates can't be added or multiplied; days_between(a, b) gives "
                "the days between two"
            )
        _require(
            kinds, [FieldType.NUMBER] * 2, f"'{op}' works on numbers; & joins text"
        )
        return FieldType.NUMBER
    if op == "&":
        return FieldType.TEXT
    assert op in _COMPARISONS
    if kinds[0] != kinds[1]:
        raise CollectionError(
            f"'{op}' compares two values of one kind; this compares "
            f"{_type_name(kinds[0])} with {_type_name(kinds[1])}"
        )
    if kinds[0] is FieldType.CHECKBOX and op not in ("=", "!="):
        raise CollectionError("True-or-false values compare with = and != only")
    return FieldType.CHECKBOX


def _call(fn: str, kinds: list[FieldType | None]) -> FieldType:
    if fn == "if":
        if kinds[0] is not FieldType.CHECKBOX:
            raise CollectionError("if() starts with a true-or-false condition")
        if kinds[1] != kinds[2]:
            raise CollectionError(
                "if() gives one kind of value, and its two outcomes differ"
            )
        assert kinds[1] is not None
        return kinds[1]
    if fn in ("round", "abs"):
        _require(kinds, [FieldType.NUMBER] * len(kinds), f"{fn}() works on numbers")
        return FieldType.NUMBER
    if fn in ("min", "max"):
        if kinds[0] != kinds[1] or kinds[0] not in (FieldType.NUMBER, FieldType.DATE):
            raise CollectionError(f"{fn}() takes two numbers or two dates")
        assert kinds[0] is not None
        return kinds[0]
    assert fn == "days_between"
    _require(kinds, [FieldType.DATE] * 2, "days_between() takes two dates")
    return FieldType.NUMBER


def _require(
    kinds: list[FieldType | None], wanted: list[FieldType], problem: str
) -> None:
    if kinds != wanted:
        raise CollectionError(problem)


def _type_name(kind: FieldType | None) -> str:
    return _TYPE_NAMES.get(kind, "a value") if kind is not None else "a value"


def _value_type(field: CollectionField) -> FieldType:
    if field.type is FieldType.LINK:
        raise CollectionError(
            f"'{field.name}' is a link; read one of its fields, like {field.name}.name"
        )
    if field.type is FieldType.MULTI_SELECT:
        raise CollectionError(
            f"'{field.name}' holds several options, which a formula can't read"
        )
    if field.type is FieldType.FILE:
        raise CollectionError(f"'{field.name}' holds files, which a formula can't read")
    # A URL, an email or a phone number is read as the text it holds.
    return FieldType.TEXT if field.type.is_text else _VALUE_TYPES[field.type]


def _rollup_type(fn: str, field: CollectionField | None) -> FieldType:
    if field is None:
        return FieldType.NUMBER
    kind = _value_type(field)
    allowed = {
        "sum": (FieldType.NUMBER, FieldType.CHECKBOX),
        "average": (FieldType.NUMBER,),
        "min": (FieldType.NUMBER, FieldType.DATE),
        "max": (FieldType.NUMBER, FieldType.DATE),
    }[fn]
    if kind not in allowed:
        raise CollectionError(
            f"{fn}() works on {' or '.join(_KIND_NAMES[k] for k in allowed)} fields; "
            f"'{field.name}' is a {_KIND_NAMES[kind]} field"
        )
    return kind


def _refuse_cross_row_formula(
    field: CollectionField, same_collection: bool, path: list[str]
) -> None:
    if field.formula and (field.reads or same_collection):
        raise CollectionError(
            f"'{'.'.join(path)}' reads a formula that is itself worked out from "
            "other rows, which another row can't read"
        )


def _links_to(field: CollectionField, collection_id: str) -> bool:
    return field.type is FieldType.LINK and field.target == collection_id

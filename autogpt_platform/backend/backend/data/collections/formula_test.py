"""Formulas without a database: what parses and checks, what is refused and
why, how a value is worked out, and that no accepted formula takes more steps
than it has parts."""

import random
from decimal import Decimal
from typing import Any

import pytest

from .computed import _rollup_value
from .fields import FieldSet
from .formula import MAX_FORMULA_PARTS
from .formula_check import Checked, Rollup, Scope, check_formulas
from .formula_eval import Evaluator, stored, work_out
from .model import CollectionError, CollectionField, FieldType

N, T, D, C = FieldType.NUMBER, FieldType.TEXT, FieldType.DATE, FieldType.CHECKBOX
DEALS, COMPANIES, LINES, SPLITS = "deals", "companies", "lines", "splits"


def _deals(*formulas: tuple[str, str]) -> FieldSet:
    return FieldSet(
        [
            CollectionField(name="Deal", type=T),
            CollectionField(name="amount", type=N),
            CollectionField(name="probability", type=N),
            CollectionField(
                name="Stage", type=FieldType.SELECT, options=["Lead", "Won"]
            ),
            CollectionField(name="won", type=C),
            CollectionField(name="phone", type=FieldType.PHONE),
            CollectionField(name="opened", type=D),
            CollectionField(name="closed", type=D),
            CollectionField(name="tags", type=FieldType.MULTI_SELECT),
            CollectionField(name="company", type=FieldType.LINK, target=COMPANIES),
            CollectionField(
                name="contacts", type=FieldType.LINK, target=COMPANIES, many=True
            ),
            *(
                CollectionField(name=name, type=N, formula=formula)
                for name, formula in formulas
            ),
        ]
    )


def _scope(deals: FieldSet, companies: FieldSet | None = None) -> Scope:
    link = FieldType.LINK
    return Scope(
        DEALS,
        {
            DEALS: ("Deals", deals),
            COMPANIES: (
                "Companies",
                companies
                or FieldSet(
                    [
                        CollectionField(name="name", type=T),
                        CollectionField(name="employees", type=N),
                    ]
                ),
            ),
            LINES: (
                "Lines",
                FieldSet(
                    [
                        CollectionField(name="amount", type=N),
                        CollectionField(name="open", type=C),
                        CollectionField(name="due", type=D),
                        CollectionField(name="deal", type=link, target=DEALS),
                    ]
                ),
            ),
            SPLITS: (
                "Splits",
                FieldSet(
                    [
                        CollectionField(name="amount", type=N),
                        CollectionField(name="buyer", type=link, target=DEALS),
                        CollectionField(name="seller", type=link, target=DEALS),
                    ]
                ),
            ),
        },
    )


def _check(expression: str) -> Checked:
    return check_formulas(_scope(_deals(("f", expression))))[0]


@pytest.mark.parametrize(
    "expression, kind",
    [
        ("amount * probability", N),
        ("{amount} - 1", N),
        ('{Stage} = "won"', C),
        ('Deal & " (" & amount & ")"', T),
        ('"Call " & phone', T),
        ("if(won, amount, 0)", N),
        ("days_between(opened, closed)", N),
        ("round(amount / 3, 2)", N),
        ("abs(-amount)", N),
        ("max(opened, closed)", D),
        ("min(amount, 100)", N),
        ("company.employees * 2", N),
        ("company.name", T),
        ("sum(Lines.amount)", N),
        ("count(Lines)", N),
        ("average(Lines.amount)", N),
        ("max(Lines.due)", D),
        ("sum(Lines.open)", N),
        ("count(Splits.buyer)", N),
        ("sum(Splits.seller.amount)", N),
        ('not won and amount >= 1000 or Stage != "Lead"', C),
    ],
)
def test_a_formula_checks_and_takes_the_type_it_gives(expression: str, kind: FieldType):
    assert _check(expression).type is kind


@pytest.mark.parametrize(
    "expression, problem",
    [
        ("amount ^ 2", "Powers aren't allowed"),
        ("amount ** 2", "Powers aren't allowed"),
        ("today()", "today() isn't allowed"),
        ("now()", "now() isn't allowed"),
        ("amount!", "'!' isn't allowed"),
        ("amount % 2", "'%' isn't allowed"),
        ("factorial(3)", "There's no function 'factorial'"),
        ("1 < 2 < 3", "Compare two values at a time"),
        ("amount +", "The formula ends too soon"),
        ("round(amount)", "round() takes 2 values"),
        ("company.employees.x", "more than one link away"),
        ("contacts.employees", "links to several rows"),
        ("sum(amount > 1)", "names their collection and field"),
        ("count(Lines.deal.amount)", "count() names the collection"),
        ("tags", "holds several options"),
        ("company", "is a link"),
        ("opened + 1", "Dates can't be added"),
        ("Deal * 2", "works on numbers"),
        ("if(amount, 1, 2)", "true-or-false condition"),
        ('if(won, 1, "x")', "two outcomes differ"),
        ('amount = "x"', "compares two values of one kind"),
        ("won < true", "compare with = and != only"),
        ("nope + 1", "There's no field named 'nope'"),
        ("Deal.name", "isn't a link"),
        ("company.size", "'Companies' has no field named 'size'"),
        ("sum(Others.amount)", "No collection named 'Others' links here"),
        ("sum(Splits.amount)", "links here through buyer and seller"),
        ("sum(Lines.company.amount)", "'Lines.company' doesn't link here"),
        ("average(Lines.open)", "average() works on number fields"),
        ("x" * 301, "at most 300 characters"),
        (" + ".join(["1"] * 26), "at most 50 parts"),
        ("(" * 21 + "1" + ")" * 21, "nests brackets at most 20 deep"),
        ("   ", "can't be empty"),
        ("true\fand false", "control character"),
    ],
)
def test_a_formula_is_refused_saying_why(expression: str, problem: str):
    with pytest.raises(CollectionError) as refused:
        _check(expression)
    assert problem in str(refused.value)


def test_a_syntax_error_says_what_a_formula_can_use():
    with pytest.raises(CollectionError) as refused:
        _check("amount ^ 2")
    assert "sum(Lines.amount)" in str(refused.value)


def test_formulas_are_worked_out_after_the_formulas_they_read():
    plan = check_formulas(
        _scope(_deals(("c", "b * 2"), ("a", "amount + 1"), ("b", "a + 1")))
    )
    assert [p.field for p in plan] == ["a", "b", "c"]
    row: dict[str, Any] = {"amount": 1}
    for checked in plan:
        row[checked.field] = work_out(checked, row, {}, {})
    assert (row["a"], row["b"], row["c"]) == (2, 3, 6)


@pytest.mark.parametrize(
    "formulas, problem",
    [
        ((("a", "b + 1"), ("b", "a + 1")), "are worked out from each other"),
        ((("a", "a + 1"),), "'a' is worked out from itself"),
        (
            (("a", "amount"), ("b", "a"), ("c", "b"), ("d", "c")),
            "A chain of formulas reading formulas is at most 3 long",
        ),
        (tuple((f"f{i}", "amount") for i in range(11)), "at most 10 formula fields"),
    ],
)
def test_the_formulas_of_a_collection_are_refused_together(
    formulas: tuple[tuple[str, str], ...], problem: str
):
    with pytest.raises(CollectionError) as refused:
        check_formulas(_scope(_deals(*formulas)))
    assert problem in str(refused.value)


def test_a_field_takes_its_type_and_what_it_reads_from_its_formula():
    deals = _deals(("label", 'Deal & "!"'), ("pipeline", "sum(Lines.amount)"))
    check_formulas(_scope(deals))
    label, pipeline = deals.require("label"), deals.require("pipeline")
    assert (label.type, label.reads) == (T, [])
    assert (pipeline.type, pipeline.reads) == (N, [LINES])


def test_another_row_reads_only_a_formula_that_row_works_out_from_itself():
    companies = FieldSet(
        [
            CollectionField(name="employees", type=N),
            CollectionField(name="size", type=N, formula="employees * 2"),
            CollectionField(
                name="deals", type=N, formula="count(Deals)", reads=[DEALS]
            ),
        ]
    )
    scope = _scope(_deals(("f", "company.size + 1")), companies)
    assert check_formulas(scope)[0].type is N
    with pytest.raises(CollectionError, match="worked out from other rows"):
        check_formulas(_scope(_deals(("f", "company.deals")), companies))


@pytest.mark.parametrize(
    "expression, row, expected",
    [
        ("amount * probability", {"amount": 100, "probability": 0.25}, 25),
        ("amount * probability", {"amount": 100}, None),
        ("amount / 0", {"amount": 5}, None),
        ("0.1 + 0.2", {}, 0.3),
        ("round(10 / 3, 2)", {}, 3.33),
        ('Deal & " " & Stage', {"Deal": "Acme"}, "Acme "),
        ('Deal & ": " & amount', {"Deal": "Acme", "amount": 1.5}, "Acme: 1.5"),
        ("if(won, 1, 2)", {}, 2),
        ("if(won, 1, 2)", {"won": True}, 1),
        ('{Stage} = "won"', {"Stage": "Won"}, True),
        ('{Stage} = "won"', {}, None),
        ("not won", {}, True),
        (
            "days_between(opened, closed)",
            {"opened": "2026-11-01", "closed": "2026-11-29T09:00"},
            28,
        ),
        (
            "max(opened, closed)",
            {"opened": "2026-11-01", "closed": "2026-10-01"},
            "2026-11-01",
        ),
        ("amount * amount * amount", {"amount": 1e200}, None),
        # Two finite inputs can divide past a float; round()'s places can't take it.
        (
            "round(1, amount / probability)",
            {"amount": 1e300, "probability": 1e-300},
            None,
        ),
    ],
)
def test_a_value_is_worked_out_and_a_missing_input_leaves_it_empty(
    expression: str, row: dict[str, Any], expected: Any
):
    assert work_out(_check(expression), row, {}, {}) == expected


def test_a_link_and_a_rollup_are_read_from_what_the_store_found():
    hop = _check("company.employees * 2")
    assert work_out(hop, {}, {("company", "employees"): 40}, {}) == 80
    total = _check("sum(Lines.amount) + count(Lines)")
    keys = [r.key for r in total.rollups]
    assert work_out(total, {}, {}, {keys[0]: 30.0, keys[1]: 2}) == 32
    # A field name may hold ":", so two roll-ups can't share a key built with it.
    split = Rollup(fn="sum", source=LINES, link="a", field="b:c", type=N)
    assert split.key != split.model_copy(update={"link": "a:b", "field": "c"}).key
    places = _check("round(1, sum(Lines.amount))")
    (summed,) = places.rollups
    past = _rollup_value(summed, Decimal("2e308"))
    assert work_out(places, {}, {}, {summed.key: past}) is None


def test_no_accepted_formula_takes_more_steps_than_its_parts():
    rng = random.Random(20261129)
    accepted = 0
    for _ in range(4000):
        kind = rng.choice([N, T, C])
        text = _random_expression(rng, kind, rng.randint(1, 6))
        try:
            checked = _check(text)
        except CollectionError as e:
            assert any(
                bound in str(e)
                for bound in ("at most 300", "at most 50 parts", "brackets at most")
            ), (text, str(e))
            continue
        accepted += 1
        assert checked.type is kind, text
        evaluator = Evaluator(_random_row(rng), {("company", "employees"): 12}, {})
        value = evaluator.value(checked.tree)
        assert evaluator.steps <= checked.tree.parts() <= MAX_FORMULA_PARTS
        assert stored(value, kind) == stored(stored(value, kind), kind)
    assert accepted > 1000


def _random_expression(rng: random.Random, kind: FieldType, depth: int) -> str:
    leaves = {
        N: ["amount", "probability", "3", "2.5", "company.employees", "count(Lines)"],
        T: ["Deal", "Stage", '"x"'],
        C: ["won", "true", "false"],
    }
    if depth == 0 or rng.random() < 0.25:
        return rng.choice(leaves[kind])

    def sub(k: FieldType) -> str:
        return _random_expression(rng, k, depth - 1)

    choices = {
        N: [
            lambda: f"({sub(N)} {rng.choice('+-*/')} {sub(N)})",
            lambda: f"round({sub(N)}, {rng.randint(0, 4)})",
            lambda: f"abs({sub(N)})",
            lambda: f"-{sub(N)}",
            lambda: f"if({sub(C)}, {sub(N)}, {sub(N)})",
            lambda: f"min({sub(N)}, {sub(N)})",
            lambda: "days_between(opened, closed)",
        ],
        T: [
            lambda: f"({sub(T)} & {sub(rng.choice([N, T, C]))})",
            lambda: f"if({sub(C)}, {sub(T)}, {sub(T)})",
        ],
        C: [
            lambda: f"({sub(N)} {rng.choice(['<', '>', '=', '!=', '<=', '>='])} {sub(N)})",
            lambda: f"({sub(C)} {rng.choice(['and', 'or'])} {sub(C)})",
            lambda: f"(not {sub(C)})",
            lambda: f'({sub(T)} = "x")',
        ],
    }
    return rng.choice(choices[kind])()


def _random_row(rng: random.Random) -> dict[str, Any]:
    maybe = {
        "Deal": rng.choice(["Acme", "", None]),
        "Stage": rng.choice(["Won", "Lead", None]),
        "amount": rng.choice([0, 1, -3, 2.5, 1e300, None]),
        "probability": rng.choice([0, 0.5, None]),
        "won": rng.choice([True, False, None]),
        "opened": rng.choice(["2026-11-01", None]),
        "closed": rng.choice(["2026-11-20T10:00", None]),
    }
    return {k: v for k, v in maybe.items() if v is not None}

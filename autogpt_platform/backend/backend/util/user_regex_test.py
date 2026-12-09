import pytest
import regex

from backend.util import user_regex
from backend.util.user_regex import MAX_COMPILED_ITEMS, compile_user_regex

# Each compiles to just over the limit, through a different part of the count.
OVER_THE_LIMIT = [
    f"a{{{MAX_COMPILED_ITEMS}}}",
    f"a{{{MAX_COMPILED_ITEMS},}}",
    f"(?:a{{{MAX_COMPILED_ITEMS // 2}}})+",
    f"(?:(?:a{{10}}){{10}}){{{MAX_COMPILED_ITEMS // 100}}}",
    f"(?x)a{{{' '.join(str(MAX_COMPILED_ITEMS))}}}",
    f"a(?b)a{{{MAX_COMPILED_ITEMS}}}",
    f"(?i)[a-z]{{{MAX_COMPILED_ITEMS}}}",
    f"(?=a{{{MAX_COMPILED_ITEMS}}})",
]


@pytest.mark.parametrize("pattern", OVER_THE_LIMIT)
def test_a_pattern_over_the_limit_is_refused_before_it_is_compiled(
    mocker, pattern: str
):
    compile_pattern = mocker.patch.object(user_regex.regex, "compile")

    with pytest.raises(ValueError, match="repeats too much"):
        compile_user_regex(pattern)

    compile_pattern.assert_not_called()


@pytest.mark.parametrize(
    "pattern, text",
    [
        (f"a{{{MAX_COMPILED_ITEMS - 10}}}", "a" * (MAX_COMPILED_ITEMS - 10)),
        (r"^\d{4}-\d{2}-\d{2}$", "2026-10-31"),
        (r"^.{1,1000000}$", "any line"),
        ("|".join(f"word{index}" for index in range(500)), "word499"),
        (r"(?:colour){e<=1}", "color"),
        (r"(\d)(?1)", "42"),
    ],
)
def test_a_pattern_within_the_limit_compiles_and_matches(pattern: str, text: str):
    assert compile_user_regex(pattern).search(text, timeout=1.0)


def test_the_compiled_pattern_is_not_cached(mocker):
    compile_pattern = mocker.spy(user_regex.regex, "compile")

    compile_user_regex(r"\d+", regex.IGNORECASE)

    compile_pattern.assert_called_once_with(
        r"\d+", regex.IGNORECASE, cache_pattern=False
    )


@pytest.mark.parametrize("pattern", ["(?V0V1)a", "a{e<=4294967296}"])
def test_invalid_versions_and_fuzzy_limits_raise_pattern_errors(pattern: str):
    with pytest.raises(regex.error):
        compile_user_regex(pattern)


@pytest.mark.parametrize("pattern", [r"[^\d\D]", r"(?V1)[a&&[\PL\pL]]"])
def test_case_insensitive_sets_compile(pattern: str):
    assert compile_user_regex(pattern, regex.IGNORECASE).pattern == pattern


@pytest.mark.parametrize(
    "pattern",
    ["(" * 3000 + ")" * 3000, "(?V1)" + "[" * 3000],
    ids=["nested-groups", "nested-sets"],
)
def test_excessive_nesting_is_refused(pattern: str):
    with pytest.raises(ValueError, match="nested too deeply"):
        compile_user_regex(pattern)


@pytest.mark.parametrize("stage", ["_parse", "regex.compile"])
def test_internal_errors_are_logged_and_chained_as_pattern_errors(
    mocker, caplog, stage: str
):
    failure = RuntimeError("unexpected compiler error")
    mocker.patch(f"backend.util.user_regex.{stage}", side_effect=failure)

    with pytest.raises(regex.error, match="unexpected compiler error") as caught:
        compile_user_regex("x")
    assert caught.value.__cause__ is failure
    (record,) = [
        record for record in caplog.records if record.name == user_regex.__name__
    ]
    assert record.levelname == "ERROR"
    assert record.exc_info and record.exc_info[1] is failure


@pytest.mark.parametrize("stage", ["_parse", "regex.compile"])
def test_recursion_errors_are_reported_as_excessive_nesting(mocker, stage: str):
    failure = RecursionError()
    mocker.patch(f"backend.util.user_regex.{stage}", side_effect=failure)

    with pytest.raises(ValueError, match="nested too deeply") as caught:
        compile_user_regex("x")
    assert caught.value.__cause__ is failure


def test_parser_memory_error_propagates(mocker):
    failure = MemoryError()
    mocker.patch.object(user_regex, "_parse", side_effect=failure)

    with pytest.raises(MemoryError) as caught:
        compile_user_regex("x")
    assert caught.value is failure

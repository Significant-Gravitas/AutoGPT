"""How a shell command is told apart into commands, words and what feeds them."""

import time

import pytest

from backend.copilot.gate.shell_syntax import SimpleCommand, read_syntax


@pytest.mark.parametrize(
    "text, words",
    [
        ("a 'b c' \"d e\"f", ["a", "b c", "d ef"]),
        ("a\\ b 'it'\\''s' \"\\\"c\\\" \\d\"", ["a b", "it's", '"c" \\d']),
        ("a \\\n  b", ["a", "b"]),
        ('a "b\\\nc" d\\\ne', ["a", "bc", "de"]),
        # An escape is not decoded, so the word stays as written.
        ("a $'b c' $'d\\'e' f", ["a", "b c", "$'d\\'e'", "f"]),
        # What the shell fills in stays as written, whatever is in it.
        ('a "$B/c" ${D:-"}"}', ["a", "$B/c", '${D:-"}"}']),
        ('a $((1 + (2))) x$(b "c)")', ["a", "$((1 + (2)))", 'x$(b "c)")']),
        ("a <(b) `c 'd'`", ["a", "<(b)", "`c 'd'`"]),
        # Neither a comment nor a group.
        ("a#b ${#c} {d,e}/f }", ["a#b", "${#c}", "{d,e}/f", "}"]),
        # A redirect is no word, nor is the descriptor it names.
        ("a >b 2>&1 c &>>d e3 <f", ["a", "c", "e3"]),
    ],
)
def test_the_words_of_a_command_are_unquoted(text, words):
    # A command in one of its words is read before it.
    assert _commands(text)[-1].words == words


@pytest.mark.parametrize(
    "text, stdin",
    [
        ("a < b", ["b"]),
        ("a 0<b > c", ["b"]),
        ("a <<E\nb\nE", [None]),
        ("a <<< b", [None]),
        ("a <>b", ["b"]),
        # Another descriptor is kept as written; one of its own feeds no stdin.
        ("a 3< b <&3 >&2", ["<&3"]),
        ("a 3< b 4<&3", []),
        ("a <<E < b\nE", [None, "b"]),
    ],
)
def test_what_feeds_the_stdin_of_a_command(text, stdin):
    (command,) = _commands(text)
    assert command.stdin == stdin


@pytest.mark.parametrize(
    "text",
    [
        "a <<E\nit's ( {\nE\nlast",
        "a <<'E' <<-\"F\"\n$(x\nE\n\t`\n\tF\nlast",
        "a <<E | b &&\nE x\nE\nlast",
        "a $(b <<E\n)\nE\n) && last",
        # In quotes, a comment or arithmetic, `<<` opens nothing.
        "a '<<E' \"<<E\" # <<E\nlast",
        "((1 << E)); a $((2 << E))\nlast",
        'a $(( $(b ")" \')\') + ${c:-")"} << E ))\nlast',
        "((a $'b\\'c (') ); a $((b <<E\n)\nE\n) ) && last",
        # A `case` closes its patterns with a `)` nothing opened.
        "a $(case x in y) b ;; (z) c ;; esac)\nlast",
        "x=(a ')' # )\n  c)\nlast",
        "for x do last; done",
        # A test's brackets and operators are its own.
        "[[ $a =~ ^(b|$c)$ || $d < e && ! ( f ) ]] && last",
    ],
)
def test_text_that_only_looks_like_shell_hides_no_command_after_it(text):
    assert _commands(text)[-1].words == ["last"]


def test_a_bracket_in_quotes_does_not_end_a_sum():
    """It would take the commands before it for arithmetic, and hide them."""
    commands = _commands("((a; b '))' \"((\" ) ); last")
    assert [command.words for command in commands] == [
        ["a"],
        ["b", "))", "(("],
        ["last"],
    ]


def test_a_heredoc_without_its_end_takes_the_rest():
    assert [command.words for command in _commands("a <<E\nb\nc")] == [["a"]]


@pytest.mark.parametrize(
    "text",
    [
        "a 'b",
        'a "b',
        "a $(b",
        "a `b",
        "a ${b",
        "(a",
        "{ a",
        "if a; then b",
        "x=(a",
        "[[ a",
        "a)",
        # A word or a bracket where bash allows none, or that opens what is not read:
        # another function's body, a coprocess.
        "a; }",
        "a; done",
        "a; then b",
        "while a; else b; done",
        "f() if a; then b; fi",
        "time f() { a; }",
        "function f # b\n{ a; }",
        "coproc { a; }",
        "a (b)",
        "coproc (a)",
        'a "$(coproc { case b in c) d ;; esac; })"',
        "a >",
        # An operator split over two lines, and the old arithmetic.
        "a &\\\n& b",
        "a |\\\n| b",
        "a $[1 << 2]\nb",
        # Bash loses the heredoc's body here, and runs its lines.
        "((a <<E\nb\nE\n) )",
        # Too long to tell a sum's `<<` from a heredoc's.
        "((" + " " * 2_000 + "1 << 2 ))\nb",
        "a $((" + " " * 2_000 + "1 << 2 ))\nb",
    ],
)
def test_what_cannot_be_read_is_unfinished(text):
    """Read on regardless, it would hide the commands after it, or misplace them."""
    assert read_syntax(text).unfinished


def test_a_pattern_in_brackets_is_not_another_shell_syntax():
    assert _commands("a !(b|c) *.@(d|e); last")[-1].words == ["last"]


def test_brackets_that_could_be_arithmetic_are_not_read_again_at_every_level():
    """Twice at each level is a million million times for the innermost of 40."""
    started = time.process_time()

    syntax = read_syntax("a $((b; " * 40 + ") )" * 40)

    assert not syntax.unfinished
    assert time.process_time() - started < 5


def _commands(text: str) -> list[SimpleCommand]:
    syntax = read_syntax(text)
    assert not syntax.unfinished
    return [step.command for step in syntax.steps if step.command is not None]

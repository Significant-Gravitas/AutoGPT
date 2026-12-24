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
        # A `~` or `$HOME` that is quoted names a folder, not the home folder.
        (
            'a "~/b" \'~\'/c \\~ ~"/d" ~/"e f" ~g',
            ["a", "./~/b", "./~/c", "./~", "./~/d", "~/e f", "~g"],
        ),
        (
            "a '$HOME/b' \\${HOME} \"$\"HOME/c",
            ["a", "./$HOME/b", "./${HOME}", "./$HOME/c"],
        ),
        # It is, however it is written or split over two lines.
        (
            'a ~\\\n/b ~\\\n "$HOME/c" "${HOME}"\'/d\' $HO\\\nME',
            ["a", "~/b", "~", "$HOME/c", "${HOME}/d", "$HOME"],
        ),
        # A redirect is no word, nor is the descriptor it names.
        ("a >b 2>&1 c &>>d e3 <f", ["a", "c", "e3"]),
        ("a >\\\n b c", ["a", "c"]),
    ],
)
def test_the_words_of_a_command_are_unquoted(text, words):
    # A command in one of its words is read before it.
    assert _commands(text)[-1].words == words


@pytest.mark.parametrize(
    "text, as_code",
    [
        ("a '~/b' \"~\"/c", ["a", "~/b", "~/c"]),
        # All that a substitution prints is not here to read.
        ('a "$(b)" $(c) "`d`"', ["a", None, None, None]),
        # It is where the shell leaves it as it is, for another to fill in.
        ("a $(b) '$(b)' \\$\\(b\\) \"\\$(b)\"", ["a", None, *["$(b)"] * 3]),
        ('a "$(b)"/c $(b)$(c) "$b" ${b}', ["a", "$(b)/c", "$(b)$(c)", "$b", "${b}"]),
        ("for x in $(b); do a b; done", ["a", "b"]),
    ],
)
def test_the_words_of_a_command_as_code_for_a_shell(text, as_code):
    assert _commands(text)[-1].as_code == as_code


@pytest.mark.parametrize(
    "text, stdin",
    [
        ("a < b", ["b"]),
        ("a 0<b > c", ["b"]),
        ("a <<E\nb\nE", [None]),
        ("a <<< b", [None]),
        ("a <>b", ["b"]),
        ("a <'~/b'", ["./~/b"]),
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
        "!(a); last",
        "if (a)then last; fi",
        "a <<E\nit's ( {\nE\nlast",
        "a <<'E' <<-\"F\"\n$(x\nE\n\t`\n\tF\nlast",
        "a <<E | b &&\nE x\nE\nlast",
        # A `\\` joins two lines of a body, unless its tag is quoted or it is escaped.
        "a <<EOF\nEO\\\nF\nlast",
        "a <<E\nb \\\nE\n( {\nE\nlast",
        "a <<E\nb \\\\\nE\nlast",
        "a <<'E'\nb \\\nE\nlast",
        "(a <<'E'; )\nit's (\nE\nlast",
        "a <<'E' $(b)\n$(\nE\nlast",
        "a $(b <<E\n)\nE\n) && last",
        # In quotes, a comment or arithmetic, `<<` opens nothing.
        "a '<<E' \"<<E\" # <<E\nlast",
        "((1 << E)); a $((2 << E))\nlast",
        "((1 << E)\\\n); a $((2 << E)\\\n\\\n)\nlast",
        'a $(( $(b ")" \')\') + ${c:-")"} << E ))\nlast',
        "((a $'b\\'c (') ); a $((b <<E\n)\nE\n) ) && last",
        # Nor does a quote in `${…}` end it, or open what it holds.
        "a ${b:-'}'} ${c#'$('} ${d:-$'\\'}'}; last",
        "a \"${b:-'}'}\" \"${c#'\"'}\" \"${d:-$'\\'}'}\"; last",
        "[[ -n ${a:-'}'} ]] && last",
        # In a heredoc's body, it is no quote.
        "a <<E\n${b:-it's} ${c}\nE\nlast",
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


def test_a_quote_in_braces_is_one_between_double_quotes_too():
    """Taken for an apostrophe, the text after it is quoted the other way round, and
    what runs reads as a word."""
    text = "a \"${b:-it's}\" '}\"; last; c \"''\"' #'"
    commands = _commands(text)
    assert [command.words for command in commands[1:]] == [["last"], ["c", "'' #"]]


@pytest.mark.parametrize(
    "text",
    [
        "a ${b:-<(last)}",
        "a ${b#c >(last)}",
        "[[ -f <(last) ]]",
        "a=(b <(last))",
        "case <(last) in b) ;; esac",
        # Between double quotes, some of the quoted text is filled in all the same.
        "a \"${b:-'$(last)'}\"",
        "a \"${b:-'`last`'}\"",
        "a <<E\n${b:-it's} $(last) ${c:-it's}\nE",
    ],
)
def test_a_command_that_fills_in_a_word_is_read_wherever_it_is(text):
    assert ["last"] in [command.words for command in _commands(text)]


@pytest.mark.parametrize(
    "text", ["a ${b:-'$(c)'}", "a ${b:-$'`c`'}", 'a "${b:-<(c)}"', "a <<E\n<(c)\nE"]
)
def test_what_fills_in_nothing_there_is_no_command(text):
    assert len(_commands(text)) == 1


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
        "a ${b:-it's}",
        'a "${b:-it\'s}"',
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
        # A pattern's group, where one is allowed, can be any part of a name.
        "a b@(c|d).e",
        "a !(b)",
        "!(a)/b",
        "!((a))/b",
        "a <@(b)",
        "<+(a).b c",
        "a <<@(b)\nc\n@(b)\nd",
        'a "$(coproc { case b in c) d ;; esac; })"',
        "a >",
        # An operator or its like split over two lines, and the old arithmetic.
        "a &\\\n& b",
        "a |\\\n\\\n| b",
        "case a in a) b;\\\n; esac",
        "a 2\\\n>b c",
        "a >\\\n>b",
        "a <\\\n<E\nb\nE",
        "a <<\\\n-E\nb\n\tE",
        "[[ -e <\\\n(b) ]]",
        "a ${b:->\\\n(c)}",
        'a "$\\\n(b)"',
        "a <<E\n$\\\n(b)\nE",
        "(\\\n(1 << 2))\nb",
        "a $[1 << 2]\nb",
        # Bash 5.3 runs what is in these; before, they were a mistake.
        "a ${ b; }",
        'a "${| b; }"',
        "a ${\\\n\tb; }",
        # Bash loses the heredoc's body here, and runs its lines, or takes the rest of the
        # command for the body.
        "((a <<E\nb\nE\n) )",
        "{ a <<E; }; b \\\n c\nd\nE",
        # The lines after these are commands to bash 5.1, and the body to 5.2.
        "a $(b <<E)\nc\nE",
        "a <(b <<E) c\nd\nE",
        "a <<'E' $(b <<F; )\nc\nE",
        # Too long to tell a sum, which may set a variable, from two subshells, where `<<`
        # opens a heredoc.
        "((" + " " * 2_000 + "1 << 2 ))\nb",
        "a $((HOME = 1" + " " * 2_000 + "))\nb",
    ],
)
def test_what_cannot_be_read_is_unfinished(text):
    """Read on regardless, it would hide the commands after it, or misplace them."""
    assert read_syntax(text).unfinished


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


@pytest.mark.parametrize(
    "text",
    [
        "./x.sh 1; ./y.sh 2",
        "time if ./x.sh 1; then ./y.sh; fi",
        "for i in 1 2; do ./x.sh; done",
        'a=(1 2) ./x.sh "$A" > log',
        "case $a in (b) ./x.sh;; esac; ./y.sh",
    ],
)
def test_a_command_has_every_word_in_each_of_its_forms(text):
    commands = [step.command for step in read_syntax(text).steps if step.command]
    assert commands
    for command in commands:
        assert len(command.words) == len(command.as_code) == len(command.written)

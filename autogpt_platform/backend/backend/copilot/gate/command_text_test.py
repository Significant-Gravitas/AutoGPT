"""What the text of a command tells of itself."""

import re

import pytest

from backend.copilot.gate.command_text import (
    WorkedOut,
    apart,
    with_what_it_sets,
    without_comments,
)


@pytest.mark.parametrize(
    "command, filled_in",
    [
        ("D=src; cd $D && make -C ${D}/x", "D=src; cd src && make -C src/x"),
        ("D='a b'; cd \"$D\"", "D='a b'; cd \"a b\""),
        ('D="$PWD/src"; cd $D', 'D="$PWD/src"; cd $PWD/src'),
        ("D=$(pwd); cd `pwd`/x; cd $D", "D=$PWD; cd $PWD/x; cd $PWD"),
        ("for d in a b; do cd ../$d; done", "for d in a b; do cd ../a; done"),
        (r"cd \/tm\p/w && echo \$D \"", r"cd /tmp/w && echo \$D \""),
        ("make -C .\\\n./x", "make -C ../x"),
        # Not before it is set, nor where the text does not tell to what.
        ("cd $D; D=src", "cd $D; D=src"),
        ("D=$(cat x); cd $D", "D=$(cat x); cd $D"),
        ("D=src; D=$(cat x); cd $D", "D=src; D=$(cat x); cd $D"),
        ("D=src; D+=/x; cd $D", "D=src; D+=/x; cd $D"),
        ("for d in $(ls); do cd $d; done", "for d in $(ls); do cd $d; done"),
        ("D=src; read D < x; cd $D", "D=src; read D < x; cd $D"),
        # Only for the program that comes next, or for a shell of its own.
        ("D=src make; cd $D", "D=src make; cd $D"),
        ("(D=src; make); cd $D", "(D=src; make); cd $D"),
        ("D=src E=x && cd $D/$E", "D=src E=x && cd src/x"),
        ("cd $'a b'", "cd 'a b'"),
        ("D=src; for D in $(ls); do cd $D", "D=src; for D in $(ls); do cd $D"),
        ("DIR=src; cd $D $DIRS", "DIR=src; cd $D $DIRS"),
        ("D=src; cd ${D#s} ${D:1}", "D=src; cd ${D#s} ${D:1}"),
        ("# D=src\ncd $D", "\ncd $D"),
    ],
)
def test_what_it_sets_a_name_to_stands_for_that_name(command, filled_in):
    assert with_what_it_sets(command, is_windows=False) == filled_in


def test_only_so_much_is_put_in_for_names():
    command = f"D={'x' * 100}; " + "$D" * 80_000

    assert len(with_what_it_sets(command, is_windows=False)) < 300_000


def test_on_windows_a_line_goes_on_after_another_sign():
    command = "D=src & cd ^\r\n..\\x $D"

    assert with_what_it_sets(command, is_windows=True) == "D=src & cd ..\\x $D"


def test_a_comment_is_a_line_of_its_own():
    text = "#!/bin/sh\n  # one\nmake # two\n#include <x.h>\n#"

    assert without_comments(text) == "#!/bin/sh\n\nmake # two\n#include <x.h>\n"


@pytest.mark.parametrize(
    "text, runs",
    [
        ("cd $(cat a)/b", ["cat a"]),
        ('x "$(cat "$(ls b)")" `c d`', ['cat "$__0__"', "c d", "ls b"]),
        ("cp $(OUT)/a $((1 + 2))", ["OUT"]),
        ("$__0__ $(echo $__1__)", ["echo $_1__"]),
        ("$(echo $____0__)", ["echo $_0__"]),
        ("$(a", []),
    ],
)
def test_what_a_command_prints_has_a_name_that_is_a_part_of_a_word(text, runs):
    apart_from_it = WorkedOut(text)

    assert "`" not in apart_from_it.text and ")/" not in apart_from_it.text
    assert apart_from_it.those_in(apart_from_it.text) == runs
    as_written = apart_from_it.as_written(apart_from_it.text)
    assert as_written == re.sub(r"\$_+", "$_", text)


@pytest.mark.parametrize(
    "command, own, fed",
    [
        ("make\npytest", "make\npytest", []),
        (
            "cat > src/a.js <<'EOF'\nx\ny\nEOF\nmake",
            "cat > src/a.js <<'EOF'\nmake",
            [("src/a.js", "x\ny")],
        ),
        ('tee -a "a.js" <<-EOF\n\tx\n\tEOF', 'tee -a "a.js" <<-EOF', [("a.js", "\tx")]),
        ("cat <<EOF >a.js\nx\nEOF", "cat <<EOF >a.js", [("a.js", "x")]),
        # That is run, wherever what it prints goes.
        ("node - <<EOF >a.txt\nx\nEOF", "node - <<EOF >a.txt", [("", "x")]),
        ("cat <<EOF | node -\nx\nEOF", "cat <<EOF | node -", [("", "x")]),
        ("tee a.js <<EOF | node -\nx\nEOF", "tee a.js <<EOF | node -", [("", "x")]),
        ("a <<A; b <<B\nx\nA\ny\nB\nc", "a <<A; b <<B\nc", [("", "x\ny")]),
        # One that nothing ends goes on to the last line.
        ("bash <<EOF\nx\ny", "bash <<EOF", [("", "x\ny")]),
        # No such text.
        ('cat <<< "x"\nmake', 'cat <<< "x"\nmake', []),
        ("echo $((1<<2))\nmake", "echo $((1<<2))\nmake", []),
    ],
)
def test_a_text_that_is_fed_to_something_is_told_apart(command, own, fed):
    assert apart(command) == (own, fed)

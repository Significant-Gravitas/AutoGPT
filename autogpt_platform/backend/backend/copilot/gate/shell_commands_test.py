"""The folders each command of a shell command may run in, held against bash's own."""

import os
import posixpath
import re
import subprocess
import sys
from itertools import count
from pathlib import Path

import pytest

from backend.copilot.gate.shell_commands import read_commands

_HOME = "/home/user"

# Where each `pwd` runs, under the home folder. Every one of them does run.
_KNOWN = [
    ("cd a && pwd >&2; pwd >&2", ["a", "a"]),
    ("cd a >/dev/null\ncd 'b'\npwd >&2", ["a/b"]),
    ("cd a; cd; pwd >&2; cd ~/a; cd $HOME; pwd >&2", ["", ""]),
    # What runs in a shell of its own keeps its `cd` to itself: a subshell, a
    # substitution, a part of a pipeline.
    ("(cd a; pwd >&2); pwd >&2", ["a", ""]),
    ("x=$(cd a; pwd >&2); pwd >&2", ["a", ""]),
    ('echo "$(cd a && pwd >&2)"; pwd >&2', ["a", ""]),
    ("x=`cd a; pwd >&2`; pwd >&2", ["a", ""]),
    # What fills in a heredoc's body runs with the command it feeds.
    ("cat <<E; cd a; pwd >&2\n$(pwd >&2)\nE", ["a", ""]),
    ("(cat <<E; cd a; cat <<F; cd b\n$(pwd >&2)\nE\n`pwd >&2`\nF\n)", ["", "a"]),
    ("$((cd a; pwd >&2) | cat); pwd >&2", ["a", ""]),
    ("cd a | cat; pwd >&2", [""]),
    ("true | { cd a; cd b; pwd >&2; }; pwd >&2", ["a/b", ""]),
    ("true |\n  while read x; do :; done | { cd a; pwd >&2; } && pwd >&2", ["a", ""]),
    # So does a list left in the background, as a whole.
    ("cd a && pwd >&2 & pwd >&2", ["a", ""]),
    ("cd a &&\ncd b && pwd >&2 & pwd >&2", ["a/b", ""]),
    ("cd a; { cd b; pwd >&2; } & pwd >&2", ["a/b", "a"]),
    # A group shares the shell it is in, as does what comes before a `cd`.
    ("{ cd a; }; pwd >&2", ["a"]),
    ("{ cd a; } 2>/dev/null; (cd b) 3>&1; pwd >&2", ["a"]),
    ("time { cd a; pwd >&2\n}; pwd >&2", ["a", "a"]),
    ("time -p { cd a; }; time -p -- (cd b; pwd >&2); pwd >&2", ["a/b", "a"]),
    ("time ! { cd a; } | cat; time -- { cd b; }; pwd >&2", ["b"]),
    ("X=1 cd a; time -- cd b; pwd >&2; builtin cd ~; pwd >&2", ["a/b", ""]),
    # A loop starts every turn where it began when no `cd` in it is its own, and a
    # full path is the same one every time.
    ("for d in 1 2; do pwd >&2; (cd a; pwd >&2); done; pwd >&2", ["", "a", ""]),
    ("for d in 1 2; do cd ~/a; pwd >&2; done; cd ~; pwd >&2", ["a", ""]),
    ("while false; do cd a; done; cd ~/b; pwd >&2", ["b"]),
    # A branch's `cd` holds in that branch, and one that ends where it began
    # leaves the folder known.
    ("if cd a; then cd b; pwd >&2; fi", ["a/b"]),
    ("if true; then cd a; cd ..; fi; pwd >&2", [""]),
    ("case x in y) cd a ;; (x | z) cd b; pwd >&2 ;; esac", ["b"]),
    # A function without a `cd` of its own leaves the shell where it was.
    ("run() { (cd a); echo; }; cd b; run; pwd >&2", ["b"]),
    ("run() ( cd a ); cd b; run; pwd >&2", ["b"]),
    # What follows a `&&` runs only where all before it worked.
    ("true && cd a && pwd >&2", ["a"]),
    ("cd a || exit 1; pwd >&2", ["a"]),
    # What follows a `||`, or an `else`, runs where the one before it failed.
    ("cd c 2>/dev/null || pwd >&2", [""]),
    ("true && cd c 2>/dev/null || pwd >&2", [""]),
    ("{ cd c 2>/dev/null; } || pwd >&2", [""]),
    ("if cd c 2>/dev/null; then :; else pwd >&2; fi", [""]),
    ("if cd a; [[ a == b ]]; then :; else pwd >&2; fi", ["a"]),
    # A `!` turns the two round.
    ("if ! cd c 2>/dev/null; then pwd >&2; fi", [""]),
    ("! cd a || pwd >&2", ["a"]),
    ("! false; cd c 2>/dev/null || pwd >&2", [""]),
]

# Where a `pwd` may run, when what comes before it may fail or be passed over.
_EITHER = [
    ("false && cd a; pwd >&2", ["a", ""]),
    ("true && cd a; pwd >&2", ["a", ""]),
    ("false || true && cd a; pwd >&2", ["a", ""]),
    ("cd a && false && cd b; pwd >&2", ["a/b", "a"]),
    # A test, a sum or a redirect of its own can fail as well.
    ("cd a; [[ a == b ]] && cd b; pwd >&2", ["a/b", "a"]),
    ("cd a; ((0)) && cd b; pwd >&2", ["a/b", "a"]),
    ("cd a; 2>/dev/null < c && cd b; pwd >&2", ["a/b", "a"]),
    ("{ false && cd a; }; pwd >&2", ["a", ""]),
    # Had all of it worked, the shell would have exited.
    ("cd c 2>/dev/null && true && exit; pwd >&2", ["c", ""]),
    ("cd c 2>/dev/null || cd b; pwd >&2", ["c", "b"]),
    ("false || { cd a; cd b; }; pwd >&2", ["a/b", ""]),
    ("if false; then cd a; fi; pwd >&2", ["a", ""]),
    ("if cd a; then :; fi 3>&1; pwd >&2", ["a", ""]),
    ("if true; then cd a; else cd b; fi; pwd >&2", ["a", "b"]),
    ("if false; then :; elif cd a; then cd b; fi; pwd >&2", ["a/b", ""]),
    ("if cd a && false; then :; elif pwd >&2; then :; fi", ["a", ""]),
    ("case x in x) cd a ;; y) cd b ;; esac; pwd >&2", ["a", "b", ""]),
    ("case x in x) cd a ;& y) pwd >&2 ;; esac", ["a", ""]),
    ("case x in x) cd a ;;& x) pwd >&2 ;; esac", ["a", ""]),
]


@pytest.mark.parametrize("command, folders", _KNOWN)
def test_each_command_is_placed_in_the_folder_it_runs_in(command, folders):
    assert _placed(command) == [{_path(folder)} for folder in folders]


@pytest.mark.parametrize("command, folders", _EITHER)
def test_a_command_is_placed_in_every_folder_it_may_run_in(command, folders):
    assert _placed(command) == [{_path(folder) for folder in folders}]


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX bash")
@pytest.mark.parametrize("command, folders", _KNOWN)
def test_bash_runs_them_there(command, folders, tmp_path):
    home = tmp_path.resolve()
    assert _bash_places(command, home) == {
        (str(place), str(home / folder)) for place, folder in enumerate(folders)
    }


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX bash")
@pytest.mark.parametrize("command, folders", _EITHER)
def test_bash_runs_it_in_one_of_them(command, folders, tmp_path):
    home = tmp_path.resolve()
    ((_, ran_in),) = _bash_places(command, home)
    assert ran_in in {str(home / folder) for folder in folders}


def _bash_places(command: str, home: Path) -> set[tuple[str, ...]]:
    """Which `pwd` of the command bash runs where, in a home folder without a `c`."""
    (home / "a" / "b").mkdir(parents=True)
    (home / "b").mkdir()
    done = subprocess.run(
        ["bash", "-c", f"{_numbered(command)}\nwait"],
        cwd=home,
        env={"PATH": os.environ["PATH"], "HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    return {tuple(line) for line in re.findall(r"^@(\d+) (.+)$", done.stderr, re.M)}


@pytest.mark.parametrize(
    "command",
    [
        # A loop goes any number of times.
        "while x; do cd ~/a; done; pwd",
        "until x; do { cd a; }; done; pwd",
        "for d in 1 2; do pwd; cd a; done",
        "for d in 1 2; do cd a; pwd; done",
        "go() { cd a; }; while x; do pwd; go; done",
        # One to a folder the command does not name.
        "cd $DIR; pwd",
        'cd "$(mktemp -d)" && pwd',
        "cd -; pwd",
        "cd a; pushd b; popd; pwd",
        # One by a function called on the way, straight or through another.
        "go() { cd a; }; go; pwd",
        "go() { if x; then cd a; fi; }; run() { go; }; cd b; run && pwd",
        "run() { mid; }; mid() { { go; }; }; go() { cd a; }; run; pwd",
        # And a function's body, which runs wherever it is called.
        "run() { pwd; }; cd a; run",
        "function run { pwd; }; run",
        # Too many folders to name the script in each, or one too deep to exist.
        "x && cd a; x && cd b; x && cd c; x && cd d; pwd",
        "cd a/b; " * 1_500 + "pwd",
    ],
)
def test_a_folder_that_cannot_be_told_is_unknown(command):
    assert _placed(command) == [None]


def test_an_absolute_cd_is_known_from_anywhere():
    command = "cd $DIR; cd /srv; pwd; run() { cd /tmp; pwd; }"
    assert _placed(command) == [{"/srv"}, {"/tmp"}]


def _path(folder: str) -> str:
    return posixpath.normpath(posixpath.join(_HOME, folder))


def _numbered(command: str) -> str:
    """``command`` with each `pwd` in it saying which one it is."""
    numbers = count()
    return re.sub(r"\bpwd\b", lambda _: f"echo @{next(numbers)} $PWD", command)


def _placed(command: str) -> list[frozenset[str] | None]:
    """Where the reader puts each `pwd`, in the order they are written in."""
    shell = read_commands(_numbered(command), frozenset({_HOME}))
    assert not shell.unfinished
    found = {
        placed.command.words[1]: placed.folders
        for placed in shell.commands
        if placed.command.words[2:] == ["$PWD"]
    }
    return [found[number] for number in sorted(found)]

"""The folders each command of a shell command may run in, held against bash's own."""

import os
import posixpath
import re
import subprocess
import sys
from itertools import count
from pathlib import Path

import pytest

from backend.copilot.gate.shell_commands import Shell, read_commands

_HOME = "/home/user"

# Every folder each `pwd` may run in, under the home folder, which is ".". All of them do
# run, in a home folder without a `c`.
_PLACES = [
    ("cd a && pwd >&2; pwd >&2", ["a", "a ."]),
    ("cd a >/dev/null && cd 'b' && pwd >&2", ["a/b"]),
    ("cd a && cd && pwd >&2; cd ~/a && cd $HOME && pwd >&2", [".", "."]),
    ("cd -- a && cd -L b && pwd >&2", ["a/b"]),
    # A CDPATH leads no such path elsewhere, and this is no new home.
    ("CDPATH=~/b; cd ./a && pwd >&2; cd ~/a && pwd >&2", ["a", "a"]),
    ("HOME=$HOME; cd a; cd && pwd >&2", ["."]),
    # Nor is there one where a command prints or counts the name.
    ("printf %s -v HOME; printf -vx HOME; cd a && cd && pwd >&2", ["."]),
    ("printf CDPATH=%s CDPATH; cd a && pwd >&2; cd ~/b && pwd >&2", ["a", "b"]),
    ("((${#HOME} + ${#CDPATH})); cd a && pwd >&2; cd ~/b && pwd >&2", ["a", "b"]),
    ("export X={1,2} ${Y:-Z}=3; cd a && pwd >&2; cd ~/b && pwd >&2", ["a", "b"]),
    # Quoted, a `~` is a folder of that name.
    ("mkdir '~'; cd '~' && pwd >&2; cd ~/a && pwd >&2", ["~", "a"]),
    ("cd ~/a && cd ~\\\n && pwd >&2", ["."]),
    # What runs in a shell of its own keeps its `cd` to itself: a subshell, a
    # substitution, a part of a pipeline.
    ("(cd a && pwd >&2); pwd >&2", ["a", "."]),
    ("x=$(cd a && pwd >&2); pwd >&2", ["a", "."]),
    ('echo "$(cd a && pwd >&2)"; pwd >&2', ["a", "."]),
    ("x=`cd a && pwd >&2`; pwd >&2", ["a", "."]),
    ("$((cd a && pwd >&2) | cat); pwd >&2", ["a", "."]),
    ("cd a | cat; pwd >&2", ["."]),
    ("true | { cd a && cd b && pwd >&2; }; pwd >&2", ["a/b", "."]),
    ("true |\n while read x; do :; done | { cd a && pwd >&2; } && pwd >&2", ["a", "."]),
    # What fills in a heredoc's body runs with the command it feeds.
    ("cat <<E; cd a && pwd >&2\n$(pwd >&2)\nE", ["a", "."]),
    ("(cat <<E; cd a && cat <<F; cd b\n$(pwd >&2)\nE\n`pwd >&2`\nF\n)", [".", "a"]),
    # A list left in the background is a shell of its own, as a whole.
    ("cd a && pwd >&2 & pwd >&2", ["a", "."]),
    ("cd a &&\ncd b && pwd >&2 & pwd >&2", ["a/b", "."]),
    ("{ cd a && pwd >&2; } & pwd >&2", ["a", "."]),
    # A group shares the shell it is in, as does what comes before a `cd`.
    ("{ cd a; } && pwd >&2", ["a"]),
    (
        '{ cd a; } > "$(echo /dev/null)" && pwd >&2; (cd b) 3>&1 && pwd >&2',
        ["a", "a ."],
    ),
    ("time { cd a && pwd >&2\n} && pwd >&2", ["a", "a"]),
    ("time -p { cd a; } && time -p -- (cd b && pwd >&2) && pwd >&2", ["a/b", "a"]),
    ("time ! { cd a; } | cat; time -- { cd b; } && pwd >&2", ["b"]),
    ("X=1 cd a && time -- cd b && pwd >&2; builtin cd ~ && pwd >&2", ["a/b", "."]),
    # Bash refuses the assignment, and goes there all the same.
    ("X[0]=1 cd a; pwd >&2", ["a ."]),
    # A loop starts every turn where it began when no `cd` in it is its own, and a
    # full path is the same one every time.
    ("for d in 1 2; do pwd >&2; (cd a && pwd >&2); done; pwd >&2", [".", "a", "."]),
    ("for d in 1 2; do cd ~/a && pwd >&2; done; cd ~ && pwd >&2", ["a", "."]),
    ("for ((i = 0; i < 1; i++)) do cd ~/a && pwd >&2; done", ["a"]),
    ("for x in HOME; do cd ~/a && pwd >&2; done", ["a"]),
    ("while false; do cd a; done; cd ~/b && pwd >&2", ["b"]),
    # A branch's `cd` holds in that branch, and may not have run after it.
    ("if cd a; then cd b && pwd >&2; fi", ["a/b"]),
    ("case x in y) cd a ;; (x | z) cd b && pwd >&2 ;; esac", ["b"]),
    ("if false; then cd a || exit; fi; pwd >&2", ["a ."]),
    ("if cd a; then :; fi 3>&1; pwd >&2", ["a ."]),
    ("if true; then cd a || exit; else cd b || exit; fi; pwd >&2", ["a b"]),
    ("case x in x) cd a || exit ;; y) cd b || exit ;; esac; pwd >&2", ["a b ."]),
    ("case x in x) cd a ;& y) pwd >&2 ;; esac", ["a ."]),
    ("case x in x) cd a ;;& x) pwd >&2 ;; esac", ["a ."]),
    # A function without a `cd` of its own leaves the shell where it was.
    ("run() { (cd a); echo; }; cd b && run && pwd >&2", ["b"]),
    ("run() ( cd ~/a ); cd b && run && pwd >&2", ["b"]),
    # What follows a `&&` runs where all before it worked; what follows a `||`, or an
    # `else`, where the one before it failed. A `!` turns the two round.
    ("true && cd a && pwd >&2", ["a"]),
    ("cd a || exit 1; pwd >&2", ["a"]),
    ("cd c || pwd >&2", ["."]),
    ("true && cd c || pwd >&2", ["."]),
    ("{ cd c; } || pwd >&2", ["."]),
    ("if cd c; then :; else pwd >&2; fi", ["."]),
    ("if ! cd c; then pwd >&2; fi", ["."]),
    ("! cd a || pwd >&2", ["a"]),
    ("! false; cd c || pwd >&2", ["."]),
    # After either, any part of the list may have failed: a command, a `cd`, a test, a
    # sum, a redirect.
    ("cd c; pwd >&2", ["c ."]),
    ("cd a b; pwd >&2", ["a ."]),
    ("false && cd a; pwd >&2", ["a ."]),
    ("false || true && cd a; pwd >&2", ["a ."]),
    ("cd a && false && cd b; pwd >&2", ["a a/b ."]),
    ("cd a && [[ a == b ]] && { cd b || exit; }; pwd >&2", ["a a/b ."]),
    ("cd a && ((0)) && { cd b || exit; }; pwd >&2", ["a a/b ."]),
    ("cd a && < c && { cd b || exit; }; pwd >&2", ["a a/b ."]),
    ("{ false && cd a; }; pwd >&2", ["a ."]),
    ("cd c || cd b; pwd >&2", ["b c ."]),
    ("false || { cd a; cd b; }; pwd >&2", ["a a/b b ."]),
    ("if cd a && false; then :; elif pwd >&2; then :; fi", ["a ."]),
    ("cd c && true && exit; pwd >&2", ["c ."]),
    ("cd a || exit $?; pwd >&2", ["a"]),
    # So may an `exit`: with a redirect that does, or one that only prints its help.
    ("cd a && exit < c; pwd >&2", ["a ."]),
    ("cd a && exit --help; pwd >&2", ["a ."]),
    ("cd a && -p exit; pwd >&2; cd ~ && cd a && -- cd b; pwd >&2", ["a .", "a ."]),
    # A block whose redirect fails does not run.
    ("{ cd a || exit; } < c; pwd >&2", ["a ."]),
    ("{ cd a && true; } < c || pwd >&2", ["a ."]),
]


@pytest.mark.parametrize("command, places", _PLACES)
def test_a_command_is_placed_in_every_folder_it_may_run_in(command, places):
    assert _placed(command) == [
        {_path(folder) for folder in folders.split()} for folders in places
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX bash")
@pytest.mark.parametrize("command, places", _PLACES)
def test_bash_runs_it_in_one_of_them(command, places, tmp_path):
    ran_in = _bash_places(command, tmp_path.resolve())
    assert {number for number, _ in ran_in} == set(range(len(places)))
    for number, folder in ran_in:
        assert folder in places[number].split()


def _bash_places(command: str, home: Path) -> set[tuple[int, str]]:
    """Which `pwd` of the command bash runs where."""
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
    return {
        (int(number), os.path.relpath(folder, home))
        for number, folder in re.findall(r"^@(\d+) (.+)$", done.stderr, re.M)
    }


@pytest.mark.parametrize(
    "command",
    [
        # A loop goes any number of times.
        "while x; do cd ~/a; done; pwd",
        "while x; do cd ~/a || exit; done; pwd",
        "until x; do { cd a; }; done; pwd",
        "for d in 1 2; do pwd; cd a; done",
        "for d in 1 2; do cd a; pwd; done",
        # Not even a full path helps, as the `cd` to it may fail.
        "for d in 1 2; do cd ~/a; pwd; done",
        "while x; do cd a; done; cd ~/b; pwd",
        "go() { cd a; }; while x; do pwd; go; done",
        # One to a folder the command does not name.
        "cd $DIR; pwd",
        'cd "$(mktemp -d)" && pwd',
        "cd -; pwd",
        "cd a; pushd b; popd; pwd",
        "cd -- -L && pwd",
        # One to a folder that a CDPATH may have elsewhere, or a new home folder.
        "CDPATH=~/b; cd a && pwd",
        "CDPATH=~/b cd a/b && pwd",
        "CDPATH=~/b cd '~/a' && pwd",
        "HOME=~/a; cd && pwd",
        "HOME+=/a; cd ~ && pwd",
        "HOME[0]=~/a; cd && pwd",
        "CDPATH[0]=~/b; cd a && pwd",
        # Which either may be without a `=`.
        "read -r HOME; cd && pwd",
        "printf -v CDPATH %s ~/b; cd a && pwd",
        "printf -vHOME %s ~/a; cd && pwd",
        "printf -v x -v HOME ~/a; cd && pwd",
        "wait -p HOME; cd && pwd",
        # Any name may come out of a brace expansion.
        "export {HOME,X}=~/a; cd && pwd",
        "declare CD{PATH,X}=~/b; cd a && pwd",
        # So may one that a sum names.
        "((HOME = 1)); cd && pwd",
        "for ((HOME = 1; 0; )); do :; done; cd && pwd",
        "echo $((x = 1, CDPATH = 1)); cd a && pwd",
        "((!CDPATH++)); cd a && pwd",
        "((HO\\\nME = 1)); cd && pwd",
        "let 'x = 1, HOME = 1'; cd && pwd",
        "for HOME in ~/a; do :; done; cd && pwd",
        "cat <<E; for HOME in ~/a\n$(date)\nE\ndo :; done; cd && pwd",
        "select CDPATH in ~/b; do break; done; cd a && pwd",
        # One by a function called on the way, straight or through another.
        "go() { cd a; }; go; pwd",
        "go() { if x; then cd a; fi; }; run() { go; }; cd b; run && pwd",
        "run() { mid; }; mid() { { go; }; }; go() { cd a; }; run; pwd",
        # And a function's body, which runs wherever it is called.
        "run() { pwd; }; cd a; run",
        "function run { pwd; }; run",
        # Too many folders to name the script in each, or one too deep to exist.
        "cd a; cd b; cd c; cd d; cd e; pwd",
        pytest.param("cd a/b && " * 1_500 + "pwd", id="1500-cds"),
    ],
)
def test_a_folder_that_cannot_be_told_is_unknown(command):
    assert _placed(command) == [None]


@pytest.mark.parametrize(
    "builtin", ": break continue eval return set shift times trap unset".split()
)
def test_sh_keeps_what_is_set_before_some_of_its_builtins(builtin):
    assert _placed(f"HOME=~/a {builtin}; cd && pwd") == [None]


def test_an_absolute_cd_that_worked_is_known_from_anywhere():
    command = "cd $DIR; cd /srv && pwd; run() { cd /tmp && pwd; }; run; cd /etc || pwd"
    assert _placed(command) == [{"/srv"}, {"/tmp"}, None]


def _path(folder: str) -> str:
    return posixpath.normpath(posixpath.join(_HOME, folder))


def _numbered(command: str) -> str:
    """``command`` with each `pwd` in it saying which one it is."""
    numbers = count()
    return re.sub(r"\bpwd\b", lambda _: f"echo @{next(numbers)} $PWD", command)


def _placed(command: str) -> list[frozenset[str] | None]:
    """Where the reader puts each `pwd`, in the order they are written in."""
    shell = read_commands(_numbered(command), Shell(folders=frozenset({_HOME})))
    assert not shell.unfinished
    found = {
        placed.command.words[1]: placed.folders
        for placed in shell.commands
        if placed.command.words[2:] == ["$PWD"]
    }
    return [found[number] for number in sorted(found)]

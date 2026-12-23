"""The folder each command of a shell command runs in, held against bash's own."""

import os
import posixpath
import subprocess
import sys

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
    ("time { cd a; pwd >&2\n}; pwd >&2", ["a", "a"]),
    ("X=1 cd a; time cd b; pwd >&2; builtin cd ~; pwd >&2", ["a/b", ""]),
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
    # A `cd` is taken to work.
    ("cd a || exit 1; pwd >&2", ["a"]),
    ("false || true && cd a; pwd >&2", ["a"]),
]


@pytest.mark.parametrize("command, folders", _KNOWN)
def test_each_command_is_placed_in_the_folder_it_runs_in(command, folders):
    assert _placed(command) == [
        posixpath.normpath(posixpath.join(_HOME, folder)) for folder in folders
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX bash")
@pytest.mark.parametrize("command, folders", _KNOWN)
def test_bash_runs_them_there(command, folders, tmp_path):
    home = tmp_path.resolve()
    (home / "a" / "b").mkdir(parents=True)
    (home / "b").mkdir()
    done = subprocess.run(
        ["bash", "-c", f"{command}\nwait"],
        cwd=home,
        env={"PATH": os.environ["PATH"], "HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    # `time` reports on the same stream.
    ran_in = {line for line in done.stderr.splitlines() if line.startswith("/")}
    assert ran_in == {str(home / folder) for folder in folders}


@pytest.mark.parametrize(
    "command",
    [
        # A `cd` that may not have run.
        "make || cd a; pwd",
        "[ -d a ] || { mkdir a; cd a; }; pwd",
        "if [ -d a ]; then cd a; fi; pwd",
        "if x; then cd a; else cd b; fi; pwd",
        "case $1 in a) cd a ;; b) ;; esac; pwd",
        "while x; do cd ~/a; done; pwd",
        "until x; do { cd a; }; done; pwd",
        # One that did, or may have, before this branch or this turn of the loop.
        "if cd a && x; then :; else pwd; fi",
        "if cd a; then :; elif x; then pwd; fi",
        "case $1 in a) cd a ;& b) pwd ;; esac",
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
    ],
)
def test_a_folder_that_cannot_be_told_is_unknown(command):
    assert _placed(command) == [None]


def test_an_absolute_cd_is_known_from_anywhere():
    assert _placed("cd $DIR; cd /srv; pwd; run() { cd /tmp; pwd; }") == ["/srv", "/tmp"]


def _placed(command: str) -> list[str | None]:
    """Where the reader puts each `pwd`."""
    shell = read_commands(command, _HOME)
    assert not shell.unfinished
    return [placed.cwd for placed in shell.commands if placed.command.words == ["pwd"]]

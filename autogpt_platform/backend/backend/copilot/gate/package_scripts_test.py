"""Which package's scripts an ``npm`` command runs."""

import pytest

from backend.copilot.gate.package_scripts import Package, npm_package
from backend.copilot.gate.program_options import ITEMS, Unclear


@pytest.mark.parametrize(
    "words",
    [
        "run build",
        "run -s build -- --watch",
        "test",
        "install --prefer-offline --no-audit -g typescript",
        "version patch --allow-same-version --Color",
        # An option npm does not know takes no word, so this is no folder.
        "--loglevel error run build",
        # After a `--`, every word is the command's.
        "-- run build",
        "run build -- --prefix app -w one",
        "$COMMAND",
        # In a workspace, this installs, and so runs its packages' scripts.
        "init -y",
    ],
)
def test_a_command_of_npm_runs_the_scripts_of_the_package_it_is_in(words):
    assert npm_package(words.split()) == Package()


@pytest.mark.parametrize(
    "words",
    [
        *["", "-v", "--version", "--help -s", "--"],
        # Commands that only look something up, or run a program that is no script.
        *["view react version", "config set a b", "ls --all", "exec -- tsc"],
    ],
)
def test_npm_given_no_command_that_runs_a_script_runs_none(words):
    assert npm_package(words.split()) is None


def test_a_word_after_an_option_of_npm_may_be_its_value():
    """`info` is a level of its log as well as a command, so the scripts may run."""
    assert npm_package("--loglevel info run build".split()) == Package()


@pytest.mark.parametrize(
    "words, folder",
    [
        ("--prefix app run build", "app"),
        ("run build --prefix=~/app", "~/app"),
        ("-C app test", "app"),
        ("--prefix=app test", "app"),
        ("test -C=app", "app"),
        # With any number of dashes, and the last of them counts.
        ("-prefix app test", "app"),
        ("--C app test", "app"),
        ("--prefix other -C app test", "app"),
        # Its value is no command.
        ("--prefix app", "app"),
    ],
)
def test_npm_told_the_folder_of_the_package_runs_that_ones_scripts(words, folder):
    package = npm_package(words.split())
    assert package == (
        Package(folder=folder) if "test" in words or "run" in words else None
    )


@pytest.mark.parametrize(
    "words",
    [
        # A workspace is another package, or several.
        "run build -w one",
        "-ws test",
        "--workspace=one test",
        "--workspaces run build",
        # npm takes its options shortened, and those of one letter together.
        "--prefi app test",
        "-sC app test",
        "-ws=false test",
        "--prefix",
        "--prefix= test",
        f"run {ITEMS}",
    ],
)
def test_npm_told_of_another_package_in_a_way_not_read_is_unclear(words):
    with pytest.raises(Unclear):
        npm_package(words.split())

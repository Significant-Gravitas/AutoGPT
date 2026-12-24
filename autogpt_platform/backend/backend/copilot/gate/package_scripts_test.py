"""Which package's scripts an ``npm`` command runs."""

import pytest

from backend.copilot.gate.package_scripts import Package, npm_package, scripts_code
from backend.copilot.gate.program_options import ITEMS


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
        # A word that the shell or `xargs` fills in is taken for no option.
        "$COMMAND",
        "run $SCRIPT",
        f"install {ITEMS}",
        # In a workspace, this installs, and so runs its packages' scripts.
        "init -y",
    ],
)
def test_a_command_of_npm_runs_the_scripts_of_the_package_it_is_in(words):
    package = npm_package(words.split())
    assert package is not None and package.folder is None


@pytest.mark.parametrize(
    "words",
    [
        *["", "-v", "--version", "--help -s", "--"],
        # Commands that only look something up, or run a program that is no script.
        *["view react version", "config set a b", "ls --all", "exec -- tsc"],
        # Nor does one that runs in an installed package.
        *["explore jest -- ./x.sh", "edit jest"],
    ],
)
def test_npm_given_no_command_that_runs_a_script_runs_none(words):
    assert npm_package(words.split()) is None


def test_a_word_after_an_option_of_npm_may_be_its_value():
    """`info` is a level of its log as well as a command, so the scripts may run."""
    assert npm_package("--loglevel info run build".split()) == Package()
    assert npm_package("info run build".split()) is None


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
    if "test" in words or "run" in words:
        assert package is not None and package.folder == folder
    else:
        assert package is None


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
        # A shell of its choosing runs the scripts.
        "run build --script-shell=./x.sh",
        "--script-shell ./x.sh test",
        "--scr ./x.sh test",
        "test --script-s=./x.sh",
    ],
)
def test_npm_told_of_another_package_in_a_way_not_read_names_none(words):
    """The one it is in, shown, would stand for the one that runs."""
    assert npm_package(words.split()) is None


@pytest.mark.parametrize(
    "words, scripts",
    [
        ("run build", ["prebuild", "build", "postbuild"]),
        ("run-script -s build -- --watch", ["prebuild", "build", "postbuild"]),
        ("--prefix app run build", ["prebuild", "build", "postbuild"]),
        ("-- run build", ["prebuild", "build", "postbuild"]),
        ("run -- build", ["prebuild", "build", "postbuild"]),
        ("urn build", ["prebuild", "build", "postbuild"]),
        ("rum build", ["prebuild", "build", "postbuild"]),
        ("t", ["pretest", "test", "posttest"]),
        ("tst", ["pretest", "test", "posttest"]),
        ("stop", ["prestop", "stop", "poststop"]),
        ("start", ["prestart", "start", "poststart"]),
        # Without a script of that name, it stops the package and starts it.
        (
            "restart",
            ["prerestart", "restart", "postrestart", "prestop", "stop", "poststop"]
            + ["prestart", "start", "poststart"],
        ),
        (
            "ci",
            ["preinstall", "install", "postinstall", "prepublish", "preprepare"]
            + ["prepare", "postprepare"],
        ),
        (
            "it --offline",
            ["preinstall", "install", "postinstall", "prepublish"]
            + ["preprepare", "prepare", "postprepare", "pretest", "test", "posttest"],
        ),
        # An option that takes no word, or has its value with it, is no doubt.
        ("-s run --if-present -ddd build", ["prebuild", "build", "postbuild"]),
        ("run --no-color --loglevel=error build", ["prebuild", "build", "postbuild"]),
        ("-g --json t", ["pretest", "test", "posttest"]),
        ("run --no-color build", ["prebuild", "build", "postbuild"]),
        # Not told here: a command shortened, or a word that may be the value of an
        # option: `error` is a script too.
        ("tes", []),
        ("--loglevel error run build", []),
        ("run --loglevel error build", []),
        ("--loglevel test start", []),
        ("--no-color= test", ["pretest", "test", "posttest"]),
        ("run build --loglevel error", ["prebuild", "build", "postbuild"]),
        ("run", []),
        # Nor what runs before or after one of these.
        ("version patch", []),
        ("publish --access public", []),
        ("pack", []),
    ],
)
def test_the_scripts_a_command_of_npm_runs_are_told_by_their_names(words, scripts):
    package = npm_package(words.split())
    assert package is not None and list(package.scripts) == scripts


_PACKAGE = """{"name": "app", "scripts": {
  "prebuild": "rm -rf dist", "build": "tsc && node scripts/pack.js", "lint": "eslint ."
}}"""


@pytest.mark.parametrize(
    "text, names, codes",
    [
        (
            _PACKAGE,
            ("prebuild", "build", "postbuild"),
            ["rm -rf dist", "tsc && node scripts/pack.js"],
        ),
        (_PACKAGE, ("lint",), ["eslint ."]),
        (_PACKAGE, ("test",), []),
        # Without a script to start it, npm runs the package's server.
        (_PACKAGE, ("prestart", "start", "poststart"), ["node server.js"]),
        ('{"scripts": {"start": "node app.js"}}', ("start",), ["node app.js"]),
        # What npm could not read either runs nothing.
        ('{"name": "app"}', ("build",), []),
        ('{"scripts": ["build"]}', ("build",), []),
        ('{"scripts": {"build": 1}}', ("build",), []),
        ('{"scripts": 5}', ("build",), []),
        ('["scripts"]', ("build",), []),
        ("{", ("build",), []),
        ("", ("build",), []),
    ],
)
def test_the_code_of_a_packages_scripts_is_read_from_its_file(text, names, codes):
    assert scripts_code(text, names) == codes


def test_a_package_nested_too_deep_to_read_runs_nothing():
    """An error here would refuse the call."""
    assert scripts_code("[" * 100_000, ("build",)) == []


@pytest.mark.parametrize(
    "command", "install i add ci clean-install install-test it cit".split()
)
def test_a_command_of_npm_that_installs_runs_the_scripts_for_that(command):
    package = npm_package([command, "--offline"])
    assert package is not None and "postinstall" in package.scripts
    assert ("test" in package.scripts) is (command in ("install-test", "it", "cit"))

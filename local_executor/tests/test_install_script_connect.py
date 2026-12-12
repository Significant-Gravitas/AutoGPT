"""install.sh handed an AutoGPT's addresses: what the one command for a Mac
or a Linux computer runs.

    curl ... | sh -s -- --platform-url <backend> --platform-oauth-url <address>/auth

After the install, the script hands `connect` and the addresses to the
build it put in place (`autogpt-shim connect`, tests/test_connect.py),
which signs the computer in, sets AutoGPT to start at login and starts it.

Which AutoGPT is never the script's to choose. With no address it installs
and does no more, and `connect` with no address is refused. The one command
a deployment gives is the script at its root, which hands this one that
deployment's two addresses (tests/test_install_root_command.py).

The script and the build are of different ages: a deployment serves the
script, and the build is the newest release's. So the script asks the
build whether it has `connect` before anything is signed in or started,
and for one from before it prints the commands that build has.

As in tests/test_install_scripts.py, this runs the real script on a
computer of stand-ins. The build here is a shell script that writes down
what it was started with, and ends as the test says.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from autogpt_local_executor import as_root, cli, config, connect
from tests.test_install_scripts import (
    BACK_TO_AUTOGPT,
    COMPANION,
    FAILED,
    IN_THIS_TERMINAL,
    INSTALL_SH,
    PROFILE_LINE,
    PROFILE_MARK,
    ROOT,
    TO_CONNECT,
    VERSION,
    Computer,
    _archive,
    _real,
    _refused,
    _text,
    posix,
    proof,
)

# A build that has `connect`. Every start is written down, one a line, with
# \037 after each argument. Asked for the command's help it says nothing
# is done, as the real one; asked to connect, it keeps what it was given to
# read, writes down which run it was told had warned of root and the home
# folder it was started with, says a last line, and ends as
# STAND_IN_CONNECT_STATUS says.
_HAS_CONNECT = r"""#!/bin/sh
here=$(dirname "$0")
if [ -n "${STAND_IN_LOG:-}" ]; then
    echo "$here" >> "$STAND_IN_LOG.runs"
    { printf '%s\037' "$@"; printf '\n'; } >> "$STAND_IN_LOG.shim"
fi
case "$*" in
    --version)
        echo "autogpt-shim VERSION (LABEL)"
        exit 0
        ;;
    "connect --help")
        echo "usage: autogpt-shim connect [-h]"
        exit 0
        ;;
esac
for last in "$@"; do :; done
if [ "$last" = connect ]; then
    cat > "$STAND_IN_LOG.read"
    echo "${AUTOGPT_SHIM_WARNED_OF_ROOT_BY-nothing}" > "$STAND_IN_LOG.warned-by"
    echo "$HOME" > "$STAND_IN_LOG.home"
    echo "This computer is connected to AutoGPT."
    exit "${STAND_IN_CONNECT_STATUS:-0}"
fi
echo "the stand-in was started with something the script has no use for: $*" >&2
exit 64
"""

# A build from before `connect`, which answers for a command it doesn't
# have as the program's argument parser does (the release v0.12.2's among
# them): its usage, an error that names the commands it has, and status 2.
_BEFORE_CONNECT = r"""#!/bin/sh
here=$(dirname "$0")
if [ -n "${STAND_IN_LOG:-}" ]; then
    echo "$here" >> "$STAND_IN_LOG.runs"
    { printf '%s\037' "$@"; printf '\n'; } >> "$STAND_IN_LOG.shim"
fi
if [ "$*" = --version ]; then
    echo "autogpt-shim VERSION (LABEL)"
    exit 0
fi
for word in "$@"; do
    if [ "$word" = connect ]; then
        echo "usage: autogpt-shim [-h] [--version] {auth,start,status,install} ..." >&2
        echo "autogpt-shim: error: argument command: invalid choice: 'connect' (choose from 'auth', 'start', 'status', 'install')" >&2
        exit ${STAND_IN_ASKED_STATUS:-2}
    fi
done
echo "the stand-in was started with something the script has no use for: $*" >&2
exit 64
"""

BACKEND = "https://backend.example.com"
SIGN_IN_PAGES = "https://app.example.com/auth"
# The two addresses of an AutoGPT as a command hands them to the script,
# and as the script hands them on to the build.
THAT_AUTOGPT = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)
TO_THAT_AUTOGPT = [f"--platform-url={BACKEND}", f"--platform-oauth-url={SIGN_IN_PAGES}", "connect"]
# What the script says where the install is in place and the rest is not.
NOT_CONNECTED = "AutoGPT is installed on this computer, but it is not signed in and not started:"


class _Connecting(Computer):
    """A computer whose tests say `connect` for the command that connects
    it. The script connects a computer to the AutoGPT whose addresses it is
    handed, and to none without them: a test that names none hands it
    these two. The word `connect` before them changes nothing, so each
    test here is run both ways, with the word and with the addresses
    alone."""

    by_default: tuple[str, ...] = ()
    hands_it_the_word = True

    def install(self, *options: str, **settings: str | None) -> subprocess.CompletedProcess[str]:
        if options == ("connect",):
            options = ("connect", *THAT_AUTOGPT)
        if not self.hands_it_the_word and options[:1] == ("connect",):
            options = options[1:]
        return super().install(*options, **settings)


@pytest.fixture(params=[False, True], ids=["the addresses alone", "connect before them"])
def computer(tmp_path: Path, request: pytest.FixtureRequest) -> Computer:
    computer = _Connecting(tmp_path)
    computer.hands_it_the_word = request.param
    return computer


def _starts(computer: Computer) -> list[list[str]]:
    """What the build was started with, each time, after the two times the
    script runs every build to ask what it is."""
    log = Path(f"{computer.log}.shim")
    if not log.exists():
        return []
    starts = [line.split("\x1f")[:-1] for line in log.read_text(encoding="utf-8").splitlines()]
    return [start for start in starts if start != ["--version"]]


def _connects(computer: Computer, **how: object) -> Path:
    """Release a build that has `connect`, as the newest."""
    archive = _archive(computer.folder / "dist", program=_HAS_CONNECT, **how)  # type: ignore[arg-type]
    computer.released(archive)
    return archive


# ── The script hands on to the build ─────────────────────────────────────────


@posix
def test_connect_goes_on_from_the_install_to_the_build(computer: Computer) -> None:
    archive = _connects(computer)

    run = computer.install("connect")

    assert run.returncode == 0, run.stdout + run.stderr
    # Asked first whether it has the command, then handed it, with the
    # addresses the script was handed and nothing else.
    assert _starts(computer) == [["connect", "--help"], TO_THAT_AUTOGPT]
    # The install is as any other.
    assert os.readlink(computer.link) == str(
        computer.build(archive) / "autogpt-shim" / "autogpt-shim"
    )
    assert computer.working_folders() == []
    # What a person reads: a download, what was installed and where, and
    # then the build's own lines, the last of which says it is connected.
    assert run.stdout == (
        "Looking for AutoGPT in the newest AutoGPT release...\n"
        "Downloading AutoGPT for this computer (linux-x86_64)...\n"
        "\n"
        f"Installed autogpt-shim {VERSION} (one):\n"
        f"  {computer.link}\n"
        f"{computer.commands} was added to your PATH in {computer.home}/.bashrc, so that new "
        "terminals have the autogpt-shim command.\n"
        "\n"
        "This computer is connected to AutoGPT.\n"
    )
    assert run.stderr == ""
    # There is no next step to go back to AutoGPT for, and no command to
    # open a new terminal for.
    assert "go back to AutoGPT" not in run.stdout
    assert "new terminal for the next step" not in run.stdout
    assert not re.search(r"executor|daemon|token", run.stdout)


@posix
@pytest.mark.parametrize(
    ("given", "handed"),
    [
        (
            ["connect", "--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES],
            [f"--platform-url={BACKEND}", f"--platform-oauth-url={SIGN_IN_PAGES}", "connect"],
        ),
        # Either alone, as the program takes them.
        (["connect", "--platform-url", BACKEND], [f"--platform-url={BACKEND}", "connect"]),
        (
            ["connect", "--platform-oauth-url", SIGN_IN_PAGES],
            [f"--platform-oauth-url={SIGN_IN_PAGES}", "connect"],
        ),
        # In the other order, and written with an equals sign.
        (
            ["connect", f"--platform-oauth-url={SIGN_IN_PAGES}", f"--platform-url={BACKEND}"],
            [f"--platform-url={BACKEND}", f"--platform-oauth-url={SIGN_IN_PAGES}", "connect"],
        ),
        (
            ["--platform-url", BACKEND, "connect"],
            [f"--platform-url={BACKEND}", "connect"],
        ),
        # A deployment on this computer, over plain HTTP.
        (
            ["connect", "--platform-url", "http://localhost:8006"],
            ["--platform-url=http://localhost:8006", "connect"],
        ),
    ],
    ids=["both", "the backend", "the sign-in pages", "with =", "before connect", "loopback"],
)
def test_the_two_addresses_reach_the_build_as_its_own_options(
    computer: Computer, given: list[str], handed: list[str]
) -> None:
    _connects(computer)

    run = computer.install(*given)

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer) == [["connect", "--help"], handed]


# An address that is one word to the script, and would be more to a shell
# that read it again: each of these does something when it is evaluated.
_NOT_TO_BE_RUN = [
    "https://autogpt.example/$(touch${IFS}RAN)",
    "https://autogpt.example/`touch${IFS}RAN`",
    "https://autogpt.example/;touch${IFS}RAN",
    "https://autogpt.example/&&touch${IFS}RAN",
    "https://autogpt.example/|touch${IFS}RAN",
    "https://autogpt.example/'$(touch${IFS}RAN)'",
    'https://autogpt.example/"$(touch${IFS}RAN)"',
    "https://autogpt.example/$HOME/*",
    "-o/dev/null",
    "--help",
]


@posix
@pytest.mark.parametrize("address", _NOT_TO_BE_RUN)
@pytest.mark.parametrize("build", ["has connect", "before connect"])
def test_an_address_is_handed_on_as_one_argument_and_never_read_as_shell(
    computer: Computer, address: str, build: str
) -> None:
    """The addresses come from the command line of a `curl | sh`. Whether
    one is an address AutoGPT can use is for the build to say, which gets
    it as it came: nothing in it is run, here or in a command the script
    prints."""
    program = _HAS_CONNECT if build == "has connect" else _BEFORE_CONNECT
    computer.released(_archive(computer.folder / "dist", program=program))
    ran = computer.folder / "cwd"
    ran.mkdir()

    run = subprocess.run(
        ["/bin/sh", str(INSTALL_SH), "connect", "--platform-url", address],
        env={
            "PATH": computer.path,
            "HOME": str(computer.home),
            "XDG_DATA_HOME": str(computer.data),
            "SHELL": "/bin/bash",
            "STAND_IN_LOG": str(computer.log),
            "STAND_IN_RELEASES": str(computer.releases),
        },
        cwd=ran,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    if build == "has connect":
        assert run.returncode == 0, run.stdout + run.stderr
        assert _starts(computer) == [
            ["connect", "--help"],
            [f"--platform-url={address}", "connect"],
        ]
    else:
        assert run.returncode == 1, run.stdout + run.stderr
        assert _starts(computer) == [["connect", "--help"]]
        # The commands it prints, pasted into a shell, start the program
        # with that same one argument.
        typed = [line[2:] for line in run.stderr.splitlines() if line.startswith("  ")]
        assert len(typed) == 3
        for line, command in zip(typed, ("auth", "start", "install"), strict=True):
            pasted = subprocess.run(
                ["/bin/sh", "-c", f"set -- {line}; shift; printf '%s\\037' \"$@\""],
                cwd=ran,
                env={"PATH": "/usr/bin:/bin", "HOME": str(computer.home)},
                capture_output=True,
                text=True,
                check=True,
            )
            assert pasted.stdout.split("\x1f")[:-1] == [f"--platform-url={address}", command]
    assert list(ran.iterdir()) == [], "something in the address was run"
    assert not list(computer.home.glob("RAN"))


@posix
@pytest.mark.parametrize("status", [1, 78, 130])
def test_the_command_ends_as_the_build_ended(computer: Computer, status: int) -> None:
    """1 where something is left for the person to do, 78 for an address
    the build refuses: the script adds no word of its own to the build's."""
    archive = _connects(computer)

    run = computer.install(
        "connect", "--platform-url", "http://autogpt.example", STAND_IN_CONNECT_STATUS=str(status)
    )

    assert run.returncode == status
    assert run.stdout.endswith("\n\nThis computer is connected to AutoGPT.\n")
    assert run.stderr == ""
    # The install it made stands.
    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    assert computer.builds() == [computer.build(archive).name]
    assert computer.working_folders() == []


@posix
def test_the_build_is_given_nothing_to_read(computer: Computer) -> None:
    """Piped as the card pipes it, the script is what `sh` reads its
    commands from, and what `sh` has not read yet is there for whatever it
    starts. The build, started from it, is given none of it.

    Here more follows the script than a shell reads ahead, so there is
    something left for the build to be given."""
    _connects(computer)
    env = {
        "PATH": computer.path,
        "HOME": str(computer.home),
        "XDG_DATA_HOME": str(computer.data),
        "SHELL": "/bin/bash",
        "STAND_IN_LOG": str(computer.log),
        "STAND_IN_RELEASES": str(computer.releases),
    }
    piped = computer.folder / "piped"
    piped.write_bytes(INSTALL_SH.read_bytes() + b"# What follows the script.\n" * 40_000)

    with open(piped, "rb") as script:
        run = subprocess.run(
            ["/bin/sh", "-s", "--", "connect", "--platform-url", BACKEND],
            env=env,
            stdin=script,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer) == [["connect", "--help"], [f"--platform-url={BACKEND}", "connect"]]
    assert Path(f"{computer.log}.read").read_bytes() == b""
    assert run.stdout.endswith("This computer is connected to AutoGPT.\n")


@posix
def test_told_to_install_only_the_build_is_only_asked_what_it_is(computer: Computer) -> None:
    """`install-only`: the script installs, and no more. How to connect is
    for the command that was run to say. This script, run by its own
    address, would be wrong to say "again without install-only": that
    installs, and connects nothing. The command at a deployment's root
    says it (tests/test_install_root_command.py)."""
    _connects(computer)

    run = computer.install("install-only")

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer) == []
    assert computer.runs_of_a_build() == ["unpacked", "in place"]
    assert "Looking for AutoGPT in the newest AutoGPT release...\n" in run.stdout
    assert "Downloading AutoGPT for this computer (linux-x86_64)...\n" in run.stdout
    assert run.stdout.endswith(f"\n{IN_THIS_TERMINAL}  {PROFILE_LINE.split(' #')[0]}\n")
    assert TO_CONNECT not in run.stdout
    assert "go back to AutoGPT" not in run.stdout


@posix
def test_with_nothing_after_it_the_script_installs_and_connects_to_nothing(tmp_path: Path) -> None:
    """Which AutoGPT a computer is connected to is said by whoever serves
    the command or runs it, never chosen by this script. Handed no address
    it has none to connect to, the hosted AutoGPT's included: it installs,
    and the build that has `connect` is not even asked whether it does."""
    computer = Computer(tmp_path)
    _connects(computer)

    run = computer.install()

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer) == []
    assert computer.runs_of_a_build() == ["unpacked", "in place"]
    assert run.stdout.endswith(f"\n{BACK_TO_AUTOGPT}\n")
    assert "connected" not in run.stdout
    assert TO_CONNECT not in run.stdout
    assert run.stderr == ""


@posix
@pytest.mark.parametrize("program", [_HAS_CONNECT, _BEFORE_CONNECT], ids=["has", "before"])
def test_connect_with_no_address_is_refused_before_anything_is_downloaded(
    tmp_path: Path, program: str
) -> None:
    """`connect` and no address names no AutoGPT. It was the hosted one
    once, by the build's own default, which is a choice all the same. So
    neither a build that connects nor the commands of one that doesn't can
    be reached without an address."""
    computer = Computer(tmp_path)
    computer.released(_archive(computer.folder / "dist", program=program))

    run = computer.install("connect")

    _refused(
        run,
        '"connect" needs to be told which AutoGPT: --platform-url and --platform-oauth-url, '
        "each with an address. Run the command again as AutoGPT shows it.",
    )
    assert computer.curl_calls() == []
    assert not computer.base.exists()
    assert _starts(computer) == []


@posix
def test_the_two_addresses_alone_connect_this_computer_to_that_autogpt(tmp_path: Path) -> None:
    """For an AutoGPT that is not the hosted one the command is the two
    addresses after `sh -s --`, and no word."""
    computer = Computer(tmp_path)
    _connects(computer)

    run = computer.install("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer) == [
        ["connect", "--help"],
        [f"--platform-url={BACKEND}", f"--platform-oauth-url={SIGN_IN_PAGES}", "connect"],
    ]


@posix
def test_the_download_is_gone_before_the_build_waits_for_a_sign_in(computer: Computer) -> None:
    """The sign-in may wait for minutes, and the archive is tens of megabytes."""
    archive = _archive(
        computer.folder / "dist",
        program=_HAS_CONNECT.replace(
            'cat > "$STAND_IN_LOG.read"',
            'cat > "$STAND_IN_LOG.read"; ls -A "$XDG_DATA_HOME/autogpt-local-executor" > "$STAND_IN_LOG.there"',
        ),
    )
    computer.released(archive)

    run = computer.install("connect")

    assert run.returncode == 0, run.stdout + run.stderr
    assert Path(f"{computer.log}.there").read_text(encoding="utf-8") == "standalone\n"


# ── A build from before `connect` ────────────────────────────────────────────


@posix
@pytest.mark.parametrize(
    ("given", "options"),
    [
        (
            ["connect", "--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES],
            f" --platform-url={BACKEND} --platform-oauth-url={SIGN_IN_PAGES}",
        ),
        # One alone, as the program takes it: the commands carry what the
        # run was handed, and no more.
        (["connect", "--platform-url", BACKEND], f" --platform-url={BACKEND}"),
        (
            ["--platform-oauth-url", SIGN_IN_PAGES],
            f" --platform-oauth-url={SIGN_IN_PAGES}",
        ),
    ],
    ids=["both addresses", "the backend alone", "the sign-in pages alone"],
)
def test_a_build_from_before_connect_is_installed_and_given_its_own_commands(
    computer: Computer, given: list[str], options: str
) -> None:
    """A deployment serves the script and the newest release is the build:
    until a release has `connect`, the card's command meets a build without
    it. Nothing is half done: the install is whole, nothing was signed in
    or started, and the commands that build has are printed, each with the
    addresses the run was handed. There is always one: with none the
    script never gets here."""
    archive = _archive(computer.folder / "dist", program=_BEFORE_CONNECT)
    computer.released(archive)

    run = computer.install(*given)

    assert run.returncode == 1
    # The build was asked, and was never started to connect.
    assert _starts(computer) == [["connect", "--help"]]
    command = str(computer.link)
    assert run.stderr == (
        "\n"
        f"{NOT_CONNECTED} the version that was installed (autogpt-shim {VERSION} (one)) is "
        "from before this one command could do that. Until a newer version is released, "
        "these commands do it.\n"
        "Sign this computer in:\n"
        f"  {command}{options} auth\n"
        "Start AutoGPT, which stays connected for as long as this runs:\n"
        f"  {command}{options} start\n"
        "Or have it start at each login instead, with this and then the command it prints:\n"
        f"  {command}{options} install\n"
    )
    # Not the build's own usage and error, which name its parts.
    assert "invalid choice" not in run.stdout + run.stderr
    assert FAILED not in run.stderr
    # Installed, and said so.
    assert f"Installed autogpt-shim {VERSION} (one):\n  {computer.link}\n" in run.stdout
    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    assert computer.builds() == [computer.build(archive).name]
    assert computer.working_folders() == []


@posix
def test_the_commands_are_typed_by_name_where_the_name_runs_the_install(
    computer: Computer,
) -> None:
    """By its full path in a terminal that has no `autogpt-shim` yet, which
    is every terminal straight after a first install."""
    computer.released(_archive(computer.folder / "dist", program=_BEFORE_CONNECT))
    on_path = f"{computer.commands}{os.pathsep}{computer.path}"

    run = computer.install("connect", "--platform-url", BACKEND, PATH=on_path)

    assert run.returncode == 1
    assert f"\n  autogpt-shim --platform-url={BACKEND} auth\n" in run.stderr
    assert f"\n  autogpt-shim --platform-url={BACKEND} start\n" in run.stderr
    assert str(computer.link) not in run.stderr


@posix
def test_a_command_under_a_folder_with_a_space_is_typed_in_quotes(tmp_path: Path) -> None:
    computer = Computer(tmp_path)
    home = tmp_path / "home of alex"
    home.mkdir()
    computer.released(_archive(computer.folder / "dist", program=_BEFORE_CONNECT))

    run = computer.install("connect", "--platform-url", BACKEND, HOME=str(home))

    assert run.returncode == 1
    assert f"\n  '{home}/.local/bin/autogpt-shim' --platform-url={BACKEND} auth\n" in run.stderr


@posix
@pytest.mark.parametrize("status", [1, 64, 126])
def test_a_build_that_cannot_be_asked_is_not_taken_for_one_from_before_connect(
    computer: Computer, status: int
) -> None:
    """Only the status a build ends with for a command it doesn't have (2)
    is that answer. Any other is a build that didn't answer."""
    computer.released(_archive(computer.folder / "dist", program=_BEFORE_CONNECT))

    run = computer.install("connect", STAND_IN_ASKED_STATUS=str(status))

    assert run.returncode == 1
    assert run.stderr == (
        "\n"
        f"{NOT_CONNECTED} the version that was installed (autogpt-shim {VERSION} (one)) "
        f'could not be asked to ("autogpt-shim connect --help" ended with status {status}). Run '
        "the command again, and if it ends the same way, tell whoever runs your AutoGPT.\n"
    )
    assert _starts(computer) == [["connect", "--help"]]
    assert "from before" not in run.stderr


# What every command of the program but `connect` starts with.
_WARNING = "WARNING: This is experimental, untested software."


@posix
@pytest.mark.parametrize(
    ("program", "ends"),
    [(_HAS_CONNECT, 0), (_BEFORE_CONNECT, 1)],
    ids=["a build with connect", "a build from before connect"],
)
def test_the_command_that_connects_shows_no_warning_of_the_scripts_or_of_its_ask(
    computer: Computer, program: str, ends: int
) -> None:
    """A run of `connect` prints no warning banner, and that holds for the
    card's command as a whole: the script has none of its own, and what a
    build says when it is asked whether it has `connect` is never shown,
    whichever way it answers. (The program's own rule is held where its
    command line is, in tests/test_connect.py.)"""
    shebang, rest = program.split("\n", 1)
    warns = (
        f'case "$*" in *--help*) echo "{_WARNING}"; echo "{_WARNING}" >&2 ;; esac\n'
        if program is _HAS_CONNECT
        else f'case "$*" in *connect*) echo "{_WARNING}"; echo "{_WARNING}" >&2 ;; esac\n'
    )
    archive = _archive(computer.folder / "dist", program=f"{shebang}\n{warns}{rest}")
    computer.released(archive)

    run = computer.install("connect")

    assert run.returncode == ends
    assert ["connect", "--help"] in _starts(computer)
    assert "WARNING" not in run.stdout + run.stderr
    assert "experimental" not in run.stdout + run.stderr
    assert "WARNING" not in _text(INSTALL_SH) and "experimental" not in _text(INSTALL_SH)


def test_a_build_answers_the_scripts_question_as_the_script_reads_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The script asks a build for `connect --help`. This program ends 0
    for it, having done nothing else. For a command it doesn't have, as a
    build from before `connect` is asked, the same parser ends 2."""
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", "connect", "--help"])
    with pytest.raises(SystemExit) as ended:
        cli.main()
    assert ended.value.code == 0
    said = capsys.readouterr()
    assert said.out.startswith("usage: autogpt-shim connect ")
    # Nor the warning every other command starts with.
    assert "WARNING" not in said.out + said.err

    monkeypatch.setattr(sys, "argv", ["autogpt-shim", "connect-as-no-build-has-it", "--help"])
    with pytest.raises(SystemExit) as ended:
        cli.main()
    assert ended.value.code == 2
    assert "invalid choice: 'connect-as-no-build-has-it'" in capsys.readouterr().err


def test_the_program_takes_the_addresses_as_the_script_hands_them() -> None:
    """Before the command, each with an equals sign: the one form in which
    an address that starts with a hyphen is still the option's value."""
    parser = cli._build_parser()

    given = parser.parse_args(
        [f"--platform-url={BACKEND}", f"--platform-oauth-url={SIGN_IN_PAGES}", "connect"]
    )
    assert (given.command, given.platform_url, given.platform_oauth_url) == (
        "connect",
        BACKEND,
        SIGN_IN_PAGES,
    )
    assert (
        parser.parse_args(["--platform-url=-o/dev/null", "connect"]).platform_url == "-o/dev/null"
    )
    # And as a person types them after it, where the card's command has them.
    typed = parser.parse_args(["connect", "--platform-url", BACKEND])
    assert (typed.platform_url, typed.platform_oauth_url) == (BACKEND, None)


# ── What the script refuses, before it downloads anything ────────────────────


@posix
@pytest.mark.parametrize("option", ["--platform-url", "--platform-oauth-url"])
@pytest.mark.parametrize(
    "address",
    [
        "",
        " ",
        "https://autogpt.example/a b",
        "https://autogpt.example/\ttab",
        "https://autogpt.example/\nid",
        "https://autogpt.example\\@evil.example",
        "https://autogpt.example/\x1b[2J",
        "https://autogpt.example/\x7f",
    ],
    ids=[
        "empty",
        "a space",
        "with a space",
        "with a tab",
        "two lines",
        "a backslash",
        "an escape",
        "a delete",
    ],
)
def test_what_is_no_address_is_refused_by_the_name_of_its_option(
    computer: Computer, option: str, address: str
) -> None:
    """What no address holds, and what must never reach a terminal in a
    command the script prints. The program refuses each of these as well
    (test_the_script_refuses_nothing_the_program_takes)."""
    _connects(computer)

    run = computer.install("connect", option, address)

    _refused(run, f"{option} was given what is no address")
    # The address is not shown: a control character in it would be sent
    # to the terminal.
    assert address not in run.stderr or address in ("", " ")
    assert "\x1b" not in run.stderr and "\x7f" not in run.stderr
    assert computer.curl_calls() == []
    assert not computer.base.exists()
    assert not computer.link.exists()


# Where a password or a key is written in an address, and what the script
# says of each. The program takes none of these (config). A build from
# before `connect` is handed none, and the script prints what it was given
# in the commands it has for that build.
_USER = "with a user name or a password in it"
_AFTER = 'with something after a "?" or a "#" in it'
_HOLDS_A_SECRET = {
    "a user name and a password": ("https://alex:hunter2@autogpt.example", _USER),
    "a password alone": ("https://:hunter2@autogpt.example/auth", _USER),
    "a user name alone": ("https://hunter2@autogpt.example", _USER),
    "in capitals": ("HTTPS://alex:hunter2@AutoGPT.example", _USER),
    "before a port": ("https://alex:hunter2@autogpt.example:8443/auth", _USER),
    "over a web socket": ("wss://alex:hunter2@autogpt.example", _USER),
    "with no https before it": ("alex:hunter2@autogpt.example", _USER),
    "before a question mark": ("https://alex:hunter2@autogpt.example?next", _USER),
    "a key after a question mark": ("https://autogpt.example/auth?key=hunter2", _AFTER),
    "a key straight after the name": ("https://autogpt.example?hunter2", _AFTER),
    "a key after a hash": ("https://autogpt.example/auth#hunter2", _AFTER),
    "a key after both": ("https://autogpt.example/?#hunter2", _AFTER),
    "a key after a second question mark": ("https://autogpt.example/??hunter2", _AFTER),
}


@posix
@pytest.mark.parametrize("build", ["has connect", "before connect"])
@pytest.mark.parametrize("option", ["--platform-url", "--platform-oauth-url"])
@pytest.mark.parametrize(
    ("address", "why"), list(_HOLDS_A_SECRET.values()), ids=list(_HOLDS_A_SECRET)
)
def test_an_address_that_holds_a_password_or_a_key_is_refused_before_any_download(
    computer: Computer, build: str, option: str, address: str, why: str
) -> None:
    """Whatever build the newest release has. For one from before `connect`
    the script prints the commands that build has, each with the addresses
    it was given: a password in one would be printed three times, for a
    person to copy to whoever helps them."""
    program = _HAS_CONNECT if build == "has connect" else _BEFORE_CONNECT
    computer.released(_archive(computer.folder / "dist", program=program))

    run = computer.install("connect", option, address)

    _refused(run, f"{option} was given an address {why}, which AutoGPT does not take.")
    assert "Run the command again as AutoGPT shows it." in run.stderr
    # Neither the address nor anything of it is shown.
    assert "hunter2" not in run.stdout + run.stderr
    assert computer.curl_calls() == []
    assert not computer.base.exists()
    assert not computer.link.exists()
    assert _starts(computer) == []


@pytest.mark.parametrize(
    "address",
    [
        "",
        " ",
        "https://autogpt.example/a b",
        "https://autogpt.example/\ttab",
        "https://autogpt.example/\nid",
        "https://autogpt.example\\@evil.example",
        "https://autogpt.example/\x1b[2J",
        "https://autogpt.example/\x7f",
        *(address for address, _why in _HOLDS_A_SECRET.values()),
    ],
)
def test_the_script_refuses_nothing_the_program_takes(address: str) -> None:
    """The script's own look at an address is only what keeps it, and a
    password in it, out of a terminal. What is an address AutoGPT can use
    is the program's to say (config), and each one the script turns away
    the program does too."""
    for schemes in ({"https", "http"}, {"https", "wss", "http", "ws"}):
        with pytest.raises(ValueError):
            config._validate_platform_endpoint(address, schemes)


# Addresses the program takes that are one character from one the script
# refuses: an @ after the name's end, and a "?" or a "#" with nothing after.
_TAKEN_ALL_THE_SAME = [
    "https://autogpt.example/?",
    "https://autogpt.example/#",
    "https://autogpt.example/?#",
    "https://autogpt.example?",
    "https://autogpt.example#",
    "https://autogpt.example/a@b",
    "https://autogpt.example/alex:hunter2@there",
    "HTTPS://AutoGPT.example:8443/auth",
    "wss://autogpt.example",
    "http://localhost:8006",
    "http://[::1]:8006/auth",
]


@posix
@pytest.mark.parametrize("address", _TAKEN_ALL_THE_SAME)
def test_the_script_hands_on_an_address_the_program_takes_that_is_close_to_one_it_refuses(
    computer: Computer, address: str
) -> None:
    config._validate_platform_endpoint(address, {"https", "wss", "http", "ws"})
    _connects(computer)

    run = computer.install("connect", "--platform-url", address)

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer) == [["connect", "--help"], [f"--platform-url={address}", "connect"]]


@posix
@pytest.mark.parametrize(
    ("given", "why"),
    [
        (["connect", "--platform-url"], "--platform-url has no address after it"),
        (["connect", "--platform-oauth-url"], "--platform-oauth-url has no address after it"),
        (
            ["connect", "--platform-url", BACKEND, "--platform-url", BACKEND],
            "--platform-url is there twice",
        ),
        (
            ["connect", f"--platform-oauth-url={SIGN_IN_PAGES}", "--platform-oauth-url", BACKEND],
            "--platform-oauth-url is there twice",
        ),
        (
            ["install-only", "--platform-url", BACKEND],
            "--platform-url and --platform-oauth-url say which AutoGPT to connect this computer "
            'to, and "install-only" leaves the connecting out. Run the command again without '
            "one or the other.",
        ),
        (
            [f"--platform-oauth-url={SIGN_IN_PAGES}", "install-only"],
            '"install-only" leaves the connecting out',
        ),
        (
            ["install-only", "connect"],
            '"connect" and "install-only" are both there, and only one can be meant: the first '
            "connects this computer after the install, and the second does not. Run the "
            "command again with one of them.",
        ),
        (["install-only", "install-only", "--connect"], '"--connect" is not an option'),
        (["connect", "--bogus"], '"--bogus" is not an option of this installer'),
        (["connect", "start"], '"start" is not an option of this installer'),
        (["connect", "--platform-ws-url", BACKEND], '"--platform-ws-url" is not an option'),
        (["Connect"], '"Connect" is not an option of this installer'),
    ],
)
def test_a_command_it_cannot_read_is_refused_before_any_download(
    computer: Computer, given: list[str], why: str
) -> None:
    _connects(computer)

    run = computer.install(*given)

    _refused(run, why)
    # Each says what to run in its place.
    assert re.search(r"Run the command again (as AutoGPT shows it|with\w* one)", run.stderr)
    assert computer.curl_calls() == []
    assert not computer.base.exists()


# ── What it says of the install, on the way to connecting ────────────────────


_STILL_THE_VERSION_IT_HAD = (
    "If AutoGPT is already running on this computer, it goes on with the version it had "
    "until it next starts.\n"
)


@posix
def test_an_update_the_build_connects_says_nothing_of_a_version_that_goes_on(
    computer: Computer,
) -> None:
    """The build starts an AutoGPT that is running again, as the version
    that was just installed (tests/test_connect.py): what the script said
    of it before the build was handed anything would be untrue by its end."""
    first = _archive(computer.folder / "first", "first", program=_HAS_CONNECT)
    computer.installed(first)
    second = _archive(computer.folder / "second", "second", program=_HAS_CONNECT)

    run = computer.install("connect", AUTOGPT_SHIM_INSTALL_ARCHIVE=str(second))

    assert run.returncode == 0, run.stdout + run.stderr
    assert _starts(computer)[-1] == TO_THAT_AUTOGPT
    assert "goes on with the version it had" not in run.stdout + run.stderr
    assert "restart it to use this install" not in run.stdout


@posix
@pytest.mark.parametrize("status", [2, 1], ids=["from before connect", "cannot be asked"])
def test_an_update_no_build_connects_says_that_what_runs_goes_on_with_the_version_it_had(
    computer: Computer, status: int
) -> None:
    """Nothing started it again, so it is said, last, with the rest of
    what was not done."""
    first = _archive(computer.folder / "first", "first", program=_BEFORE_CONNECT)
    computer.installed(first)
    second = _archive(computer.folder / "second", "second", program=_BEFORE_CONNECT)

    run = computer.install(
        "connect", AUTOGPT_SHIM_INSTALL_ARCHIVE=str(second), STAND_IN_ASKED_STATUS=str(status)
    )

    assert run.returncode == 1
    assert run.stderr.startswith(f"\n{NOT_CONNECTED} ")
    assert run.stderr.endswith(_STILL_THE_VERSION_IT_HAD)
    assert _STILL_THE_VERSION_IT_HAD not in run.stdout
    assert "restart it to use this install" not in run.stdout + run.stderr


@posix
def test_an_update_whose_connect_is_refused_before_anything_starts_says_what_runs_goes_on(
    computer: Computer,
) -> None:
    """The build ends 78 for a setting it can't go by (an address it
    refuses, say), and has by then signed nothing in and started nothing:
    an AutoGPT that was running runs on, as the version it had. The
    script's lines said a newer version was installed, and no more."""
    first = _archive(computer.folder / "first", "first", program=_HAS_CONNECT)
    computer.installed(first)
    second = _archive(computer.folder / "second", "second", program=_HAS_CONNECT)

    run = computer.install(
        "connect", AUTOGPT_SHIM_INSTALL_ARCHIVE=str(second), STAND_IN_CONNECT_STATUS="78"
    )

    assert run.returncode == 78
    assert _starts(computer)[-1] == TO_THAT_AUTOGPT
    assert run.stderr == _STILL_THE_VERSION_IT_HAD
    assert _STILL_THE_VERSION_IT_HAD not in run.stdout


@posix
@pytest.mark.parametrize(
    ("update", "status"), [(True, 1), (True, 130), (False, 78)], ids=["1", "130", "first, 78"]
)
def test_any_other_end_of_connect_says_nothing_of_a_version_that_goes_on(
    computer: Computer, update: bool, status: int
) -> None:
    """With 1 the build may have started AutoGPT again, as the version
    that was installed, before it ended: the script can't know, and the
    build's own lines say how the computer is left. And a first install
    has no version that runs on."""
    if update:
        computer.installed(_archive(computer.folder / "first", "first", program=_HAS_CONNECT))
    second = _archive(computer.folder / "second", "second", program=_HAS_CONNECT)

    run = computer.install(
        "connect", AUTOGPT_SHIM_INSTALL_ARCHIVE=str(second), STAND_IN_CONNECT_STATUS=str(status)
    )

    assert run.returncode == status
    assert "goes on with the version it had" not in run.stdout + run.stderr


def test_the_status_the_script_reads_that_from_is_the_programs_for_a_setting() -> None:
    """What the script goes by when it says, after 78, that an AutoGPT
    that was running runs on: 78 is the program's status for a setting it
    can't go by. That a run which ends with it has signed nothing in and
    started nothing is held by what such a run does, for each such
    setting (tests/test_connect.py,
    test_a_run_that_ends_78_has_reached_nothing_of_the_computer)."""
    assert connect.SETTING == 78
    assert '    if [ "$status" = 78 ]; then\n' in _text(INSTALL_SH)


@posix
def test_a_first_install_no_build_connects_says_nothing_of_a_version_that_goes_on(
    computer: Computer,
) -> None:
    computer.released(_archive(computer.folder / "dist", program=_BEFORE_CONNECT))

    run = computer.install("connect")

    assert run.returncode == 1
    assert "goes on with the version it had" not in run.stdout + run.stderr


@posix
def test_a_second_run_installs_nothing_and_hands_on_all_the_same(computer: Computer) -> None:
    """On a computer that is connected, the build is what says that
    nothing was changed (tests/test_connect.py)."""
    _connects(computer)
    assert computer.install("connect").returncode == 0
    profile = (computer.home / ".bashrc").read_bytes()

    run = computer.install("connect")

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout == (
        "Looking for AutoGPT in the newest AutoGPT release...\n"
        "\n"
        f"autogpt-shim {VERSION} (one) is already installed:\n"
        f"  {computer.link}\n"
        "\n"
        "This computer is connected to AutoGPT.\n"
    )
    assert (computer.home / ".bashrc").read_bytes() == profile
    assert _starts(computer)[-2:] == [["connect", "--help"], TO_THAT_AUTOGPT]


@posix
def test_the_profile_gets_the_line_as_it_does_without_connect(computer: Computer) -> None:
    _connects(computer)

    run = computer.install("connect")

    assert run.returncode == 0, run.stdout + run.stderr
    assert (computer.home / ".bashrc").read_text(encoding="utf-8") == f"{PROFILE_LINE}\n"
    # The line to run in this terminal is for a next step, and there is none.
    assert IN_THIS_TERMINAL not in run.stdout


@posix
def test_for_a_shell_it_does_not_know_it_prints_the_line_for_later(computer: Computer) -> None:
    _connects(computer)

    run = computer.install("connect", SHELL="/usr/bin/tcsh")

    assert run.returncode == 0, run.stdout + run.stderr
    assert (
        f"To use the autogpt-shim command in a terminal later, add {computer.commands} to your "
        "PATH in the profile of your shell (/usr/bin/tcsh), which this installer does not know. "
        'In sh, bash and zsh the line is:\n  export PATH="$HOME/.local/bin:$PATH"\n'
    ) in run.stdout
    assert run.stdout.endswith("\n\nThis computer is connected to AutoGPT.\n")


@posix
def test_a_profile_it_cannot_change_is_named_with_the_line_for_later(computer: Computer) -> None:
    if os.geteuid() == 0:
        pytest.skip("root can write to any file")
    _connects(computer)
    profile = computer.home / ".bashrc"
    profile.write_text("# theirs\n", encoding="utf-8")
    profile.chmod(0o400)

    run = computer.install("connect")

    assert run.returncode == 0, run.stdout + run.stderr
    assert (
        "To use the autogpt-shim command in a terminal later, add this line to "
        f'{profile}, which could not be changed:\n  export PATH="$HOME/.local/bin:$PATH"\n'
    ) in run.stdout
    assert profile.read_text(encoding="utf-8") == "# theirs\n"


@posix
def test_another_command_first_on_path_is_named(computer: Computer) -> None:
    _connects(computer)
    theirs = computer.stand_in("autogpt-shim", "echo theirs", folder=computer.folder / "theirs")
    path = f"{theirs.parent}{os.pathsep}{computer.path}"

    run = computer.install("connect", PATH=path)

    assert run.returncode == 0, run.stdout + run.stderr
    assert (
        f"Another autogpt-shim comes first on your PATH: {theirs}. Remove that one, or the "
        "autogpt-shim command will run it and not this install.\n"
    ) in run.stdout
    # The script starts its own install, by its path, and not that one.
    assert _starts(computer) == [["connect", "--help"], TO_THAT_AUTOGPT]


@posix
def test_a_failed_install_is_not_followed_by_a_connect(computer: Computer) -> None:
    """Nothing to hand on to: the newest release has no download."""
    run = computer.install("connect")

    _refused(run, "the newest AutoGPT release has no download for this installer yet")
    assert _starts(computer) == []


# ── Run as root ──────────────────────────────────────────────────────────────

# What the script says first to root, on the stream its failures go to, with
# a line of its own after it: to somebody logged in as root, and to somebody
# who put `sudo` in front.
WARNED = f"{connect.SAYS_AS_ROOT}\n\n"
WARNED_WITH_SUDO = f"{connect.SAYS_AS_ROOT} {connect.SAYS_WITHOUT_SUDO}\n\n"

# A build that says what the program says of root, as the process the
# script started: the script's stand-in for a build hands over to a Python
# that asks the program itself, with root stood in for there too.
_SAYS_WHAT_THE_PROGRAM_SAYS_OF_ROOT = r"""#!/bin/sh
case "$*" in
    --version)
        echo "autogpt-shim VERSION (LABEL)"
        exit 0
        ;;
    "connect --help")
        exit 0
        ;;
esac
exec "$STAND_IN_PYTHON" -c '
import os, sys
from autogpt_local_executor import as_root, connect
as_root.effective_user = lambda: 0
warning = connect.root_warning(os.environ)
if warning is not None:
    print(f"{warning}\n", file=sys.stderr)
print("This computer is connected to AutoGPT.")
'
"""


# Who a folder belongs to, as a test says it: the script asks `find` to name
# the folder where it is another account's than root's. Every folder at or
# under $STAND_IN_ANOTHERS is, and no other. Anything else asked of `find`
# is the computer's own to answer.
_WHOSE_A_FOLDER_IS = r"""if [ "$1" = -L ] && [ "$3" = -prune ] && [ "$*" = "-L $2 -prune ! -user 0" ]; then
    case "$2/" in
        "${STAND_IN_ANOTHERS:-/nowhere}"/*) printf '%s\n' "$2" ;;
    esac
    exit 0
fi
exec REAL_FIND "$@"
"""
# Root's own home folder, as the account database has it, which the script
# asks `getent` for.
_ROOTS_OWN_HOME = r"""if [ "$*" = "passwd 0" ] && [ -n "${STAND_IN_ROOTS_HOME:-}" ]; then
    echo "root:x:0:0:root:$STAND_IN_ROOTS_HOME:/bin/sh"
    exit 0
fi
exit 2
"""


def run_by_root(computer: Computer) -> None:
    """Stand in for root on this computer: the script asks `id` who runs
    it. No test is root's, and none needs to be.

    Every folder is root's own until a test says whose it is
    (STAND_IN_ANOTHERS), and root's own home is where the test says
    (STAND_IN_ROOTS_HOME): nothing here asks about the real one."""
    computer.stand_in("id", "echo 0")
    computer.stand_in("find", _WHOSE_A_FOLDER_IS.replace("REAL_FIND", _real("find")))
    computer.stand_in("getent", _ROOTS_OWN_HOME)


def the_programs_own_python() -> dict[str, str]:
    """What a build of _SAYS_WHAT_THE_PROGRAM_SAYS_OF_ROOT is run with:
    this Python and this package, and where that Python finds its own
    libraries, on a runner that has to say (the script's own environment
    here holds nothing of the tests')."""
    its_libraries = {
        name: os.environ[name]
        for name in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
        if name in os.environ
    }
    return {"STAND_IN_PYTHON": sys.executable, "PYTHONPATH": str(ROOT), **its_libraries}


def test_the_script_and_the_program_warn_root_in_the_same_words() -> None:
    """Whichever of the two says it, a person reads one sentence. And the
    script leaves its process ID where the program looks for it."""
    script = _text(INSTALL_SH)

    assert f"    warning='{connect.SAYS_AS_ROOT}'\n" in script
    assert f'warning="$warning {connect.SAYS_WITHOUT_SUDO}"' in script
    assert f"    export {connect.WARNED_OF_ROOT_BY}=$$\n" in script
    # No setting of the program's: nothing a config file or a service gets.
    assert connect.WARNED_OF_ROOT_BY.startswith(config.ShimConfig.model_config["env_prefix"])
    setting = connect.WARNED_OF_ROOT_BY.removeprefix(config.ShimConfig.model_config["env_prefix"])
    assert setting.lower() not in config.ShimConfig.model_fields


@posix
def test_run_as_root_the_script_warns_before_it_downloads_anything(computer: Computer) -> None:
    """So that there is still time for Ctrl+C. The warning is all the
    script has said on that stream when its first download begins, and it
    is not said a second time."""
    _connects(computer)
    run_by_root(computer)
    # A curl that keeps what the script had said when it was first asked
    # for anything, and then hands out the release's files.
    releases = proof.stand_in_curl(computer.folder / "releases-curl")
    computer.stand_in(
        "curl",
        '[ -e "$SAID.at-the-first-download" ] || cp "$SAID" "$SAID.at-the-first-download"\n'
        'exec "$RELEASES_CURL" "$@"',
    )
    said = computer.folder / "said"
    typed = computer.stand_in(
        "typed", 'exec /bin/sh "$INSTALLER" "$@" 2>"$SAID"', folder=computer.folder
    )

    run = computer.install(
        "connect",
        SCRIPT=str(typed),
        INSTALLER=str(INSTALL_SH),
        SAID=str(said),
        RELEASES_CURL=str(releases),
        SUDO_UID="1000",
    )

    assert run.returncode == 0, run.stdout + said.read_text(encoding="utf-8")
    assert len(computer.curl_calls()) == 2
    at_the_first_download = Path(f"{said}.at-the-first-download").read_text(encoding="utf-8")
    assert at_the_first_download == WARNED_WITH_SUDO
    assert said.read_text(encoding="utf-8") == WARNED_WITH_SUDO


@posix
@pytest.mark.parametrize(
    ("sudo_says", "has_an_account_of_their_own"),
    [
        ("1000", True),
        ("501", True),
        # Logged in as root, with no sudo anywhere.
        (None, False),
        # Root ran sudo: there is no other account to run it from.
        ("0", False),
        ("00", False),
        # Nothing sudo writes.
        ("", False),
        ("-1", False),
        ("1000 ", False),
        ("tester", False),
        ("１０００", False),
    ],
)
def test_the_script_tells_only_a_run_through_sudo_to_run_it_again_without(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sudo_says: str | None,
    has_an_account_of_their_own: bool,
) -> None:
    """As the program tells them apart (tests/test_connect.py): by the
    account sudo says it was run from. The two never differ."""
    computer = Computer(tmp_path)
    run_by_root(computer)

    # Refused, so that nothing is downloaded: the warning comes all the same.
    run = computer.install("--no-such-option", SUDO_UID=sudo_says)

    warned = WARNED_WITH_SUDO if has_an_account_of_their_own else WARNED
    assert run.returncode == 1
    assert run.stderr.startswith(f"{warned}\n{FAILED} ")
    assert run.stderr.count(connect.SAYS_AS_ROOT) == 1
    monkeypatch.setattr(as_root, "effective_user", lambda: 0)
    assert f"{connect.root_warning({} if sudo_says is None else {'SUDO_UID': sudo_says})}\n\n" == (
        warned
    )


@posix
@pytest.mark.parametrize(
    ("options", "program", "settings", "ends"),
    [
        (("connect",), _HAS_CONNECT, {}, 0),
        (("connect",), _HAS_CONNECT, {"STAND_IN_CONNECT_STATUS": "78"}, 78),
        (("connect",), _BEFORE_CONNECT, {}, 1),
        (("install-only",), _HAS_CONNECT, {}, 0),
        ((), _HAS_CONNECT, {}, 0),
        (("--no-such-option",), _HAS_CONNECT, {}, 1),
    ],
    ids=[
        "connects",
        "a setting the build refuses",
        "a build from before connect",
        "install-only",
        "nothing after it",
        "an option it does not take",
    ],
)
def test_for_root_the_script_does_what_it_does_for_anybody(
    tmp_path: Path, options: tuple[str, ...], program: str, settings: dict[str, str], ends: int
) -> None:
    """A warning, and nobody is turned away: the same steps, the same
    status and the same other lines, however the run ends."""

    def run_by(who: str) -> tuple[int, str, str, list[list[str]], str]:
        folder = tmp_path / who
        folder.mkdir()
        computer = _Connecting(folder) if options[:1] == ("connect",) else Computer(folder)
        computer.released(_archive(folder / "dist", program=program))
        if who == "root":
            run_by_root(computer)
        run = computer.install(*options, **settings)
        return (
            run.returncode,
            run.stdout.replace(str(folder), "<folder>"),
            run.stderr.replace(str(folder), "<folder>"),
            _starts(computer),
            computer.says() if computer.link.exists() else "nothing is installed",
        )

    status, out, err, starts, installed = run_by("anybody")
    assert status == ends, out + err
    assert connect.SAYS_AS_ROOT not in out + err

    assert run_by("root") == (status, out, WARNED + err, starts, installed)


@posix
@pytest.mark.parametrize("shell", ["/bin/sh", "bash --posix"])
def test_the_build_is_told_which_run_warned_and_only_where_one_did(
    tmp_path: Path, shell: str
) -> None:
    """The script leaves its own process ID for the build it starts, which
    takes the word of the process that started it and of no other
    (tests/test_connect.py). A run that did not warn leaves nothing."""
    if shell != "/bin/sh" and not shutil.which("bash"):
        pytest.skip("this computer has no bash")
    told = {}
    for who in ("anybody", "root"):
        (tmp_path / who).mkdir()
        computer = _Connecting(tmp_path / who)
        _connects(computer)
        if who == "root":
            run_by_root(computer)
        run = computer.install("connect", RUN_WITH=shell)
        assert run.returncode == 0, run.stdout + run.stderr
        was_told = Path(f"{computer.log}.warned-by").read_text(encoding="utf-8").strip()
        told[who] = (was_told, str(computer.process))

    assert told["anybody"][0] == "nothing"
    assert told["root"][0] == told["root"][1]


@posix
def test_the_script_and_the_build_it_starts_warn_root_once_between_them(
    computer: Computer,
) -> None:
    """The script warns before it downloads, and the build would warn
    before it signs in. A run of the command shows the warning once."""
    computer.released(
        _archive(computer.folder / "dist", program=_SAYS_WHAT_THE_PROGRAM_SAYS_OF_ROOT)
    )
    run_by_root(computer)

    run = computer.install("connect", SUDO_UID="1000", **the_programs_own_python())

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stderr == WARNED_WITH_SUDO
    assert run.stdout.endswith("\n\nThis computer is connected to AutoGPT.\n")


@posix
def test_a_build_that_is_root_under_a_script_that_was_not_warns_itself(
    computer: Computer,
) -> None:
    """Nothing but the script that started it keeps a build quiet: not a
    script that had no reason to warn, and not a value of that variable
    from another run, which another process left."""
    computer.released(
        _archive(computer.folder / "dist", program=_SAYS_WHAT_THE_PROGRAM_SAYS_OF_ROOT)
    )

    run = computer.install(
        "connect",
        SUDO_UID="1000",
        **{connect.WARNED_OF_ROOT_BY: str(os.getpid())},
        **the_programs_own_python(),
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stderr == WARNED_WITH_SUDO
    assert run.stdout.endswith("\n\nThis computer is connected to AutoGPT.\n")


# ── Root's own home ──────────────────────────────────────────────────────────


def handed_anothers_home(computer: Computer) -> tuple[Path, dict[str, str | None]]:
    """Root on this computer, handed the home folder of whoever ran sudo,
    as a Mac's sudo hands it: the computer's home folder is that
    account's, and root's own is another, which this returns with what
    the run is given to say so."""
    run_by_root(computer)
    own = computer.folder / "roots-own-home"
    own.mkdir()
    return own, {
        "STAND_IN_ANOTHERS": str(computer.home),
        "STAND_IN_ROOTS_HOME": str(own),
        "SUDO_UID": "1000",
        # No folder of the run's own for the install: where it goes
        # follows from the home folder.
        "XDG_DATA_HOME": None,
    }


def _everything_in(folder: Path) -> dict[str, bytes | None]:
    """Every file and folder under `folder`, with what each file holds."""
    return {
        found.relative_to(folder).as_posix(): found.read_bytes() if found.is_file() else None
        for found in sorted(folder.rglob("*"))
    }


@posix
def test_root_handed_anothers_home_sets_up_in_its_own_and_writes_nothing_of_theirs(
    computer: Computer,
) -> None:
    """A run as root never writes into a home folder that belongs to
    another account. Handed one, it installs under root's own home, adds
    the PATH line to root's profile and starts the build with that home.
    And the person's own run afterwards, without sudo, finds their home
    as they left it and installs there as if the first had not happened."""
    archive = _connects(computer)
    (computer.home / ".bashrc").write_text("# theirs\n", encoding="utf-8")
    theirs = _everything_in(computer.home)
    own, as_sudo_hands_it = handed_anothers_home(computer)

    run = computer.install("connect", **as_sudo_hands_it)

    assert run.returncode == 0, run.stdout + run.stderr
    # Said as to any root, and no more: where it was set up is in the lines
    # that name the install.
    assert run.stderr == WARNED_WITH_SUDO
    link = own / ".local" / "bin" / "autogpt-shim"
    build = own / ".local" / "share" / COMPANION / "standalone" / computer.build(archive).name
    assert os.readlink(link) == str(build / "autogpt-shim" / "autogpt-shim")
    assert f"Installed autogpt-shim {VERSION} (one):\n  {link}\n" in run.stdout
    assert (own / ".bashrc").read_text(encoding="utf-8") == f"{PROFILE_LINE}\n"
    assert f"{own}/.local/bin was added to your PATH in {own}/.bashrc" in run.stdout
    assert _starts(computer) == [["connect", "--help"], TO_THAT_AUTOGPT]
    assert Path(f"{computer.log}.home").read_text(encoding="utf-8") == f"{own}\n"
    # Nothing of theirs was made, changed or removed.
    assert _everything_in(computer.home) == theirs
    assert str(computer.home) not in run.stdout

    # Their own run, afterwards.
    computer.stand_in("id", "echo 1000")
    again = computer.install("connect", XDG_DATA_HOME=None)

    assert again.returncode == 0, again.stdout + again.stderr
    assert again.stderr == ""
    assert f"Installed autogpt-shim {VERSION} (one):\n  {computer.link}\n" in again.stdout
    assert computer.says() == f"autogpt-shim {VERSION} (one)"
    assert Path(f"{computer.log}.home").read_text(encoding="utf-8") == f"{computer.home}\n"
    assert (computer.home / ".bashrc").read_text(encoding="utf-8") == (
        f"# theirs\n{PROFILE_LINE}\n"
    )


@posix
@pytest.mark.parametrize(
    ("names", "shell", "profile"),
    [
        ("XDG_DATA_HOME", "/bin/bash", ".bashrc"),
        ("XDG_CONFIG_HOME", "/usr/bin/fish", ".config/fish/config.fish"),
        ("ZDOTDIR", "/bin/zsh", ".zshrc"),
    ],
)
@pytest.mark.parametrize("there", [True, False], ids=["a folder that is there", "not there yet"])
@pytest.mark.parametrize("home_is", ["theirs", "roots own"])
def test_root_goes_by_no_folder_of_anothers_that_their_environment_names(
    computer: Computer, names: str, shell: str, profile: str, there: bool, home_is: str
) -> None:
    """Besides the home folder, an environment names the folder the
    install goes to, the one fish reads its profile from and the one zsh
    does. Each that is another account's is left to its default under the
    home folder, whether it is there yet or is still to be made, and
    whether or not the home folder was that account's too: sudo can hand
    over either without the other."""
    _connects(computer)
    own, as_sudo_hands_it = handed_anothers_home(computer)
    named = computer.home / "named" / "by" / "them"
    if there:
        named.mkdir(parents=True)
    theirs = _everything_in(computer.home)
    if home_is == "roots own":
        # As Debian's sudo hands it: root's own home, and the rest kept.
        as_sudo_hands_it["HOME"] = str(own)

    run = computer.install("connect", **{**as_sudo_hands_it, names: str(named), "SHELL": shell})

    assert run.returncode == 0, run.stdout + run.stderr
    assert (own / ".local" / "bin" / "autogpt-shim").is_symlink()
    assert (own / ".local" / "share" / COMPANION / "standalone").is_dir()
    assert PROFILE_MARK in (own / profile).read_text(encoding="utf-8")
    assert _everything_in(computer.home) == theirs
    assert str(computer.home) not in run.stdout + run.stderr


@posix
def test_a_folder_root_owns_is_gone_by_wherever_it_is(computer: Computer) -> None:
    """A root login's own home, or a folder root was given on purpose
    (`HOME`, and a folder for the install): each is root's, and is used as
    it is, whatever the account database says root's home is."""
    archive = _connects(computer)
    run_by_root(computer)
    own = computer.folder / "roots-own-home"
    own.mkdir()

    run = computer.install("connect", STAND_IN_ROOTS_HOME=str(own))

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stderr == WARNED
    assert os.readlink(computer.link) == str(
        computer.build(archive) / "autogpt-shim" / "autogpt-shim"
    )
    assert Path(f"{computer.log}.home").read_text(encoding="utf-8") == f"{computer.home}\n"
    assert list(own.iterdir()) == []


@posix
def test_an_account_that_is_not_root_is_left_the_folders_it_was_handed(
    computer: Computer,
) -> None:
    """Only root's run is another matter: an ordinary account can't write
    into a folder that is not its own to begin with, and is told so by
    the system where it tries."""
    archive = _connects(computer)
    own, as_sudo_hands_it = handed_anothers_home(computer)
    computer.stand_in("id", "echo 1000")

    run = computer.install("connect", **as_sudo_hands_it)

    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stderr == ""
    assert os.readlink(computer.link).startswith(str(computer.home))
    assert computer.builds(computer.home / ".local" / "share") == [computer.build(archive).name]
    assert list(own.iterdir()) == []


@posix
def test_where_there_is_no_getent_roots_home_is_what_the_account_database_says(
    computer: Computer,
) -> None:
    """A Mac has no getent, and root's home there is /var/root. The
    script then reads `~root`, as a shell does, which is the account
    database's word too.

    Nothing is installed to find that out: the run ends where it asks
    which system this is, and what it had made of HOME by then is kept."""
    import pwd

    _connects(computer)
    _own, as_sudo_hands_it = handed_anothers_home(computer)
    computer.stand_in("getent", "exit 127")
    computer.stand_in(
        "uname",
        'echo "$HOME" > "$STAND_IN_LOG.home-it-goes-by"\n'
        'case "$1" in -s) echo Plan9 ;; -m) echo x86_64 ;; esac',
    )

    run = computer.install("connect", **{**as_sudo_hands_it, "STAND_IN_ROOTS_HOME": None})

    _refused(run, "this installer has no build for Plan9 on x86_64")
    goes_by = Path(f"{computer.log}.home-it-goes-by").read_text(encoding="utf-8")
    assert goes_by == f"{pwd.getpwuid(0).pw_dir}\n"
    assert list(computer.home.iterdir()) == []


def test_the_script_goes_by_roots_own_before_it_reads_any_folder_it_was_handed() -> None:
    """Every folder the script takes from its environment is one it asks
    about first, and all of them before anything is read from one. The
    build asks about its own (autogpt_local_executor/as_root.py), which
    are these but zsh's, and more."""
    script = _text(INSTALL_SH)
    code = "\n".join(line for line in script.splitlines() if not line.lstrip().startswith("#"))

    handed = set(re.findall(r"\b(XDG_[A-Z]+_(?:HOME|DIR)|ZDOTDIR)\b", code))
    assert handed == {"XDG_DATA_HOME", "XDG_CONFIG_HOME", "ZDOTDIR"}
    for name in handed:
        assert (
            f'    if belongs_to_another "${{{name}:-}}"; then\n        unset {name}\n    fi\n'
        ) in script, name
    assert handed - {"ZDOTDIR"} <= set(as_root.FOLDERS)
    assert '    if belongs_to_another "${HOME:-}"; then\n' in script
    main = script[script.index("\nmain() {\n") :]
    assert main.index("    warn_of_root\n") < main.index("    go_by_roots_own_home\n")
    assert main.index("    go_by_roots_own_home\n") < main.index('    read_options "$@"\n')


# ── The docs give the command, and the lines it ends with ────────────────────

_README = ROOT / "README.md"
_SECTION = "### One command that also connects the computer"
# The one command, which connects the computer to the AutoGPT that serves
# it, and what follows it to give the two addresses by hand.
_UNIX_CONNECT = "curl -fsSL <your AutoGPT address>/install.sh | sh"
_FOR_ANOTHER = (
    f"{_UNIX_CONNECT} -s -- --platform-url <its backend> "
    "--platform-oauth-url <your AutoGPT address>/auth"
)


def _the_readmes_section() -> str:
    readme = _README.read_text(encoding="utf-8")
    return readme[readme.index(_SECTION) : readme.index("### The Windows app")]


def test_the_readme_gives_the_command_that_connects_and_what_it_says() -> None:
    section = _the_readmes_section()

    # For the AutoGPT that serves it, and with the two addresses given by
    # hand, with no word and no quotes.
    assert f"```bash\n{_UNIX_CONNECT}\n```" in section
    assert f"```bash\n{_FOR_ANOTHER}\n```" in section
    assert "sh -s -- connect" not in section
    # Who says which AutoGPT, and what each of the two parts does with none.
    told = " ".join(section.split())
    assert "is never chosen by a script" in told
    assert "connects the computer to the AutoGPT that served it" in told
    assert "to none without them" in told
    assert "to the hosted AutoGPT unless" not in told
    # The card's command has nothing after `sh`: the two options are what
    # the deployment's answer hands on, not what the card shows.
    readme = " ".join(_README.read_text(encoding="utf-8").split())
    assert "as the setup card's one command has them" not in readme
    assert "the command itself has nothing after `sh`" in readme
    assert "the platform's setup card passes" not in readme
    # The two lines it ends with, as the program says them, and the one for
    # a computer that somebody connected by hand under another sign-in.
    for said in (
        connect.SAYS_CONNECTED,
        connect.SAYS_ALREADY_CONNECTED,
        connect.SAYS_UNDER_ANOTHER_SIGN_IN,
    ):
        assert f"```text\n{said}\n```" in section, said
    # What it says first to somebody who put `sudo` in front, and that it
    # then goes on.
    assert f"```text\n{connect.SAYS_AS_ROOT} {connect.SAYS_WITHOUT_SUDO}\n```" in section
    assert "it refuses nothing, leaves no step out and ends with the same status" in told
    # And where a run as root sets itself up, with what sudo hands it.
    assert "writes into no home folder that belongs to another account" in told
    assert "use root's own home in its place" in told
    for folder in (*as_root.FOLDERS, "ZDOTDIR"):
        assert f"`{folder}`" in section, folder
    assert "goes as if the first had not been run" in told
    assert "chown" not in section
    # The statuses it ends with.
    assert (connect.CONNECTED, connect.NOT_CONNECTED, connect.SETTING) == (0, 1, 78)
    assert "It ends with status 0 when" in section and "1 when something is left" in section
    assert "and 78 for a setting it can't go by" in section
    # And where it is sent to from the other documents.
    assert "one-command-that-also-connects-the-computer" in (
        ROOT / "docs" / "CROSS_PLATFORM.md"
    ).read_text(encoding="utf-8")
    security = " ".join((ROOT / "docs" / "SECURITY.md").read_text(encoding="utf-8").split())
    assert "warn once when they are run as root" in security
    assert "(../README.md#one-command-that-also-connects-the-computer)" in security


@posix
def test_the_docs_quote_what_a_build_from_before_connect_is_told(computer: Computer) -> None:
    """The README has all of it and the release runbook its first line, for
    the newest release there is, which is from before `connect`."""
    archive = _archive(
        computer.folder / "dist",
        "autogpt-platform-beta-v0.12.2",
        version="0.0.1.dev0",
        program=_BEFORE_CONNECT,
    )
    computer.released(archive)

    # As the command at the hosted AutoGPT's root hands the installer that
    # AutoGPT's two addresses.
    run = computer.install(
        "connect",
        "--platform-url",
        config.HOSTED_PLATFORM_URL,
        "--platform-oauth-url",
        config.HOSTED_PLATFORM_OAUTH_URL,
        PATH=f"{computer.commands}{os.pathsep}{computer.path}",
    )

    assert run.returncode == 1
    told = run.stderr.strip("\n")
    assert f"```text\n{told}\n```" in _the_readmes_section()
    runbook = (ROOT / "docs" / "RELEASE_RUNBOOK.md").read_text(encoding="utf-8")
    assert f"```text\n{told.splitlines()[0]}\n```" in runbook


def test_the_script_names_the_build_its_options_as_the_program_spells_them() -> None:
    """The two options are the program's own, and the script hands each on
    under the name it was given by."""
    script = _text(INSTALL_SH)
    parser = cli._build_parser()
    options = {option for action in parser._actions for option in action.option_strings}

    handed = set(re.findall(r'set -- "\$@" "(--[a-z-]+)=\$', script))
    assert handed == {"--platform-url", "--platform-oauth-url"} <= options
    assert "            --platform-url | --platform-oauth-url)\n" in script
    assert "            --platform-url=* | --platform-oauth-url=*)\n" in script
    # Handed on as arguments. Nothing of the script reads a string as shell.
    assert not re.search(r"^\s*eval\b|\beval \"|\$\(eval|\bsh -c\b", script, re.MULTILINE)
    assert '    "$link" "$@" connect </dev/null || status=$?\n' in script
    assert '    "$link" connect --help </dev/null >/dev/null 2>&1 || known=$?\n' in script

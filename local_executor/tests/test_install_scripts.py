"""The one-command install: install.sh and install.ps1.

The platform's setup card shows one command per operating system, and each
runs a script the deployment serves from the frontend's public/local-pc/
folder. The script keeps a pinned copy of uv, checks it against a SHA-256,
and has it install the companion on a Python that uv downloads.

Three things are checked here, none of which touches the network:

- The two scripts pin the same uv, the same checksums and the same
  companion. They are edited by hand, one line each, at every release.
- What install.sh does with its options and with a computer it can't
  install on. uv is a stand-in that records how it was called, and the
  programs the script asks about the computer (uname, ldd, curl) are
  stand-ins too.
- The docs give the commands the scripts take.

scripts/prove_install_script.py runs both scripts for real, on each
operating system, in CI.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT.parent / "autogpt_platform" / "frontend" / "public" / "local-pc"
INSTALL_SH = SCRIPTS / "install.sh"
INSTALL_PS1 = SCRIPTS / "install.ps1"

if not SCRIPTS.is_dir() and not os.environ.get("GITHUB_ACTIONS"):
    # The package on its own, outside the repository the scripts are in.
    pytest.skip("the install scripts are in the AutoGPT repository", allow_module_level=True)

COMPANION = "autogpt-local-executor"
FAILED = "AutoGPT Local PC install failed:"
TARGETS = {
    "uv-aarch64-apple-darwin.tar.gz",
    "uv-x86_64-apple-darwin.tar.gz",
    "uv-aarch64-unknown-linux-gnu.tar.gz",
    "uv-x86_64-unknown-linux-gnu.tar.gz",
    "uv-aarch64-unknown-linux-musl.tar.gz",
    "uv-x86_64-unknown-linux-musl.tar.gz",
    "uv-aarch64-pc-windows-msvc.zip",
    "uv-x86_64-pc-windows-msvc.zip",
}
_CHECKSUM = re.compile(r"\b([0-9a-f]{64})  (uv-[\w.-]+)")
# A commit of the main repository, by its full ID, or one exact release.
_PINNED_SPEC = re.compile(
    rf"{COMPANION} @ https://github\.com/Significant-Gravitas/AutoGPT/archive/[0-9a-f]{{40}}\.zip"
    rf"#subdirectory=local_executor|{COMPANION}==\d+(\.\d+)+"
)


def _text(script: Path) -> str:
    # A Windows checkout gives install.ps1 its own line endings.
    return script.read_bytes().decode("ascii").replace("\r\n", "\n")


def _pin(script: Path, shell_name: str, powershell_name: str) -> str:
    """The value one of the script's pins is set to, which it sets once."""
    name = re.escape(shell_name if script.suffix == ".sh" else f"${powershell_name}")
    values = re.findall(rf"^\s*{name} ?= ?'([^']*)'$", _text(script), re.MULTILINE)
    assert len(values) == 1, (script.name, shell_name, values)
    return values[0]


def _checksums(script: Path) -> dict[str, str]:
    return {name: checksum for checksum, name in _CHECKSUM.findall(_text(script))}


UV_VERSION = _pin(INSTALL_SH, "UV_VERSION", "UvVersion")
COMPANION_SPEC = _pin(INSTALL_SH, "COMPANION_SPEC", "CompanionSpec")
PACKAGES_AS_OF = _pin(INSTALL_SH, "COMPANION_PACKAGES_AS_OF", "CompanionPackagesAsOf")


# ── The two scripts agree ────────────────────────────────────────────────────


def test_the_two_scripts_pin_the_same_uv_the_same_checksums_and_the_same_companion() -> None:
    assert _pin(INSTALL_PS1, "UV_VERSION", "UvVersion") == UV_VERSION
    assert re.fullmatch(r"\d+\.\d+\.\d+", UV_VERSION)
    assert _checksums(INSTALL_SH) == _checksums(INSTALL_PS1)
    assert set(_checksums(INSTALL_SH)) == TARGETS
    assert _pin(INSTALL_PS1, "COMPANION_SPEC", "CompanionSpec") == COMPANION_SPEC
    assert _pin(INSTALL_PS1, "COMPANION_PYTHON", "CompanionPython") == _pin(
        INSTALL_SH, "COMPANION_PYTHON", "CompanionPython"
    )
    assert _pin(INSTALL_PS1, "COMPANION_PACKAGES_AS_OF", "CompanionPackagesAsOf") == PACKAGES_AS_OF


def test_the_packages_the_companion_needs_are_pinned_to_a_moment_that_has_passed() -> None:
    """uv, Python and the companion are pinned; the packages the companion
    needs were whatever the index had that minute, so a release made after
    the pin was tested, a hijacked one among them, reached every install."""
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", PACKAGES_AS_OF), PACKAGES_AS_OF
    moment = datetime.datetime.fromisoformat(PACKAGES_AS_OF.replace("Z", "+00:00"))
    assert moment <= datetime.datetime.now(datetime.UTC)


def test_the_companion_is_pinned_to_one_build_in_one_place() -> None:
    """A branch's name, or no version, installs whatever is newest that day,
    which may speak another protocol than the deployment that served the
    script."""
    assert _PINNED_SPEC.fullmatch(COMPANION_SPEC), COMPANION_SPEC
    for script in (INSTALL_SH, INSTALL_PS1):
        assert _text(script).count(COMPANION_SPEC) == 1, script.name


@pytest.mark.parametrize(
    "moving",
    [
        f"{COMPANION}",
        f"{COMPANION}>=1.0",
        f"{COMPANION} @ https://github.com/Significant-Gravitas/AutoGPT/archive/dev.zip"
        "#subdirectory=local_executor",
        f"{COMPANION} @ https://github.com/Significant-Gravitas/AutoGPT/archive/bc661985.zip"
        "#subdirectory=local_executor",
    ],
)
def test_a_spec_that_can_move_is_no_pin(moving: str) -> None:
    assert not _PINNED_SPEC.fullmatch(moving)


@pytest.mark.parametrize("script", [INSTALL_SH, INSTALL_PS1], ids=lambda script: script.name)
def test_the_scripts_are_plain_ascii(script: Path) -> None:
    """`irm` reads a file served without a charset as Latin-1 in Windows
    PowerShell and as UTF-8 in PowerShell 7. ASCII is the same in both."""
    raw = script.read_bytes()
    assert raw.isascii()
    if script.suffix == ".sh":
        assert b"\r" not in raw, "sh reads a carriage return as part of the command"


def test_a_download_cut_short_runs_nothing() -> None:
    """`curl ... | sh` runs each line as it arrives. All the work is in
    functions, called from the script's last line."""
    lines = _text(INSTALL_SH).rstrip("\n").splitlines()
    assert lines[-1] == 'main "$@"'
    # PowerShell reads the whole script before it runs any, and install.ps1
    # is one block: without its last brace it doesn't parse.
    powershell = [line for line in _text(INSTALL_PS1).splitlines() if not line.startswith("#")]
    assert [line for line in powershell if line.strip()][0] == "& {"
    assert powershell[-1] == "}"


# ── The docs give the commands the scripts take ──────────────────────────────

_MAIN_REPOSITORY = "github.com/Significant-Gravitas/AutoGPT"
_PIPX_SOURCE = re.compile(
    rf"git\+https://{re.escape(_MAIN_REPOSITORY)}\.git"
    r"@(<commit>|[0-9a-f]{40})#subdirectory=local_executor"
)
_DOCUMENTS = [
    "README.md",
    "packaging/README.md",
    *sorted(f"docs/{path.name}" for path in (ROOT / "docs").glob("*.md")),
]


@pytest.mark.parametrize("document", _DOCUMENTS)
def test_a_pipx_install_from_the_main_repository_names_a_commit(document: str) -> None:
    for line in (ROOT / document).read_text(encoding="utf-8").splitlines():
        if "pipx install" in line and _MAIN_REPOSITORY in line and "--editable" not in line:
            assert _PIPX_SOURCE.search(line), (document, line.strip())


def test_the_readme_gives_both_commands_and_the_manual_way() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    install = readme[readme.index("## Install") : readme.index("### Which platform")]

    # As the card shows it on HTTPS: curl held to HTTPS, redirects included.
    assert (
        "curl --proto '=https' --tlsv1.2 -fsSL '<your AutoGPT address>/local-pc/install.sh' | sh"
        in install
    )
    assert "/local-pc/install.ps1' | iex" in install
    assert _PIPX_SOURCE.search(install)
    # The scripts send a person here when they can't install.
    for script in (INSTALL_SH, INSTALL_PS1):
        assert "blob/dev/local_executor/README.md#install-alpha" in _text(script)
    assert "## Install (alpha)" in readme


def test_the_docs_name_the_options_the_scripts_read() -> None:
    documented = (ROOT / "README.md").read_text(encoding="utf-8") + (
        ROOT / "docs" / "COMPUTER_USE.md"
    ).read_text(encoding="utf-8")
    for name in ("AUTOGPT_SHIM_INSTALL_COMPUTER_USE", "AUTOGPT_SHIM_INSTALL_SPEC"):
        assert name in documented
        assert name in _text(INSTALL_SH)
        assert name in _text(INSTALL_PS1)
    assert "--computer-use" in documented


def test_the_installers_settings_are_none_of_the_shims() -> None:
    """They share the shim's AUTOGPT_SHIM_ prefix. One that was also a
    setting of the shim would configure it, in the shell it was set in."""
    from autogpt_local_executor.config import ShimConfig

    assert not [field for field in ShimConfig.model_fields if field.startswith("install_")]


# ── install.sh, on a computer of stand-ins ───────────────────────────────────

posix = pytest.mark.skipif(sys.platform == "win32", reason="install.sh is for macOS and Linux")

# Records how it was called, one line a call with \x1f after each argument,
# and answers as uv would.
_STAND_IN_UV = r"""#!/bin/sh
{ printf '%s\037' "$@"; printf '\n'; } >> "$STAND_IN_LOG"
case "$1 ${2:-}" in
    "--version ") echo "uv $STAND_IN_VERSION (stand-in)" ;;
    "tool list") printf '%s' "${STAND_IN_LISTED:-}" ;;
    "tool dir") echo "$STAND_IN_COMMANDS" ;;
    "tool install")
        printf '%s\n' "${UV_CACHE_DIR:-}" > "$STAND_IN_LOG.cache"
        printf '%s\n' "${UV_PYTHON_PREFERENCE-not set}" > "$STAND_IN_LOG.preference"
        { cat "$(dirname "$UV_CACHE_DIR")/pid"; echo "$PPID"; } > "$STAND_IN_LOG.owner" 2>&1
        mkdir -p "$STAND_IN_COMMANDS"
        printf '#!/bin/sh\necho "autogpt-shim 9.9.9"\n' > "$STAND_IN_COMMANDS/autogpt-shim"
        chmod +x "$STAND_IN_COMMANDS/autogpt-shim"
        exit "${STAND_IN_INSTALL_STATUS:-0}"
        ;;
    "tool update-shell")
        echo "${STAND_IN_PROFILE_SAID:-}" >&2
        exit "${STAND_IN_PROFILE_STATUS:-0}"
        ;;
esac
"""


class Computer:
    """A home folder to run install.sh in."""

    def __init__(self, folder: Path) -> None:
        self.home = folder / "home"
        self.data = folder / "data"
        self.commands = folder / "commands"
        self.stand_ins = folder / "stand-ins"
        self.log = folder / "uv.log"
        for made in (self.home, self.stand_ins):
            made.mkdir()
        # None of the PATH of whoever runs the tests: an autogpt-shim on it
        # (CI installs the package) is one the script would find.
        self.path = os.pathsep.join([str(self.stand_ins), "/usr/bin", "/bin", "/usr/sbin", "/sbin"])
        self.runs_on("Linux", "x86_64")

    @property
    def base(self) -> Path:
        return self.data / COMPANION

    def stand_in(self, name: str, script: str, *, folder: Path | None = None) -> Path:
        program = (folder or self.stand_ins) / name
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")
        program.chmod(0o755)
        return program

    def runs_on(self, system: str, processor: str, *, libc: str = "GNU libc") -> None:
        self.stand_in(
            "uname",
            f'case "$1" in -s) echo {system} ;; -m) echo {processor} ;; -o) echo GNU/Linux ;; esac',
        )
        self.stand_in("ldd", f"echo 'ldd ({libc}) 2.39'")
        self.stand_in("getconf", "echo 64")
        self.stand_in("sysctl", "echo 0")

    def has_uv(self, version: str = UV_VERSION, *, data: Path | None = None) -> Path:
        uv = (data or self.data) / COMPANION / "uv" / version / "uv"
        uv.parent.mkdir(parents=True, exist_ok=True)
        uv.write_text(_STAND_IN_UV, encoding="utf-8")
        uv.chmod(0o755)
        return uv

    def install(
        self, *options: str, script: Path = INSTALL_SH, **settings: str | None
    ) -> subprocess.CompletedProcess[str]:
        env: dict[str, str | None] = {
            "PATH": self.path,
            "HOME": str(self.home),
            "XDG_DATA_HOME": str(self.data),
            "STAND_IN_LOG": str(self.log),
            "STAND_IN_VERSION": UV_VERSION,
            "STAND_IN_COMMANDS": str(self.commands),
            **settings,
        }
        return subprocess.run(
            ["/bin/sh", str(script), *options],
            env={name: value for name, value in env.items() if value is not None},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def uv_calls(self) -> list[list[str]]:
        if not self.log.exists():
            return []
        return [
            line.split("\x1f")[:-1] for line in self.log.read_text(encoding="utf-8").splitlines()
        ]

    def installs(self) -> list[list[str]]:
        return [call for call in self.uv_calls() if call[:2] == ["tool", "install"]]

    def requirement(self) -> str:
        (call,) = self.installs()
        return call[-1]

    def left_behind(self) -> list[str]:
        """What is in the installer's own folder, apart from its uv."""
        if not self.base.exists():
            return []
        return sorted(
            path.relative_to(self.base).as_posix()
            for path in self.base.rglob("*")
            if path.relative_to(self.base).parts[:2] != ("uv", UV_VERSION)
            and path != self.base / "uv"
        )


@pytest.fixture
def computer(tmp_path: Path) -> Computer:
    return Computer(tmp_path)


def _refused(run: subprocess.CompletedProcess[str], why: str) -> None:
    assert run.returncode == 1, run.stdout + run.stderr
    said = [line for line in run.stderr.splitlines() if line.startswith(FAILED)]
    # One sentence, which says what to do.
    assert len(said) == 1, run.stderr
    assert why in said[0], said[0]


@posix
def test_it_installs_the_pinned_companion_on_a_python_of_uvs_own(computer: Computer) -> None:
    computer.has_uv()

    run = computer.install()

    assert run.returncode == 0, run.stdout + run.stderr
    assert computer.installs() == [
        ["tool", "install", "--python", "3.12", "--managed-python", "--force", "--reinstall"]
        + ["--link-mode", "copy", "--resolution", "highest"]
        + ["--prerelease", "if-necessary-or-explicit"]
        + ["--exclude-newer", PACKAGES_AS_OF, COMPANION_SPEC]
    ]
    assert f"{computer.commands}/autogpt-shim" in run.stdout
    assert "autogpt-shim 9.9.9" in run.stdout
    assert "go back to AutoGPT" in run.stdout
    assert "computer use" not in run.stdout
    assert computer.left_behind() == []


@posix
@pytest.mark.parametrize("theirs", [None, "/the/persons/own/cache"])
def test_what_it_downloads_goes_to_a_cache_of_its_own_that_it_removes(
    computer: Computer, theirs: str | None
) -> None:
    """uv's shared cache would keep what the install downloads: the whole
    repository's archive, until a release is on a package index."""
    computer.has_uv()

    run = computer.install(UV_CACHE_DIR=theirs)

    assert run.returncode == 0, run.stdout + run.stderr
    cache = Path(Path(f"{computer.log}.cache").read_text(encoding="utf-8").strip())
    assert cache.parent.parent == computer.base
    assert cache.parent.name.startswith(".install.")
    assert not cache.parent.exists()


@posix
def test_a_setting_of_the_persons_own_uv_does_not_stop_the_install(computer: Computer) -> None:
    """uv refuses --managed-python beside UV_PYTHON_PREFERENCE ("the argument
    `--managed-python` cannot be used with `--python-preference`"), which
    someone who keeps their own uv on the system's Python has set."""
    computer.has_uv()

    run = computer.install(UV_PYTHON_PREFERENCE="only-system")

    assert run.returncode == 0, run.stdout + run.stderr
    assert "--managed-python" in computer.installs()[0]
    seen = Path(f"{computer.log}.preference").read_text(encoding="utf-8").strip()
    assert seen == "not set"


def _working_folder(folder: Path, *, minutes: float = 0, record: str | None = None) -> Path:
    """A run's working folder holding a download, last changed `minutes`
    ago, with `record` as what it says of the process that made it."""
    folder.mkdir(parents=True)
    (folder / "uv.tar.gz").write_text("a download", encoding="utf-8")
    if record is not None:
        (folder / "pid").write_text(record, encoding="utf-8")
    then = time.time() - minutes * 60
    os.utime(folder, (then, then))
    return folder


def _ended_process() -> int:
    """The ID of a process that has run and gone."""
    process = subprocess.Popen(["/bin/sh", "-c", "exit 0"])
    process.wait()
    return process.pid


_THREE_DAYS = 60 * 24 * 3


@posix
def test_a_run_records_its_process_in_its_working_folder(computer: Computer) -> None:
    computer.has_uv()

    run = computer.install()

    assert run.returncode == 0, run.stdout + run.stderr
    # What the folder said while uv ran, and whose child uv was.
    recorded, parent = Path(f"{computer.log}.owner").read_text(encoding="utf-8").split()
    assert recorded == parent
    assert int(recorded) > 1


@posix
@pytest.mark.parametrize("minutes", [0, 90, _THREE_DAYS])
def test_a_working_folder_whose_run_is_alive_is_left_however_old(
    computer: Computer, minutes: int
) -> None:
    """A folder's age doesn't show that its run has stopped: the download
    alone can pass an hour on a slow line, and what uv writes inside its
    cache doesn't change the folder's own time."""
    computer.has_uv()
    theirs = _working_folder(
        computer.base / ".install.AbCdEf", minutes=minutes, record=f"{os.getpid()}\n"
    )

    run = computer.install()

    assert run.returncode == 0, run.stdout + run.stderr
    assert (theirs / "uv.tar.gz").read_text(encoding="utf-8") == "a download"
    # Its own it still removes.
    assert computer.left_behind() == [
        ".install.AbCdEf",
        ".install.AbCdEf/pid",
        ".install.AbCdEf/uv.tar.gz",
    ]


@posix
@pytest.mark.parametrize("minutes", [0, 5, _THREE_DAYS])
def test_a_working_folder_whose_run_has_ended_is_removed_however_fresh(
    computer: Computer, minutes: int
) -> None:
    computer.has_uv()
    for name in (".install.AbCdEf", ".install.GhIjKl"):
        _working_folder(computer.base / name, minutes=minutes, record=f"{_ended_process()}\n")

    run = computer.install()

    assert run.returncode == 0, run.stdout + run.stderr
    assert computer.left_behind() == []


@posix
def test_a_working_folder_of_a_process_this_account_may_not_signal_is_left(
    computer: Computer,
) -> None:
    """Asked about another account's process, `kill -0` fails as it does
    for one that is gone. Process 1 is always there, and is root's."""
    computer.has_uv()
    _working_folder(computer.base / ".install.AbCdEf", minutes=_THREE_DAYS, record="1\n")

    run = computer.install()

    assert run.returncode == 0, run.stdout + run.stderr
    assert ".install.AbCdEf/uv.tar.gz" in computer.left_behind()


# What a folder holds when its run was killed before it could say whose it
# was, or says nothing that is a process's ID.
_NO_RECORD = [None, "", "\n", "not a number\n", "0\n", "-1\n", "12 34\n", "1e3\n", "9" * 20]


@posix
@pytest.mark.parametrize("minutes", [0, 5, 45])
@pytest.mark.parametrize("record", _NO_RECORD)
def test_a_working_folder_that_names_no_process_is_left_while_it_is_fresh(
    computer: Computer, minutes: int, record: str | None
) -> None:
    computer.has_uv()
    theirs = _working_folder(computer.base / ".install.AbCdEf", minutes=minutes, record=record)

    run = computer.install()

    assert run.returncode == 0, run.stdout + run.stderr
    assert (theirs / "uv.tar.gz").read_text(encoding="utf-8") == "a download"


@posix
@pytest.mark.parametrize("minutes", [90, _THREE_DAYS])
@pytest.mark.parametrize("record", _NO_RECORD)
def test_a_working_folder_that_names_no_process_is_removed_once_it_is_old(
    computer: Computer, minutes: int, record: str | None
) -> None:
    computer.has_uv()
    _working_folder(computer.base / ".install.AbCdEf", minutes=minutes, record=record)
    _working_folder(computer.base / ".install.GhIjKl", minutes=minutes, record=record)

    run = computer.install()

    assert run.returncode == 0, run.stdout + run.stderr
    assert computer.left_behind() == []


@posix
@pytest.mark.parametrize(
    ("options", "setting"),
    [
        (["--computer-use"], None),
        ([], "1"),
        ([], "true"),
        ([], "YES"),
        ([], "on"),
        # The option is the later word.
        (["--computer-use"], "0"),
    ],
)
def test_computer_use_is_included_when_asked_for(
    computer: Computer, options: list[str], setting: str | None
) -> None:
    computer.has_uv()

    run = computer.install(*options, AUTOGPT_SHIM_INSTALL_COMPUTER_USE=setting)

    assert run.returncode == 0, run.stdout + run.stderr
    name, source = COMPANION_SPEC.split(" ", 1)
    assert computer.requirement() == f"{name}[computer-use] {source}"
    assert "It includes the packages computer use needs." in run.stdout


@posix
def test_an_update_keeps_computer_use(computer: Computer) -> None:
    """The card's command names no option. Someone who added computer use
    and ran it again to update would otherwise lose computer use."""
    computer.has_uv()

    run = computer.install(
        STAND_IN_LISTED=f"other-tool v1.0\n- other\n{COMPANION} v0.0.1 [extras: computer-use]\n"
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert computer.requirement().startswith(f"{COMPANION}[computer-use] @ ")
    assert "Keeping computer use" in run.stdout
    assert "restart it to use this install" in run.stdout


@posix
@pytest.mark.parametrize(
    ("options", "setting"),
    [(["--no-computer-use"], None), ([], "0"), ([], "false"), ([], "No"), ([], "off")],
)
def test_computer_use_is_left_out_when_that_is_asked_for(
    computer: Computer, options: list[str], setting: str | None
) -> None:
    computer.has_uv()

    run = computer.install(
        *options,
        AUTOGPT_SHIM_INSTALL_COMPUTER_USE=setting,
        STAND_IN_LISTED=f"{COMPANION} v0.0.1 [extras: computer-use]\n- autogpt-shim\n",
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert computer.requirement() == COMPANION_SPEC
    assert "Keeping computer use" not in run.stdout


@posix
@pytest.mark.parametrize(
    "listed",
    [
        "",
        f"{COMPANION} v0.0.1\n- autogpt-shim\n",
        # Another tool's extra, and a tool whose name only starts the same.
        f"other-tool v1.0 [extras: computer-use]\n- other\n{COMPANION} v0.0.1\n- autogpt-shim\n",
        f"{COMPANION}-extras v1.0 [extras: computer-use]\n- other\n",
    ],
)
def test_computer_use_is_not_added_to_an_install_without_it(
    computer: Computer, listed: str
) -> None:
    computer.has_uv()

    run = computer.install(STAND_IN_LISTED=listed)

    assert run.returncode == 0, run.stdout + run.stderr
    assert computer.requirement() == COMPANION_SPEC


_ARCHIVE = "https://example.com/build.zip#subdirectory=local_executor"


@posix
@pytest.mark.parametrize(
    ("spec", "with_computer_use"),
    [
        (
            f"{COMPANION} @ file:///src/local_executor",
            f"{COMPANION}[computer-use] @ file:///src/local_executor",
        ),
        (f"{COMPANION} @ {_ARCHIVE}", f"{COMPANION}[computer-use] @ {_ARCHIVE}"),
        (f"{COMPANION}[hardware] @ /src", f"{COMPANION}[computer-use,hardware] @ /src"),
        (
            f"{COMPANION}[hardware,local-llm] @ /src",
            f"{COMPANION}[computer-use,hardware,local-llm] @ /src",
        ),
        # Named already: not named twice.
        (f"{COMPANION}[computer-use] @ /src", f"{COMPANION}[computer-use] @ /src"),
        (
            f"{COMPANION}[hardware,computer-use] @ /src",
            f"{COMPANION}[hardware,computer-use] @ /src",
        ),
    ],
)
def test_another_build_can_be_named_by_where_it_comes_from(
    computer: Computer, spec: str, with_computer_use: str
) -> None:
    computer.has_uv()

    assert computer.install(AUTOGPT_SHIM_INSTALL_SPEC=spec).returncode == 0
    assert computer.requirement() == spec

    computer.log.unlink()
    assert computer.install("--computer-use", AUTOGPT_SHIM_INSTALL_SPEC=spec).returncode == 0
    assert computer.requirement() == with_computer_use


@posix
@pytest.mark.parametrize(
    "spec",
    [
        # From a package index, where the name is not registered: whoever
        # registers it would be what these install.
        COMPANION,
        f"{COMPANION}==1.0",
        f"{COMPANION}>=1.0",
        f"{COMPANION}[computer-use]",
        f"{COMPANION}[computer-use]==1.0",
        # Not this package.
        "requests",
        f"{COMPANION}-of-someone-elses @ {_ARCHIVE}",
        f"some-other-package @ {_ARCHIVE}",
        # Not the form the scripts read.
        f"{COMPANION} @ ",
        f"{COMPANION}@{_ARCHIVE}",
        f"{COMPANION}[] @ {_ARCHIVE}",
        f"{COMPANION}[hardware; x] @ {_ARCHIVE}",
        f" @ {_ARCHIVE}",
    ],
)
def test_a_build_that_does_not_say_where_it_comes_from_is_refused(
    computer: Computer, spec: str
) -> None:
    computer.has_uv()

    run = computer.install(AUTOGPT_SHIM_INSTALL_SPEC=spec)

    _refused(run, 'the package\'s name, then " @ " and where the package comes from')
    assert f'AUTOGPT_SHIM_INSTALL_SPEC is "{spec}"' in run.stderr
    assert f'"{COMPANION} @ <address or folder>"' in run.stderr
    assert computer.uv_calls() == []
    assert computer.left_behind() == []


@posix
@pytest.mark.parametrize(
    ("options", "settings", "why"),
    [
        (["--bogus"], {}, '"--bogus" is not an option of this installer'),
        ([], {"AUTOGPT_SHIM_INSTALL_COMPUTER_USE": "maybe"}, "says neither yes nor no"),
        ([], {"HOME": None}, "HOME is not set"),
    ],
)
def test_it_refuses_what_it_cannot_do_and_installs_nothing(
    computer: Computer, options: list[str], settings: dict[str, str | None], why: str
) -> None:
    computer.has_uv()

    run = computer.install(*options, **settings)

    _refused(run, why)
    assert computer.uv_calls() == []
    assert computer.left_behind() == []


@posix
@pytest.mark.parametrize(
    ("system", "processor", "why"),
    [
        ("Linux", "riscv64", "no build for Linux on riscv64"),
        ("Linux", "i686", "no build for Linux on i686"),
        ("FreeBSD", "x86_64", "no build for FreeBSD on x86_64"),
        ("MINGW64_NT-10.0-26100", "x86_64", "On Windows, run the PowerShell command"),
    ],
)
def test_a_computer_with_no_build_is_told_the_manual_way(
    computer: Computer, system: str, processor: str, why: str
) -> None:
    computer.runs_on(system, processor)

    run = computer.install()

    _refused(run, why)
    if "no build" in why:
        assert "pipx" in run.stderr
        assert "local_executor/README.md#install-alpha" in run.stderr
    assert not computer.base.exists()


def _refusing_curl(computer: Computer, *, folder: Path | None = None) -> Path:
    """A curl that records the address it was given and downloads nothing."""
    asked = computer.log.with_name("asked")
    computer.stand_in(
        "curl",
        f'for word in "$@"; do last=$word; done\necho "$last" > "{asked}"\nexit 22',
        folder=folder,
    )
    return asked


@posix
@pytest.mark.parametrize(
    ("system", "processor", "libc", "apple_silicon", "archive"),
    [
        ("Darwin", "arm64", "", False, "uv-aarch64-apple-darwin.tar.gz"),
        ("Darwin", "x86_64", "", False, "uv-x86_64-apple-darwin.tar.gz"),
        # A terminal under Rosetta, on an Apple silicon Mac.
        ("Darwin", "x86_64", "", True, "uv-aarch64-apple-darwin.tar.gz"),
        ("Linux", "x86_64", "GNU libc", False, "uv-x86_64-unknown-linux-gnu.tar.gz"),
        ("Linux", "aarch64", "Ubuntu GLIBC 2.39", False, "uv-aarch64-unknown-linux-gnu.tar.gz"),
        ("Linux", "amd64", "GNU libc", False, "uv-x86_64-unknown-linux-gnu.tar.gz"),
        ("Linux", "x86_64", "musl libc (x86_64)", False, "uv-x86_64-unknown-linux-musl.tar.gz"),
        ("Linux", "aarch64", "musl libc (aarch64)", False, "uv-aarch64-unknown-linux-musl.tar.gz"),
    ],
)
def test_it_downloads_the_uv_built_for_the_computer(
    computer: Computer, system: str, processor: str, libc: str, apple_silicon: bool, archive: str
) -> None:
    computer.runs_on(system, processor, libc=libc)
    if apple_silicon:
        computer.stand_in("sysctl", "echo 1")
    asked = _refusing_curl(computer)

    run = computer.install()

    _refused(run, "could not download")
    assert asked.read_text(encoding="utf-8").strip() == (
        f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/{archive}"
    )
    assert "Check that this computer can reach github.com" in run.stderr
    assert computer.left_behind() == []


def _only(computer: Computer, *programs: str) -> str:
    """A PATH that has the stand-ins and `programs`, and nothing else."""
    folder = computer.stand_ins.with_name("only")
    folder.mkdir()
    for name in programs:
        found = shutil.which(name, path="/usr/bin:/bin:/usr/sbin:/sbin")
        assert found, name
        (folder / name).symlink_to(found)
    return os.pathsep.join([str(computer.stand_ins), str(folder)])


# What the script runs before it downloads.
_BEFORE_DOWNLOAD = ("tr", "mkdir", "rm", "mktemp", "cut")


@posix
def test_a_computer_with_neither_curl_nor_wget_is_told_so(computer: Computer) -> None:
    run = computer.install(PATH=_only(computer, *_BEFORE_DOWNLOAD))

    _refused(run, "neither curl nor wget")
    assert computer.left_behind() == []


@posix
def test_wget_downloads_where_there_is_no_curl(computer: Computer) -> None:
    asked = computer.log.with_name("asked")
    computer.stand_in("wget", f'echo "$*" > "{asked}"\nexit 4')

    run = computer.install(PATH=_only(computer, *_BEFORE_DOWNLOAD))

    _refused(run, "could not download")
    quiet, to, destination, address = asked.read_text(encoding="utf-8").split()
    assert (quiet, to) == ("-q", "-O")
    assert Path(destination).parent.parent == computer.base
    assert address.endswith(f"/{UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz")


@posix
def test_a_download_that_fails_its_checksum_is_refused_and_removed(computer: Computer) -> None:
    computer.stand_in(
        "curl",
        'while [ $# -gt 0 ]; do if [ "$1" = -o ]; then echo "not uv" > "$2"; fi; shift; done',
    )

    run = computer.install()

    _refused(run, "does not match its pinned checksum")
    assert hashlib.sha256(b"not uv\n").hexdigest() in run.stderr
    assert "nothing was installed" in run.stderr
    assert computer.left_behind() == []
    assert not (computer.base / "uv" / UV_VERSION).exists()


def _archive(folder: Path, target: str, uv: str) -> Path:
    """A release archive of a stand-in uv, laid out as uv's own are."""
    source = folder / f"uv-{target}"
    source.mkdir(parents=True)
    (source / "uv").write_text(uv, encoding="utf-8")
    (source / "uv").chmod(0o755)
    archive = folder / f"uv-{target}.tar.gz"
    with tarfile.open(archive, "w:gz") as packed:
        packed.add(source, arcname=source.name)
    return archive


def _script_pinning(computer: Computer, archives: list[Path]) -> Path:
    """install.sh with these archives' checksums in place of the pinned
    ones, and a curl that hands the archives out."""
    script = _text(INSTALL_SH)
    for archive in archives:
        checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
        script, changed = re.subn(
            rf"[0-9a-f]{{64}}(  {re.escape(archive.name)})", rf"{checksum}\1", script
        )
        assert changed == 1, archive.name
    computer.stand_in(
        "curl",
        'while [ $# -gt 1 ]; do if [ "$1" = -o ]; then to=$2; fi; shift; done\n'
        f'cp "{archives[0].parent}/$(basename "$1")" "$to"',
    )
    changed_script = computer.log.with_name("install.sh")
    changed_script.write_bytes(script.encode("ascii"))
    return changed_script


@posix
def test_a_download_that_matches_is_unpacked_and_used(computer: Computer, tmp_path: Path) -> None:
    archive = _archive(tmp_path / "release", "x86_64-unknown-linux-gnu", _STAND_IN_UV)
    (computer.base / "uv" / "0.1.0").mkdir(parents=True)
    (computer.base / "uv" / "0.1.0" / "uv").write_text("an earlier pin's", encoding="utf-8")
    _working_folder(computer.base / ".install.AbCdEf", minutes=120)

    run = computer.install(script=_script_pinning(computer, [archive]))

    assert run.returncode == 0, run.stdout + run.stderr
    assert (computer.base / "uv" / UV_VERSION / "uv").read_text(encoding="utf-8") == _STAND_IN_UV
    assert computer.requirement() == COMPANION_SPEC
    # The earlier pin's copy, and what a killed run left, are gone.
    assert computer.left_behind() == []

    # A second run has its uv, and downloads nothing.
    computer.stand_in("curl", "exit 22")
    assert computer.install().returncode == 0


@posix
def test_a_uv_another_run_put_in_place_meanwhile_is_used_and_left_alone(
    computer: Computer, tmp_path: Path
) -> None:
    """Two first runs at once each downloaded uv, and each removed the
    folder it goes in before moving its own copy there: the one that came
    second removed a uv the first was already running."""
    archive = _archive(tmp_path / "release", "x86_64-unknown-linux-gnu", _STAND_IN_UV)
    script = _script_pinning(computer, [archive])
    theirs = tmp_path / "another-runs-uv"
    theirs.write_text(_STAND_IN_UV + "# another run's copy\n", encoding="utf-8")
    place = computer.base / "uv" / UV_VERSION
    # The other run's copy lands while this one is downloading its own.
    computer.stand_in(
        "curl",
        'while [ $# -gt 1 ]; do if [ "$1" = -o ]; then to=$2; fi; shift; done\n'
        f'cp "{archive.parent}/$(basename "$1")" "$to"\n'
        f'mkdir -p "{place}" && cp "{theirs}" "{place}/uv" && chmod +x "{place}/uv"',
    )

    run = computer.install(script=script)

    assert run.returncode == 0, run.stdout + run.stderr
    assert (place / "uv").read_text(encoding="utf-8") == theirs.read_text(encoding="utf-8")
    assert sorted(path.name for path in place.iterdir()) == ["uv"]
    assert computer.requirement() == COMPANION_SPEC
    assert computer.left_behind() == []


@posix
def test_where_the_build_for_glibc_does_not_run_the_static_one_is_used(
    computer: Computer, tmp_path: Path
) -> None:
    """A C library older than uv's build for glibc needs: the loader
    refuses the program. The musl build is linked statically."""
    release = tmp_path / "release"
    archives = [
        _archive(release, "x86_64-unknown-linux-gnu", "#!/bin/sh\nexit 127\n"),
        _archive(release, "x86_64-unknown-linux-musl", _STAND_IN_UV),
    ]

    run = computer.install(script=_script_pinning(computer, archives))

    assert run.returncode == 0, run.stdout + run.stderr
    assert "Trying the static one" in run.stdout
    assert computer.requirement() == COMPANION_SPEC


@posix
def test_a_uv_that_cannot_install_is_reported_and_nothing_is_left(computer: Computer) -> None:
    computer.has_uv()

    run = computer.install(STAND_IN_INSTALL_STATUS="2")

    _refused(run, "uv could not install the Local PC executor, and its own message above says why")
    # Whatever stopped uv, the script doesn't guess: it was blaming the
    # internet connection for an extra that has no build for the computer.
    assert "internet" not in run.stderr
    assert "local_executor/README.md#install-alpha" in run.stderr
    assert computer.left_behind() == []


@posix
def test_a_data_folder_that_is_not_absolute_is_not_used(computer: Computer) -> None:
    """As the XDG specification says of XDG_DATA_HOME."""
    computer.has_uv(data=computer.home / ".local" / "share")

    run = computer.install(XDG_DATA_HOME="relative/folder")

    assert run.returncode == 0, run.stdout + run.stderr
    assert len(computer.installs()) == 1
    assert not (Path.cwd() / "relative").exists()


@posix
@pytest.mark.parametrize(
    ("status", "said", "expected"),
    [
        ("0", "Restart your shell to apply changes", "was just added to your PATH"),
        ("2", "the Bash configuration files are already up-to-date", "already adds"),
        ("2", "the current shell could not be determined", 'export PATH="{commands}:$PATH"'),
    ],
)
def test_it_says_when_a_new_terminal_is_needed(
    computer: Computer, status: str, said: str, expected: str
) -> None:
    computer.has_uv()

    run = computer.install(STAND_IN_PROFILE_STATUS=status, STAND_IN_PROFILE_SAID=said)

    assert run.returncode == 0, run.stdout + run.stderr
    assert expected.format(commands=computer.commands) in run.stdout
    assert "new terminal" in run.stdout
    assert ["tool", "update-shell"] in computer.uv_calls()
    # Why, where the person has a step of their own to take.
    assert ("uv's reason" in run.stdout) == ("export PATH" in expected)
    if "export PATH" in expected:
        assert f"(uv's reason: {said})" in run.stdout


@posix
def test_it_says_when_no_new_terminal_is_needed(computer: Computer) -> None:
    computer.has_uv()

    run = computer.install(PATH=f"{computer.path}{os.pathsep}{computer.commands}")

    assert run.returncode == 0, run.stdout + run.stderr
    assert "no new terminal is needed" in run.stdout
    # The person's profile is left alone.
    assert ["tool", "update-shell"] not in computer.uv_calls()


@posix
def test_it_says_when_another_install_comes_first_on_path(computer: Computer) -> None:
    computer.has_uv()
    other = computer.stand_in("autogpt-shim", "echo an earlier install")

    run = computer.install()

    assert run.returncode == 0, run.stdout + run.stderr
    assert f"Another autogpt-shim comes first on your PATH: {other}" in run.stdout

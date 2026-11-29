#!/usr/bin/env python3
"""Prove the one-command install by running it the way a person does.

    python scripts/prove_install_script.py            # this checkout's companion
    python scripts/prove_install_script.py --pinned   # the companion the script pins

The platform's Local PC setup card shows one command per operating system,
and the scripts those commands run are in the frontend's public/local-pc/
folder. This serves that folder on 127.0.0.1 and runs the card's own
command against it: `curl ... | sh` on macOS and Linux, `irm ... | iex` on
Windows, in a PowerShell under the Restricted execution policy (the default
on Windows 10 and 11). Every file is served as application/octet-stream,
the type a deployment gives a .ps1, which says nothing about the file being
text.

Without --pinned it installs this checkout's own package (through
AUTOGPT_SHIM_INSTALL_SPEC), runs the command again beside the working
folders of other runs and under settings of the person's own uv, turns
computer use on and off, has the companion write its autostart entry,
checks that the script refuses what it should, and removes the install
with the README's commands.

It installs into the home folder of whoever runs it: CI runs it on a
throwaway runner. On macOS and Linux, --sandbox DIR makes DIR the home
folder for the run, so that everything stays inside it.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import http.server
import os
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable, Iterator
from pathlib import Path

WINDOWS = sys.platform == "win32"
REPOSITORY = Path(__file__).resolve().parents[2]
PUBLIC = REPOSITORY / "autogpt_platform" / "frontend" / "public"
PACKAGE = REPOSITORY / "local_executor"
README = PACKAGE / "README.md"
SCRIPT = "local-pc/install.ps1" if WINDOWS else "local-pc/install.sh"
COMPANION = "autogpt-local-executor"
FAILED = "AutoGPT Local PC install failed:"
IN_ACTIONS = bool(os.environ.get("GITHUB_ACTIONS"))


# ── What is served, and the command that fetches it ──────────────────────────


class _NoTextType(http.server.SimpleHTTPRequestHandler):
    def guess_type(self, path):
        return "application/octet-stream"

    def log_message(self, format, *args):
        pass


@contextlib.contextmanager
def served(folder: Path) -> Iterator[str]:
    """`folder` over HTTP on this computer; yields the address."""
    handler = functools.partial(_NoTextType, directory=str(folder))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@contextlib.contextmanager
def served_changed(change: Callable[[str], str]) -> Iterator[str]:
    """A copy of the script with `change` made to it, served the same way."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder, SCRIPT)
        copy.parent.mkdir(parents=True)
        text = (PUBLIC / SCRIPT).read_bytes().decode("ascii")
        changed = change(text)
        if changed == text:
            raise SystemExit("NOT PROVED: the change to the script changed nothing")
        copy.write_bytes(changed.encode("ascii"))
        with served(Path(folder)) as address:
            yield address


def card_command(address: str, *options: str) -> str:
    """The setup card's command for this OS (LocalExecutorSetup/helpers.ts),
    as the card gives it for an address on this computer over plain HTTP,
    which the one served here is. For an HTTPS address the card also holds
    curl to HTTPS; prove_curl_is_held_to_https checks this computer's curl
    honours that."""
    if WINDOWS:
        return f"irm '{address}/{SCRIPT}' | iex"
    shell = " ".join(["sh", "-s", "--", *options]) if options else "sh"
    return f"curl -fsSL '{address}/{SCRIPT}' | {shell}"


def run(argv: list[str], env: dict[str, str], *, shown: str = "") -> tuple[int, str]:
    """Run `argv`, showing what it prints; its exit status and that text."""
    print(f"  $ {shown or shlex.join(argv)}", flush=True)
    process = subprocess.Popen(
        argv,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    said = []
    assert process.stdout is not None
    for line in process.stdout:
        print(f"  | {line.rstrip()}", flush=True)
        said.append(line)
    return process.wait(), "".join(said)


def install(
    address: str,
    env: dict[str, str],
    *options: str,
    host: str = "powershell.exe",
    then: str = "",
) -> tuple[int, str]:
    """Run the card's command, and `then` after it in the same shell."""
    line = card_command(address, *options) + (f"; {then}" if then else "")
    if WINDOWS:
        policy = ["-NoProfile", "-ExecutionPolicy", "Restricted"]
        return run([host, *policy, "-Command", line], env, shown=f"{host}> {line}")
    return run(["sh", "-c", line], env, shown=line)


# ── Where an install lands ───────────────────────────────────────────────────


def expect(holds: object, what: str) -> None:
    if not holds:
        raise SystemExit(f"NOT PROVED: {what}")
    print(f"  ok: {what}", flush=True)


@contextlib.contextmanager
def stage(title: str) -> Iterator[None]:
    print(f"::group::{title}" if IN_ACTIONS else f"\n== {title}", flush=True)
    try:
        yield
    finally:
        if IN_ACTIONS:
            print("::endgroup::", flush=True)


def home_of(env: dict[str, str]) -> Path:
    return Path(env["USERPROFILE"] if WINDOWS else env["HOME"])


def data_folder(env: dict[str, str]) -> Path:
    """The installer's own folder: its copy of uv, and its working folder."""
    if WINDOWS:
        return Path(env["LOCALAPPDATA"]) / COMPANION
    return Path(env.get("XDG_DATA_HOME") or home_of(env) / ".local" / "share") / COMPANION


def commands_folder(env: dict[str, str]) -> Path:
    """Where uv puts `autogpt-shim` unless told otherwise."""
    named = env.get("UV_TOOL_BIN_DIR") or env.get("XDG_BIN_HOME")
    return Path(named) if named else home_of(env) / ".local" / "bin"


def with_path(env: dict[str, str], folder: Path, *, on: bool) -> dict[str, str]:
    """`env` as a terminal that has `folder` on its PATH, or one that doesn't."""
    kept = [
        entry
        for entry in env.get("PATH", "").split(os.pathsep)
        if entry and os.path.normcase(os.path.normpath(entry)) != os.path.normcase(str(folder))
    ]
    return {**env, "PATH": os.pathsep.join([str(folder), *kept] if on else kept)}


class Installed:
    """What the script installed with `env`, read back from disk and from uv."""

    def __init__(self, env: dict[str, str]) -> None:
        self.env = env
        copies = sorted(data_folder(env).glob("uv/*/uv.exe" if WINDOWS else "uv/*/uv"))
        expect(len(copies) == 1, f"the installer keeps one copy of uv ({copies})")
        self.uv = copies[0]
        self.commands = Path(self.ask("tool", "dir", "--bin"))
        self.environment = Path(self.ask("tool", "dir")) / COMPANION
        self.shim = self.commands / ("autogpt-shim.exe" if WINDOWS else "autogpt-shim")
        self.python = self.environment / ("Scripts/python.exe" if WINDOWS else "bin/python")

    def ask(self, *arguments: str) -> str:
        answered = subprocess.run(
            [str(self.uv), *arguments],
            env=self.env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        expect(answered.returncode == 0, f"uv {' '.join(arguments)} answers ({answered.stderr})")
        return answered.stdout.strip()

    def version(self) -> str:
        status, said = run([str(self.shim), "--version"], self.env)
        expect(status == 0 and said.startswith("autogpt-shim "), f"{self.shim} --version answers")
        return said.strip()

    def has_computer_use(self) -> bool:
        status, _ = run([str(self.python), "-c", "import cua_driver"], self.env)
        return status == 0

    def expect_one_install(self) -> None:
        tools = [line for line in self.ask("tool", "list").splitlines() if not line.startswith("-")]
        expect(
            len(tools) == 1 and tools[0].startswith(f"{COMPANION} "),
            f"uv lists one install of the companion ({tools})",
        )
        left = sorted(path.name for path in data_folder(self.env).iterdir())
        expect(
            "uv" in left and not [name for name in left if name.startswith(".install.")],
            f"the installer's folder holds its uv and no working folder ({left})",
        )

    def expect_a_python_of_uvs_own(self) -> None:
        """The system's Python is never used, so every install runs the same one."""
        config = (self.environment / "pyvenv.cfg").read_text(encoding="utf-8")
        settings = dict(line.split(" = ", 1) for line in config.splitlines() if " = " in line)
        downloaded = self.ask("python", "dir")
        home = settings.get("home", "")
        expect(
            os.path.normcase(downloaded) in os.path.normcase(home),
            f"the install's Python is one uv downloaded ({home})",
        )
        version = settings.get("version_info", "")
        expect(version.startswith("3.12."), f"it is Python 3.12 ({version})")


# ── The autostart entry ──────────────────────────────────────────────────────

_TASK = "{http://schemas.microsoft.com/windows/2004/02/mit/task}"


def autostart_program(entry: Path) -> str:
    """The program the autostart entry `entry` starts."""
    if entry.suffix == ".plist":
        with open(entry, "rb") as file:
            return plistlib.load(file)["ProgramArguments"][0]
    if entry.suffix == ".service":
        for line in entry.read_text(encoding="utf-8").splitlines():
            if line.startswith("ExecStart="):
                # systemd doubles % and $, and quotes words as a shell does.
                words = line.removeprefix("ExecStart=").replace("%%", "%").replace("$$", "$")
                return shlex.split(words)[0]
        raise SystemExit(f"NOT PROVED: {entry} has an ExecStart line")
    command = ElementTree.parse(entry).getroot().find(f".//{_TASK}Exec/{_TASK}Command")
    expect(command is not None and command.text, f"{entry} names a command")
    assert command is not None and command.text is not None
    return command.text.strip().strip('"')


def prove_autostart(installed: Installed) -> None:
    with stage("The autostart entry names a program that is there"):
        # As in a new terminal, which has the commands' folder on its PATH.
        env = with_path(installed.env, installed.commands, on=True)
        status, said = run([str(installed.shim), "install"], env)
        expect(status == 0, "autogpt-shim install writes the entry")
        wrote = re.search(r"^Wrote autostart entry: (.+)$", said, re.MULTILINE)
        expect(wrote, "it says where it wrote the entry")
        assert wrote is not None
        program = Path(autostart_program(Path(wrote.group(1).strip())))
        expect(program.is_file(), f"the entry starts a file that exists ({program})")
        status, said = run([str(program), "--version"], installed.env)
        expect(status == 0 and said.startswith("autogpt-shim "), "that program is the companion")


# ── What the script refuses ──────────────────────────────────────────────────


def expect_refused(status: int, said: str, sentence: str) -> None:
    expect(status != 0, "the command fails")
    # Windows PowerShell breaks an error's lines at the window's width.
    said = " ".join(said.split())
    expect(FAILED in said and sentence in said, f'it says why: "{sentence}"')


def reversed_checksums(script: str) -> str:
    return re.sub(r"\b[0-9a-f]{64}\b", lambda found: found.group(0)[::-1], script)


def unreachable_downloads(script: str) -> str:
    # Nothing listens on port 1, so the download is refused at once.
    return script.replace(
        "https://github.com/astral-sh/uv/releases/download", "https://127.0.0.1:1"
    )


def prove_refusals(address: str, env: dict[str, str], installed: Installed) -> None:
    before = installed.version()

    with stage("A setting that says neither yes nor no is refused"):
        status, said = install(address, {**env, "AUTOGPT_SHIM_INSTALL_COMPUTER_USE": "maybe"})
        expect_refused(status, said, "says neither yes nor no")

    # From a package index, where the companion's name is anyone's to
    # register until it has a release there, or not the companion at all.
    for spec in (COMPANION, f"{COMPANION}==1.0", "requests"):
        with stage(f"A build that does not say where it comes from is refused: {spec}"):
            status, said = install(address, {**env, "AUTOGPT_SHIM_INSTALL_SPEC": spec})
            expect_refused(status, said, "where the package comes from")

    if WINDOWS:
        with stage("A processor with no build is refused"):
            other = {**env, "PROCESSOR_ARCHITECTURE": "x86"}
            other.pop("PROCESSOR_ARCHITEW6432", None)
            status, said = install(address, other)
            expect_refused(status, said, "has no build for Windows on x86")

    # With no copy of uv yet, so that the script has to download one.
    variable = "LOCALAPPDATA" if WINDOWS else "XDG_DATA_HOME"
    for title, change, sentence in (
        ("A download that fails its checksum", reversed_checksums, "pinned checksum"),
        ("A download that cannot be reached", unreachable_downloads, "could not download"),
    ):
        with stage(f"{title} is refused, and nothing is left behind"):
            with tempfile.TemporaryDirectory() as empty, served_changed(change) as changed:
                status, said = install(changed, {**env, variable: empty})
                expect_refused(status, said, sentence)
                left = [path for path in Path(empty).rglob("*") if path.is_file()]
                expect(not left, f"no file is left in the installer's folder ({left})")

    with stage("The install that was there is untouched"):
        expect(installed.version() == before, f"it is still {before}")


# ── The whole proof ──────────────────────────────────────────────────────────


def profile_names(env: dict[str, str], folder: Path) -> bool:
    """Whether a shell profile, or on Windows the account's PATH, has `folder`."""
    if WINDOWS:
        import winreg

        machine = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
        entries: list[str] = []
        for root, name in (
            (winreg.HKEY_CURRENT_USER, "Environment"),
            (winreg.HKEY_LOCAL_MACHINE, machine),
        ):
            with winreg.OpenKey(root, name) as key:
                try:
                    value, _kind = winreg.QueryValueEx(key, "Path")
                except FileNotFoundError:
                    continue
            entries += [os.path.expandvars(entry).rstrip("\\") for entry in value.split(";")]
        return os.path.normcase(str(folder)) in [os.path.normcase(entry) for entry in entries]
    home = home_of(env)
    profiles = [home / name for name in (".bashrc", ".bash_profile", ".profile", ".zshenv")]
    return any(
        str(folder) in profile.read_text(encoding="utf-8", errors="replace")
        for profile in profiles
        if profile.is_file()
    )


def working_folder(env: dict[str, str], name: str, *, process: int | None, hours: float) -> Path:
    """A working folder in the installer's own folder, as another run of the
    script would have left it: holding a download, naming `process` as the
    one that made it (or none), and last changed `hours` ago."""
    folder = data_folder(env) / name
    folder.mkdir()
    (folder / "download").write_text("a download", encoding="utf-8")
    if process is not None:
        (folder / "pid").write_text(f"{process}\n", encoding="ascii")
    then = time.time() - hours * 60 * 60
    os.utime(folder, (then, then))
    return folder


def ended_process() -> int:
    """The ID of a process that has run and gone."""
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def prove_curl_is_held_to_https(address: str, env: dict[str, str]) -> None:
    """On an HTTPS deployment the card's command gives curl these options.
    This computer's curl has to know them, and to refuse plain HTTP under
    them, which the address served here is."""
    with stage("This computer's curl refuses plain HTTP when the card's command holds it to HTTPS"):
        run(["curl", "--version"], env)
        held = ["curl", "--proto", "=https", "--tlsv1.2", "-fsSL", f"{address}/{SCRIPT}"]
        status, said = run(held, env)
        expect(status == 1, f"curl refuses the address (exit status {status})")
        expect("rotocol" in said, "and says the protocol is why")


def prove_checkout(address: str, env: dict[str, str]) -> None:
    if not WINDOWS:
        prove_curl_is_held_to_https(address, env)
    env = {**env, "AUTOGPT_SHIM_INSTALL_SPEC": f"{COMPANION} @ {PACKAGE.as_uri()}"}
    commands = commands_folder(env)
    new_terminal = with_path(env, commands, on=False)

    with stage("First install, in a terminal that has never seen the companion"):
        # On Windows the script puts the folder on this window's PATH, so the
        # next command in the same window finds the companion.
        then = "autogpt-shim --version" if WINDOWS else ""
        status, said = install(address, new_terminal, then=then)
        expect(status == 0, "the command succeeds")
        installed = Installed(env)
        expect(
            str(installed.shim) in said, f"it prints the companion's full path ({installed.shim})"
        )
        expect("go back to AutoGPT" in said, "it sends the person back to AutoGPT")
        if WINDOWS:
            expect("works in this window now" in said, "it says this window needs no restart")
            after = said.split("go back to AutoGPT", 1)[1]
            expect(installed.version() in after, "the next command in that window found it")
        else:
            expect("Open a new terminal" in said, "it says a new terminal is needed")
            installed.version()
        expect(profile_names(env, installed.commands), "new terminals get the folder on PATH")
        expect(not installed.has_computer_use(), "computer use is not included by default")
        installed.expect_one_install()
        installed.expect_a_python_of_uvs_own()

    with stage("Second run, in a terminal that has the folder on its PATH"):
        # Folders of other runs: one whose process is alive (this proof's
        # own) and looks three days old, one whose process has gone and is
        # new, and two that name no process, new and two hours old.
        at_work = working_folder(env, ".install.at-work", process=os.getpid(), hours=72)
        ended = working_folder(env, ".install.ended", process=ended_process(), hours=0)
        starting = working_folder(env, ".install.starting", process=None, hours=0)
        killed = working_folder(env, ".install.killed", process=None, hours=2)
        status, said = install(address, with_path(env, commands, on=True), host="pwsh.exe")
        expect(status == 0, "the command succeeds again")
        expect("no new" in said, "it says no new terminal is needed")
        expect(
            (at_work / "download").is_file(),
            "a folder whose run is alive is left, though it looks three days old",
        )
        expect(not ended.exists(), "a folder whose run has ended is removed, though it is new")
        expect((starting / "download").is_file(), "a new folder that names no run is left")
        expect(not killed.exists(), "a two-hour-old folder that names no run is removed")
        shutil.rmtree(at_work)
        shutil.rmtree(starting)
        installed = Installed(env)
        installed.version()
        installed.expect_one_install()

    with stage("Under settings of the person's own uv"):
        theirs = {
            # Links into uv's cache, which the script removes when it ends.
            "UV_LINK_MODE": "symlink",
            # Pre-releases: httpx's has none of the names the companion uses.
            "UV_PRERELEASE": "allow",
            # uv refuses --managed-python beside this one.
            "UV_PYTHON_PREFERENCE": "only-system",
        }
        status, said = install(address, {**env, **theirs})
        expect(status == 0, "the command succeeds")
        # After the script has ended, and its cache with it.
        installed.version()
        uses = "import httpx, autogpt_local_executor.cli; httpx.AsyncClient"
        status, _said = run([str(installed.python), "-c", uses], installed.env)
        expect(status == 0, "the install imports, with a released httpx")
        links = [str(path) for path in installed.environment.rglob("*.py") if path.is_symlink()]
        expect(not links, f"none of the install's files is a link ({links[:3]})")
        installed.expect_one_install()
        installed.expect_a_python_of_uvs_own()

    with stage("Computer use, asked for"):
        if WINDOWS:
            status, said = install(address, {**env, "AUTOGPT_SHIM_INSTALL_COMPUTER_USE": "1"})
        else:
            status, said = install(address, env, "--computer-use")
        expect(status == 0, "the command succeeds")
        expect(installed.has_computer_use(), "cua-driver can be imported in the install")
        installed.expect_one_install()

    with stage("An update keeps computer use"):
        status, said = install(address, env)
        expect(status == 0, "the plain command succeeds")
        expect("Keeping computer use" in said, "it says it keeps computer use")
        expect(installed.has_computer_use(), "cua-driver can still be imported")

    with stage("Computer use, turned off by the variable"):
        status, said = install(address, {**env, "AUTOGPT_SHIM_INSTALL_COMPUTER_USE": "0"})
        expect(status == 0, "the command succeeds")
        expect(not installed.has_computer_use(), "cua-driver is gone from the install")
        installed.expect_one_install()

    prove_autostart(installed)
    prove_refusals(address, env, installed)
    prove_removal(installed)


def readme_commands(language: str, marker: str) -> list[str]:
    """The README's block of `language` commands that has `marker` in it."""
    for block in README.read_text(encoding="utf-8").split("```")[1::2]:
        tag, _, commands = block.partition("\n")
        if tag.strip() == language and marker in commands:
            return [line.strip() for line in commands.splitlines() if line.strip()]
    raise SystemExit(f"NOT PROVED: the README has {language} commands with {marker!r}")


def prove_removal(installed: Installed) -> None:
    with stage("The README's commands remove the install"):
        env = installed.env
        for line in readme_commands(
            "powershell" if WINDOWS else "bash", f"tool uninstall {COMPANION}"
        ):
            if WINDOWS:
                policy = ["-NoProfile", "-ExecutionPolicy", "Restricted"]
                argv = ["powershell.exe", *policy, "-Command", line]
                status, _said = run(argv, env, shown=f"powershell.exe> {line}")
            else:
                status, _said = run(["sh", "-c", line], env, shown=line)
            expect(status == 0, "the command succeeds")
        expect(not installed.shim.exists(), f"{installed.shim} is gone")
        expect(not installed.environment.exists(), f"{installed.environment} is gone")
        expect(not data_folder(env).exists(), f"{data_folder(env)} is gone")


def folder_size(folder: Path) -> int:
    return sum(path.lstat().st_size for path in folder.rglob("*") if path.is_file())


def prove_pinned(address: str, env: dict[str, str]) -> None:
    with stage("The companion the script pins installs"):
        started = time.monotonic()
        status, _said = install(address, with_path(env, commands_folder(env), on=False))
        expect(status == 0, f"the command succeeds ({time.monotonic() - started:.0f} s)")
        installed = Installed(env)
        installed.version()
        installed.expect_one_install()
        installed.expect_a_python_of_uvs_own()
        for name, folder in (
            ("the installer's uv", data_folder(env)),
            ("the companion's environment", installed.environment),
        ):
            print(f"  {name}: {folder_size(folder) / 1e6:.0f} MB in {folder}")


def sandboxed(env: dict[str, str], folder: Path) -> dict[str, str]:
    if WINDOWS:
        raise SystemExit("--sandbox is for macOS and Linux: on Windows, PATH is in the registry.")
    # A home folder of its own, and none of the settings that would send
    # uv or the companion to a folder outside it.
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    kept = {name: value for name, value in env.items() if not name.startswith(("XDG_", "UV_"))}
    return {**kept, "HOME": str(folder)}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--pinned", action="store_true", help="install what the script pins")
    parser.add_argument("--sandbox", type=Path, help="keep everything inside this folder")
    arguments = parser.parse_args()

    env = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith("AUTOGPT_SHIM_")
    }
    if not WINDOWS:
        # A bash terminal. uv writes the profile of the shell SHELL names,
        # unless PowerShell's PSModulePath is set, which GitHub's Linux
        # runners do: then it takes the terminal for PowerShell's, whose
        # profile it doesn't write, and the script prints the line to add.
        env["SHELL"] = "/bin/bash"
        env.pop("PSModulePath", None)
    if arguments.sandbox:
        env = sandboxed(env, arguments.sandbox)
    with served(PUBLIC) as address:
        if arguments.pinned:
            prove_pinned(address, env)
        else:
            prove_checkout(address, env)
    print("\nPROVED", flush=True)


if __name__ == "__main__":
    main()

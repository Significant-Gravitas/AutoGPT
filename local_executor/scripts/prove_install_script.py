#!/usr/bin/env python3
"""Prove the one-command install by running it the way a person does.

    python scripts/prove_install_script.py --archive dist/autogpt-shim-<target>.tar.gz
    python scripts/prove_install_script.py --release autogpt-platform-beta-v<version>

The platform's Local PC setup card shows one command per operating system,
and the scripts those commands run are in the frontend's public/local-pc/
folder. This serves that folder on 127.0.0.1 and runs the card's own
command against it: `curl ... | sh` on macOS and Linux, `irm ... | iex` on
Windows, in a PowerShell under the Restricted execution policy (the default
on Windows 10 and 11). Every file is served as application/octet-stream,
the type a deployment gives a .ps1, which says nothing about the file being
text.

The command for macOS and Linux fetches /install.sh, at a deployment's
root. That is no file: the frontend writes it for each deployment, with the
deployment's two addresses in it, and it fetches the installer under
/local-pc/ and hands it those (autogpt_platform/frontend/src/app/install.sh).
This has no frontend to ask, so it answers /install.sh with what one answers
for a deployment on this computer, as the frontend's own tests hold it to
the route, with this server's address where that deployment's is.

--archive takes a build that scripts/build_standalone.py made for this
computer and installs it through AUTOGPT_SHIM_INSTALL_ARCHIVE. It then
runs the command again, updates to two more builds (the same archive with
one byte of its licence changed), has the companion write its autostart
entry, checks that the script refuses what it should, and removes each
install with the README's commands.

On macOS and Linux the command goes on from the install to connect the
computer to the AutoGPT that served it, unless it is handed `install-only`,
which is how every stage above runs it. It is then run as the card gives
it as well, as far as that goes with no AutoGPT to sign in to: the build is
handed the addresses and refuses one it can't use, and with no keychain it
signs nothing in and starts nothing. The installer by its own address,
with nothing after it, installs and hands the build nothing.

It also has the script download the build, with no network and no release:
the releases are folders on this computer, laid out as GitHub lays out a
repository's. On macOS and Linux a stand-in for curl, first on PATH, hands
their files out. On Windows the script's own Invoke-WebRequest fetches them
from a server on this computer, which the one line a fork changes points
the script at. That covers the newest release and a named one, a release
with no downloads yet, a list of checksums that a second look settles and
one that stays wrong, and a connection that never answers.

--release installs a release's download from GitHub, by its tag, with
nothing else overridden. The release workflow runs it once the downloads
are attached.

Everything runs with this machine's own Python unreachable, as
scripts/check_standalone.py runs a build, and with stand-ins for the
service managers first on PATH, so no service of this account is asked
about, started or stopped.

It installs into home folders of its own, under a temporary folder or the
one --sandbox names. On Windows one thing can't be kept there: the
account's Path in the registry, which the script changes. This puts it
back as it found it, but run it on a machine you can throw away.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import http.server
import io
import json
import os
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import xml.etree.ElementTree as ElementTree
import zipfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from build_standalone import RELEASE_FILE, TARGETS, archive_name
from check_standalone import hostile_environment, pyproject_version, says

WINDOWS = sys.platform == "win32"
MACOS = sys.platform == "darwin"
REPOSITORY = Path(__file__).resolve().parents[2]
PUBLIC = REPOSITORY / "autogpt_platform" / "frontend" / "public"
PACKAGE = REPOSITORY / "local_executor"
README = PACKAGE / "README.md"
SCRIPT = "local-pc/install.ps1" if WINDOWS else "local-pc/install.sh"
# Where the card's command fetches the script from. For macOS and Linux
# that is the command at a deployment's root, which fetches the installer
# under /local-pc/ and hands it the deployment's two addresses.
FETCHED = f"/{SCRIPT}" if WINDOWS else "/install.sh"
# What the frontend answers there for a deployment on this computer, kept
# word for word by its own tests (src/app/install.sh/__tests__), the
# address that text was written for, and that deployment's backend.
ROOT_COMMAND = (
    REPOSITORY
    / "autogpt_platform"
    / "frontend"
    / "src"
    / "app"
    / "install.sh"
    / "__tests__"
    / "served"
    / "this-computer.sh"
)
ROOT_COMMAND_IS_FOR = "http://localhost:3000"
ROOT_COMMAND_BACKEND = "http://localhost:8006"
# What the command is handed to install and do no more. The one at the root
# goes on to connect the computer unless it is told so; install.ps1 only
# installs.
INSTALL_ONLY: tuple[str, ...] = () if WINDOWS else ("install-only",)
# What each command ends with where it only installed.
THEN = "go back to AutoGPT" if WINDOWS else 'run the command again without "install-only"'
COMPANION = "autogpt-local-executor"
NAME = "autogpt-shim"
PROGRAM = f"{NAME}.exe" if WINDOWS else NAME
# What each script calls what it installs, in the lines a person reads.
# install.sh says AutoGPT in every one. install.ps1 names the part still:
# its lines are as they were, and are held to that here.
FAILED = "AutoGPT Local PC install failed:" if WINDOWS else "AutoGPT install failed:"
INSTALLS = "the Local PC executor" if WINDOWS else "AutoGPT"
NO_DOWNLOAD = "no Local PC executor download" if WINDOWS else "no download for this installer"
RESTART_IT = (
    "If the executor is running, restart it"
    if WINDOWS
    else "If AutoGPT is running on this computer, restart it"
)
ARCHIVE_SETTING = "AUTOGPT_SHIM_INSTALL_ARCHIVE"
RELEASE_SETTING = "AUTOGPT_SHIM_INSTALL_RELEASE"
# The file of a release that lists its downloads' checksums.
SUMS = "autogpt-shim-SHA256SUMS"
# What install.sh gives curl besides the address, the file to write and
# `-w '%{http_code}'`: how long it waits, and how often it tries.
CURL_LIMITS = (
    "--connect-timeout",
    "30",
    "--speed-limit",
    "1",
    "--speed-time",
    "60",
    "--retry",
    "3",
    "--retry-max-time",
    "60",
)
PROFILE_MARK = "# Added by the AutoGPT Local PC installer"
MANUAL_INSTALL = "local_executor/README.md#with-pipx"
# Where the script records, on Windows, which archive the install's folder
# was unpacked from. On macOS and Linux the folder's own name says it.
INSTALLED_FROM = "installed-from.txt"
IN_ACTIONS = bool(os.environ.get("GITHUB_ACTIONS"))
# The Windows PowerShell that comes with Windows, and PowerShell 7.
POWERSHELLS = ("powershell.exe", "pwsh.exe")


# ── What is served, and the command that fetches it ──────────────────────────


def root_command(address: str) -> bytes:
    """What a deployment at `address`, on this computer over plain HTTP,
    answers at /install.sh."""
    text = ROOT_COMMAND.read_bytes().decode("ascii")
    if text.count(f"installer='{ROOT_COMMAND_IS_FOR}/local-pc/install.sh'\n") != 1:
        raise SystemExit(f"NOT PROVED: {ROOT_COMMAND} is the command of {ROOT_COMMAND_IS_FOR}")
    if text.count(f"platform_url='{ROOT_COMMAND_BACKEND}'\n") != 1:
        raise SystemExit(f"NOT PROVED: {ROOT_COMMAND} names the backend {ROOT_COMMAND_BACKEND}")
    return text.replace(ROOT_COMMAND_IS_FOR, address).encode("ascii")


class _NoTextType(http.server.SimpleHTTPRequestHandler):
    """Serves a folder, and keeps the paths it was asked for. /install.sh is
    answered with the command at a deployment's root, for this server's own
    address. A path under /redirect/ answers with a redirect to the path
    without it. One under /stalled/ is never answered. A file that has
    another beside it named `<file>.once` is answered with that one, the
    first time it is asked for. A path that has a file beside it named
    `<path>.dropped` has its connection closed with nothing said, the first
    time it is asked for."""

    asked: list[str]
    closing: threading.Event

    def guess_type(self, path):
        return "application/octet-stream"

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        self.asked.append(self.path)
        if self.path == "/install.sh":
            host, port = self.server.server_address[:2]
            content = root_command(f"http://{host}:{port}")
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)
            return
        if self.path.startswith("/redirect/"):
            self.send_response(302)
            self.send_header("Location", self.path.removeprefix("/redirect"))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path.startswith(f"/{STALLED}/"):
            # Held until the proof is over: the one who asked gives up first.
            self.closing.wait()
            self.close_connection = True
            return
        dropped = Path(self.translate_path(self.path) + DROPPED)
        if dropped.is_file():
            dropped.unlink()
            self.close_connection = True
            return
        once = Path(self.translate_path(self.path) + ONCE)
        if once.is_file():
            content = once.read_bytes()
            once.unlink()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return
        super().do_GET()


class Served:
    """A folder served on this computer."""

    def __init__(self, address: str, asked: list[str]) -> None:
        self.address = address
        self.asked = asked

    def fetched(self, name: str, *, under: str = "/") -> int:
        """How many times a file of that name was asked for, under a path."""
        return len(
            [
                path
                for path in self.asked
                if path.startswith(under) and path.rsplit("/", 1)[-1] == name
            ]
        )


@contextlib.contextmanager
def served(folder: Path) -> Iterator[Served]:
    """`folder` over HTTP on this computer."""
    asked: list[str] = []
    closing = threading.Event()
    handler = functools.partial(
        type("_Handler", (_NoTextType,), {"asked": asked, "closing": closing}),
        directory=str(folder),
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield Served(f"http://127.0.0.1:{server.server_address[1]}", asked)
    finally:
        closing.set()
        server.shutdown()
        server.server_close()


@contextlib.contextmanager
def served_changed(change: Callable[[str], str]) -> Iterator[str]:
    """A copy of the script with `change` made to it, served the same way."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder, SCRIPT)
        copy.parent.mkdir(parents=True)
        text = (PUBLIC / SCRIPT).read_bytes().decode("ascii").replace("\r\n", "\n")
        changed = change(text)
        if changed == text:
            raise SystemExit("NOT PROVED: the change to the script changed nothing")
        copy.write_bytes(changed.encode("ascii"))
        with served(Path(folder)) as copy_served:
            yield copy_served.address


def card_command(address: str, *options: str, powershell: bool = WINDOWS) -> str:
    """The one command for this OS, as it is given for an address on this
    computer over plain HTTP, which the one served here is: curl follows
    no redirect, as irm follows none. For an HTTPS address the command is
    `curl -fsSL <address>/install.sh | sh`.

    On macOS and Linux the command with nothing after it goes on to connect
    the computer to the AutoGPT at `address`; `options` are what follows
    `sh -s --` (`install-only`, or the addresses of another AutoGPT)."""
    if powershell:
        return f"irm -MaximumRedirection 0 '{address}/local-pc/install.ps1' | iex"
    shell = " ".join(["sh", "-s", "--", *options]) if options else "sh"
    return f"curl -fsSL --max-redirs 0 {address}/install.sh | {shell}"


def run(
    argv: list[str], env: dict[str, str], *, shown: str = "", cwd: Path | None = None
) -> tuple[int, str]:
    """Run `argv`, showing what it prints; its exit status and that text."""
    print(f"  $ {shown or shlex.join(argv)}", flush=True)
    process = subprocess.Popen(
        argv,
        env=env,
        cwd=cwd,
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


class Terminal:
    """A terminal a person pastes the command into: its environment, and
    the folder it is in."""

    def __init__(self, env: dict[str, str], folder: Path) -> None:
        self.env = env
        self.folder = folder

    def having(self, **settings: str) -> Terminal:
        return Terminal({**self.env, **settings}, self.folder)

    def at_home(self, home: Path) -> Terminal:
        """The same terminal for an account whose home folder is `home`."""
        home.mkdir(parents=True, exist_ok=True)
        return self.having(
            HOME=str(home),
            USERPROFILE=str(home),
            APPDATA=str(home / "AppData" / "Roaming"),
            LOCALAPPDATA=str(home / "AppData" / "Local"),
        )

    def with_path(self, folder: Path, *, on: bool) -> Terminal:
        """This terminal with `folder` on its PATH, or without it."""
        kept = [
            entry
            for entry in self.env.get("PATH", "").split(os.pathsep)
            if entry and os.path.normcase(os.path.normpath(entry)) != os.path.normcase(str(folder))
        ]
        return self.having(PATH=os.pathsep.join([str(folder), *kept] if on else kept))

    def install(
        self,
        address: str,
        *options: str,
        host: str = POWERSHELLS[0],
        then: str = "",
        path: str = "",
    ) -> tuple[int, str]:
        """Run the command, and `then` after it in the same shell. With no
        `options` it installs and does no more (INSTALL_ONLY): connecting
        is prove_connect's, which hands the script what the card does."""
        line = card_command(address + path, *(options or INSTALL_ONLY)) + (
            f"; {then}" if then else ""
        )
        return self.run_line(line, host=host)

    def run_line(self, line: str, *, host: str = POWERSHELLS[0]) -> tuple[int, str]:
        """Run what a person would type or paste, in their shell."""
        if WINDOWS:
            policy = ["-NoProfile", "-ExecutionPolicy", "Restricted"]
            return run(
                [host, *policy, "-Command", line],
                self.env,
                shown=f"{host}> {line}",
                cwd=self.folder,
            )
        return run(["sh", "-c", line], self.env, shown=line, cwd=self.folder)

    def run(self, argv: list[str]) -> tuple[int, str]:
        return run(argv, self.env, cwd=self.folder)


# ── Releases to download from, on this computer ──────────────────────────────

# A repository whose releases never answer.
STALLED = "stalled"
# What a file is named that is handed out in another's place, once.
ONCE = ".once"
# Beside a file's path: the first time that path is asked for, the connection
# is closed with nothing said.
DROPPED = ".dropped"

# curl, for install.sh's downloads alone. A release's address is answered
# from $STAND_IN_RELEASES, a folder laid out as GitHub lays out a
# repository's releases (latest/download/<file>, download/<tag>/<file>):
#
# - a file that is there is handed out, or `<file>.once` in its place the
#   first time, as when a release was published between two requests;
# - one that is not there is answered as GitHub answers, with a 404;
# - a folder that holds a file named `stalled` never answers. curl gives
#   such a connection up only when told how long to wait, so this ends at
#   once when it was told, and waits ten minutes when it was not;
# - with no folder named, GitHub can't be reached.
#
# Every call is written down in $STAND_IN_LOG.curl, one line each, with
# \037 after each argument. Any other address is handed on to the curl of
# this computer (@REAL@), which is how the card's command fetches the
# script.
STAND_IN_CURL = r"""#!/bin/sh
if [ -n "${STAND_IN_LOG:-}" ]; then
    { printf '%s\037' "$@"; printf '\n'; } >>"$STAND_IN_LOG.curl"
fi
to=''
format=''
gives_up=no
previous=''
for argument in "$@"; do
    case "$previous" in
        -o) to=$argument ;;
        -w) format=$argument ;;
    esac
    if [ "$argument" = --speed-time ]; then
        gives_up=yes
    fi
    previous=$argument
done
url=$previous
answered() {
    # The answer's status, as -w '%{http_code}' prints it.
    if [ -n "$format" ]; then
        printf '%s' "$1"
    fi
}
case "$url" in
    https://github.com/*/releases/latest/download/*) file=latest/download/${url##*/} ;;
    https://github.com/*/releases/download/*) file=download/${url#*/releases/download/} ;;
    *)
        if [ -n "@REAL@" ]; then
            exec "@REAL@" "$@"
        fi
        echo "curl: (6) Could not resolve host" >&2
        exit 6
        ;;
esac
releases=${STAND_IN_RELEASES:-}
if [ -z "$releases" ]; then
    answered 000
    echo "curl: (6) Could not resolve host: github.com" >&2
    exit 6
fi
if [ -e "$releases/stalled" ]; then
    if [ "$gives_up" != yes ]; then
        exec sleep 600
    fi
    answered 000
    echo "curl: (28) Operation too slow. Less than 1 bytes/sec transferred the last 60 seconds" >&2
    exit 28
fi
if [ -f "$releases/$file.once" ]; then
    mv "$releases/$file.once" "$to" || exit 23
    answered 200
    exit 0
fi
if [ ! -f "$releases/$file" ]; then
    answered 404
    echo "curl: (22) The requested URL returned error: 404" >&2
    exit 22
fi
cp "$releases/$file" "$to" || exit 23
answered 200
"""


def stand_in_curl(folder: Path, *, real: str | None = None) -> Path:
    """Put the stand-in for curl in `folder`, to be first on a PATH. `real`
    is the curl it hands every other address on to; without one it reaches
    nothing else."""
    folder.mkdir(parents=True, exist_ok=True)
    program = folder / "curl"
    program.write_text(STAND_IN_CURL.replace("@REAL@", real or ""), encoding="utf-8", newline="\n")
    program.chmod(0o755)
    return program


def curl_calls(log: Path) -> list[list[str]]:
    """Each call the stand-in for curl wrote down in `log`, as its arguments."""
    written = Path(f"{log}.curl")
    if not written.exists():
        return []
    return [line.split("\x1f")[:-1] for line in written.read_text(encoding="utf-8").splitlines()]


def checksum_line(archive: Path) -> str:
    """The archive's line in a release's list of checksums, as `sha256sum`
    writes it."""
    return f"{sha256(archive)}  {archive.name}"


def attach(
    releases: Path,
    tag: str,
    *archives: Path,
    newest: bool = True,
    lines: Sequence[str] | None = None,
    lines_at_first: Sequence[str] | None = None,
) -> None:
    """Attach `archives` to the release `tag` of the repository whose
    releases are the folder `releases`, with the list of their checksums,
    or `lines` in that list's place. The newest release is also what
    GitHub's `latest` names. `lines_at_first` is what the list holds the
    first time it is asked for."""
    folders = [releases / "download" / tag]
    if newest:
        folders.append(releases / "latest" / "download")
    listed = [checksum_line(archive) for archive in archives] if lines is None else lines
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        for archive in archives:
            shutil.copyfile(archive, folder / archive.name)
        (folder / SUMS).write_text(
            "".join(f"{line}\n" for line in listed), encoding="ascii", newline="\n"
        )
        if lines_at_first is not None:
            (folder / f"{SUMS}{ONCE}").write_text(
                "".join(f"{line}\n" for line in lines_at_first), encoding="ascii", newline="\n"
            )


def downloading_from(releases: str) -> Callable[[str], str]:
    """A change to install.ps1 as a fork makes it, in its one line: the
    downloads are at `releases`."""

    def change(script: str) -> str:
        return re.sub(
            r"^(    \$ShimReleases = )'[^'\n]*'$",
            lambda found: f"{found.group(1)}'{releases}'",
            script,
            flags=re.MULTILINE,
        )

    return change


# ── Builds ───────────────────────────────────────────────────────────────────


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def this_target() -> str:
    """The build for this computer, as install.sh and install.ps1 choose it."""
    import platform

    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    if WINDOWS:
        return f"windows-{machine}"
    if MACOS:
        return f"macos-{'arm64' if machine == 'aarch64' else machine}"
    return f"linux-{machine}"


class Build:
    """An archive that build_standalone.py made, or a copy of one with a
    byte changed or a release recorded in it."""

    def __init__(self, archive: Path) -> None:
        self.archive = archive.resolve()
        self.name = self.archive.name
        if self.name != archive_name(this_target()):
            raise SystemExit(
                f"{self.name} is not a build for this computer, which is named "
                f"{archive_name(this_target())}."
            )
        # The archive's name carries no version: it is the checkout's, which
        # the build was made from.
        self.version = pyproject_version()
        self.sha256 = sha256(self.archive)
        # What the install's record of it says, as a line of `sha256sum`.
        self.line = f"{self.sha256}  {self.name}"
        # The release the build was made for, if it records one, and with
        # it what `--version` prints.
        recorded = self.read(f"{NAME}/{RELEASE_FILE.as_posix()}")
        self.release = recorded.decode("ascii").strip() if recorded is not None else None
        self.says = says(self.version, self.release)

    def read(self, name: str) -> bytes | None:
        """The file `name` in the archive, or None where it has none."""
        if self.archive.suffix == ".zip":
            with zipfile.ZipFile(self.archive) as bundle:
                return bundle.read(name) if name in bundle.namelist() else None
        with tarfile.open(self.archive) as bundle:
            try:
                content = bundle.extractfile(name)
            except KeyError:
                return None
            return content.read() if content is not None else None

    def files(self) -> dict[str, str]:
        """Each file in the archive, from `autogpt-shim/` down, with its
        SHA-256 (or what it links to)."""
        held: dict[str, str] = {}
        if self.archive.suffix == ".zip":
            with zipfile.ZipFile(self.archive) as bundle:
                for info in bundle.infolist():
                    if not info.is_dir():
                        held[info.filename] = hashlib.sha256(bundle.read(info)).hexdigest()
            return held
        with tarfile.open(self.archive) as bundle:
            for member in bundle:
                if member.issym():
                    held[member.name] = f"-> {member.linkname}"
                elif member.isfile() or member.islnk():
                    # A hard link is unpacked as the file it names.
                    content = bundle.extractfile(member)
                    assert content is not None
                    held[member.name] = hashlib.sha256(content.read()).hexdigest()
        return held

    def changed(self, folder: Path, byte: bytes) -> Build:
        """The same build with the last byte of its licence replaced, in
        `folder` under the same name: another archive, with another
        SHA-256, that installs the same program."""
        licence = f"{NAME}/LICENSE"
        changed = self._copy(folder, lambda name, content: content[:-1] + byte, licence)
        if changed.sha256 == self.sha256 or licence not in changed.files():
            raise SystemExit("NOT PROVED: the changed copy of the build is another archive")
        return changed

    def made_for(self, folder: Path, release: str) -> Build:
        """The same build as build_standalone.py makes it with --release:
        the release's tag in the one file a build records it in."""
        record = f"{NAME}/{RELEASE_FILE.as_posix()}"
        made = self._copy(folder, lambda name, content: content, None, add={record: release})
        if made.release != release or made.says != says(self.version, release):
            raise SystemExit("NOT PROVED: the copy of the build records the release")
        return made

    def _copy(
        self,
        folder: Path,
        change: Callable[[str, bytes], bytes],
        changed: str | None,
        *,
        add: dict[str, str] | None = None,
    ) -> Build:
        """The archive again in `folder`, under the same name: with the
        file `changed` passed through `change`, and each file of `add` put
        in as one line of text, in the place of one of that name."""
        folder.mkdir(parents=True)
        copy = folder / self.name
        added = {name: f"{text}\n".encode("ascii") for name, text in (add or {}).items()}
        if self.archive.suffix == ".zip":
            with (
                zipfile.ZipFile(self.archive) as old,
                zipfile.ZipFile(copy, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as new,
            ):
                for info in old.infolist():
                    if info.filename in added:
                        continue
                    content = old.read(info)
                    if info.filename == changed:
                        content = change(info.filename, content)
                    new.writestr(info, content)
                for name, content in added.items():
                    new.writestr(name, content)
        else:
            with (
                tarfile.open(self.archive) as old,
                tarfile.open(copy, "w:gz", compresslevel=1) as new,
            ):
                for member in old:
                    if member.name in added:
                        continue
                    held = old.extractfile(member) if member.isfile() else None
                    if member.name == changed:
                        assert held is not None
                        held = io.BytesIO(change(member.name, held.read()))
                    new.addfile(member, held)
                for name, content in added.items():
                    member = tarfile.TarInfo(name)
                    member.size = len(content)
                    member.mode = 0o644
                    new.addfile(member, io.BytesIO(content))
        return Build(copy)


def stand_in_build(folder: Path, like: Build, *, program: bytes | None, driver: bool) -> Path:
    """An archive named as `like` is that is not the companion: `program`
    in the place of its program (or none), with or without a file where the
    driver goes."""
    held = {}
    if program is not None:
        held[f"{NAME}/{PROGRAM}"] = program
    if driver:
        held[f"{NAME}/_internal/cua_driver/bin/cua-driver{'.exe' if WINDOWS else ''}"] = b"\n"
    held[f"{NAME}/LICENSE"] = b"A stand-in.\n"
    folder.mkdir(parents=True)
    archive = folder / like.name
    if WINDOWS:
        with zipfile.ZipFile(archive, "w") as bundle:
            for name, content in held.items():
                bundle.writestr(name, content)
    else:
        with tarfile.open(archive, "w:gz") as bundle:
            for name, content in held.items():
                member = tarfile.TarInfo(name)
                member.size = len(content)
                member.mode = 0o755
                bundle.addfile(member, io.BytesIO(content))
    return archive


# ── Where an install lands ───────────────────────────────────────────────────


class Install:
    """What the script installs for the account a terminal belongs to."""

    def __init__(self, terminal: Terminal) -> None:
        self.terminal = terminal
        env = terminal.env
        if WINDOWS:
            # The installer's own folder, and in it the one folder the
            # executor is in, whatever the build.
            self.data = Path(env["LOCALAPPDATA"]) / COMPANION
            self.commands = self.data / NAME
        else:
            self.data = Path(env["HOME"]) / ".local" / "share" / COMPANION
            self.commands = Path(env["HOME"]) / ".local" / "bin"
        # The command: on Windows the program itself, elsewhere a link to
        # the build in use.
        self.command = self.commands / PROGRAM

    def folder_of(self, build: Build) -> Path:
        """The folder that holds `build` once it is installed."""
        if WINDOWS:
            return self.commands
        # Named by the start of the archive's SHA-256, and nothing else.
        return self.data / "standalone" / build.sha256[:12] / NAME

    def builds(self) -> list[str]:
        """The builds that are kept (macOS and Linux)."""
        folder = self.data / "standalone"
        return sorted(path.name for path in folder.iterdir()) if folder.is_dir() else []

    def version(self) -> str:
        status, said = self.terminal.run([str(self.command), "--version"])
        expect(status == 0 and said.startswith(f"{NAME} "), f"{self.command} --version answers")
        return said.strip()

    def expect_is(self, build: Build) -> None:
        """The command runs `build`, whose folder holds that build's files
        and no other's."""
        folder = self.folder_of(build)
        if WINDOWS:
            recorded = (folder / INSTALLED_FROM).read_text(encoding="ascii").strip()
            expect(recorded == build.line, f"the install says it is {build.name}")
        else:
            names = os.readlink(self.command)
            expect(names == str(folder / NAME), f"the command is a link to {folder / NAME}")
        self.expect_whole(build)
        expect(self.version() == build.says, f"it says it is {build.says}")

    def expect_whole(self, build: Build) -> None:
        """The folder of `build` holds that build's files, each as the
        archive has it, and nothing of another build."""
        folder = self.folder_of(build)
        found: dict[str, str] = {}
        # A link is compared as a link, and a folder behind one not entered:
        # the archive holds the link, and the folder under its own name.
        for parent, folders, files in os.walk(folder, followlinks=False):
            for path in (Path(parent, name) for name in (*folders, *files)):
                name = f"{NAME}/{path.relative_to(folder).as_posix()}"
                if path.is_symlink():
                    found[name] = f"-> {os.readlink(path)}"
                elif path.is_file() and path.name != INSTALLED_FROM:
                    found[name] = sha256(path)
        wanted = build.files()
        differ = sorted(
            name for name in wanted.keys() | found.keys() if wanted.get(name) != found.get(name)
        )
        expect(
            not differ,
            f"{folder} holds the {len(wanted)} files of {build.name} "
            f"(sha256 {build.sha256[:12]}), each as the archive has it ({differ[:5]})",
        )

    def expect_tidy(self) -> None:
        """The installer's folder holds the install and no working folder."""
        left = sorted(path.name for path in self.data.iterdir())
        allowed = {NAME, "logs", f"{NAME}.xml"} if WINDOWS else {"standalone"}
        expect(
            not set(left) - allowed and not [name for name in left if name.startswith(".install.")],
            f"the installer's folder holds the install and no working folder ({left})",
        )

    def expect_nothing(self) -> None:
        expect(
            not self.command.exists() and not self.command.is_symlink(),
            f"there is no {self.command}, nor a link of that name to nothing",
        )
        files = (
            [path for path in self.data.rglob("*") if path.is_file()] if self.data.exists() else []
        )
        expect(not files, f"no file is in the installer's folder ({files[:5]})")


def expect_refused(status: int, said: str, sentence: str) -> None:
    expect(status != 0, "the command fails")
    # Windows PowerShell breaks an error's lines at the window's width.
    said = " ".join(said.split())
    expect(FAILED in said and sentence in said, f'it says why: "{sentence}"')


# ── The account's Path in the registry (Windows) ─────────────────────────────


def account_path() -> tuple[str, int] | None:
    """The account's Path as the registry holds it, with each %NAME% in it,
    and its kind; None where it has none."""
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
        try:
            return winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            return None


def set_account_path(value: tuple[str, int] | None) -> None:
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE) as key:
        if value is None:
            with contextlib.suppress(FileNotFoundError):
                winreg.DeleteValue(key, "Path")
        else:
            winreg.SetValueEx(key, "Path", 0, value[1], value[0])


@contextlib.contextmanager
def account_path_put_back() -> Iterator[None]:
    """Whatever the proof does to the account's Path, it is as it was
    afterwards."""
    if not WINDOWS:
        yield
        return
    before = account_path()
    try:
        yield
    finally:
        set_account_path(before)


def give_account_path(kind_name: str) -> tuple[str, int]:
    """Give the account a Path of that kind (REG_EXPAND_SZ or REG_SZ) that
    has a %NAME% in it and ends in a `;`, as the Path of a real account
    can, and return it. The script is to keep it character for character."""
    import winreg

    there = account_path()
    entries = [entry for entry in (there[0] if there else "").split(";") if entry]
    theirs = r"%USERPROFILE%\a-folder-of-the-persons-own"
    if theirs not in entries:
        entries.append(theirs)
    given = (";".join(entries) + ";", getattr(winreg, kind_name))
    set_account_path(given)
    return given


def expect_account_path(wanted: tuple[str, int], what: str) -> None:
    found = account_path()
    expect(found == wanted, f"the account's Path in the registry is {what} ({found})")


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


def prove_autostart(install: Install, scratch: Path) -> Path:
    """Have the companion write its autostart entry, and return the program
    the entry starts."""
    with stage("The autostart entry names the command, which an update leaves in place"):
        # As in a new terminal, which has the commands' folder on its PATH.
        terminal = install.terminal.with_path(install.commands, on=True)
        status, said = terminal.run([str(install.command), "install"])
        expect(status == 0, f"{NAME} install writes the entry")
        wrote = re.search(r"^Wrote autostart entry: (.+)$", said, re.MULTILINE)
        expect(wrote, "it says where it wrote the entry")
        assert wrote is not None
        program = Path(autostart_program(Path(wrote.group(1).strip())))
        expect(
            os.path.normcase(program) == os.path.normcase(install.command),
            f"the entry starts {install.command}, not a file of one build ({program})",
        )
        status, said = install.terminal.run([str(program), "--version"])
        expect(status == 0 and said.startswith(f"{NAME} "), "that program is the companion")
        asked = scratch / "service-manager-asked"
        asked_for = asked.read_text(encoding="utf-8").splitlines() if asked.exists() else []
        if MACOS:
            # It asks launchd about its earlier label, and is told there is none.
            expect(
                all(line.startswith("launchctl print ") for line in asked_for),
                f"it asked only the stand-in for launchd, and unloaded nothing ({asked_for})",
            )
        elif not WINDOWS:
            expect(not asked_for, f"it ran no service manager ({asked_for})")
        return program


def prove_packaged(install: Install, build: Build, own_home: Terminal) -> None:
    with stage("What is installed is the packaged build, with its driver inside"):
        # In the account's own home folder, where macOS looks for the
        # keychain the build is asked to reach.
        status, said = own_home.run([str(install.command), "--packaged-helper", "self-check"])
        expect(status == 0, "the self-check runs")
        report, _end = json.JSONDecoder().raw_decode(said, said.index("{"))
        expect(
            report.get("packaged") is True,
            "it runs as the packaged build, on no Python of this computer",
        )
        expect(report.get("version") == build.version, f"its version is {build.version}")
        expect(
            report.get("release") == build.release,
            f"the release it was made for is {build.release or 'none'}",
        )
        driver = report.get("driver") or {}
        held = (install.folder_of(build) / "_internal" / "cua_driver" / "bin").resolve()
        found = Path(driver.get("found") or ".").resolve()
        expect(
            driver.get("inside") is True
            and driver.get("runnable") is True
            and os.path.normcase(found.parent) == os.path.normcase(held),
            f"the cua-driver it finds is inside the install, and a program ({driver})",
        )


# ── A shim that is running ───────────────────────────────────────────────────


@contextlib.contextmanager
def running_shim(install: Install, scratch: Path) -> Iterator[subprocess.Popen[bytes]]:
    """A shim started from the install that stays running: it follows an
    audit log, which nothing writes to."""
    log = scratch / "an-audit-log" / "audit.log"
    log.parent.mkdir(exist_ok=True)
    log.write_bytes(b"")
    env = {**install.terminal.env, "AUTOGPT_SHIM_AUDIT_LOG_PATH": str(log)}
    process = subprocess.Popen(
        [str(install.command), "audit", "tail"],
        env=env,
        cwd=install.terminal.folder,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Long enough to have loaded its Python and its packages.
        time.sleep(5)
        expect(
            process.poll() is None, f"a shim is running from the install (process {process.pid})"
        )
        yield process
    finally:
        process.kill()
        process.wait(timeout=60)


# ── The whole proof ──────────────────────────────────────────────────────────


def profile_of(terminal: Terminal) -> Path:
    """The profile a terminal's bash reads, where the script adds its line."""
    return Path(terminal.env["HOME"]) / (".bash_profile" if MACOS else ".bashrc")


def marked_lines(profile: Path) -> list[str]:
    if not profile.is_file():
        return []
    return [
        line for line in profile.read_text(encoding="utf-8").splitlines() if PROFILE_MARK in line
    ]


def working_folder(install: Install, name: str, *, process: int | None, hours: float) -> Path:
    """A working folder in the installer's own folder, as another run of the
    script would have left it: holding a download, naming `process` as the
    one that made it (or none), and last changed `hours` ago."""
    folder = install.data / name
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


def prove_curl_is_held_to_https(address: str, terminal: Terminal) -> None:
    """The script gives curl these options for every download it makes.
    This computer's curl has to know them, and to refuse plain HTTP under
    them, which the address served here is."""
    with stage("This computer's curl refuses plain HTTP when the script holds it to HTTPS"):
        terminal.run(["curl", "--version"])
        held = ["curl", "--proto", "=https", "--tlsv1.2", "-fsSL", f"{address}/{SCRIPT}"]
        status, said = terminal.run(held)
        expect(status == 1, f"curl refuses the address (exit status {status})")
        expect("rotocol" in said, "and says the protocol is why")


def prove_no_redirect_is_followed(
    public: Served, terminal: Terminal, build: Build, scratch: Path
) -> None:
    """Windows PowerShell follows a redirect from HTTPS to plain HTTP, and
    so does curl unless it is held to HTTPS, which it can't be for an
    address on this computer over plain HTTP. So the card's command tells
    each to follow none: a deployment serves the script itself. Here the
    address answers with a redirect to the script, which would install if
    it were followed."""
    script = FETCHED
    for host in POWERSHELLS if WINDOWS else ("sh",):
        with stage(f"The card's command follows no redirect ({host})"):
            fresh = Install(terminal.at_home(scratch / f"redirected-{host.split('.')[0]}"))
            given = fresh.terminal.having(**{ARCHIVE_SETTING: str(build.archive)})
            # The control: the same client, sent to the script itself,
            # reaches this server. One that reached nothing would ask for
            # no redirect's destination either.
            fetch = card_command(public.address).rsplit(" | ", 1)[0]
            before = public.asked.count(script)
            given.run_line(f"{fetch} | Out-Null" if WINDOWS else f"{fetch} >/dev/null", host=host)
            expect(
                public.asked.count(script) == before + 1,
                f"sent to the script itself, the command's client fetches it ({script})",
            )
            redirect = f"/redirect{script}"
            asked_before = public.asked.count(redirect)
            _status, said = given.install(public.address, host=host, path="/redirect")
            expect(
                public.asked.count(redirect) == asked_before + 1,
                f"sent to a redirect, it asks for it ({redirect})",
            )
            expect(
                public.asked.count(script) == before + 1,
                "and does not ask for where the redirect leads",
            )
            if not WINDOWS:
                # curl's own exit status is lost to the pipe, so what it
                # prints is how a person learns why nothing was installed.
                expect("curl: (47)" in said, "curl says it was given a redirect to follow")
            fresh.expect_nothing()


def prove_first_install(address: str, install: Install, build: Build) -> tuple[str, int] | None:
    """Returns, on Windows, the Path the account had before the install."""
    with stage("First install, in a terminal that has never seen the companion"):
        new_terminal = install.terminal.with_path(install.commands, on=False)
        given = give_account_path("REG_EXPAND_SZ") if WINDOWS else None
        # On Windows the script puts the folder on this window's PATH, so the
        # next command in the same window finds the companion.
        then = f"{NAME} --version" if WINDOWS else ""
        status, said = new_terminal.having(**{ARCHIVE_SETTING: str(build.archive)}).install(
            address, then=then
        )
        expect(status == 0, "the command succeeds")
        expect(f"Installed {build.says}:" in said, "it says what it installed")
        expect(
            str(install.command) in said, f"it prints the command's full path ({install.command})"
        )
        expect(build.sha256 in said, "it prints the SHA-256 of the build it was given")
        expect("restart it" not in said, "it does not speak of an executor to restart")
        expect(THEN in said, f"it says what comes next ({THEN})")
        if given is not None:
            expect("works in this window now" in said, "it says this window needs no restart")
            after = said.split(THEN, 1)[1]
            expect(build.says in after, "the next command in that window found it")
            expect_account_path(
                (f"{install.commands};{given[0]}", given[1]),
                "the folder, then what was there character for character, of the same kind",
            )
        else:
            profile = profile_of(install.terminal)
            expect("Open a new terminal" in said, "it says a new terminal is needed")
            expect(str(profile) in said, f"and names the profile it changed ({profile})")
            expect(len(marked_lines(profile)) == 1, "that profile has the line, once")
            found = install.terminal.having(PATH="/usr/bin:/bin").run_line(
                f'. "{profile}"; command -v {NAME}'
            )
            expect(
                found[1].strip() == str(install.command),
                "a shell that reads the profile finds the command",
            )
            line = 'export PATH="$HOME/.local/bin:$PATH"'
            expect(
                f"\n  {line}\n" in said,
                "it prints the line that puts the folder on PATH in this terminal",
            )
            found = install.terminal.having(PATH="/usr/bin:/bin").run_line(
                f"{line}; command -v {NAME}"
            )
            expect(
                found[1].strip() == str(install.command),
                "a terminal that runs the line finds the command, with no new terminal",
            )
        install.expect_is(build)
        install.expect_tidy()
        return given


def prove_second_run(address: str, install: Install, build: Build) -> None:
    with stage("Second run, in a terminal that has the folder on its PATH: nothing changes"):
        # Folders of other runs: one whose process is alive (this proof's
        # own) and looks three days old, one whose process has gone and is
        # new, and two that name no process, new and two hours old.
        at_work = working_folder(install, ".install.at-work", process=os.getpid(), hours=72)
        ended = working_folder(install, ".install.ended", process=ended_process(), hours=0)
        starting = working_folder(install, ".install.starting", process=None, hours=0)
        killed = working_folder(install, ".install.killed", process=None, hours=2)
        program = install.folder_of(build) / PROGRAM
        before = (install.command.lstat(), program.stat(), account_path() if WINDOWS else None)
        terminal = install.terminal.with_path(install.commands, on=True)
        status, said = terminal.having(**{ARCHIVE_SETTING: str(build.archive)}).install(
            address, host=POWERSHELLS[1]
        )
        expect(status == 0, "the command succeeds again")
        expect(f"{build.says} is already installed:" in said, "it says the build is in place")
        expect("Installing the build" not in said, "it unpacks nothing")
        expect("restart it" not in said, "it does not ask for a restart")
        expect("no new" in said, "it says no new terminal is needed")
        after = (install.command.lstat(), program.stat(), account_path() if WINDOWS else None)
        expect(
            [(found.st_ino, found.st_mtime_ns, found.st_size) for found in before[:2]]
            == [(found.st_ino, found.st_mtime_ns, found.st_size) for found in after[:2]],
            "the command and the program are the files they were",
        )
        if WINDOWS:
            expect(before[2] == after[2], "the account's Path is as it was")
        else:
            expect(
                len(marked_lines(profile_of(install.terminal))) == 1,
                "the profile has the line once",
            )
        expect(
            (at_work / "download").is_file(),
            "a folder whose run is alive is left, though it looks three days old",
        )
        expect(not ended.exists(), "a folder whose run has ended is removed, though it is new")
        expect((starting / "download").is_file(), "a new folder that names no run is left")
        expect(not killed.exists(), "a two-hour-old folder that names no run is removed")
        shutil.rmtree(at_work)
        shutil.rmtree(starting)
        install.expect_is(build)
        install.expect_tidy()


def prove_updates(
    address: str,
    install: Install,
    first: Build,
    second: Build,
    third: Build,
    program: Path,
    scratch: Path,
) -> None:
    """An update to `second`, then to `third`: two more archives of the same
    build, with one byte of the licence changed in each."""
    with stage("An update to another build moves the command to it"):
        with contextlib.ExitStack() as still_running:
            if not WINDOWS:
                # Started from the first build, and left running across the update.
                shim = still_running.enter_context(running_shim(install, scratch))
            status, said = install.terminal.having(
                **{ARCHIVE_SETTING: str(second.archive)}
            ).install(address)
            expect(status == 0, "the command succeeds")
            expect(f"Installed {second.says}:" in said, "it says what it installed")
            expect(RESTART_IT in said, "it says to restart what is running")
            install.expect_is(second)
            if not WINDOWS:
                expect(
                    install.builds()
                    == sorted(path.parent.name for path in map(install.folder_of, (first, second))),
                    f"the build the command named before is kept beside the new one ({install.builds()})",
                )
                install.expect_whole(first)
                expect(
                    shim.poll() is None, "and the shim that was started from it is still running"
                )
        status, said = install.terminal.run([str(program), "--version"])
        expect(
            status == 0 and said.strip() == second.says,
            "the autostart entry's program still starts the companion",
        )
        if not WINDOWS:
            expect(
                Path(os.path.realpath(program)) == (install.folder_of(second) / NAME).resolve(),
                "and it is the new build that it starts",
            )
        install.expect_tidy()

    with stage("A second update drops the build before the last"):
        status, said = install.terminal.having(**{ARCHIVE_SETTING: str(third.archive)}).install(
            address, host=POWERSHELLS[1]
        )
        expect(status == 0, "the command succeeds")
        install.expect_is(third)
        if not WINDOWS:
            expect(
                install.builds()
                == sorted(path.parent.name for path in map(install.folder_of, (second, third))),
                f"the first build is gone, and the one before this is kept ({install.builds()})",
            )
        install.expect_tidy()


def prove_update_while_running(
    address: str, install: Install, there: Build, newer: Build, scratch: Path
) -> None:
    """Windows keeps one folder for the executor, and replaces it whole by
    renaming it away. It refuses the rename while a program runs from it."""
    with stage("An update while the executor is running is refused, and changes nothing"):
        with running_shim(install, scratch) as shim:
            status, said = install.terminal.having(**{ARCHIVE_SETTING: str(newer.archive)}).install(
                address
            )
            expect_refused(status, said, "could not be replaced, and nothing has changed")
            expect("stop the executor" in " ".join(said.split()), "it says to stop the executor")
            expect(shim.poll() is None, "the shim is still running")
            install.expect_is(there)
            install.expect_tidy()
    with stage("With the executor stopped, the same update goes through"):
        status, said = install.terminal.having(**{ARCHIVE_SETTING: str(newer.archive)}).install(
            address
        )
        expect(status == 0, "the command succeeds")
        install.expect_is(newer)
        install.expect_tidy()


def prove_refusals(address: str, install: Install, there: Build, scratch: Path) -> None:
    terminal = install.terminal
    given = terminal.having(**{ARCHIVE_SETTING: str(there.archive)})

    if not WINDOWS:
        for option in ("--computer-use", "--no-computer-use"):
            with stage(f"An option the script does not have is refused: {option}"):
                status, said = given.install(address, option)
                expect_refused(status, said, f'"{option}" is not an option of this installer')

    # Before anything is downloaded: each would otherwise go into an address.
    for named in ("../../elsewhere", "v1.0 beta", "-v1.0", "releases/v1.0", "v1.0;id"):
        with stage(f"A release named by what is no tag is refused: {named}"):
            status, said = terminal.having(**{RELEASE_SETTING: named}).install(address)
            expect_refused(status, said, "which is not a release's tag")
            # With a build given as well, which would otherwise be installed.
            status, said = given.having(**{RELEASE_SETTING: named}).install(
                address, host=POWERSHELLS[1]
            )
            expect_refused(status, said, "which is not a release's tag")

    with stage("With a release named and a build given, the build is what is installed"):
        status, said = given.having(**{RELEASE_SETTING: "a-release-that-is-not-there"}).install(
            address
        )
        expect(status == 0, "the command succeeds, and so asked for no release")
        expect(
            "AUTOGPT_SHIM_INSTALL_RELEASE is set as well (a-release-that-is-not-there) and "
            "was not used" in " ".join(said.split()),
            "it says the release was not used",
        )

    for title, named in (
        ("a file that is not there", str(scratch / "nowhere" / there.name)),
        ("an address", f"https://example.com/{there.name}"),
    ):
        with stage(f"A build that is not a file on this computer is refused: {title}"):
            status, said = terminal.having(**{ARCHIVE_SETTING: named}).install(address)
            expect_refused(status, said, "which is not a file on this computer")

    others = scratch / "other-names"
    others.mkdir()
    suffix = ".zip" if WINDOWS else ".tar.gz"
    for name in (
        next(name for name in map(archive_name, TARGETS) if name != there.name),
        f"build{suffix}",
        # As a build was named while its name carried a version.
        f"{NAME}-{there.version}-{this_target()}{suffix}",
    ):
        with stage(f"A file that is not named as this computer's build is refused: {name}"):
            shutil.copyfile(there.archive, others / name)
            status, said = terminal.having(**{ARCHIVE_SETTING: str(others / name)}).install(address)
            expect_refused(status, said, "a build for this computer is named")

    if WINDOWS:
        for processor in ("ARM64", "x86"):
            with stage(f"A processor with no build is refused: {processor}"):
                other = {**given.env, "PROCESSOR_ARCHITECTURE": processor}
                other.pop("PROCESSOR_ARCHITEW6432", None)
                status, said = Terminal(other, terminal.folder).install(address)
                expect_refused(status, said, f"has no build for Windows on {processor}")
                expect(MANUAL_INSTALL in " ".join(said.split()), "and it gives the pipx way")

    not_a_program = (
        b"MZ this is not a program\r\n"
        if WINDOWS
        else b"#!/bin/sh\necho 'it does not start' >&2\nexit 127\n"
    )
    for title, archive, sentence in (
        (
            "A build that does not start on this computer",
            stand_in_build(scratch / "does-not-start", there, program=not_a_program, driver=True),
            "does not start on this computer",
        ),
        (
            "An archive without the driver",
            stand_in_build(scratch / "no-driver", there, program=not_a_program, driver=False),
            f"does not hold {INSTALLS} as this installer knows it",
        ),
        (
            "An archive without the program",
            stand_in_build(scratch / "no-program", there, program=None, driver=True),
            f"does not hold {INSTALLS} as this installer knows it",
        ),
    ):
        with stage(f"{title} is refused"):
            status, said = terminal.having(**{ARCHIVE_SETTING: str(archive)}).install(address)
            expect_refused(status, said, sentence)
            if "start" in sentence:
                expect(MANUAL_INSTALL in " ".join(said.split()), "and it gives the pipx way")

    broken = scratch / "not-an-archive" / there.name
    broken.parent.mkdir()
    broken.write_bytes(b"not an archive\n" * 100)
    with stage("A file that cannot be unpacked is refused"):
        status, said = terminal.having(**{ARCHIVE_SETTING: str(broken)}).install(address)
        expect_refused(status, said, "could not unpack")

    with stage("The install that was there is untouched by all of it"):
        install.expect_is(there)
        install.expect_tidy()


# ── The command that goes on to connect ──────────────────────────────────────


def prove_connect(address: str, install: Install, there: Build, scratch: Path) -> None:
    """The card's command as it connects the computer (macOS and Linux):
    the installer hands on to the build, with the addresses it was given.
    An address after the command goes in the deployment's place, and the
    one of the two that was left out stays the deployment's.

    As far as that goes with no AutoGPT to sign in to. The build refuses an
    address it can't connect to, before it signs anything in. And with no
    keychain, which is this proof's own environment on Linux, it signs
    nothing in and starts nothing. Past that it would open a browser and
    wait for a person, so a Mac, which has a keychain, stops before that."""
    given = install.terminal.having(**{ARCHIVE_SETTING: str(there.archive)})
    asked = scratch / "service-manager-asked"

    def asked_for() -> list[str]:
        return asked.read_text(encoding="utf-8").splitlines() if asked.exists() else []

    with stage("The installer by its own address, with nothing after it, connects to nothing"):
        # The command a setup card from before the one command gives, for
        # every deployment: the installer itself, and then commands of its
        # own to sign in and start. Which AutoGPT is never the installer's
        # to choose, so with no address it installs and does no more.
        before = asked_for()
        status, said = given.run_line(
            f"curl -fsSL --max-redirs 0 '{address}/local-pc/install.sh' | sh"
        )
        said = " ".join(said.split())
        expect(status == 0, f"the command succeeds ({status})")
        expect(f"{there.says} is already installed:" in said, "the install is as it was")
        expect(
            said.endswith("Next, go back to AutoGPT and run the sign-in command it shows."),
            "it ends by sending the person back to AutoGPT, and nothing of the build follows",
        )
        expect(asked_for() == before, "no service manager was asked anything")
        install.expect_is(there)
        install.expect_tidy()
    with stage("The command hands the build the addresses, and the build refuses one it can't use"):
        before = asked_for()
        status, said = given.install(
            address,
            "--platform-url",
            "http://autogpt.example",
            "--platform-oauth-url",
            "https://autogpt.example/auth",
        )
        said = " ".join(said.split())
        expect(f"{there.says} is already installed:" in said, "the install is as it was")
        expect(
            "--platform-url is not an address AutoGPT can connect to" in said,
            "the build names the option whose address it refuses",
        )
        expect(status == 78, f"the command ends as the build does for it (78, not {status})")
        expect(
            "go back to AutoGPT" not in said and THEN not in said,
            "it sends the person to no next step",
        )
        expect(asked_for() == before, "no service manager was asked anything")
        install.expect_is(there)
        install.expect_tidy()
    if MACOS:
        return
    with stage("With no keychain, nothing is signed in and nothing is started"):
        before = asked_for()
        # No keychain, whatever the shell this proof is run from says of
        # one: a PYTHON_KEYRING_BACKEND of its own reaches the build, and
        # one that keeps nothing and refuses nothing (keyring's `null`)
        # answers that no sign-in is kept, which sends the build on to a
        # sign-in nobody is there to make.
        no_keychain = given.having(PYTHON_KEYRING_BACKEND="keyring.backends.fail.Keyring")
        status, said = no_keychain.install(address, "--platform-url", "https://autogpt.example")
        said = " ".join(said.split())
        expect(
            "No keychain can be reached from this terminal, and one is where AutoGPT keeps its "
            "sign-in." in said,
            "the build says what keeps it from signing in",
        )
        expect(
            "Whether it is signed in can't be read until the keychain can be" in said,
            "and what is true of the computer",
        )
        # The address this run gave, and for the one it did not give the
        # deployment's own: never one the program would choose by itself.
        expect(
            f"--platform-url https://autogpt.example --platform-oauth-url {address}/auth connect"
            in said,
            "and the command that goes on from there: for the address it was given, with the "
            "deployment's own sign-in pages",
        )
        expect(status == 1, f"the command ends with 1 (not {status})")
        looked = asked_for()[len(before) :]
        # Asked twice, and only asked: when the run begins, and once more
        # for what it says of the computer after the keychain's answer,
        # which a keychain can take a minute to give.
        expect(
            looked
            == [
                "systemctl --user show "
                "--property=ActiveState,UnitFileState,NeedDaemonReload,MainPID autogpt-shim.service"
            ]
            * 2,
            "the service manager was asked what it has of AutoGPT, at the start and for the "
            f"last lines, and told nothing ({looked})",
        )
        install.expect_is(there)
        install.expect_tidy()
    with stage("With nothing after it, the command connects to the AutoGPT that served it"):
        # The command as the card gives it, and no word after it: the
        # deployment's own two addresses reach the build, and no other.
        status, said = no_keychain.run_line(card_command(address))
        said = " ".join(said.split())
        expect(
            "No keychain can be reached from this terminal, and one is where AutoGPT keeps its "
            "sign-in." in said,
            "the build was handed on to, and says what keeps it from signing in",
        )
        expect(
            f"--platform-url {ROOT_COMMAND_BACKEND} --platform-oauth-url {address}/auth connect"
            in said,
            "the command it gives to go on names the deployment that served the command: "
            f"its backend ({ROOT_COMMAND_BACKEND}) and its sign-in pages ({address}/auth)",
        )
        expect(
            "agpt.co" not in said,
            "and nothing it says names the hosted AutoGPT",
        )
        expect(status == 1, f"the command ends with 1 (not {status})")
        install.expect_is(there)
        install.expect_tidy()


# A program that starts from a run's working folder and from nowhere else:
# what a rule of the computer that allows programs by their folder makes of
# a build. In C#, which every Windows can compile.
_STARTS_ONLY_IN_A_WORKING_FOLDER = r"""
class StandIn
{
    static int Main()
    {
        string here = System.Reflection.Assembly.GetExecutingAssembly().Location;
        if (here.Contains("\\.install."))
        {
            System.Console.WriteLine("autogpt-shim 0.0.0");
            return 0;
        }
        System.Console.Error.WriteLine("it does not start from here");
        return 1;
    }
}
"""


def starts_only_in_a_working_folder(folder: Path) -> bytes:
    """That program, compiled with the C# compiler Windows comes with."""
    folder.mkdir()
    source, program = folder / "stand-in.cs", folder / "stand-in.exe"
    source.write_text(_STARTS_ONLY_IN_A_WORKING_FOLDER, encoding="ascii")
    windows = Path(os.environ.get("WINDIR") or r"C:\Windows")
    compilers = sorted((windows / "Microsoft.NET" / "Framework64").glob("v4*/csc.exe"))
    if not compilers:
        raise SystemExit(f"NOT PROVED: {windows} has a C# compiler to make a stand-in with")
    made = subprocess.run(
        [str(compilers[-1]), "/nologo", "/target:exe", f"/out:{program}", str(source)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if made.returncode != 0 or not program.is_file():
        raise SystemExit(
            f"NOT PROVED: the stand-in compiles ({made.stdout[-600:]} {made.stderr[-600:]})"
        )
    return program.read_bytes()


def prove_a_build_that_does_not_start_in_place_is_taken_out(
    address: str, install: Install, there: Build, scratch: Path
) -> None:
    """Windows. The script runs a build from where it unpacked it before it
    touches the install, and again from the install's place. One that
    starts from the first and not from the second comes out again, and the
    install that was there goes back."""
    program = starts_only_in_a_working_folder(scratch / "stand-in-program")
    archive = stand_in_build(scratch / "starts-elsewhere", there, program=program, driver=True)
    given = {ARCHIVE_SETTING: str(archive)}

    with stage("A build that does not start from the install's place is taken out again"):
        fresh = Install(install.terminal.at_home(scratch / "taken-out"))
        status, said = fresh.terminal.having(**given).install(address)
        expect_refused(status, said, "does not start from there")
        said = " ".join(said.split())
        expect("it does not start from here" in said, "it quotes what the program said")
        expect("so it was taken out again. Nothing was installed." in said, "it says what is left")
        fresh.expect_nothing()

    with stage("Over an install, that build is taken out and the install is put back"):
        status, said = install.terminal.having(**given).install(address, host=POWERSHELLS[1])
        expect_refused(status, said, "does not start from there")
        expect(
            "The install that was there is back in place." in " ".join(said.split()),
            "it says the install that was there is back",
        )
        install.expect_is(there)
        install.expect_tidy()


def prove_a_command_of_their_own_is_kept(
    address: str, terminal: Terminal, build: Build, scratch: Path
) -> None:
    """pipx and uv put their `autogpt-shim` in ~/.local/bin as well."""
    with stage("A command this installer did not make is not replaced"):
        theirs = Install(terminal.at_home(scratch / "theirs"))
        theirs.commands.mkdir(parents=True)
        theirs.command.write_text("#!/bin/sh\necho theirs\n", encoding="utf-8")
        status, said = theirs.terminal.having(**{ARCHIVE_SETTING: str(build.archive)}).install(
            address
        )
        expect_refused(status, said, "is not an install this command made")
        expect(f"pipx uninstall {COMPANION}" in said, "it says how to remove a pipx install")
        expect(
            theirs.command.read_text(encoding="utf-8") == "#!/bin/sh\necho theirs\n",
            "their file is as it was",
        )
        expect(not theirs.data.exists(), "and nothing was unpacked")


class Downloads:
    """Where the script downloads from in this proof: repositories' releases
    that are folders on this computer.

    On macOS and Linux a stand-in for curl, first on the terminal's PATH,
    hands their files out, and the script is the one a deployment serves.
    On Windows a server on this computer does, and the script is a copy
    whose one line for a fork names that server: Invoke-WebRequest is the
    script's own."""

    def __init__(self, scratch: Path, tidy: contextlib.ExitStack) -> None:
        self.root = scratch / "repositories"
        self.root.mkdir()
        self.logs = scratch / "downloads-asked"
        self.logs.mkdir()
        self.stand_ins = scratch / "stand-in-curl"
        self.server: Served | None = None
        if WINDOWS:
            self.server = tidy.enter_context(served(self.root))
        else:
            stand_in_curl(self.stand_ins, real=shutil.which("curl"))

    def out_of_reach(self, terminal: Terminal) -> Terminal:
        """`terminal` with no release in reach, GitHub's own included: on
        macOS and Linux the stand-in for curl answers for GitHub, and has
        nothing to answer with."""
        if WINDOWS:
            return terminal
        return terminal.with_path(self.stand_ins, on=True)

    def repository(self, name: str) -> Path:
        """The releases of a repository, which has none yet."""
        releases = self.root / name / "releases"
        (releases / "latest" / "download").mkdir(parents=True)
        return releases

    def stalled(self) -> Path:
        """The releases of a repository that never answers."""
        releases = self.repository(STALLED)
        (releases / "stalled").write_text("Nothing arrives.\n", encoding="utf-8")
        return releases

    def dropping_once(self, name: str) -> Path:
        """The releases of a repository with no downloads yet, which closes
        the connection the first time its list of checksums is asked for.
        (The server's doing, so on Windows only.)"""
        releases = self.repository(name)
        (releases / "latest" / "download" / f"{SUMS}{DROPPED}").write_text(
            "Closed once.\n", encoding="utf-8"
        )
        return releases

    @contextlib.contextmanager
    def reaching(
        self, releases: Path | None, terminal: Terminal, address: str
    ) -> Iterator[tuple[Terminal, str]]:
        """A terminal, and the address of the scripts, for a run that
        downloads from `releases`: or, with none, from a place that can't
        be reached."""
        if self.server is not None:
            # Nothing listens on port 1, so a download is refused at once.
            there = "https://127.0.0.1:1/releases"
            if releases is not None:
                there = f"{self.server.address}/{releases.parent.name}/releases"
            with served_changed(downloading_from(there)) as changed:
                yield terminal, changed
            return
        settings = {"STAND_IN_LOG": str(self._log(releases))}
        if releases is not None:
            settings["STAND_IN_RELEASES"] = str(releases)
        yield self.out_of_reach(terminal).having(**settings), address

    def _log(self, releases: Path | None) -> Path:
        return self.logs / (releases.parent.name if releases is not None else "nowhere")

    def fetched(self, releases: Path, name: str) -> int:
        """How many times the file `name` was asked for, of any release of
        that repository."""
        if self.server is not None:
            return self.server.fetched(name, under=f"/{releases.parent.name}/")
        return len(
            [
                call
                for call in curl_calls(self._log(releases))
                if "/releases/" in call[-1] and call[-1].rsplit("/", 1)[-1] == name
            ]
        )


def prove_curl_tells_a_missing_file_from_a_failure(address: str, terminal: Terminal) -> None:
    """install.sh asks curl for the answer's status, to tell a release that
    has no download from a GitHub it can't reach. This computer's curl has
    to give it, and to know the options that set how long it waits. (The
    script also holds it to HTTPS, which the address served here is not.)"""
    with stage("This computer's curl says when a file is not there, and knows the time limits"):
        limits = " ".join(CURL_LIMITS)
        missing = f"{address}/local-pc/no-such-file"
        status, said = terminal.run_line(
            f"code=$(curl -fsSL {limits} -o /dev/null -w '%{{http_code}}' '{missing}' 2>/dev/null); "
            'echo "status $? answer $code"'
        )
        expect(
            "status 22 answer 404" in said, "for a file that is not there: status 22, answer 404"
        )
        status, said = terminal.run_line(
            f"code=$(curl -fsSL {limits} -o /dev/null -w '%{{http_code}}' '{address}/{SCRIPT}' "
            '2>/dev/null); echo "status $? answer $code"'
        )
        expect("status 0 answer 200" in said, "for one that is: status 0, answer 200")


def prove_downloads(
    downloads: Downloads, address: str, terminal: Terminal, build: Build, scratch: Path
) -> tuple[Install, Build]:
    """The script with nothing overridden: it reads the newest release's
    list of checksums, downloads this computer's archive, holds it to the
    list and installs it. The account's home folder has a space and other
    alphabets in its name. Returns the install, and the build it holds at
    the end."""
    install = Install(terminal.at_home(scratch / "Jürgen 山田's home"))
    if WINDOWS:
        give_account_path("REG_SZ")
    looking = f"Looking for {INSTALLS} in"
    downloading = f"Downloading {INSTALLS} for this computer ({this_target()})"

    with stage("A release that cannot be reached is refused, and nothing is left behind"):
        with downloads.reaching(None, install.terminal, address) as (reaching, script):
            status, said = reaching.install(script)
        expect_refused(status, said, "could not download")
        expect("can reach github.com" in " ".join(said.split()), "it says what to check")
        install.expect_nothing()

    stalled = downloads.stalled()
    for host in POWERSHELLS if WINDOWS else ("sh",):
        with stage(f"A connection that never answers is given up, with the same message ({host})"):
            started = time.monotonic()
            with downloads.reaching(stalled, install.terminal, address) as (reaching, script):
                status, said = reaching.install(script, host=host)
            waited = time.monotonic() - started
            expect_refused(status, said, "could not download")
            expect("can reach github.com" in " ".join(said.split()), "it says what to check")
            expect(waited < 240, f"it gave up, after {waited:.0f} s")
            expect(downloads.fetched(stalled, SUMS) >= 1, "it had asked for the list of checksums")
            install.expect_nothing()

    empty = downloads.repository("no-downloads-yet")
    for host in POWERSHELLS if WINDOWS else ("sh",):
        with stage(
            f"A newest release with no downloads yet is told from one out of reach ({host})"
        ):
            with downloads.reaching(empty, install.terminal, address) as (reaching, script):
                status, said = reaching.install(script, host=host)
            expect_refused(status, said, f"the newest AutoGPT release has {NO_DOWNLOAD} yet")
            expect(
                "arrive a few minutes after it is published" in " ".join(said.split()),
                "it says the downloads arrive shortly after a release",
            )
            expect(
                "can reach github.com" not in " ".join(said.split()),
                "and does not send the person to check their network",
            )
            expect(
                "returned error: 404" not in said,
                "nor shows the downloader's own error beside the script's words",
            )
            install.expect_nothing()

        with stage(f"A named release with no downloads is said to have none ({host})"):
            named = install.terminal.having(**{RELEASE_SETTING: "v0.0.0-not-there"})
            with downloads.reaching(empty, named, address) as (reaching, script):
                status, said = reaching.install(script, host=host)
            expect_refused(status, said, f"the release v0.0.0-not-there has {NO_DOWNLOAD}")
            install.expect_nothing()

    # Windows PowerShell now and then loses the connection on GitHub's
    # redirect from a release's address, and the next try goes through. The
    # answer here is the one that was met for real: no downloads yet.
    for number, host in enumerate(POWERSHELLS if WINDOWS else ()):
        dropping = downloads.dropping_once(f"drops-once-{number}")
        with stage(f"A connection that is closed once is tried again ({host})"):
            with downloads.reaching(dropping, install.terminal, address) as (reaching, script):
                status, said = reaching.install(script, host=host)
            expect_refused(status, said, f"the newest AutoGPT release has {NO_DOWNLOAD} yet")
            expect(
                "can reach github.com" not in " ".join(said.split()),
                "and does not send the person to check their network",
            )
            expect(downloads.fetched(dropping, SUMS) == 2, "the list was asked for a second time")
            install.expect_nothing()

    # Another archive of the same build, as an earlier release's would be.
    earlier = build.changed(scratch / "earlier-build", b"e")

    wrong = downloads.repository("wrong-checksum")
    attach(wrong, "v1", build.archive, lines=[f"{earlier.sha256}  {build.name}"])
    with stage("A download that does not match the list of checksums is refused and removed"):
        with downloads.reaching(wrong, install.terminal, address) as (reaching, script):
            status, said = reaching.install(script)
        expect_refused(status, said, "does not match the SHA-256 that the newest AutoGPT release")
        said = " ".join(said.split())
        expect(f"expected {earlier.sha256}, got {build.sha256}" in said, "it gives both")
        expect("it was removed and nothing was installed" in said, "it says so")
        expect(downloads.fetched(wrong, build.name) == 1, "the build was downloaded once")
        expect(
            downloads.fetched(wrong, SUMS) == 2,
            "the list was read a second time before the download was refused",
        )
        install.expect_nothing()

    newest = downloads.repository("newest")
    attach(newest, "v2", build.archive)
    with stage("The newest release's build is downloaded, checked and installed"):
        given = account_path() if WINDOWS else None
        with downloads.reaching(newest, install.terminal, address) as (reaching, script):
            status, said = reaching.with_path(install.commands, on=False).install(script)
        expect(status == 0, "the command succeeds")
        expect(f"{looking} the newest AutoGPT release..." in said, "it says where it looks")
        expect(downloading in said, "it says what it downloads")
        expect(f"Installed {build.says}:" in said, "it says what it installed")
        expect(downloads.fetched(newest, SUMS) == 1, "the list of checksums was read once")
        expect(downloads.fetched(newest, build.name) == 1, "the build was downloaded once")
        install.expect_is(build)
        install.expect_tidy()
        if given is not None:
            expect_account_path(
                (f"{install.commands};{given[0]}", given[1]),
                "the folder, then what was there, still as REG_SZ",
            )

    with stage("The command again reads the list of checksums and downloads nothing else"):
        with downloads.reaching(newest, install.terminal, address) as (reaching, script):
            status, said = reaching.install(script, host=POWERSHELLS[1])
        expect(status == 0, "the command succeeds")
        expect(f"{build.says} is already installed:" in " ".join(said.split()), "it says so")
        expect(downloading not in said, "it says nothing of a download")
        expect(downloads.fetched(newest, SUMS) == 2, "the list was read once more")
        expect(downloads.fetched(newest, build.name) == 1, "the build was not downloaded again")
        install.expect_is(build)

    # A release published between the script's two requests: the first is
    # answered with the list of the release before, whose build this
    # computer does not have, and the second with the new release's build.
    before = hashlib.sha256(b"the build of the release before").hexdigest()
    straddled = downloads.repository("published-meanwhile")
    attach(straddled, "v3", earlier.archive, lines_at_first=[f"{before}  {build.name}"])
    with stage("A list of checksums from the release before is settled by a second look"):
        with downloads.reaching(straddled, install.terminal, address) as (reaching, script):
            status, said = reaching.install(script)
        expect(status == 0, "the command succeeds")
        expect(f"Installed {earlier.says}:" in said, "it says what it installed")
        expect(downloads.fetched(straddled, earlier.name) == 1, "the build was downloaded once")
        expect(downloads.fetched(straddled, SUMS) == 2, "the list was read twice")
        install.expect_is(earlier)
        if not WINDOWS:
            expect(
                install.builds() == sorted([build.sha256[:12], earlier.sha256[:12]]),
                f"each build's folder is named by the start of its SHA-256 ({install.builds()})",
            )
        install.expect_tidy()
    return install, earlier


def prove_release(address: str, terminal: Terminal, tag: str, *, made_for: bool = True) -> None:
    """Install the release `tag` by naming it, with the card's command, in
    an account that has no install; run what was installed; and remove it.

    The release workflow runs this against GitHub once a release has its
    downloads, with a terminal that has nothing overridden. The proof of a
    build runs it against a release on this computer."""
    install = Install(terminal)
    named = terminal.having(**{RELEASE_SETTING: tag})
    with stage(f"The release {tag} is installed by naming it"):
        started = time.monotonic()
        status, said = named.with_path(install.commands, on=False).install(address)
        expect(status == 0, f"the command succeeds ({time.monotonic() - started:.0f} s)")
        expect(
            f"Looking for {INSTALLS} in the release {tag}..." in said,
            "it says which release it looks in",
        )
        answer = install.version()
        expect(f"Installed {answer}:" in " ".join(said.split()), f"it says it installed {answer}")
        if made_for:
            expect(
                answer.endswith(f" ({tag})"),
                f"what is installed says it is that release's build ({answer})",
            )
        install.expect_tidy()
        print(f"  the install: {folder_size(install.data) / 1e6:.0f} MB in {install.data}")

    with stage("The command again installs nothing"):
        status, said = named.install(address, host=POWERSHELLS[1])
        expect(status == 0, "the command succeeds")
        expect(f"{answer} is already installed:" in " ".join(said.split()), "it says so")

    with stage("autogpt-shim doctor runs, and says which shim it is"):
        there = terminal.with_path(install.commands, on=True)
        status, said = there.run([str(install.command), "doctor"])
        print(f"  observed: doctor's exit status is {status}", flush=True)
        expect("Traceback" not in said, "doctor ends without an error of its own")
        which = [line for line in said.splitlines() if line.startswith("[INFO] autogpt-shim")]
        expect(
            len(which) == 1 and which[0].rstrip().endswith(f"  {answer.removeprefix(f'{NAME} ')}"),
            f"it names the shim as --version does ({which})",
        )
    prove_removal(install)


def readme_commands(language: str, marker: str) -> str:
    """The README's block of `language` commands that has `marker` in it."""
    for block in README.read_text(encoding="utf-8").split("```")[1::2]:
        tag, _, commands = block.partition("\n")
        if tag.strip() == language and marker in commands:
            return commands.strip()
    raise SystemExit(f"NOT PROVED: the README has {language} commands with {marker!r}")


def prove_removal(install: Install, *, entry: Path | None = None) -> None:
    """Remove the install with the commands the README gives. What stays is
    what the README says stays: the line in the shell's profile, and the
    autostart entry, which is `autogpt-shim uninstall`'s to remove."""
    with stage(f"The README's commands remove the install in {install.data}"):
        commands = readme_commands(
            *(("powershell", "Remove-Item") if WINDOWS else ("bash", f".local/share/{COMPANION}"))
        )
        status, _said = install.terminal.run_line(commands)
        expect(status == 0, "the commands succeed")
        expect(
            not install.command.exists() and not install.command.is_symlink(),
            f"{install.command} is gone",
        )
        expect(not install.data.exists(), f"{install.data} is gone")
        if WINDOWS:
            found = account_path()
            expect(
                found is not None and str(install.commands) not in found[0].split(";"),
                f"the account's Path no longer names the folder ({found})",
            )
            return
        home = Path(install.terminal.env["HOME"])
        kept = {profile_of(install.terminal), entry}
        left = [
            path
            for path in home.rglob("*")
            if (path.is_file() or path.is_symlink()) and path not in kept
        ]
        expect(not left, f"no other file is left in the home folder ({left[:5]})")


def scrubbed(env: dict[str, str]) -> dict[str, str]:
    """`env` as a terminal that knows nothing of the companion: none of its
    settings, a bash for a shell, and none of the folders an XDG variable
    would send the script to."""
    kept = {
        name: value
        for name, value in env.items()
        if not name.upper().startswith(("AUTOGPT_SHIM_", "XDG_")) and name != "ZDOTDIR"
    }
    if not WINDOWS:
        kept["SHELL"] = "/bin/bash"
    return kept


def prove_build(public: Served, archive: Path, scratch: Path, tidy: contextlib.ExitStack) -> None:
    address = public.address
    own_home, at_home, folder, marker = hostile_environment(scratch)
    downloads = Downloads(scratch, tidy)
    # No release is in reach of this terminal: where the script is given no
    # build, it has nothing to download.
    terminal = downloads.out_of_reach(Terminal(scrubbed(at_home), folder))
    install = Install(terminal)
    first = Build(archive)
    print(
        f"{first.name}: {first.archive.stat().st_size / 1e6:.1f} MB, sha256 {first.sha256}",
        flush=True,
    )
    with stage("Two more builds: the same archive with one byte of its licence changed"):
        second = first.changed(scratch / "second-build", b"2")
        third = first.changed(scratch / "third-build", b"3")
        for build in (second, third):
            print(f"  {build.archive}: sha256 {build.sha256}", flush=True)

    # The account's own home folder, with the same traps for a Python.
    own = Terminal(scrubbed(own_home), folder)
    prove_no_redirect_is_followed(public, terminal, first, scratch)
    if not WINDOWS:
        prove_curl_is_held_to_https(address, terminal)
        prove_curl_tells_a_missing_file_from_a_failure(address, terminal)
    had = prove_first_install(address, install, first)
    prove_packaged(install, first, own)
    prove_second_run(address, install, first)
    program = prove_autostart(install, scratch)
    prove_updates(address, install, first, second, third, program, scratch)
    there = third
    if WINDOWS:
        prove_update_while_running(address, install, third, first, scratch)
        there = first
    prove_refusals(address, install, there, scratch)
    if not WINDOWS:
        prove_connect(address, install, there, scratch)
    if WINDOWS:
        prove_a_build_that_does_not_start_in_place_is_taken_out(address, install, there, scratch)
    else:
        prove_a_command_of_their_own_is_kept(address, terminal, first, scratch)
    downloaded, held = prove_downloads(downloads, address, terminal, first, scratch)
    prove_packaged(downloaded, held, own)
    observe_autostart(downloaded)
    for made in (install, downloaded):
        prove_removal(made, entry=autostart_entry(made))
    # What the release workflow runs against GitHub, here against a release
    # on this computer: the same build, made for that release.
    tag = "autogpt-platform-beta-v9.9.9"
    tagged = first.made_for(scratch / "build-made-for-a-release", tag)
    released = downloads.repository("with-a-named-release")
    attach(released, tag, tagged.archive, newest=False)
    with downloads.reaching(released, terminal.at_home(scratch / "release-home"), address) as (
        reaching,
        script,
    ):
        prove_release(script, reaching, tag)
    if had is not None:
        import winreg

        with stage("The account's Path is what it was before the first install"):
            # As text, though the second install was made with it as REG_SZ.
            expect_account_path((had[0], winreg.REG_SZ), "the text it had, with its %NAME%")
    with stage("Nothing of this machine's Python was used"):
        expect(not marker.exists(), "none of the traps set for a Python of this machine ran")


def observe_autostart(install: Install) -> None:
    """Not part of the proof: what `autogpt-shim install` does for an
    account whose home folder has a space and other alphabets in its name.
    It prints the entry's path, which is the shim's own business, and here
    its output goes to a pipe and not to a terminal."""
    with stage("Observed, and not required: the autostart entry for that home folder"):
        terminal = install.terminal.with_path(install.commands, on=True)
        status, said = terminal.run([str(install.command), "install"])
        entry = autostart_entry(install)
        if WINDOWS:
            entry = install.data / f"{NAME}.xml"
        written = entry is not None and entry.is_file()
        print(f"  observed: exit status {status}; the entry is written: {written}", flush=True)
        if written and entry is not None:
            try:
                program = autostart_program(entry)
            except (OSError, ValueError, SystemExit, ElementTree.ParseError) as problem:
                print(f"  observed: the entry could not be read: {problem!r}", flush=True)
                return
            names = os.path.normcase(program) == os.path.normcase(install.command)
            print(f"  observed: the entry starts the command: {names} ({program!r})", flush=True)


def autostart_entry(install: Install) -> Path | None:
    """The file `autogpt-shim install` wrote for the account, outside the
    installer's own folder."""
    home = Path(install.terminal.env["HOME"])
    pattern = "Library/LaunchAgents/*.plist" if MACOS else ".config/systemd/user/*.service"
    found = sorted(home.glob(pattern))
    return found[0] if found else None


def folder_size(folder: Path) -> int:
    return sum(path.lstat().st_size for path in folder.rglob("*") if path.is_file())


def prove_released(address: str, tag: str, scratch: Path) -> None:
    """--release: the download of the release `tag`, from GitHub."""
    own_home, at_home, folder, marker = hostile_environment(scratch)
    del own_home
    prove_release(address, Terminal(scrubbed(at_home), folder), tag)
    with stage("Nothing of this machine's Python was used"):
        expect(not marker.exists(), "none of the traps set for a Python of this machine ran")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--archive", type=Path, help="a build that build_standalone.py made")
    what.add_argument(
        "--release", metavar="TAG", help="install that release's download, from GitHub"
    )
    parser.add_argument(
        "--sandbox", type=Path, help="keep everything inside this folder, and keep it"
    )
    arguments = parser.parse_args()
    # The proof prints the paths it checks, one of them under a home folder
    # named in other alphabets. A Windows runner's output is in a code page
    # that has no such characters, and the line must still be printed.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    if arguments.archive is not None and not arguments.archive.is_file():
        parser.error(f"{arguments.archive} is not a file")
    if this_target() not in TARGETS:
        raise SystemExit(f"No build is made for this computer ({this_target()}).")

    with contextlib.ExitStack() as tidy:
        if arguments.sandbox:
            arguments.sandbox.mkdir(parents=True, exist_ok=True)
            # Resolved, as the program reports its own path: macOS keeps its
            # temporary folders behind a link, and Windows has short names.
            scratch = Path(tempfile.mkdtemp(prefix="run-", dir=arguments.sandbox)).resolve()
        else:
            scratch = Path(
                tidy.enter_context(tempfile.TemporaryDirectory(prefix="prove-install-"))
            ).resolve()
        tidy.enter_context(account_path_put_back())
        public = tidy.enter_context(served(PUBLIC))
        if arguments.release is not None:
            prove_released(public.address, arguments.release, scratch)
        else:
            prove_build(public, arguments.archive, scratch, tidy)
    print("\nPROVED", flush=True)


if __name__ == "__main__":
    main()
